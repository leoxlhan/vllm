"""External real-PCP ownership and changed-input CUDA graph validation."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import replace
from datetime import timedelta
from pathlib import Path


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def worker(rank, world_size, rendezvous, output):
    import numpy as np
    import torch
    import torch.distributed as dist
    import vllm
    from vllm.config import (
        CUDAGraphMode,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        get_pcp_group,
        get_world_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    output = Path(output)
    source = Path(os.environ["IDLE_SOURCE"]).resolve()
    assert Path(vllm.__file__).resolve() == source / "vllm/__init__.py"
    log = (output / f"rank-{rank}.jsonl").open("x", buffering=1)

    def record(event, **fields):
        log.write(json.dumps({"event": event, "time": time.time(), **fields}) + "\n")

    config = VllmConfig(
        parallel_config=ParallelConfig(prefill_context_parallel_size=world_size)
    )
    record("worker_start", pid=os.getpid(), rank=rank, source=str(source))
    cases = []
    try:
        torch.accelerator.set_device_index(rank)
        device = torch.device("cuda", rank)
        with set_current_vllm_config(config):
            init_distributed_environment(
                world_size=world_size,
                rank=rank,
                local_rank=rank,
                distributed_init_method=rendezvous,
                timeout=timedelta(seconds=180),
            )
            initialize_model_parallel(prefill_context_model_parallel_size=world_size)
            pcp = get_pcp_group()
            assert pcp.ranks == list(range(world_size))
            assert pcp.rank_in_group == rank
            cpu_group = get_world_group().cpu_group
            for query_len in (1, 4):
                capacity = world_size * query_len
                buffers = InputBuffers(world_size, capacity, device)
                manager = PCPManager(
                    world_size,
                    rank,
                    device,
                    shard_decode_requests=True,
                    max_num_reqs=world_size,
                    max_num_tokens=capacity,
                )
                for step, batch_size in enumerate((1, world_size, 1)):
                    batch = InputBatch.make_dummy(
                        batch_size,
                        batch_size * query_len,
                        buffers,
                        is_padding=False,
                        uniform_token_count=query_len,
                    )
                    computed = np.arange(batch_size, dtype=np.int32) * 8 + 16
                    batch.input_ids.copy_(
                        torch.arange(batch.num_tokens, device=device) + step * 1000 + 7
                    )
                    batch.positions.copy_(
                        torch.tensor(
                            [p + i for p in computed for i in range(query_len)],
                            device=device,
                        )
                    )
                    batch.seq_lens.copy_(torch.from_numpy(computed + query_len))
                    batch = replace(
                        batch,
                        num_computed_tokens_np=computed,
                        seq_lens_cpu_upper_bound=torch.from_numpy(computed + query_len),
                    )
                    local = manager.partition_batch(
                        batch,
                        BatchExecutionDescriptor(
                            cg_mode=CUDAGraphMode.FULL,
                            num_tokens=2 * query_len,
                            num_reqs=2,
                            uniform_token_count=query_len,
                        ),
                    )
                    owner = rank if rank < batch_size else 0
                    source_rows = slice(owner * query_len, (owner + 1) * query_len)
                    contract = {
                        "rank": rank,
                        "num_tokens": local.num_tokens,
                        "query_lens": local.num_scheduled_tokens.tolist(),
                        "input_ids": local.input_ids[:query_len].tolist(),
                        "positions": local.positions[:query_len].tolist(),
                        "expected_ids": batch.input_ids[source_rows].tolist(),
                        "expected_positions": batch.positions[source_rows].tolist(),
                    }
                    contract["valid"] = (
                        contract["num_tokens"] == query_len
                        and contract["query_lens"] == [query_len]
                        and contract["input_ids"] == contract["expected_ids"]
                        and contract["positions"] == contract["expected_positions"]
                    )
                    contracts = [None] * world_size
                    dist.all_gather_object(contracts, contract, group=cpu_group)
                    record(
                        "input_contract",
                        query_len=query_len,
                        step=step,
                        batch_size=batch_size,
                        ranks=contracts,
                    )
                    assert all(item["valid"] for item in contracts), (
                        "FULL decode requires a valid owner query or replica on "
                        f"every execution rank: {contracts}"
                    )

                    def forward(local, manager):
                        hidden = torch.stack(
                            (
                                local.input_ids.float(),
                                local.positions.float(),
                                torch.full_like(
                                    local.input_ids, rank, dtype=torch.float32
                                ),
                            ),
                            dim=1,
                        )
                        hidden.masked_fill_(local.is_padding[:, None], -1000 - rank)
                        return manager.restore_hidden_states(hidden)

                    def expected(batch, query_len):
                        return torch.stack(
                            (
                                batch.input_ids.float(),
                                batch.positions.float(),
                                torch.arange(batch.num_reqs, device=device)
                                .repeat_interleave(query_len)
                                .float(),
                            ),
                            dim=1,
                        )

                    torch.testing.assert_close(
                        forward(local, manager),
                        expected(batch, query_len),
                        rtol=0,
                        atol=0,
                    )
                    dist.barrier(group=cpu_group)
                    with pcp.graph_capture() as context:
                        for _ in range(3):
                            forward(local, manager)
                        context.stream.synchronize()
                        dist.barrier(group=cpu_group)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=context.stream):
                            restored = forward(local, manager)
                    graph.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(
                        restored, expected(batch, query_len), rtol=0, atol=0
                    )
                    for replay in range(2):
                        # Public InputBatch buffers retain their captured addresses.
                        batch.input_ids.add_(257)
                        batch.positions.add_(3)
                        local.input_ids[:query_len].add_(257)
                        local.positions[:query_len].add_(3)
                        graph.replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(
                            restored, expected(batch, query_len), rtol=0, atol=0
                        )
                        record(
                            "changed_input_replay_passed",
                            query_len=query_len,
                            step=step,
                            batch_size=batch_size,
                            replay=replay + 1,
                            restored=restored.tolist(),
                        )
                    cases.append(
                        {
                            "query_len": query_len,
                            "step": step,
                            "batch_size": batch_size,
                            "eager_exact": True,
                            "graph_original_exact": True,
                            "changed_input_replays_exact": 2,
                        }
                    )
                    del graph, restored
                    dist.barrier(group=cpu_group)
            record("passed", cases=cases)
            write_json(
                output / f"rank-{rank}-result.json", {"rank": rank, "cases": cases}
            )
    except BaseException:
        record("failed", error=traceback.format_exc())
        raise
    finally:
        cleanup_dist_env_and_memory()
        record("cleanup_complete")
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, choices=(2, 4), default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source = Path(os.environ["IDLE_SOURCE"]).resolve()
    manifest = {
        "source": str(source),
        "source_head": subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_status": subprocess.check_output(
            ["git", "-C", str(source), "status", "--short", "--untracked-files=no"],
            text=True,
        ).strip(),
        "manager_sha256": hashlib.sha256(
            (source / "vllm/v1/worker/gpu/pcp_manager.py").read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "argv": sys.argv,
        "world_size": args.world_size,
        "query_lens": [1, 4],
        "batch_sequence": [1, args.world_size, 1],
        "graphs_per_rank": 6,
        "changed_input_replays_per_rank": 12,
        "execute": args.execute,
        "scope": "real PCP restore ownership, no model/attention/MoE execution",
    }
    print(json.dumps(manifest, indent=2), flush=True)
    if not args.execute:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "manifest.json", manifest)
    import torch.multiprocessing as mp

    started = time.time()
    try:
        mp.spawn(
            worker,
            args=(
                args.world_size,
                (args.output.resolve() / "rendezvous").as_uri(),
                str(args.output.resolve()),
            ),
            nprocs=args.world_size,
            join=True,
        )
    except BaseException:
        write_json(
            args.output / "summary.json",
            {"status": "failed", "error": traceback.format_exc()},
        )
        raise
    results = [
        json.loads((args.output / f"rank-{rank}-result.json").read_text())
        for rank in range(args.world_size)
    ]
    assert all(len(result["cases"]) == 6 for result in results)
    write_json(
        args.output / "summary.json",
        {"status": "passed", "seconds": time.time() - started, "results": results},
    )


if __name__ == "__main__":
    main()
