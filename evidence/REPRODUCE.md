# Reproduction commands and setup outline

These commands describe the saved experiment using portable paths. They require an isolated eight-H20/SM90 GPU allocation, the original type of GLM-5.3-W4AFP8 checkpoint, and a compatible private environment. This document does not start a service. Completed candidate results are trigger: 1/1, transition: 10/10 and GSM128: 126/128 with zero anomalies; raw evidence is included. The exact recorded argv/source/native hashes take precedence over this reconstructed setup outline.

## Source trees and environment

Define paths to the extracted evidence, fresh repository, private environment and local checkpoint. The archive contains no weights, production snapshot or private Python environment.

```bash
export EXPERIMENT_ROOT="$PWD/pcp-idle-query-repro"
export EVIDENCE_ROOT="$PWD/pcp-idle-query-evidence"
export MODEL_PATH="/path/to/GLM-5.3-W4AFP8"
export BASE=8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1
mkdir -p "$EXPERIMENT_ROOT"
uv venv --python 3.14 "$EXPERIMENT_ROOT/.venv"
git clone https://github.com/vllm-project/vllm.git "$EXPERIMENT_ROOT/repository"
git -C "$EXPERIMENT_ROOT/repository" worktree add --detach "$EXPERIMENT_ROOT/eval-base" "$BASE"
git -C "$EXPERIMENT_ROOT/repository" worktree add --detach "$EXPERIMENT_ROOT/eval-fix" "$BASE"
for variant in eval-base eval-fix; do
  git -C "$EXPERIMENT_ROOT/$variant" apply \
    "$EVIDENCE_ROOT/build-info/eval-preparation/01_62998_current_source.diff" \
    "$EVIDENCE_ROOT/build-info/eval-preparation/05_68630_moe_deferred_tp_reduce.diff"
done
git -C "$EXPERIMENT_ROOT/eval-fix" apply \
  "$EVIDENCE_ROOT/build-info/eval-preparation/04-idle-query-current.diff"
```

Provision the private venv according to `build-info/build-toolchain.json` and `observed-packages.log` before building. Observed versions include Python 3.14.10, PyTorch 2.14.0 with CUDA 13.0 build, Triton 3.8.0, FlashInfer 0.7.6.post1, Humming 0.1.20 and NCCL 2.31.2. The retained environment's PyTorch metadata requested NCCL 2.30.7; that inherited mismatch is recorded, not silently resolved. The compilation toolchain used CUDA 13.2/nvcc 13.2.86 and GCC 13.3.0. Public wheel availability and a fully reproducible package installer are outside this evidence bundle; do not claim that a newly resolved dependency set is identical.

DeepGEMM must be `e9ba7349966c8fb96d89a2d3475d36d7b62feb7c`; FlashMLA is `b18ed7442d7da2fdc38eac11436e28acc04cb1e6`. Other exact dependency commits are in `external-source-pins.json`. Build both sides from the same native sources/toolchain with `TORCH_CUDA_ARCH_LIST=9.0`, then verify native and generated Python artifact identity. The original experiment built once and copied the audited artifacts, including generated FlashMLA wrappers, to both worktrees; the public bundle contains hashes, not native binaries. Installing or selecting a pre-existing wheel without verifying those artifacts is a different experiment.

The observed build commands used `cmake -S baseline -B native-build -G Ninja`, Release/CUDA, explicit private `VLLM_PYTHON_EXECUTABLE`, `CMAKE_CUDA_COMPILER` and install prefix, `NVCC_THREADS=2`, compile pool 16, followed by build/install of `_deep_gemm_C` and then all targets. Exact pins and artifact hashes are retained separately. This is a setup description, not evidence that this portable reconstruction has been executed.

## Runtime template and exact serving parameters

Use the same environment for both variants; change only `VARIANT` and the isolated runtime cache root. `PYTHONPATH` selects the evaluation tree. The original interfaces were `bond1` and eight `mlx5_bond_*` HCAs; adapt their names to the test host and record that change instead of pretending another fabric is identical.

```bash
export VARIANT=eval-base  # use eval-fix for the second isolated server
export IDLE_SOURCE="$EXPERIMENT_ROOT/$VARIANT"
export PYTHONPATH="$IDLE_SOURCE:$EXPERIMENT_ROOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_RUST_FRONTEND=0 VLLM_PLUGINS=''
export VLLM_SERVER_DEV_MODE=1 VLLM_LOGGING_LEVEL=DEBUG
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1
export NCCL_CUMEM_HOST_ENABLE=0 NCCL_NVLS_ENABLE=0 NCCL_DEBUG=WARN
export NCCL_NET_GDR_READ=0 NCCL_IB_DISABLE=0 NCCL_IB_GID_INDEX=3
export NCCL_IB_SL=3 NCCL_IB_TC=160 NCCL_IB_TIMEOUT=22
export NCCL_IB_CUDA_SUPPORT=1 NCCL_IB_QPS_PER_CONNECTION=4
export NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8
unset PYTORCH_CUDA_ALLOC_CONF
export VLLM_CACHE_ROOT="$EXPERIMENT_ROOT/cache/$VARIANT/vllm"
export DG_JIT_CACHE_DIR="$VLLM_CACHE_ROOT/deep_gemm"
export TORCHINDUCTOR_CACHE_DIR="$EXPERIMENT_ROOT/cache/$VARIANT/torchinductor"
export TRITON_CACHE_DIR="$EXPERIMENT_ROOT/cache/$VARIANT/triton"
export HUMMING_CACHE_DIR="$EXPERIMENT_ROOT/cache/$VARIANT/humming/cache"
export HUMMING_TMP_DIR="$EXPERIMENT_ROOT/cache/$VARIANT/humming/tmp"
export CUDA_CACHE_PATH="$EXPERIMENT_ROOT/cache/$VARIANT/cuda"
export FLASHINFER_WORKSPACE_BASE="$EXPERIMENT_ROOT/cache/$VARIANT/flashinfer"
export TVM_FFI_CACHE_DIR="$EXPERIMENT_ROOT/cache/$VARIANT/tvm-ffi"
export CUTE_DSL_CACHE_DIR="$EXPERIMENT_ROOT/cache/$VARIANT/cute-dsl"
export TORCH_EXTENSIONS_DIR="$EXPERIMENT_ROOT/cache/$VARIANT/torch-extensions"
cd "$IDLE_SOURCE"
"$EXPERIMENT_ROOT/.venv/bin/python" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-pcp-idle-query --host 127.0.0.1 --port 18042 \
  --max-model-len 131072 --max-num-seqs 32 --max-num-batched-tokens 8192 \
  --trust-remote-code --scheduling-policy priority \
  --enable-expert-parallel --enable-ep-weight-filter \
  --kv-cache-dtype fp8_ds_mla --gpu-memory-utilization 0.93 \
  --moe-backend humming --enable-auto-tool-choice \
  --tool-call-parser glm47 --reasoning-parser glm47 \
  --tensor-parallel-size 4 --prefill-context-parallel-size 2 \
  --decode-context-parallel-size 1 --data-parallel-size 1 \
  --block-size 64 --cp-kv-cache-interleave-size 1 \
  --attention-config '{"backend":"FLASHMLA_SPARSE","sparse_mla_shard_q":true,"sparse_mla_shard_q_min_tokens":1024,"sparse_mla_shard_q_mode":"default"}' \
  -cc '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --no-enable-prefix-caching
```

Engine seed is the default 0. Request seed is 42; they are not the same setting. The model's W4AFP8 quantization is detected from its config; no alternate FP8 dispatcher or special query-width threshold is added. The old O-projection observer extension is intentionally absent on both E2E sides. DEBUG uses existing logs; it is not a performance run. Preserve the actual graph/path observations rather than inferring them only from CLI flags.

The original run also used private `TMPDIR`, HF/UV/config caches and venv. Supply fresh equivalents for a new environment. Mutable runtime/JIT caches above are per variant, while the experiment shared its private venv/native/HF/UV/TMP resources. These commands do not manage or restore anyone's production service; run only in a separately allocated test environment.

## Fixed requests and quality client

Start the client only after the selected server is ready. Keep both server stdout/stderr and complete client outputs. Output directories must be new. Do not repeat a failed request to select a better answer. The loopback client has a 600-second per-request timeout; baseline's observed disconnect was caused by operator shutdown before that timeout.

```bash
"$EXPERIMENT_ROOT/.venv/bin/python" -B "$EVIDENCE_ROOT/validation/quality_client.py" \
  --suite trigger --output "$EXPERIMENT_ROOT/results/$VARIANT/trigger"

# Only after the repair's trigger is acceptable:
"$EXPERIMENT_ROOT/.venv/bin/python" -B "$EVIDENCE_ROOT/validation/quality_client.py" \
  --suite transition --output "$EXPERIMENT_ROOT/results/$VARIANT/transition"
"$EXPERIMENT_ROOT/.venv/bin/python" -B "$EVIDENCE_ROOT/validation/quality_client.py" \
  --suite gsm128 --output "$EXPERIMENT_ROOT/results/$VARIANT/gsm128"
```

The trigger is GSM8K index0 from the frozen current input file, observed at 595 prompt tokens on the baseline. It is not the old 704-token historical diagnostic request. Transition submits 1 → 8 → 1 requests, waiting for each wave to finish. Concurrency is intent, not proof that the scheduler formed one batch; actual rank/graph logs must confirm the executed layouts. GSM128 takes indices 0..127, C8, four-shot prompts, temperature 0, request seed 42, reasoning_effort low, max_tokens 2048. Preserve explicit-answer scoring, all reasoning/content and raw responses. The gate is zero blocking anomalies and ≥120/128 correct; it does not establish unchanged full-model accuracy.

The exported `quality-manifest.json` records original hashes. Frozen input objects and pure scorer are intended to remain byte-identical; the public verifier checks exported hashes and re-scores every saved response. If privacy redaction changes any prompt, export must stop. If a response needs redaction, the resulting score and diagnostics must remain identical or publication is blocked.

## Regression tests

Use parent plus the exact new test file for the red run; candidate product/test bytes are mapped to fda by `publication-20261207/source/commit-mapping.json`. Do not label a test run as executed on fda if its original log recorded the earlier dirty tree. `validation/unit-a1/*/command.json` and raw pytest summaries are the exact observed commands; the following are portable path reconstructions:

```bash
"$EXPERIMENT_ROOT/.venv/bin/python" -B -m pytest -v -s \
  tests/v1/worker/test_gpu_pcp_manager.py \
  -k idle_full_decode_has_valid_query_without_duplicate_kv \
  --basetemp="$EXPERIMENT_ROOT/results/new-unit-tmp"

"$EXPERIMENT_ROOT/.venv/bin/python" -B -m pytest -v -s \
  tests/v1/worker/test_gpu_pcp_manager.py \
  --basetemp="$EXPERIMENT_ROOT/results/new-manager-tmp"

# Four-GPU external ownership check; set IDLE_SOURCE/PYTHONPATH to the chosen unit tree.
"$EXPERIMENT_ROOT/.venv/bin/python" -B "$EVIDENCE_ROOT/validation/check-hidden-restore.py" \
  --world-size 4 --output "$EXPERIMENT_ROOT/results/new-hidden-check" --execute
```

Select one GPU for manager pytest and four GPUs for the external check, matching the original explicit allocations. The external graph check validates hidden-state restoration and changed-input replay per layout. It does not execute attention/MTP or prove real KV kernel write counts. The raw baseline failure and early exit are retained, not converted to a skipped test.

The publication preparer did not execute these reconstructed examples. The coordinator executed the recorded local commands and sealed both attempts; original command arrays and outcomes are included. No performance experiment was run.

## Launch-plan metadata versus actual execution

The saved `launch.json` retains `execute: false` and the original warning because `launch-eval.py` generated a plan. The coordinator’s `engine_service.py` then consumed its `command` and `env_overrides` to start the actual server. Readiness, server/source logs and client results are the execution evidence. The original launch metadata is not rewritten. The private lifecycle helper and production snapshots are intentionally absent from this package.

Candidate stop completed with no owned processes remaining. The external controller used SIGTERM without further escalation, while framework-internal cleanup emitted force-kill warnings after requests completed. Those raw warnings and the first-request JIT warnings are retained. Neither is suppressed or recast as an inference failure; no performance claim relies on these runs.
