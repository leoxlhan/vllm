# Reproduction and recorded-command boundaries

This attachment preserves recorded commands in `results/ARM/launch.json`,
`results/ARM/bench/*.command.json`, benchmark CLI output, and detailed raw output.
`<MODEL_PATH>` and `<EXPERIMENT_ROOT>` replace private paths. Those JSON commands
are evidence, not directly runnable commands with the placeholders unchanged.
No command in this document was rerun while exporting this attachment.

## Source and environment

The measured upstream ancestor was
`d4d5313884d22fa94973c61919dcda97b8a75084`. The common serving baseline was
`f8bde9c853c650a60290524834927b1268fc1639`; A2A was
`1bc3ed00bef6f4a471c7c0806ad23b7dcccbfe35`; AGRS was
`5cab840c7d23d4be9f57f7c76e2f639c98b98451`.
The prerequisite and O patches in `sources/` reconstruct the measured source
changes; reconstructed commits need not have the same commit metadata/ID.

For example, prepare a fresh checkout and private environment, without changing
an existing installation:

```bash
git clone https://github.com/vllm-project/vllm.git vllm-pcp-experiment
cd vllm-pcp-experiment
git checkout d4d5313884d22fa94973c61919dcda97b8a75084
# EVIDENCE points to this extracted attachment. Apply the same prerequisites
# to off, A2A and AGRS trees; omit the O patch for the off baseline.
git apply "$EVIDENCE/sources/01_62998_current_source.diff"
git apply "$EVIDENCE/sources/04_pcp_empty_rank_full.diff"
git apply "$EVIDENCE/sources/05_68630_moe_deferred_tp_reduce.diff"
git apply "$EVIDENCE/sources/validated-agrs.patch"
uv venv --python 3.14 .venv
TORCH_CUDA_ARCH_LIST=9.0 VLLM_USE_PRECOMPILED=0 \
  uv pip install --python .venv/bin/python -e .
```

Build details and dependency versions can affect numeric dispatch and results.
`sources/observed-packages.txt` records the actual environment's package versions;
it is an observation, not a tested portable lockfile or a command claiming fresh
main has been benchmarked. Native libraries were shared by the three measured
source trees; main runtime/JIT caches were variant-specific. Python was3.14.10;
hardware was8 NVIDIA H20 GPUs. Supply suitable network interfaces for your host.
Private network addresses, interface bindings, process IDs and full environment
snapshots are intentionally not published.

The model directory was labelled GLM-5.3-W4AFP8. For public reproduction:

```bash
hf download PhalaCloud/GLM-5.3-W4AFP8 \
  --revision 03179e95916f9f79a92536e76da63f9251d93d4f \
  --local-dir "$MODEL_PATH"
```

Only config/index/README identity against that immutable public revision was
verified. Full weight-byte identity and the original local download revision
were not established. No weights are included. See `sources/public-model-identity.md`.

## Serving command

The following is a reconstructed portable command from the recorded argv, with
the same substantive settings. Select the source tree first. `PCP=1/2/4/8`
means physical`TP=8/4/2/1`. The formal matrix contains off at all four topologies
and both O variants at PCP2/4/8. AGRS/A2A selection is by source, not a new CLI flag.

```bash
PCP=2
TP=$((8 / PCP))
.venv/bin/python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name glm-pcp-o-proj --host 127.0.0.1 --port 18032 \
  --max-model-len 131072 --max-num-seqs 32 --max-num-batched-tokens 8192 \
  --trust-remote-code --scheduling-policy priority \
  --enable-expert-parallel --enable-ep-weight-filter \
  --kv-cache-dtype fp8_ds_mla --gpu-memory-utilization 0.93 \
  --moe-backend humming --enable-auto-tool-choice \
  --tool-call-parser glm47 --reasoning-parser glm47 \
  --tensor-parallel-size "$TP" --prefill-context-parallel-size "$PCP" \
  --decode-context-parallel-size 1 --data-parallel-size 1 \
  --block-size 64 --cp-kv-cache-interleave-size 1 \
  --attention-config '{"backend":"FLASHMLA_SPARSE","sparse_mla_shard_q":true,"sparse_mla_shard_q_min_tokens":1024,"sparse_mla_shard_q_mode":"default"}' \
  -cc '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --no-enable-prefix-caching
```

The original argv additionally used an external loopback-only worker observer
(`--worker-extension-cls pcp_probe.PCPProbe`). It collected scoped coverage,
memory metadata and two narrow loaded-module witnesses outside benchmark timing.
The portable command above omits that observer and is not a replacement for all
the original gates. Saved source/runtime/witness evidence is included in the
attachment; the server itself is never launched by the offline verifier.

Engine seed was default0 (no`--seed` flag in recorded server argv); dataset and
request seed were42. `dtype=torch.bfloat16` and `quantization=w4afp8` were resolved
from the model/defaults, not extra flags invented for this export. All arms used
the same MTP3, graph CLI, EP/Humming, FP8 KV, APC-off and0.93 memory utilization.
Actual MTP prefill capture used PIECEWISE and decode used FULL with the common
compatibility patches. ShardQ eligibility requires PCP1 in this measured code;
CLI true does not mean it executed for PCP>1 or for every TP8 prefill step.

## Quality and benchmark protocol

Inputs in `protocol/inputs/` are the exact fixed1319 GSM8K questions with4-shot
messages, plus12 smoke and14 coverage/supplement requests. Full accuracy used C24,
temperature0, request seed42, reasoning_effort low and max_tokens2048. The scorer
is included unchanged; it does not select a number using the gold answer.
Raw records retain content, reasoning, finish_reason and usage. Candidates had
to have no blocking anomaly and no more than6 fewer correct answers than the
same-topology off arm. Failures were not retried or removed.

After configuring the exported `protocol/common.py` model path to the same local
checkpoint (the fixed request messages/model alias stay unchanged), the recorded
quality-client invocation has this form:

```bash
.venv/bin/python "$EVIDENCE/protocol/accuracy.py" --arm pcp2-agrs \
  --suite full --output-dir "$NEW_QUALITY_RESULTS"
```

That command sends requests and is provided only for an explicitly controlled
reproduction. The attachment verifier below does not call it.

All33 benchmark groups use the recorded OpenAI completions CLI:11 shapes×3
repetitions,792 measured requests plus66 external warmups per complete arm.
Two external warmup requests per group were audited before the measured requests;
CLI readiness/internal warmup were both0. `bench_client.py` imposed a600-second
per-request timeout and stopped subsequent queued sends after the first failure,
with no retry. No timeouts occurred in the completed benchmark groups.

Example measured group, reconstructed with public paths:

```bash
.venv/bin/python "$EVIDENCE/protocol/bench_client.py" bench serve \
  --backend openai --base-url http://127.0.0.1:18032 --endpoint /v1/completions \
  --model glm-pcp-o-proj --tokenizer "$MODEL_PATH" --trust-remote-code \
  --dataset-name random --random-input-len 4096 --random-output-len 256 \
  --random-range-ratio 0.0 --random-prefix-len 0 --num-prompts 64 \
  --max-concurrency 16 --request-rate inf --ignore-eos --seed 42 \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --extra-body '{"cache_salt":"pcpo-pcp2-agrs-mixed-i4096-o256-c16-1","temperature":0,"seed":42}' \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --save-result --save-detailed --result-dir "$NEW_RESULTS" \
  --result-filename mixed-i4096-o256-c16.r1.raw.json \
  --metadata server_arm=pcp2-agrs profile=mixed-i4096-o256-c16 repetition=1 \
  phase=measured client_policy=pcpo-bench-v2 request_timeout_seconds=600 \
  ready_check_timeout_sec=0 internal_warmups=0 validation_seed=42 \
  target_input=4096 target_output=256
```

This example alone omits the prior two-request warmup and quality gate. Consult
the recorded warmup/measured commands and protocol sources to reproduce the whole
sequence. Exported harness files containing placeholders require configuring
the local model/source roots; their original hashes and export hashes are listed
separately. No production lifecycle/controller/snapshot or credentials are shipped.

Shapes(input,output,concurrency):4096/256/16;8192/32/1,8;128/256/1,8;
16384/128/1,8;32768/128/1,8;65536/128/1,8. Each C1 group has8 measured requests,
C8 has32, and C16 has64. Keep the negative results and the original order.

## Unit evidence and offline replay

Saved pytest summaries are exactly:

- AGRS at`45067a93cc8e3764d15cb43b313aaf2c524e0790`:
  `2 passed in 59.36s` (`tests/unit-agrs-final.log` and its`.commit`).
- A2A staging at`ca861ff385b64446018d1c7cc33d65f11e2e6f19`:
  `2 passed in 49.28s` (`tests/unit-a2a-staging.log` and
  `tests/a2a-staging-validation.commit`).

These old unit runs are not new tests on the later v3 serving commits or the
publication rebase. No separate original command sidecar was found. A
**reconstructed reproduction command**, based on the saved test path/log, is:

```bash
.venv/bin/python -m pytest tests/distributed/test_pcp_o_proj.py -v
```

To replay all exported full-quality scores, raw benchmark vectors/three-repeat
statistics and retained native FP8 outcomes without GPU/network/model imports:

```bash
uv venv --python 3.14 .venv
.venv/bin/python -B verify_public.py
```

The verifier checks export hashes and raw consistency. Passing it means the
attachment is internally consistent, not that all arms/numerical criteria passed.

## Publication-only CPU validation

Publication head `491003c7db0f40aca31ebe127a776bb9030708bf` (parent `8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1`) passed pre-commit and the exact saved CPU-only runner in `tests/publication/cpu-export-validation.py`: **37 passed, 6 deselected in 29.63s**, exit 0, CUDA remained uninitialized. Its JSON records the pytest selection. These are separate from the older GPU unit tests and f8/5cab full-model measurements. No new-head GPU or end-to-end execution is claimed.

The historical 04 compatibility patch has overlapping pending upstream work in [#69903](https://github.com/vllm-project/vllm/pull/69903). See `sources/patch04-existing-work-review.md`; neither that head nor a replacement for historical 04 was runtime-tested here.
