# PCP O-projection activation-exchange evidence

This is the complete local evidence attachment for an AI-assisted experimental AGRS Draft PR. The human owner has authorized publication of code and the related test evidence. That authorization does not make the change ready to merge, establish human test/review accountability, or erase the failures below. This attachment is separate from the vLLM product diff.

**All ten selected attempts have final outcomes: eight complete, one blocked by full-model output integrity (PCP4-A2A), and one operator-aborted startup (PCP4-AGRS).** Complete arms include every 11-profile × 3-repeat benchmark, 264 measured groups overall, plus their external warmups. No failed arm was retried or replaced. All negative and positive results are included.

## Source identities and scope

- Measured upstream ancestor: `d4d5313884d22fa94973c61919dcda97b8a75084`.
- Common measured baseline: `f8bde9c853c650a60290524834927b1268fc1639`.
- Measured A2A: `1bc3ed00bef6f4a471c7c0806ad23b7dcccbfe35`.
- Measured AGRS: `5cab840c7d23d4be9f57f7c76e2f639c98b98451`.
- Publication head `491003c7db0f40aca31ebe127a776bb9030708bf` has parent `8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1`. This distinct source has passed pre-commit and CPU export tests: **37 passed, 6 deselected in 29.63s**, exit 0, CUDA uninitialized. Saved runner/log/result and pre-commit output are under `tests/publication/`. **No new-main full-model/GPU rerun is claimed.**
- The common measured baseline contains historical compatibility patches 01/#62998,04/FULL idle-padding and05/#68630. These are test prerequisites, not undisclosed O changes or claims that fresh main independently reproduces every old defect.
- As checked by the coordinator on 2026-12-06, #62998 and #68630 have public before/after reproducers and remained open/unmerged. Historical 04 has a prior B1/MTP FULL idle reproduction plus source analysis; no independent reproducer on fresh 8a/native dependencies was run here. Unchanged Python files do not establish unchanged behavior after native/DeepGEMM updates. PR states are dated observations, not permanent facts.
- Open [#69903](https://github.com/vllm-project/vllm/pull/69903), reviewed at `aff969b18182dd49f2428bc6c0998ea2366c0338`, contains a directly overlapping generic zero-query indexer fix. It was **not** substituted for historical 04 or runtime-tested in this matrix. Reuse or split that existing work instead of proposing a duplicate 04 fix. See [the dated source review](sources/patch04-existing-work-review.md) for the separate FlashMLA guard in #68585 and current DeepGEMM static checks; these do not substitute for a new GPU reproducer.
- The three measured trees share the same compatibility prerequisite. Their O-only patches and source manifest are in `sources/`. Historical native-boundary/unit evidence remains bound to the older SHAs explicitly listed in its files.

AGRS implements **activation AllGather → local feature slice → sharded O → PCP ReduceScatter**. It matches the actual ABO helper path, whose outer comment mentioned all-to-all but whose helper used all-gather/slice. The alternative A2A path is **activation A2A → sharded O → PCP ReduceScatter**. There is no second A2A. Both return to the existing PCP token owner; the original outer TP reduction remains separate.

AGRS is the proposed publication scope because it is the smaller implementation, follows the actual ABO path and showed greater PCP8 nominal KV capacity here. It is **not** selected as a universal throughput winner. Same-topology candidate/off comparisons evaluate O; comparisons against TP8 also change attention/GEMM/communication/layout and scheduling. In the measured community source, ShardQ eligibility requires PCP1 and further per-step prefill gates; CLI true alone does not prove execution, and no per-call trace establishes that every TP8 prefill used it.

## Configuration and raw quality

8 NVIDIA H20 GPUs; TP×PCP=8, DP1/DCP1; local GLM-5.3-W4AFP8-labelled checkpoint, 78 main layers + 1 MTP O; BF16 activations, block 128 FP8 O, W4AFP8/Humming experts, FP8 DS-MLA KV; EP, MTP3, graph CLI FULL_AND_PIECEWISE, maxlen 131072, maxseq 32, batch 8192, uniform GPU utilization 0.93, APC disabled. Engine seed 0 and request/dataset seed 42 are distinct. Public model metadata matches `PhalaCloud/GLM-5.3-W4AFP8` revision `03179e95916f9f79a92536e76da63f9251d93d4f`; **full weight-byte identity is not proved**.

Full quality is fixed GSM8K 1319, 4-shot, C24, temperature 0, seed 42, max_tokens 2048,reasoning_effort low. The strict scorer, exact requests, original response bodies/content/reasoning and CLI output are included. The candidate gate permits at most 6 fewer correct than its same-topology off and requires zero blocking anomalies plus coverage/path/identity checks. A few changed answers do not establish accuracy improvement.

| Arm (TP/PCP) | Correct/1319 | Blocking | Status | Benchmark |
|---|---:|---:|---|---|
| pcp8-off (1/8) | 1271 | 0 | complete | 33/33 complete |
| tp8-off (8/1) | 1274 | 0 | complete | 33/33 complete |
| pcp8-a2a (1/8) | 1275 | 0 | complete | 33/33 complete |
| pcp8-agrs (1/8) | 1279 | 0 | complete | 33/33 complete |
| pcp4-off (2/4) | 1273 | 0 | complete | 33/33 complete |
| pcp4-a2a (2/4) | 1271 | 1 | failed | unrun |
| pcp4-agrs (2/4) | unrun | — | startup_aborted | unrun |
| pcp2-off (4/2) | 1278 | 0 | complete | 33/33 complete |
| pcp2-a2a (4/2) | 1276 | 0 | complete | 33/33 complete |
| pcp2-agrs (4/2) | 1275 | 0 | complete | 33/33 complete |

- PCP4-A2A: 1271 versus off 1273 satisfies the count tolerance but one response exhausted 2048 output tokens, `finish_reason=length`, empty content and **6232 characters of reasoning**, causing the unchanged integrity gate to block. No performance or post-benchmark memory was run. The full raw response and unchanged scorer are included; no FP8/NCCL root cause is inferred from this one truncation.
- PCP4-AGRS: startup remained at MTP decode FULL 0/15. The operator stopped the readiness helper after 680.67 seconds, before its 2400-second deadline, after two CPU stack samples 95 seconds apart showed all eight workers at graph-entry device synchronization. This is **startup_aborted**, not a natural timeout, quality failure or proven NCCL deadlock. No ready/quality/performance result is invented.
- PCP2-AGRS passed with 1275, blocking0; versus PCP2-off 1278, 6 correct→wrong and 3 wrong→correct (net−3). Against A2A 1276 the descriptive pairing is 6 regressions / 5 improvements. These do not replace the same-off gate.

## Full same-topology performance table

Each cell is `TTFT change% / TPOT change% / total-token-throughput change%`, computed from the median of three run-level means/throughputs. Latency negative and throughput positive are favorable. All raw repeats, min/max, request vectors, input fingerprints, counters and MTP metrics are in `summary/matrix.json` and `results/ARM/bench/`. Ranges are not confidence intervals or independent restart samples.

| Input/output/concurrency | PCP8 A2A/off | PCP8 AGRS/off | PCP2 A2A/off | PCP2 AGRS/off |
|---|---|---|---|---|
| 4096 / 256 / 16 | -3.865 / +2.604 / -1.097 | +10.431 / -0.319 / -1.408 | -0.168 / +5.489 / -3.601 | -0.608 / +1.965 / -2.824 |
| 8192 / 32 / 1 | +4.072 / +5.691 / -4.526 | +10.138 / +10.043 / -9.223 | +2.193 / +15.908 / -4.668 | +2.453 / +6.683 / -3.419 |
| 8192 / 32 / 8 | +10.321 / -2.041 / -3.578 | +12.546 / +5.546 / -7.778 | -3.088 / +5.878 / -2.097 | +1.943 / +2.633 / -1.953 |
| 128 / 256 / 1 | -7.032 / -0.314 / +0.362 | -3.685 / -3.817 / +3.793 | +1.519 / +11.331 / -9.699 | -1.933 / +14.127 / -11.597 |
| 128 / 256 / 8 | +0.071 / -2.165 / +0.969 | -3.141 / -9.890 / +12.697 | +1.730 / +5.388 / +1.013 | +1.590 / -0.075 / +5.327 |
| 16384 / 128 / 1 | +4.625 / -1.902 / -1.597 | +10.125 / -5.906 / -3.026 | +2.135 / +10.032 / -3.727 | +2.426 / +15.250 / -5.090 |
| 16384 / 128 / 8 | -2.588 / +4.785 / -3.730 | +3.723 / +10.010 / -7.454 | +5.107 / +1.858 / -2.344 | +4.281 / +1.671 / -2.423 |
| 32768 / 128 / 1 | +4.566 / -2.946 / -2.328 | +10.613 / -1.511 / -6.456 | +2.212 / +17.226 / -3.879 | +2.544 / +11.310 / -3.462 |
| 32768 / 128 / 8 | -27.534 / +53.897 / +1.108 | -36.730 / +83.199 / -1.999 | +13.279 / -3.035 / -2.065 | +1.013 / +2.544 / -2.277 |
| 65536 / 128 / 1 | +4.567 / -0.236 / -3.676 | +10.200 / -1.513 / -7.618 | +2.041 / +7.624 / -2.383 | +2.474 / +11.032 / -3.045 |
| 65536 / 128 / 8 | -9.219 / +77.368 / +0.017 | -5.804 / +84.291 / -4.250 | -1.886 / +3.126 / -2.180 | -8.734 / +10.009 / -2.387 |

PCP8 AGRS decode C8 throughput **+12.697%** versus its off is a real positive observation with disjoint three-run ranges. Its C1 prefill TTFT is approximately 10.1–10.6% slower and other regressions remain. AGRS/A2A decode C8 is +11.616%, with a small 0.01159 token/s overlap between ranges. No independent reverse-order restart/MTP isolation was performed.

PCP2 A2A and AGRS each have 10/11 throughput medians below their off. AGRS decode C8 is +5.327% versus off but ranges overlap; versus A2A it is +4.270% with disjoint ranges in this run. Smaller favorable differences and all regressions remain in the data. Against new TP8, all PCP2 AGRS throughput values are lower (−33.79% to −45.83%); this is a cross-topology deployment observation, not isolated O causality.

All complete arms finished 792 measured + 66 warmup requests without failed requests, preemption or capacity markers. Zero preemption does not imply equal admission/queueing/KV residency. The 22 profile/phase input fingerprints match across all complete arms and repeats. Fixed seeds did not fix generated text or MTP verification-step counts; the PCP2-off decode C1 acceptance-rate span was 19.3849 percentage points.

## Memory: separate quantities

| Arm | O weight+scale GiB/rank | Nominal engine KV tokens | Evidence scope |
|---|---:|---:|---|
| tp8-off | 0.926007271 | 677696 | ready/post complete |
| pcp8-off | 7.408058167 | 153408 | ready/post complete |
| pcp8-a2a | 0.926007271 | 220544 | ready/post complete |
| pcp8-agrs | 0.926007271 | 242944 | ready/post complete |
| pcp4-off | 3.704029083 | 444352 | ready/post complete |
| pcp2-off | 1.852014542 | 559424 | ready/post complete |
| pcp2-a2a | 0.926007271 | 569024 | ready/post complete |
| pcp2-agrs | 0.926007271 | 578624 | ready/post complete |
| pcp4-a2a | 0.926007271 | 473088 | ready only; full quality failed, no benchmark/post |
| pcp4-agrs | unmeasured | unmeasured | startup aborted before ready |

Per-rank O saving is 6.482050896GiB (87.5%) at PCP8, 2.778021812GiB (75%, ready-only) at PCP4, and 0.926007271GiB (50%) at PCP2. These are measured O unique-storage differences, not identical full-process HBM savings. At PCP2, AGRS post-benchmark process HBM is actually 22/26MiB higher than off and 68/72MiB higher than A2A (ranks 0–3 / 4–7), while nominal KV capacity increases.

Nominal capacity is single-engine logical tokens, not multiplied by TP/PCP. Profile KV budget, final logical/rounded physical KV, per-process snapshots and the dedicated small-shape allocator interval are separate. No continuous NVML process peak or O-exclusive workspace is claimed. Host PID/GPU UUID identifiers are removed while rank-based memory values remain.

## Native FP8 numerical failures remain failures

The old d4 boundary scan at A2A `b717cf1a6515b5f909fa09072f08a573472a0b62` and AGRS `45067a93cc8e3764d15cb43b313aaf2c524e0790` has 144 native passes / 144 failures and 288 matched-M passes, at each eager/G1/G2 comparison stage. The unchanged limits are relative RMS≤2%, relative max≤5%, finite required. Native failures coincide with tested localM<32≤PCP×M samples; relative RMS is approximately 3.6–4.1%. Later A2A ca861ff3 M17 follow-up remains 24 native failures / 24 matched passes. These are original-source diagnostics, not new-main reruns.

The formal O branches did not modify FP8 dispatch/thresholds or add M17/M32 exceptions. Matched-M is diagnostic, not a native pass. Dispatch attribution is based on shape/source/config, not a captured low-level kernel trace. The user allowed full-model performance comparisons after the original full-quality gate passed; this does not relabel native failures or equate layer relative error with task accuracy percentage points.

## Contents, redaction and verification

- `results/`: all quality responses and benchmark raw vectors/logs/recorded commands; complete arm counts and failures are retained.
- `summary/matrix.json`: source-bound quality, same-topology, cross-topology and transport comparisons including unavailable outcomes.
- `native-fp8/`: raw rank records, full boundary summary, old commands and the explicit failure report.
- `memory/`: original rank-based measurements with process/UUID identity fields removed. No production snapshot or private environment is included.
- `protocol/`: original scoring/client policy and frozen requests; path placeholders may need configuring for a live reproduction.
- `sources/`: exact measured changes, dependency/model identity; no model weights.
- `tests/`: original saved pytest/pre-commit output and recorded old commit identity. The old pytest command was not separately saved; its reproduction command is labelled reconstructed.
- [REPRODUCE.md](REPRODUCE.md): actual-argument boundaries, public model pin, startup/workload/quality commands and offline replay.
- `EXPORT-MANIFEST.json`: original-local-file SHA commitments and exported SHA/size, with explicit redaction transformations. Exported files are not falsely presented as byte-identical to local raw files.

Only known metadata paths/identity fields are redacted. One credential-shaped model-generated string in a benchmark `generated_texts` element was conservatively withheld; all other benchmark fields and numerical metrics remain unchanged. No actual credential value appears in the redaction audit. Quality request/response content and all scoring-relevant fields remain unchanged. Private production recovery artifacts, complete environments, host PIDs, GPU UUIDs and internal addresses are excluded.

Run `.venv/bin/python -B verify_public.py` for offline hash/raw-score/vector/statistic consistency checks. It does not import a model, run GPU code, start a server or send HTTP. A successful export check means internally consistent evidence, **not all experimental arms or numerical criteria passed**. AI assistance was used to implement, run, analyze and prepare this evidence. Human accountability and review remain the submitter’s responsibility.
