# Independent review of the closed idle-query E2E attempts

2026-12-07. Offline review only; no GPU, HTTP or service operation. The checked
inputs are the closed `eval-base-full-a1` and `eval-fix-full-a1` artifacts.
Machine audit: [final-independent-review.json](final-independent-review.json).
Reproduction: `.venv/bin/python -B build-info/audit-final-evidence.py` (CPU only).

**Outcome:** the candidate resolves the observed serving trigger on the tested
evaluation configuration. The transition and bounded quality diagnostics also
pass their saved gates. No new blocking source or evidence inconsistency was
found. This is not proof of universal backend support, paired accuracy
improvement, or a speedup.

## Source and command binding

- PR commit: `fda2a54efd6d1c35aa6b38ae4791245422cfa278`, on
  `8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1`; two files, 128 additions and
  6 deletions, including 23 added product lines. Author/committer and DCO are
  `xiaoleihan <xiaoleihan@tencent.com>` with Codex co-author attribution.
- Unit/distributed tests ran on 8a2b working trees. Manager and test hashes
  remain byte-identical to fda2; saved test-time HEADs are not relabeled.
- E2E trees both include evaluation-only historical patches associated with
  #62998 and #68630. Recompared all **10,209 tracked entries**, including
  symlink targets: only `vllm/v1/worker/gpu/pcp_manager.py` differs.
- Baseline recorded diff hash `9948144e593acaffae924794fc382db4f80e0bf53cc3991e4e797f4bac84cdc1`;
  candidate `5065cc7465110e7f424b2fc39230a9be21d2bd1b4532d2eaf1850ec5165411be`.
  Both saved source patches, manager hashes and source/native manifest hashes
  match. The shared native manifest records the fresh 8a build and 2,126 reused
  artifacts; this audit validates its binding, not a new native build.
- Saved process argv binds to each launch. Aside from the source variant, server
  argv and saved environment overrides are identical: PCP2/TP4/DP1/DCP1, EP,
  MTP3, Humming, FLASHMLA_SPARSE, FP8 MLA cache, FULL_AND_PIECEWISE, APC off.
  Engine seed is 0; request seed is 42. Per-variant mutable caches are separate.

## Raw responses and scoring

All request fields, request fingerprints and raw/decoded response consistency
were checked. Re-ran the frozen scorer on every successful response and checked
every returned score field and final summary. Its five scoring functions are
AST-identical to the previously frozen scorer, and inputs differ from the
original frozen first 128 GSM8K records only by served-model alias.

| Closed stage | Responses | Correct | Blocking anomalies | Client exit |
| --- | ---: | ---: | ---: | ---: |
| Baseline trigger | 1 error record | no valid model score | 1 | 1 |
| Candidate same trigger | 1 HTTP 200 | 1 | 0 | 0 |
| Candidate C1→C8→C1 | 10 HTTP 200 | 10 | 0 | 0 |
| Candidate frozen GSM8K indices 0–127 | 128 HTTP 200 | 126 | 0 | 0 |

Candidate totals are **139 responses over 128 distinct inputs**, since the
trigger/transition reuse subset questions. All responses finish with `stop`;
there is no reasoning fallback or protocol anomaly. Wrong items are preserved:
index 12 gives 12 versus target 13; index 119 gives 2476923/25 versus 95200.
The saved 128-item diagnostic gate requires at least 120 correct and zero
blocking anomalies; it was not relaxed. Prompts are 554–655 tokens, max output
2,048, greedy temperature 0 and reasoning effort low. This is a bounded
diagnostic, **not full GSM8K, paired baseline accuracy, or an improvement**.

## Nonzero MTP and phase boundaries

Each metrics-before snapshot equals the preceding metrics-after for the four
aggregate MTP counters. Nonempty finite counter samples and nonnegative deltas
were checked. Each phase ends with running=waiting=0 in its saved metrics.

| Phase | Draft events | Drafted / verified tokens | Accepted | Mean acceptance length |
| --- | ---: | ---: | ---: | ---: |
| Trigger | 32 | 96 / 96 | 59 | 2.843750 |
| Transition | 373 | 1,119 / 1,119 | 710 | 2.903485 |
| GSM128 | 4,123 | 12,369 / 12,369 | 8,044 | 2.951007 |
| Aggregate | 4,528 | 13,584 / 13,584 | 8,813 | 2.946334 |

Mean acceptance length is `1 + accepted / draft_events`; aggregate acceptance
is 64.877797%. The totals are metrics deltas, not a sum of cumulative logs or
throughput measurements. Six successive server `/metrics` records bracket the
three phases at LF lines 5199–5484, 5503–6714 and 6723–11462; their chat HTTP 200
counts are exactly 1, 10 and 128. No error-pattern match occurs within them.

## Actual layout and failure scope

After startup, baseline logs one-request decode `[4,0]`: each of eight workers
has two records, with zero local tokens on PCP1. All four PCP1/TP workers reach
the DeepGEMM C++ host schedule-shape assertion documented in
[native-contract-review.md](native-contract-review.md). The operator then
stopped the failed service. The final `RemoteDisconnected` is operator-induced,
not a spontaneous HTTP 500 or natural timeout. No valid paired baseline
accuracy score exists.

Candidate one-request decode records `[4,4]` and local tokens 4 on **all eight
workers**, 129 records per worker (1,032 total). Phase counts are 264/736/32
worker records for trigger/transition/GSM128. Eight-request decode `[16,16]`
also appears in 2,968 worker records. These are host layout observations, not
independent trials or per-kernel graph traces. The Q/context/schedule dimensions
in the native-contract explanation remain source-derived, not instrumented.

Both first requests log `_per_token_group_quant_fp8_colmajor` Triton JIT during
inference. No candidate runtime error-pattern match is visible. This does not
prove absence of every internal compilation or asynchronous kernel defect, and
these diagnostic timings are not a controlled performance comparison.

## Stop and remaining publication work

All client records are closed. Both saved stop records have no remaining owned
processes. Candidate framework force-kill warnings occur after all 139 responses
and the final metrics snapshot; do not label the run warning-free or its stop
unqualified graceful. Root separately owns original-service restoration.

Static diff review adds no new host read/synchronization or collective. This
E2E launch did not set `VLLM_GPU_SYNC_CHECK=error`; such runtime coverage is not
claimed. Other topologies, long prompts, quantization/backends and the cost of
replica attention/MoE work remain unmeasured here. Local source validation is
complete for the stated scope. Public evidence/discussion URLs and final PR
assembly remain root's tasks; no new permission or upstream approval is inferred.
