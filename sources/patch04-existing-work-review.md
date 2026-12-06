# Historical 04: existing upstream work and current DeepGEMM check

Read-only source/API review, 2026-12-06. No GPU, service request, model run,
dependency update, source edit or remote write. Fixed vLLM main inspected:
`8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1`.

## Recommendation

**Do not open a duplicate standalone historical-04 fix now.** Open
[#69903](https://github.com/vllm-project/vllm/pull/69903) already contains a
direct fix for the same zero-query indexer/DeepGEMM path. Request or reuse a
focused split of its generic indexer and FULL query-width changes, then validate
it on non-hybrid GLM-5.3. Its entire hybrid-model feature is not a suitable
prerequisite to copy wholesale. The present experiment used historical 04,
not #69903; describe #69903 as overlapping pending work, not as tested here.

[#68585](https://github.com/vllm-project/vllm/pull/68585) fixes a related but
different consumer of padding-only rows: FlashMLA sparse FP8 separate decode
metadata/forward. It does not replace the indexer fix. Both paths should be
covered before replacing the historical replica-query workaround. No current
main GPU reproducer was run in this review.

## Exact pending PRs and overlap

Status is the GitHub result observed on the review date; every PR below is open
and unmerged. The SHA is the reviewed head, not a tested dependency.

| PR / reviewed head | Actual change | Relation to historical 04 |
| --- | --- | --- |
| [#69903](https://github.com/vllm-project/vllm/pull/69903), `aff969b18182dd49f2428bc6c0998ea2366c0338` | Generic `DeepseekV32IndexerMetadataBuilder.build` detects `max_decode_len == 0` and preserves a positive captured query width. `PCPManager` preserves FULL descriptor query width on local/capture batches. | **Direct overlapping fix for the diagnosed indexer path**, inside a much larger GLM-5.3-Flash/hybrid feature. Potential replacement mechanism, not demonstrated equivalent across this experiment's FlashMLA/MTP graph cases. |
| [#68585](https://github.com/vllm-project/vllm/pull/68585), `fdb2a2fc8869a5b1a5700fb2a9b16eef4a01e910` | `_resolve_decode_rows` excludes padding-only rows; separate-FP8 decode metadata skips inactive requests; forward returns zero output for an all-padding batch. | Same idle-PCP/FULL symptom, **different FlashMLA path**. Its own limitations explicitly leave the indexer builder unchanged. |
| [#67213](https://github.com/vllm-project/vllm/pull/67213), `056bb60f82a5bfb80a22c13ee64eb3a356b4947d` (draft) | Uses rank-local request counts for decode graph dispatch and preserves global staging capacity. | Dispatch correction. No positive-width indexer guard or replica-query ownership change; not independently equivalent to 04. |
| [#71518](https://github.com/vllm-project/vllm/pull/71518), `bec268677db0f219ed5c04e9ecddaf08eb78b276` | PCP-aware draft prefill graph capture, persistent restoration storage, and uniform global/rank-local dispatch decisions. | Related draft/capture work, but no indexer guard in its diff. Its stated paired #69903 is where the direct zero-query protection resides. |

The narrow search additionally covered PCP empty/padding-only/inactive queries
and `next_n`. It found #69903 through #71518's stated pairing. This is not a
claim that all GitHub history was exhaustively searched.

## Why #69903 matters

At its pinned head,
[`mla/indexer.py:1780–1788`](https://github.com/pisceskkk/vllm/blob/aff969b18182dd49f2428bc6c0998ea2366c0338/vllm/v1/attention/backends/mla/indexer.py#L1780)
changes the generic V3.2 builder, not only its newly added hybrid subclass:
`max_decode_len == 0` becomes
`max(1, min(next_n, common_attn_metadata.max_query_len))`. `write_is_uniform`
is evaluated after that correction, so zero actual decode lengths are not
treated as uniform positive-width rows.

[`pcp_manager.py:774–778`](https://github.com/pisceskkk/vllm/blob/aff969b18182dd49f2428bc6c0998ea2366c0338/vllm/v1/worker/gpu/pcp_manager.py#L774)
sets local FULL `max_query_len` from the graph descriptor;
[:915–923](https://github.com/pisceskkk/vllm/blob/aff969b18182dd49f2428bc6c0998ea2366c0338/vllm/v1/worker/gpu/pcp_manager.py#L915)
also preserves that width while preparing capture/profile inputs.
These pieces must be reviewed together when splitting the fix.

Its test `test_mamba_pcp_empty_rank_keeps_full_graph_query_width` checks query
widths 2 and 4 on an inactive rank, retaining zero actual query starts but a
positive padded graph width. It is evidence of intended semantics, not our
runtime validation. Existing added tests predominantly target the hybrid path;
add a real generic V3.2 indexer/FlashMLA regression before claiming this fully
replaces 04 for the non-hybrid model used here.

Historical 04 instead executes an existing real query on otherwise idle FULL
decode ranks and marks replicas so only the original owner contributes KV and
hidden-state gathering. The two designs are not byte-for-byte equivalents.
The generic metadata fix is a plausible smaller upstream resolution, but its
zero-work attention and collective behavior still need end-to-end checks.

## Current DeepGEMM does not add a metadata zero-width guard

New vLLM main pins DeepGEMM
`e9ba7349966c8fb96d89a2d3475d36d7b62feb7c`; d4 pinned
`44cba7d28066182852005c59052f035ebc18e211`.
Both exact revisions were fetched read-only; installed dependencies were not
touched. The relevant comparison is stronger than unchanged vLLM Python:

| Source | Comparison and current behavior |
| --- | --- |
| [`csrc/apis/attention.hpp:152–200`](https://github.com/vllm-project/DeepGEMM/blob/e9ba7349966c8fb96d89a2d3475d36d7b62feb7c/csrc/apis/attention.hpp#L152) | The entire `get_paged_mqa_logits_metadata` function is text-identical between the two revisions. It accepts 2-D contiguous int32 context lengths, takes `next_n = size(1)`, and calls the SM90 scheduler without testing positive `next_n`. Whole-file blobs differ elsewhere. |
| [`csrc/jit_kernels/impls/sm90_fp8_mqa_logits.hpp:94–138`](https://github.com/vllm-project/DeepGEMM/blob/e9ba7349966c8fb96d89a2d3475d36d7b62feb7c/csrc/jit_kernels/impls/sm90_fp8_mqa_logits.hpp#L94) | Whole-file Git blob identical: `dbafe325c86616cc47bf883eaad43df577e1aa03`. Metadata launch forwards `next_n` with no zero guard. |
| [`scheduler/sm90_paged_mqa_logits.cuh:50–61`](https://github.com/vllm-project/DeepGEMM/blob/e9ba7349966c8fb96d89a2d3475d36d7b62feb7c/deep_gemm/include/deep_gemm/scheduler/sm90_paged_mqa_logits.cuh#L50) | Whole-file Git blob identical: `8aa4a8d3e30c76509784aa6a28d72ab74260d46d`. A live batch row computes unsigned `q_idx * next_n + next_n - 1` before reading its 2-D context table. For B>0 and next_n=0 this still underflows. |

The later logits compute API has `next_n >= 1` at `attention.hpp:227`, and its
SM90 compute implementation allows widths 1/2/4. Those checks are downstream
of the separately called metadata kernel and do not protect this metadata call.

On fixed vLLM main, `mla/indexer.py:1567` tests padded `num_tokens`, so a FULL
placeholder with actual zero queries can bypass the existing empty guard.
`:1765–1789` accepts `max_decode_len=0` for the native path;
`:1351–1363` can form `[B,0]` for MTP; `:1899` calls the DeepGEMM metadata API.
`utils/deep_gemm.py:826` forwards that shape's zero width. This statically matches
the historical synchronous diagnosis in
`../build-info/pcp8-history-code-review.md` and archived
`rounds/pcp2/diagnosis/NOTES.md`. It does **not** substitute for executing a fresh
reproducer on the new compiled dependency.

## Minimal independent validation before any new bugfix proposal

1. In a new isolated GPU process/window, pin new main plus its newly built
   e9ba734 native dependency. Call the actual metadata API with contiguous CUDA
   int32 context lengths `[1,0]`, block64 and the device's SM count. Use separate
   processes for `[1,1]` and `[1,4]` positive controls; synchronize immediately
   at this call with synchronous-launch diagnostics. A faulting context must
   not be reused. This tests the dependency defect without a model/service.
2. Exercise the real generic V3.2 metadata builder with FULL-style padded
   num_tokens=4, one placeholder request, query starts `[0,0]`, MTP3 and captured
   width4; separately exercise plain decode width1. Compare unmodified main,
   the focused #69903 metadata/descriptor change, and #68585's FlashMLA guard.
   Assert the indexer never builds `[B,0]`, and the FlashMLA separate FP8 branch
   produces the required zero-work output while preserving collective shapes.
3. Only after these pass, validate PCP2/TP4 and PCP8/TP1 B1/B<PCP FULL replay,
   repeated active-to-idle transitions, MTP0/3, full batches and mixed prefill.
   Check KV writes/owner outputs are not duplicated and graph capture/replay
   uses stable valid widths. No model throughput conclusion follows from these
   correctness checks.

If contributing a focused split, explicitly coordinate and credit #69903 and
#68585 rather than opening another implementation of the same mechanism.
Keep historical f8/5cab full-model evidence labeled as such; neither the new
main nor any of these pending PR heads has been GPU-tested by this review.
