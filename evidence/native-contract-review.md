# PCP idle-query native contract review

2026-12-07. CPU read-only review of `eval-base-full-a1`; no kernel probe, model
request, GPU operation, service operation or product edit was performed for
this review. Source is `8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1` plus identical
evaluation prerequisites 01/05, without the idle-query fix. DeepGEMM is pinned to
`e9ba7349966c8fb96d89a2d3475d36d7b62feb7c` by
[external-source-pins.json](build-info/external-source-pins.json).

**Conclusion:** the ordinary serving attempt directly reproduced a DeepGEMM
C++ host-side schedule-shape assertion on all four idle PCP1/TP ranks. Source
tracing explains how zero live query width can size metadata differently from
the padded four-query tensor consumed by the MTP step-0 attention operation.
The tensor dimensions themselves were not logged: those dimensions and the
precise schedule row counts below are source-derived, not measured values.

## Direct runtime evidence

- [Readiness](results/eval-base-full-a1/readiness.json) reports ready after
  514.1874737553298 seconds. Server startup completes at
  [server.log:5132](results/eval-base-full-a1/server.log:5132).
- The decoder reports `use_flattening=False`, `supports_varlen=False`,
  `next_n=4`, `use_fp4_cache=False` at
  [server.log:3079](results/eval-base-full-a1/server.log:3079). This is a startup
  configuration log, not a dump of the failing call's tensors.
- The first ordinary GSM8K request has 595 prefill tokens: the rank-local
  prefill counts are `[297,298]` at
  [server.log:5170](results/eval-base-full-a1/server.log:5170). The following
  decode records `[4,0]`, with one request and zero local tokens on PCP1, at
  [server.log:5179](results/eval-base-full-a1/server.log:5179).
- The first assertion is at
  [server.log:5291](results/eval-base-full-a1/server.log:5291). The same assertion
  appears for `PCP1_TP0_EP4`, `PCP1_TP1_EP5`, `PCP1_TP2_EP6` and `PCP1_TP3_EP7`.
  Repeated traceback entries are not separate requests or independent trials.

  ```text
  RuntimeError: Assertion error (csrc/apis/attention.hpp:278):
  _schedule_meta_size == num_sms / num_kv_multicast + 1 and _meta_info_size == 2
  ```

- The actual traceback is `sample_tokens -> speculator.propose -> _prefill ->
  _run_model -> prefill_cudagraph_manager.run_pw_graph -> breakable graph replay
  eager attention -> sparse_attn_indexer -> fp8_fp4_paged_mqa_logits`.
  See [server.log:5206](results/eval-base-full-a1/server.log:5206),
  [:5236](results/eval-base-full-a1/server.log:5236), and
  [:5267](results/eval-base-full-a1/server.log:5267). Thus the observed failing
  consumer is MTP step-0 draft prefill's PIECEWISE/eager attention region after
  a decode-shaped target batch, not a recorded device assertion inside a FULL
  CUDA graph or a later one-token draft decode step.
- [adjudication.json](results/eval-base-full-a1/adjudication.json) records the
  operator's decision to stop after preserving the backend error. The request
  had not returned normally at that decision. Any outcome caused by that stop
  must be labeled operator-induced, not a spontaneous HTTP 500 or natural
  timeout. This review does not adjudicate final client/process cleanup.

Line numbers above count LF-delimited physical log lines, retaining progress
carriage returns; normalizing those returns into extra lines changes numbering.

## Source-derived causal chain

1. **Zero live work plus padded execution.** Baseline
   [PCPManager:475](eval-base/vllm/v1/worker/gpu/pcp_manager.py:475) retains graph
   padding but inserts an empty `slice(0,0)` segment on an idle rank (:490).
   The local query starts and sequence lengths remain zero. FULL preparation
   uses padded token/request counts in
   [DefaultModelState:237](eval-base/vllm/v1/worker/gpu/model_states/default.py:237).
   `CommonAttentionMetadata.num_actual_tokens` receives that count via
   [attn_utils:541](eval-base/vllm/v1/worker/gpu/attn_utils.py:541).

2. **The indexer derives width from a different quantity.** The indexer's
   [zero-token early return:1564](eval-base/vllm/v1/attention/backends/mla/indexer.py:1564)
   cannot fire when the padded count is positive.
   [split_decodes_and_prefills:1038](eval-base/vllm/v1/attention/backends/utils.py:1038)
   classifies all-zero, non-prefill query rows as decode and returns the padded
   token count (:1059). The builder derives `min_decode_len=max_decode_len=0`
   from query starts at
   [indexer.py:1765](eval-base/vllm/v1/attention/backends/mla/indexer.py:1765).
   The native predicate accepts `max_decode_len <= 1` (:1782); with configured
   MTP width four, native preparation builds context lengths shaped `[B,0]`
   at [:1347](eval-base/vllm/v1/attention/backends/mla/indexer.py:1347).
   Uniform zeros also leave `requires_padding=False` (:1346).

3. **Metadata scheduling uses the zero context width.** The builder passes
   those lengths to `get_paged_mqa_logits_metadata` at
   [indexer.py:1899](eval-base/vllm/v1/attention/backends/mla/indexer.py:1899).
   [deep_gemm.py:838](eval-base/vllm/utils/deep_gemm.py:838) reads `next_n` from
   `context_lens.shape[1]`. For width zero, the SM90 special case for width four
   does not apply: it requests `S` schedule slots, yielding `[S+1,2]` through
   [attention.hpp:165](cache/cmake-deps/deepgemm-src/csrc/apis/attention.hpp:165).
   Here `S` denotes the SM budget; no numeric value was dumped for this call.

4. **The consumer gets a positive padded Q width.** Draft prefill preserves
   the target's PCP local layout through
   [prepare_draft_prefill:842](eval-base/vllm/v1/worker/gpu/pcp_manager.py:842)
   and [speculator.py:181](eval-base/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:181).
   The normal reusable metadata path returns target attention metadata unchanged
   at [base speculator:456](eval-base/vllm/v1/worker/gpu/spec_decode/speculator.py:456).
   At the failing attention call, the unpadded-path reshape uses the padded
   `num_decode_tokens` and number of decode requests, not the zero maximum
   query length, in
   [sparse_attn_indexer.py:1149](eval-base/vllm/model_executor/layers/sparse_attn_indexer.py:1149).
   For the one-request/four-token case this derives Q shape `[1,4,H,D]`, with
   the context still `[1,0]` and metadata sized using zero width.

5. **The first checked mismatch is schedule shape.** The native consumer
   obtains its `next_n` from Q at
   [attention.hpp:226](cache/cmake-deps/deepgemm-src/csrc/apis/attention.hpp:226).
   SM90/next_n=4 uses two-CTA multicast and requires `[S/2+1,2]` schedule metadata
   at [:274–278](cache/cmake-deps/deepgemm-src/csrc/apis/attention.hpp:274), which
   differs from `[S+1,2]` for the same positive SM budget. The later check that
   context width equals Q width (:287) is not reached. This ordering explains
   why the visible failure is a schedule-size assertion rather than a message
   explicitly naming the zero query width.

This chain is consistent with the observed ranks, shape-producing source and
call stack. Actual Q/context/schedule tensor dimensions and both SM-budget
values were not instrumented; do not label the derived `[1,4]`, `[1,0]` or row
counts as a runtime tensor trace. A separate standalone metadata/kernel probe
was not run.

## Scope for the PR

`DG_HOST_ASSERT` throws a C++ exception
([exception.hpp:31](cache/cmake-deps/deepgemm-src/csrc/utils/exception.hpp:31)).
This assertion precedes the logits-kernel dispatch at `attention.hpp:301`.
The result is evidence of an ordinary E2E backend contract failure, **not** a
fresh illegal-memory-access reproduction, device-side assert, proven NCCL
deadlock, or proof that every earlier metadata GPU operation was safe.

The replica fix supplies a real width-four query while retaining canonical
KV/output ownership; the source prediction is that metadata and Q then agree.
That prediction is not a candidate pass result. The candidate's same-request
outcome, continuation/accuracy and any changed active MoE workload must be
evaluated separately on the matching `8a2b + 01/05 + 04` tree. The C++ host
assertion and common prerequisites must remain explicit in the final PR account.
