# PCP idle-query repair: validation evidence

This package preserves the completed local validation, including the failing baseline. Export and offline checks do not by themselves make the change ready to merge. The bounded quality run is not a full GSM8K evaluation or a performance result. Product code changes are limited to `PCPManager` and its existing GPU test file.

## Source identity

- Parent: `8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1`.
- Product commit: `fda2a54efd6d1c35aa6b38ae4791245422cfa278`.
- Unit/distributed tests ran before that commit was created. Their original records say parent HEAD plus uncommitted files. `publication-20261207/source/commit-mapping.json` maps their saved manager/test SHA256 values to the committed bytes; it does not rewrite the original recorded HEAD.
- Real-model E2E uses parent + identical historical compatibility patches 01 and 05 on both sides. The fixed side additionally has only the 04 product change. These E2E sources are **not clean upstream main versus the standalone PR**. The exact common patches, full per-side diffs, and hashes accompany the results.
- Native code was freshly built from the parent pins, including DeepGEMM `e9ba7349966c8fb96d89a2d3475d36d7b62feb7c`, for SM90. Both E2E sources use the same verified native/generated artifacts. No O-projection optimization is included.

## What has and has not been established

| Evidence | Result / scope |
| --- | --- |
| New manager regression on parent | `2 failed, 4 passed, 95 deselected in 5.22s`; the failures are the two FULL cases. Other graph modes remain non-replicating. Raw pytest output retained. |
| New manager regression on repair | `6 passed, 95 deselected in 4.27s`; complete manager file: `101 passed in 38.62s`. This is real manager/buffer metadata and ownership testing, not model accuracy. |
| Four-GPU ownership/replay check | Fixed side: 24 eager checks, 24 original graph replay checks, 48 changed-input replays are exact. Each layout has its own graph. No model attention, FP8/MTP kernel, or real KV write kernel is executed by this check. Baseline fails its first valid-query contract; later cases cannot be inferred to have run. |
| Real-model baseline | Server becomes ready. First ordinary frozen GSM8K item (595 prompt tokens) produces per-rank decode counts `[4,0]` and a DeepGEMM host-side schedule-metadata assertion. The failing stack is MTP step-0 draft prefill's PIECEWISE/eager-attention region after a decode-shaped target batch; it is not a measured device fault inside a FULL graph. |
| Baseline client termination | The request remained open after the backend assertion. Graceful stop exceeded 120 + 30 seconds, then only the two captured temporary API/resource-tracker processes received SIGKILL. Client records `RemoteDisconnected` after 479.9335638731718 seconds, exit 1. This is operator interruption after backend failure, not a natural timeout or spontaneous HTTP 500. |
| Real-model candidate | Ready after 526.1707827821374 s. Trigger: 1/1; transition: 10/10; frozen GSM128: 126/128 (98.4375%). All three clients exit 0, all responses finish normally, zero recorded anomalies. Stop completed with no owned processes remaining. The external controller used SIGTERM without escalation; framework-internal cleanup emitted force-kill warnings after requests completed, which remain in the full log. |
| Native metadata contract analysis | Source-derived explanation is separate from observed server logs. Tensor dimensions/SM-budget values were not directly instrumented. A standalone metadata diagnostic was not executed because automatic approval review rejected it; the exact status is retained. |
| Performance | Not measured. No throughput/latency improvement is claimed. |

The bounded quality diagnostic fixes GSM8K test indices 0..127 before sending requests, retains four-shot messages and sampling, and changes only the served-model alias. It requires 128 responses, no blocking anomalies, and at least 120 correct. The observed 126/128 exceeds that diagnostic gate. The two incorrect responses are retained. This is not statistical non-inferiority. The baseline did not complete inference; historical matrix scores do not substitute for a paired new-source accuracy baseline. Content and reasoning are both retained; scoring only accepts explicit final-answer formats, with the recorded strict scorer unchanged.

## Reproduction and evidence layout

See `REPRODUCE.md` for the actual serving settings, source preparation, runtime environment template, and test/client commands. Raw command arrays preserve the run's argv; local paths are placeholders in the public export. The setup recipe is reconstructed from saved build/launch manifests, not a newly executed public-environment installation.

The package includes:

- `validation/unit-a1/`: all three original pytest commands, raw logs and terminal results.
- `results/hidden-restore-*/` and corresponding `build-info/` launcher records: complete baseline and fixed rank traces, manifests and exits.
- `results/eval-*/`: full sanitized server logs, exact source/launch records, original adjudications, all executed request/response suites and scores.
- `validation/`: original fixed 128 inputs, scorer/client/preparation scripts, quality manifest, and the unexecuted metadata diagnostic status.
- `build-info/eval-preparation/`: exact 01/05/04 patches, both source diffs, source/native manifests.
- `native-contract-review.md`: explicitly labeled source analysis, with runtime evidence linked separately.
- `publication-20261207/source/`: product patch, commit/content mapping, and safe terminal summaries. Forced-stop raw process identities are excluded; their hashes and the adjudicated actions remain documented.

## Publication safeguards and limitations

The original local evidence is retained untouched. Exported files have both original/export hashes and explicit redaction counts. Numeric JSON measurements must retain their non-sensitive numeric structure. Frozen request objects cannot change; saved responses must re-score identically after export. Production-service snapshots, full environment dumps, process inventories, private venv/cache, credentials, and model weights are excluded. Process identities, GPU UUIDs, private paths/hosts/addresses are redacted from logs.

The coordinator reviewed the export inventory, sanitized launch records and automated private-path/credential/host/identity pattern scan. Offline hashes/scoring and source/result review are separate checks; none provides a universal privacy guarantee. Final export hashes are checked again before publication. The local checkpoint is labeled GLM-5.3-W4AFP8; a label or matching metadata alone does not prove that every local weight byte equals a public Hugging Face revision. The private dependency snapshot is recorded, not presented as a universally portable lockfile.

## Observed execution and offline verification

The same frozen first request was used on both sides. The baseline reports decode partition counts `[4,0]`; the repaired server reports `[4,4]` for single-request four-query decode layouts. These counts come from existing host DEBUG logs, not a per-kernel tensor trace. MTP step-0 consumes the target layout; the baseline stack passes through PIECEWISE/eager attention. The replica remains compute-only under the manager ownership tests; the package does not claim direct instrumentation of every real-model KV write.

Run `.venv/bin/python -B verify_public.py .` from the extracted package using a trusted Python environment. It makes no network/GPU calls, checks all exported file hashes, checks the 128 frozen input objects and re-scores every saved response with the included original scorer. Original run hashes and exported hashes are both recorded in `MANIFEST.json`; path placeholders and removed process identities are documented redactions.

Both first-request logs include Triton JIT warnings. Candidate cleanup warnings occur after the final requests; they are retained rather than reported as a warning-free run. Actual MTP counters and phase boundaries are independently checked in `final-independent-review.md` / `.json`; they show execution coverage, not performance improvement.
