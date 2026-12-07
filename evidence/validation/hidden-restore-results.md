# Real PCP hidden restore: baseline red, candidate green

Executed 2026-12-07 on physical GPUs 0–3 after coordinator authorization. The
four processes use a real PCP4 / TP1 group. No model or service was started.

| Source | Outcome | Observed scope |
| --- | --- | --- |
| baseline, 8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1 | Exit 1, expected contract failure | First q=1, B=1 case: local token counts `[1, 0, 0, 0]`; all ranks record the same failed positive-query contract. No graph or q=4 baseline execution. |
| code, same base plus working-tree replica fix | Exit 0 | Every rank passed q=1/4 and B=1→4→1: 24 exact eager checks, 24 original-input graph replays, 48 changed-input graph replays across four ranks. |

Input IDs and positions differ between batch steps and between graph replays.
Each rank's hidden tensor has a distinct rank column and distinct padding
sentinel. Exact restored outputs always retain the original owner rank and
global request order, so replica output cannot silently overwrite the owner.
Each layout captures its own graph; this is not a claim that one captured graph
supports changing the restoration-index allocation across batch layouts.

Both sides used script SHA256
`f4234399f9d0c2d7be165fa4b123fcb0863c0f6394213af3ca2cd7294177b7c7`.
The baseline product manager SHA256 was
`2847fe8c4a6cf25a5e81122ae6c502a83ca7c75e12cdedf2318d744277e57398`;
the candidate's was
`0aba3ba8d500ff14fcf4e96646262035f3a76b56770642563fc6e6b3dd56c4ce`.
Both hashes remained unchanged through validation. The baseline's tracked test
file was copied for the separately coordinated unit red/green check; its
product manager remained the base version. Source status is saved in manifests.

The baseline failure log also includes ordinary multiprocessing sibling
termination/communicator teardown output after the assertion. All four baseline
workers recorded the expected contract failure and `cleanup_complete`. The
candidate log contains no matches for `Traceback|Error|WARN|Warning|warning|failed`;
that is a bounded log observation, not proof of absence of every runtime issue.

Evidence:

- [Script and exact example commands](README-hidden-restore.md)
- [Machine-readable independent result audit](hidden-restore-results.json)
- [Baseline manifest](../results/hidden-restore-baseline-a1/manifest.json),
  [failed summary](../results/hidden-restore-baseline-a1/summary.json),
  [launcher argv and exit](../build-info/hidden-restore-baseline-a1-exit.json),
  [complete log](../build-info/hidden-restore-baseline-a1.log)
- [Candidate manifest](../results/hidden-restore-code-a1/manifest.json),
  [passed summary](../results/hidden-restore-code-a1/summary.json),
  [launcher argv and exit](../build-info/hidden-restore-code-a1-exit.json),
  [complete log](../build-info/hidden-restore-code-a1.log)
- [Process and GPU release evidence](hidden-restore-release.json): all eight
  recorded workers no longer exist; each had a cleanup marker. GPUs 0–3 returned
  to 2457 MiB / 0%, with only the original LMCache PID 3967564 in compute listings.

AST, Ruff check/format, and the default CPU-only plan passed before execution.
This validation exercises public PCP partition/restore APIs and real
collectives. It does not test actual attention, KV writes, MTP/FP8 kernels,
end-to-end model quality, or performance. Those remain separate checks.
