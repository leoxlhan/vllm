# PCP hidden ownership and graph replay

`check-hidden-restore.py` is an external correctness check. It uses real
`init_distributed_environment`, `initialize_model_parallel`, `PCPManager`,
`InputBuffers`, and `InputBatch` objects; it does not load a model or replace
process groups/methods. The selected source comes from the experiment's `run`
wrapper. Default invocation is a CPU-only plan; `--execute` requires an exclusive
GPU allocation from the coordinator.

For query widths 1 and 4, each rank reuses one manager and buffers through
`B=1 -> B=PCP -> B=1`. Every FULL-graph execution rank must receive a valid
query. The hidden columns encode input ID, position, and physical rank; replica
hidden states intentionally differ from the owner's output. The exact expected
output contains only the original owner's rows, in original request order.
Padding has a different sentinel on each rank.

Each batch layout has its own graph capture. An initial replay and two replays
after changing the public local/global input ID and position buffers must equal
the new exact reference. This checks replay with changed same-shape inputs; it
does not claim a graph captured for one batch layout can be reused after
`partition_batch` creates a different restoration-index allocation.

The baseline can fail the positive-query input contract before any hidden
collective. All ranks share that contract over the real CPU process group and
fail together. A failed run remains failed; the script does not retry, skip,
xfail, or change tolerances. The first such failure ends that run, so a baseline
failure on query width 1 does not imply width 4 or graph checks executed.

Example commands below require the coordinator's GPU window and new output
directories. GPU selection is explicit; `run` changes the working directory, so
the interpreter/script/output paths are absolute.

```bash
env CUDA_VISIBLE_DEVICES='' \
  <EXPERIMENT_ROOT>/run code \
  <EXPERIMENT_ROOT>/.venv/bin/python -B \
  <EXPERIMENT_ROOT>/validation/check-hidden-restore.py \
  --world-size 4 \
  --output <EXPERIMENT_ROOT>/results/hidden-restore-code-a1

env CUDA_VISIBLE_DEVICES=0,1,2,3 \
  <EXPERIMENT_ROOT>/run baseline \
  <EXPERIMENT_ROOT>/.venv/bin/python -B \
  <EXPERIMENT_ROOT>/validation/check-hidden-restore.py \
  --world-size 4 \
  --output <EXPERIMENT_ROOT>/results/hidden-restore-baseline-a1 \
  --execute

env CUDA_VISIBLE_DEVICES=0,1,2,3 \
  <EXPERIMENT_ROOT>/run code \
  <EXPERIMENT_ROOT>/.venv/bin/python -B \
  <EXPERIMENT_ROOT>/validation/check-hidden-restore.py \
  --world-size 4 \
  --output <EXPERIMENT_ROOT>/results/hidden-restore-code-a1 \
  --execute
```

The source commit, tracked status, manager/script SHA256, process IDs, rank-local
contracts, replay outputs, and terminal outcome are saved. CLI/launcher logs
are additionally saved by the coordinator. Planned graph/replay counts in the
manifest are not evidence of execution; rank events and terminal result files
are the execution evidence. Host reads and synchronizations are intentional
test assertions outside product code; this is not a timing benchmark or model
quality/attention-backend validation. No FP8 or MTP kernel executes here.
