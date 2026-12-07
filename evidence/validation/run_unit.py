"""Record the same GPU regression command against either isolated source."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("variant", choices=("baseline", "code"))
parser.add_argument("--all-manager", action="store_true")
args = parser.parse_args()
source = ROOT / args.variant
selection = "all-manager" if args.all_manager else "idle-cases"
output = ROOT / "validation" / "unit-a1" / f"{args.variant}-{selection}"
output.mkdir()
command = [
    str(ROOT / "run"), args.variant, str(ROOT / ".venv/bin/python"), "-B",
    "-m", "pytest", "-v", "-s", "tests/v1/worker/test_gpu_pcp_manager.py",
]
if not args.all_manager:
    command += ["-k", "idle_full_decode_has_valid_query_without_duplicate_kv"]
command += [f"--basetemp={output / 'tmp'}"]
record = {
    "command": command,
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    ).strip(),
    "sources": {},
}
for name in (
    "vllm/v1/worker/gpu/pcp_manager.py",
    "tests/v1/worker/test_gpu_pcp_manager.py",
):
    record["sources"][name] = hashlib.sha256((source / name).read_bytes()).hexdigest()
(output / "command.json").write_text(json.dumps(record, indent=2) + "\n")
started = time.monotonic()
with (output / "pytest.log").open("x") as stream:
    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
record.update(exit_code=result.returncode, seconds=time.monotonic() - started)
(output / "result.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({"variant": args.variant, "selection": selection,
                  "exit_code": result.returncode, "seconds": record["seconds"],
                  "log": str(output / "pytest.log")}))
raise SystemExit(result.returncode)
