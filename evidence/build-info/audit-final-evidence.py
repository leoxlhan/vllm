"""Offline audit of closed attempts; imports only the pure frozen scorer."""

import ast
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


report = {k: {} for k in ("sources", "quality", "metrics", "runtime")}
manifest = read("build-info/eval-preparation/source-manifest.json")
for name in ("eval-base", "eval-fix"):
    run = f"results/{name}-full-a1"
    source, launch = read(f"{run}/source.json"), read(f"{run}/launch.json")
    assert source["patch_sha256"] == digest(f"{run}/source.patch")
    assert source["patch_sha256"] == manifest["trees"][name]["diff_sha256"]
    assert source["manager_sha256"] == digest(f"{name}/vllm/v1/worker/gpu/pcp_manager.py")
    for key, path in (
        ("source_manifest_sha256", "source-manifest.json"),
        ("native_manifest_sha256", "native-artifacts.json"),
    ):
        assert launch[key] == digest(f"build-info/eval-preparation/{path}")
    assert read(f"{run}/process.json")["argv"][-len(launch["argv"]):] == launch["argv"]
    assert read(f"{run}/stopped.json")["remaining"] == []
    report["sources"][name] = {
        "source": source,
        "launch_sha256": digest(f"{run}/launch.json"),
        "argv_bound_to_process": True,
        "saved_remaining": [],
        "ready_seconds": read(f"{run}/readiness.json")["elapsed_seconds"],
        "client_exits": read(f"{run}/client-exits.json"),
    }
base = read("results/eval-base-full-a1/launch.json")
fix = read("results/eval-fix-full-a1/launch.json")
assert base["argv"][:1] + base["argv"][2:] == fix["argv"][:1] + fix["argv"][2:]
assert base["env_overrides"] == fix["env_overrides"]
assert base["unset_environment"] == fix["unset_environment"]
paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT / "eval-base").decode().split("\0")[:-1]
differences = []
for path in paths:
    a, b = ROOT / "eval-base" / path, ROOT / "eval-fix" / path
    if a.is_symlink() or b.is_symlink():
        same = a.is_symlink() and b.is_symlink() and a.readlink() == b.readlink()
    else:
        same = a.read_bytes() == b.read_bytes()
    if not same:
        differences.append(path)
assert differences == ["vllm/v1/worker/gpu/pcp_manager.py"]
report["pair"] = {"tracked_files_compared": len(paths), "only_difference": differences,
                  "argv_only_variant_diff": True, "saved_env_overrides_equal": True}

qm = read("validation/quality-manifest.json")
assert digest("validation/gsm128.jsonl") == qm["requests_sha256"]
assert digest("validation/scorer.py") == qm["scorer_sha256"]
inputs = [json.loads(s) for s in (ROOT / "validation/gsm128.jsonl").read_text().splitlines()]
original = Path("<PRIVATE_PATH>")
assert hashlib.sha256((original / "inputs/full.jsonl").read_bytes()).hexdigest() == qm["original_requests_sha256"]
assert hashlib.sha256((original / "accuracy.py").read_bytes()).hexdigest() == qm["original_scorer_sha256"]
old_inputs = [json.loads(s) for s in (original / "inputs/full.jsonl").read_text().splitlines()][:128]
for x, y in zip(inputs, old_inputs):
    y["request"]["model"] = "glm-pcp-idle-query"
    assert x == y
names = {"numeric", "final_answer", "message_text", "score_response", "summarize"}


def functions(path):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name in names}


assert functions(ROOT / "validation/scorer.py") == functions(original / "accuracy.py")
spec = importlib.util.spec_from_file_location("frozen_scorer", ROOT / "validation/scorer.py")
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)
all_hashes = []
for name, suites in (("eval-base", ("trigger",)), ("eval-fix", ("trigger", "transition", "gsm128"))):
    for suite in suites:
        prefix = f"results/{name}-full-a1/{suite}"
        protocol = read(f"{prefix}/protocol.json")
        raw = [json.loads(s) for s in (ROOT / prefix / "responses.jsonl").read_text().splitlines()]
        assert protocol["input_sha256"] == qm["requests_sha256"]
        assert protocol["scorer_sha256"] == qm["scorer_sha256"]
        expected = inputs[:1] if suite == "trigger" else inputs[:10] if suite == "transition" else inputs
        assert len(raw) == len(expected)
        for row, inp in zip(raw, expected):
            assert all(row[k] == v for k, v in inp.items())
            payload = json.dumps(inp["request"], ensure_ascii=False, sort_keys=True).encode()
            assert row["request_sha256"] == hashlib.sha256(payload).hexdigest()
            if name == "eval-fix":
                assert row["http_status"] == 200
                assert json.loads(row["raw_response"]) == row["response"]
                new = scorer.score_response(row["response"], row["target"], row["local_prompt_tokens"])
                assert all(row[k] == v for k, v in new.items())
        summary = scorer.summarize(raw, len(expected))
        summary["passed"] = summary["count"] == protocol["expected"] and summary["blocking"] == 0 and summary["correct"] >= protocol["minimum_correct"]
        summary["scope"] = qm["scope"]
        assert summary == read(f"{prefix}/summary.json")
        report["quality"][name + "/" + suite] = {
            **summary, "protocol": protocol,
            "request_fingerprints": [x["request_sha256"] for x in raw],
            "wrong": [{"index": x["index"], "answer": x.get("answer"), "target": x["target"], "finish_reason": x.get("finish_reason")} for x in raw if not x["correct"]],
            "response_sha256": digest(f"{prefix}/responses.jsonl"),
        }
        if name == "eval-fix":
            all_hashes.extend(x["request_sha256"] for x in raw)
assert report["quality"]["eval-base/trigger"]["request_fingerprints"] == report["quality"]["eval-fix/trigger"]["request_fingerprints"]
report["quality_summary"] = {
    "candidate_responses": len(all_hashes), "candidate_unique_inputs": len(set(all_hashes)),
    "frozen_input_hash": qm["requests_sha256"], "scorer_functions_ast_equal": True,
    "prompt_tokens_range": [min(x["local_prompt_tokens"] for x in inputs), max(x["local_prompt_tokens"] for x in inputs)],
    "request_settings": {k: v for k, v in inputs[0]["request"].items() if k != "messages"},
}


def metrics(path):
    result = {}
    for line in (ROOT / path).read_text().splitlines():
        m = re.match(r"(vllm:[^{ ]+)(?:\{([^}]+)\})?\s+(\S+)", line)
        if m and ("spec_decode" in m[1] or m[1] in ("vllm:num_requests_running", "vllm:num_requests_waiting")):
            value = float(m[3])
            assert math.isfinite(value)
            result[(m[1], m[2] or "")] = value
    return result


names = ["spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total", "spec_decode_num_accepted_tokens_total", "spec_decode_num_verified_tokens_total"]
previous, overall = None, Counter()
for phase in ("trigger", "transition", "gsm128"):
    prefix = f"results/eval-fix-full-a1/{phase}"
    before, after = metrics(prefix + "/metrics-before.txt"), metrics(prefix + "/metrics-after.txt")
    values = {}
    for name in names:
        b = [v for (k, _), v in before.items() if k == "vllm:" + name]
        a = [v for (k, _), v in after.items() if k == "vllm:" + name]
        assert len(a) == len(b) == 1 and a[0] >= b[0]
        values[name] = {"before": b[0], "after": a[0], "delta": a[0] - b[0]}
        overall[name] += a[0] - b[0]
        if previous is not None:
            assert b[0] == previous[name]
    previous = {n: values[n]["after"] for n in names}
    for name in ("num_requests_running", "num_requests_waiting"):
        samples = [v for (k, _), v in after.items() if k == "vllm:" + name]
        assert samples and all(v == 0 for v in samples)
    accepted, drafted, drafts = [values[n]["delta"] for n in (names[2], names[1], names[0])]
    report["metrics"][phase] = {"counters": values, "acceptance_fraction": accepted / drafted,
        "mean_acceptance_length": 1 + accepted / drafts, "after_running_waiting_zero": True}
report["metrics"]["overall"] = {"deltas": dict(overall),
    "acceptance_fraction": overall[names[2]] / overall[names[1]],
    "mean_acceptance_length": 1 + overall[names[2]] / overall[names[0]]}
for name in ("eval-base", "eval-fix"):
    path = f"results/{name}-full-a1/server.log"
    lines = (ROOT / path).read_bytes().decode().split("\n")
    ready = next(i for i, line in enumerate(lines) if "Application startup complete." in line)
    shutdown = next((i for i, line in enumerate(lines[ready:], ready) if "INFO:     Shutting down" in line), len(lines))
    shapes, ranks, errors, warnings = Counter(), Counter(), [], []
    for n, line in enumerate(lines[ready:shutdown], ready + 1):
        m = re.search(r"\(Worker_(PCP\d+_TP\d+_EP\d+).*PCP batch: rank=(\d+) global_batch_reqs=(\d+) fresh_prefills=(\d+) continued_prefills=(\d+) decodes=(\d+) local_reqs=(\d+) local_tokens=(\d+) per_rank_tokens=(\[[^\]]+\])", line)
        if m:
            key = (m[3], m[4], m[5], m[6], m[9])
            shapes[key] += 1
            if m.groups()[2:6] == ("1", "0", "0", "1"):
                ranks[(m[1], m[8], m[9])] += 1
        if re.search(r"\bERROR\b|Traceback|RuntimeError|Assertion error|CUDA error|NCCL WARN", line):
            errors.append({"line": n, "text": line[:450]})
        if re.search(r"\bWARNING\b|\bWARN\b|UserWarning", line):
            warnings.append({"line": n, "text": line[:450]})
    report["runtime"][name] = {
        "ready_line": ready + 1, "shutdown_line": shutdown + 1, "log_sha256": digest(path),
        "batch_shapes": [{"global_reqs": k[0], "fresh": k[1], "continued": k[2], "decodes": k[3], "per_rank_tokens": k[4], "worker_log_count": v} for k, v in shapes.items()],
        "single_decode_ranks": [{"rank": k[0], "local_tokens": k[1], "per_rank_tokens": k[2], "worker_log_count": v} for k, v in ranks.items()],
        "error_log_matches": errors, "warning_log_matches": warnings,
        "successful_chat_http_lines": sum('POST /v1/chat/completions HTTP/1.1" 200 OK' in line for line in lines[ready:shutdown]),
    }
report["scope"] = "Offline audit of closed files only; no GPU, HTTP or service operations. Log counts are worker records, not independent trials or kernel traces."
lines = (ROOT / "results/eval-fix-full-a1/server.log").read_bytes().decode().split("\n")
bounds = [i for i, line in enumerate(lines) if 'GET /metrics HTTP/1.1" 200 OK' in line]
assert len(bounds) == 6
report["candidate_phase_windows"] = {}
for phase, begin, end in zip(("trigger", "transition", "gsm128"), bounds[::2], bounds[1::2]):
    chunk = lines[begin:end + 1]
    count = sum('POST /v1/chat/completions HTTP/1.1" 200 OK' in line for line in chunk)
    assert count == report["quality"]["eval-fix/" + phase]["count"]
    report["candidate_phase_windows"][phase] = {
        "metrics_before_line": begin + 1, "metrics_after_line": end + 1,
        "http200_count": count,
        "error_matches": [line for line in chunk if re.search(r"\bERROR\b|Traceback|RuntimeError|Assertion error|CUDA error|NCCL WARN", line)],
        "jit_warnings": [line for line in chunk if "JIT compilation during inference" in line],
        "single_decode_replica_worker_log_count": sum("global_batch_reqs=1 fresh_prefills=0 continued_prefills=0 decodes=1" in line and "per_rank_tokens=[4, 4]" in line for line in chunk),
    }
assert all(not item["error_matches"] for item in report["candidate_phase_windows"].values())
report["limits"] = [
    "139 responses cover 128 distinct frozen inputs; trigger/transition repeat subset items.",
    "126/128 is a bounded candidate diagnostic, not full GSM8K or paired accuracy improvement.",
    "No performance comparison; first-request Triton JIT warning occurs on both sides.",
    "Candidate framework force-kill warnings occur after all clients/metrics completed; saved stop records have no remaining owned processes.",
    "No per-kernel graph trace, no runtime dump of derived Q/context/schedule tensor dimensions.",
    "No VLLM_GPU_SYNC_CHECK=error setting recorded; no extra sync was found in static product review.",
]
out = ROOT / "final-independent-review.json"
out.write_text(json.dumps(report, indent=2) + "\n")
for key in ("pair", "quality_summary", "metrics"):
    print(key, json.dumps(report[key]))
for key, value in report["quality"].items():
    print("quality", key, value["count"], value["correct"], value["blocking"], value["wrong"])
for key, value in report["runtime"].items():
    print("runtime", key, json.dumps({k: value[k] for k in ("ready_line", "shutdown_line", "single_decode_ranks", "successful_chat_http_lines", "warning_log_matches")}))
    print("error_log_matches", len(value["error_log_matches"]))
print("report_sha256", digest(out))
