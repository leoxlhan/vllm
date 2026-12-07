"""Run fixed correctness requests against the isolated validation server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from scorer import score_response, summarize

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:18042"


def infer(row):
    started = time.monotonic()
    result = dict(row)
    payload = json.dumps(row["request"], ensure_ascii=False, sort_keys=True).encode()
    result["request_sha256"] = hashlib.sha256(payload).hexdigest()
    request = Request(URL + "/v1/chat/completions", data=payload, method="POST",
                      headers={"Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=600) as response:
            result["http_status"] = response.status
            result["raw_response"] = response.read().decode()
        result["response"] = json.loads(result["raw_response"])
        result.update(score_response(result["response"], row["target"],
                                     row["local_prompt_tokens"]))
    except HTTPError as error:
        result.update(http_status=error.code,
                      raw_response=error.read().decode(errors="replace"),
                      correct=False, anomalies=["http_error"])
    except (OSError, ValueError) as error:
        result.update(error=repr(error), correct=False,
                      anomalies=["request_or_response_error"])
    result["seconds"] = time.monotonic() - started
    return result


def metrics(path):
    try:
        with build_opener(ProxyHandler({})).open(URL + "/metrics", timeout=5) as r:
            path.write_bytes(r.read())
    except OSError as error:
        path.with_suffix(".error.txt").write_text(repr(error) + "\n")


parser = argparse.ArgumentParser()
parser.add_argument("--suite", choices=("trigger", "transition", "gsm128"), required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
manifest = json.loads((HERE / "quality-manifest.json").read_text())
payload = (HERE / "gsm128.jsonl").read_bytes()
assert hashlib.sha256(payload).hexdigest() == manifest["requests_sha256"]
assert hashlib.sha256((HERE / "scorer.py").read_bytes()).hexdigest() == manifest["scorer_sha256"]
rows = [json.loads(line) for line in payload.splitlines()]
waves = {
    "trigger": [(rows[:1], 1)],
    "transition": [(rows[:1], 1), (rows[1:9], 8), (rows[9:10], 1)],
    "gsm128": [(rows, 8)],
}[args.suite]
expected = sum(len(records) for records, _ in waves)
minimum_correct = 120 if args.suite == "gsm128" else expected
(args.output / "protocol.json").write_text(json.dumps({
    "suite": args.suite, "waves": [[len(r), c] for r, c in waves],
    "expected": expected, "minimum_correct": minimum_correct,
    "input_sha256": manifest["requests_sha256"], "request_retries": 0,
    "scorer_sha256": manifest["scorer_sha256"],
}, indent=2) + "\n")
metrics(args.output / "metrics-before.txt")
results = []
with (args.output / "responses.jsonl").open("x", buffering=1) as log:
    for wave, (records, concurrency) in enumerate(waves):
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            for response in executor.map(infer, records):
                response["wave"] = wave
                results.append(response)
                log.write(json.dumps(response, ensure_ascii=False) + "\n")
        if any(r.get("http_status") != 200 for r in results):
            break
metrics(args.output / "metrics-after.txt")
summary = summarize(results, expected)
summary["passed"] = (summary["count"] == expected and summary["blocking"] == 0
                     and summary["correct"] >= minimum_correct)
summary["scope"] = manifest["scope"]
(args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary), flush=True)
raise SystemExit(0 if summary["passed"] else 1)
