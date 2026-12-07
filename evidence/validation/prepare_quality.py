"""Freeze a bounded subset and reuse the previously frozen strict scorer."""

import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = Path("<PRIVATE_PATH>")
source = (ORIGINAL / "accuracy.py").read_text()
tree = ast.parse(source)
names = {"numeric", "final_answer", "message_text", "score_response", "summarize"}
constants = {"SCORING_VERSION", "TRANSPORT", "BLOCKING"}
segments = []
for node in tree.body:
    if (isinstance(node, ast.FunctionDef) and node.name in names) or (
        isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets)
    ):
        segments.append(ast.get_source_segment(source, node))
assert len(segments) == len(names) + len(constants)
scorer = "import re\nimport unicodedata\nfrom collections import Counter\nfrom fractions import Fraction\n\n"
scorer += "\n\n".join(segments) + "\n"
with (HERE / "scorer.py").open("x") as f:
    f.write(scorer)
original = ORIGINAL / "inputs/full.jsonl"
rows = [json.loads(s) for s in original.read_text().splitlines()][:128]
assert [r["index"] for r in rows] == list(range(128))
for row in rows:
    row["request"]["model"] = "glm-pcp-idle-query"
with (HERE / "gsm128.jsonl").open("x") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
manifest = {
    "selection": "first 128 GSM8K test items, indices 0..127, frozen before requests",
    "original_requests_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
    "requests_sha256": hashlib.sha256((HERE / "gsm128.jsonl").read_bytes()).hexdigest(),
    "original_scorer_sha256": hashlib.sha256(source.encode()).hexdigest(),
    "scorer_sha256": hashlib.sha256(scorer.encode()).hexdigest(),
    "request_change": "served model alias only; prompts, targets and sampling unchanged",
    "scorer_change": "verbatim selected functions/constants, unused orchestration omitted",
    "diagnostic_gate": {"minimum_correct": 120, "count": 128, "blocking": 0},
    "scope": "bounded correctness diagnostic; not full GSM8K or a new-main paired accuracy estimate",
}
with (HERE / "quality-manifest.json").open("x") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(json.dumps(manifest))
