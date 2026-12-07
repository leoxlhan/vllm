"""Verify exported files and rescore saved responses offline; stdlib only."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / "MANIFEST.json").read_text())
    files = manifest["files"]
    paths = [row["path"] for row in files]
    assert len(paths) == len(set(paths))
    for row in files:
        path = root / row["path"]
        assert not path.is_symlink() and path.resolve().is_relative_to(root)
        data = path.read_bytes()
        assert digest(data) == row["exported_sha256"]
        assert len(data) == row["exported_bytes"]
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    assert actual == set(paths) | {"MANIFEST.json"}
    spec = importlib.util.spec_from_file_location(
        "exported_scorer", root / "validation/scorer.py"
    )
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    inputs = [
        json.loads(s)
        for s in (root / "validation/gsm128.jsonl").read_text().splitlines()
    ]
    assert len(inputs) == 128
    input_map = {r["id"]: r for r in inputs}
    assert len(input_map) == 128
    report = []
    for relative in paths:
        if not relative.endswith("/responses.jsonl"):
            continue
        folder = (root / relative).parent
        rows = [
            json.loads(s) for s in (folder / "responses.jsonl").read_text().splitlines()
        ]
        protocol = json.loads((folder / "protocol.json").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        for row in rows:
            original = input_map[row["id"]]
            assert row["request"] == original["request"]
            assert row["target"] == original["target"]
            request_bytes = json.dumps(
                row["request"], ensure_ascii=False, sort_keys=True
            ).encode()
            assert digest(request_bytes) == row["request_sha256"]
            if row.get("http_status") == 200:
                assert json.loads(row["raw_response"]) == row["response"]
                score = scorer.score_response(
                    row["response"], row["target"], row["local_prompt_tokens"]
                )
                assert all(row.get(k) == value for k, value in score.items())
            else:
                assert row["correct"] is False and scorer.TRANSPORT.intersection(
                    row["anomalies"]
                )
        scored = scorer.summarize(rows, protocol["expected"])
        assert all(summary.get(k) == value for k, value in scored.items())
        passed = (
            scored["count"] == protocol["expected"]
            and scored["blocking"] == 0
            and scored["correct"] >= protocol["minimum_correct"]
        )
        assert summary["passed"] == passed
        report.append(
            {
                "path": relative,
                "count": scored["count"],
                "correct": scored["correct"],
                "blocking": scored["blocking"],
                "passed": passed,
            }
        )
    print(
        json.dumps(
            {
                "files": len(paths),
                "quality_attempts": report,
                "status": "offline_hash_and_score_passed",
                "privacy_review": "independent review still required",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
