"""Scan a prepared pool for full task-sketch prompts without changing data."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from pcu_select.data.paper_pool import PromptOverlapIndex, _read_file
from pcu_select.data.provenance import sha256_file


def scan(directory: Path) -> dict:
    index = PromptOverlapIndex()
    inputs = {"pool.jsonl": sha256_file(directory / "pool.jsonl")}
    sketch_files = sorted((directory / "task/sketches").glob("*.json"))
    if not sketch_files:
        raise ValueError("no task sketches found")
    tasks = {}
    for path in sketch_files:
        inputs[str(path.relative_to(directory))] = sha256_file(path)
        for row in json.loads(path.read_text())["samples"]:
            tasks[row["sample_id"]] = path.stem
            index.add(row)
    overlaps = []
    counts = Counter()
    for line, row in enumerate(_read_file(directory / "pool.jsonl"), 1):
        counts[row.get("source", "unknown")] += 1
        if match := index.match(row):
            overlaps.append({"line": line, "sample_id": row["sample_id"],
                "source": row.get("source"), "task": tasks[match["sketch_id"]], **match})
    return {"schema_version": 1, "data_sha256": inputs, "pool_rows": sum(counts.values()),
            "source_counts": dict(counts), "containment_min_words": index.min_words,
            "overlap_count": len(overlaps), "overlaps": overlaps,
            "semantic_exclusion_ids": sorted(row["sample_id"] for row in overlaps)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = scan(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"pool_rows": report["pool_rows"], "overlap_count": report["overlap_count"],
                      "report": str(args.output)}))
    raise SystemExit(1 if report["overlap_count"] else 0)


if __name__ == "__main__":
    main()
