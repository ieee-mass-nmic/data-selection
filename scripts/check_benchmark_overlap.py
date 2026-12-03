"""Read-only full benchmark-prompt containment scan across every candidate record."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from pcu_select.data.paper_pool import PAPER_TASKS, PromptOverlapIndex, _content, _read_file
from pcu_select.data.provenance import sha256_file
from pcu_select.utils.seeding import stable_hash


def text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class BenchmarkPromptIndex:
    """Exact full-token matching with a 13-token prefix index and duplicate identities."""

    def __init__(self, min_words=13):
        if min_words < 1:
            raise ValueError("minimum containment length must be positive")
        self.min_words = min_words
        self.exact = defaultdict(list)
        self.prefixes = defaultdict(list)

    def add(self, row, *, task, index):
        tokens = PromptOverlapIndex.tokens(row["instruction"])
        if not tokens:
            raise ValueError(f"empty benchmark prompt: {task}/{index}")
        identity = {"task": task, "benchmark_index": index,
                    "eval_id": stable_hash({"task": task, "index": index, "content": _content(row)}),
                    "benchmark_instruction_sha256": text_sha256(row["instruction"]),
                    "benchmark_response_sha256": text_sha256(row["response"]),
                    "prompt_tokens": len(tokens)}
        self.exact[tokens].append(identity)
        if len(tokens) >= self.min_words:
            self.prefixes[tokens[:self.min_words]].append((tokens, identity))

    def matches(self, row):
        instruction = PromptOverlapIndex.tokens(row["instruction"])
        tokens = PromptOverlapIndex.tokens(_content(row))
        found = {}
        for identity in self.exact.get(instruction, ()):
            key = identity["task"], identity["benchmark_index"]
            found[key] = {**identity, "reason": "prompt_exact", "field": "instruction",
                          "token_start": 0, "token_end": len(instruction)}
        for start in range(len(tokens) - self.min_words + 1):
            for prompt, identity in self.prefixes.get(tokens[start:start + self.min_words], ()):
                end = start + len(prompt)
                key = identity["task"], identity["benchmark_index"]
                if key in found or tokens[start:end] != prompt:
                    continue
                field = ("instruction" if end <= len(instruction) else "response"
                         if start >= len(instruction) else "instruction_response_boundary")
                found[key] = {**identity, "reason": "prompt_containment", "field": field,
                              "token_start": start, "token_end": end}
        return list(found.values())


def scan(directory: Path) -> dict:
    directory = Path(directory).resolve()
    evaluation_paths = sorted((directory / "eval").glob("*.jsonl"))
    if {path.stem for path in evaluation_paths} != set(PAPER_TASKS):
        raise ValueError("benchmark scan requires exactly the four evaluation files")
    paths = [directory / "pool.jsonl", *evaluation_paths]
    inputs = {str(path.relative_to(directory)): sha256_file(path) for path in paths}
    index = BenchmarkPromptIndex()
    task_counts = Counter()
    for path in evaluation_paths:
        for position, row in enumerate(_read_file(path)):
            index.add(row, task=path.stem, index=position)
            task_counts[path.stem] += 1
        if not task_counts[path.stem]:
            raise ValueError(f"empty benchmark evaluation: {path.stem}")
    source_counts, overlaps, candidate_ids = Counter(), [], set()
    count = 0
    with (directory / "pool.jsonl").open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            source_counts[row.get("source") or "unknown"] += 1
            matches = index.matches(row)
            if matches:
                candidate_ids.add(row["sample_id"])
                evidence = {"pool_line": line_number, "sample_id": row["sample_id"],
                            "source": row.get("source"),
                            "candidate_instruction_sha256": text_sha256(row["instruction"]),
                            "candidate_response_sha256": text_sha256(row["response"]),
                            "candidate_content_sha256": text_sha256(_content(row)),
                            "candidate_record_sha256": text_sha256(line.rstrip("\r\n"))}
                overlaps.extend({**evidence, **match} for match in matches)
            count += 1
            if count % 50000 == 0:
                print(json.dumps({"pool_rows_scanned": count, "overlap_pairs": len(overlaps)}), flush=True)
    if inputs != {str(path.relative_to(directory)): sha256_file(path) for path in paths}:
        raise ValueError("benchmark scan inputs changed during scanning")
    return {"schema_version": 1, "algorithm": "full_token_prompt_match_v1",
            "data_directory": str(directory), "data_sha256": inputs,
            "normalization": "Unicode NFKC, casefold, Python Unicode word tokens",
            "containment_min_words": index.min_words,
            "short_prompt_rule": "whole instruction equality only",
            "candidate_views": ["instruction", "response", "instruction_response_boundary"],
            "benchmark_index_base": 0, "pool_line_base": 1,
            "benchmark_rows": sum(task_counts.values()), "benchmark_rows_by_task": dict(task_counts),
            "pool_rows": sum(source_counts.values()), "source_counts": dict(source_counts),
            "overlap_count": len(overlaps), "overlapping_candidates": len(candidate_ids),
            "overlaps": overlaps, "semantic_exclusion_ids": sorted(candidate_ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error("write the scan report outside the active data directory")
    report = scan(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: report[key] for key in
        ("benchmark_rows", "pool_rows", "overlap_count", "overlapping_candidates")}, ensure_ascii=False))
    raise SystemExit(1 if report["overlap_count"] else 0)


if __name__ == "__main__":
    main()
