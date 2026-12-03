"""Revise a prepared pool by replacing exclusions within the same source stratum."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile

from pcu_select.data.paper_pool import (
    PAPER_SOURCES, PromptOverlapIndex, SimilarityIndex, _exact, _normalized,
    _read_file, _shingles, _source_records, _views,
)
from pcu_select.data.provenance import input_fingerprints, sha256_file
from pcu_select.pipeline.data import _declared_origins, validate_snapshot
from pcu_select.utils.seeding import sample_id_of


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _identity(row):
    return sample_id_of(row["instruction"], row["response"], row["source"])


def replacement_mapping(removed, added, old_pool_sha256, new_pool_sha256):
    """Pair changed identities within a source/stratum; this never transfers labels."""
    old, new = defaultdict(list), defaultdict(list)
    for rows, grouped in ((removed, old), (added, new)):
        for row in rows:
            grouped[row["source"], str(row["stratum"])].append(row["sample_id"])
    if {key: len(rows) for key, rows in old.items()} != {key: len(rows) for key, rows in new.items()}:
        raise ValueError("replacement mapping requires equal changes in each source/stratum")
    replacements = []
    for (source, stratum), rows in sorted(old.items()):
        for before, after in zip(sorted(rows), sorted(new[source, stratum])):
            replacements.append({"old_sample_id": before, "new_sample_id": after,
                                 "source": source, "stratum": stratum})
    return {"schema_version": 1, "old_pool_sha256": old_pool_sha256,
            "new_pool_sha256": new_pool_sha256, "replacements": replacements}


def _signatures(row):
    views = _views(row, False)
    return ({_exact(text) for text in views},
            {_exact(_normalized(text)) for text in views if _normalized(text)})


def _jaccard_duplicate(left, right, threshold=.8):
    for a in (_shingles(text, 5) for text in _views(left, False)):
        for b in (_shingles(text, 5) for text in _views(right, False)):
            if a and b and len(a & b) / len(a | b) >= threshold:
                return True
    return False


def reject_near_pool(candidates, retained_path, threshold=.8):
    """Exact threshold join with a lossless prefix filter over candidate shingles.

    Jaccard(A,B)>=t implies |A intersect B|>=ceil(t*|A|). Therefore every
    match intersects any prefix of A of size |A|-ceil(t*|A|)+1. Only the small
    candidate side is indexed; the retained pool is read as a stream.
    """
    postings = defaultdict(set)
    shingles = {}
    for index, row in enumerate(candidates):
        for view, text in enumerate(_views(row, False)):
            values = _shingles(text, 5)
            if not values:
                continue
            key = (index, view)
            shingles[key] = values
            prefix_size = len(values) - math.ceil(threshold * len(values)) + 1
            for gram in sorted(values)[:prefix_size]:
                postings[gram].add(key)
    rejected = set()
    for row in _read_file(retained_path):
        for text in _views(row, False):
            values = _shingles(text, 5)
            possible = set().union(*(postings[gram] for gram in values if gram in postings))
            for key in possible:
                if key[0] in rejected:
                    continue
                other = shingles[key]
                if (threshold * len(other) <= len(values) <= len(other) / threshold
                        and len(values & other) / len(values | other) >= threshold):
                    rejected.add(key[0])
        if len(rejected) == len(candidates):
            break
    return rejected


class ExactJaccardIndex:
    """Disk-backed prefix index for accepted additions; full text decides matches."""

    def __init__(self, path, threshold=.8):
        self.threshold = threshold
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA cache_size=-8192")
        self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.execute("CREATE TABLE rows (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        self.connection.execute("CREATE TABLE prefixes (gram TEXT, row_id INTEGER, "
                                "PRIMARY KEY (gram, row_id)) WITHOUT ROWID")

    def add(self, row):
        cursor = self.connection.execute("INSERT INTO rows(payload) VALUES (?)", (json.dumps(row),))
        prefixes = set()
        for text in _views(row, False):
            values = _shingles(text, 5)
            size = len(values) - math.ceil(self.threshold * len(values)) + 1
            prefixes.update(sorted(values)[:size])
        self.connection.executemany("INSERT INTO prefixes VALUES (?, ?)",
                                    ((gram, cursor.lastrowid) for gram in prefixes))

    def matches(self, row):
        grams = sorted(set().union(*(_shingles(text, 5) for text in _views(row, False))))
        seen = set()
        for offset in range(0, len(grams), 500):
            batch = grams[offset:offset + 500]
            parameters = ",".join("?" for _ in batch)
            query = f"SELECT DISTINCT row_id FROM prefixes WHERE gram IN ({parameters})"
            for (row_id,) in self.connection.execute(query, batch):
                if row_id in seen:
                    continue
                seen.add(row_id)
                (payload,) = self.connection.execute("SELECT payload FROM rows WHERE id = ?", (row_id,)).fetchone()
                if _jaccard_duplicate(row, json.loads(payload), self.threshold):
                    return True
        return False

    def close(self):
        self.connection.close()


def refill_snapshot(source, destination, manifest_path, excluded_ids, *,
                    cache_dir=None, strict_paper=True, candidate_multiplier=4,
                    max_candidate_batch=4096, max_candidate_bytes=16 * 1024 * 1024):
    """Publish a new snapshot only after exact source/stratum quotas are restored.

    Original sample text, upstream IDs and preparation history are preserved.
    The new manifest adds exclusions; current hashes and a revision record bind
    the new pool. Any old semantic review is retained only in the revision chain.
    """
    source, destination, manifest_path = map(Path, (source, destination, manifest_path))
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError("refill destination must be a new directory distinct from its source")
    if candidate_multiplier < 1:
        raise ValueError("candidate_multiplier must be positive")
    if max_candidate_batch < 1 or max_candidate_bytes < 1:
        raise ValueError("candidate batch and byte limits must be positive")
    config = json.loads(manifest_path.read_text())
    provenance_path = source / "provenance.json"
    original = json.loads(provenance_path.read_text())
    original_provenance_hash = sha256_file(provenance_path)
    if original["manifest_sha256"] != sha256_file(manifest_path):
        raise ValueError("source manifest does not match the preparation provenance")
    if input_fingerprints(config, manifest_path.parent) != original["inputs_sha256"]:
        raise ValueError("raw source input fingerprints changed")
    for name, digest in original["artifacts_sha256"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("artifact path must stay within its source snapshot")
        if sha256_file(source / name) != digest:
            raise ValueError(f"source snapshot changed: {name}")
    excluded = set(config.get("semantic_exclusion_ids", [])) | set(excluded_ids)
    if not all(isinstance(sid, str) and sid for sid in excluded):
        raise ValueError("excluded IDs must be nonempty strings")
    cache = Path(cache_dir or Path.home() / ".cache/pcu-select/datasets")
    seed = int(config.get("seed", 0))
    sketch_prompts = PromptOverlapIndex()
    sketch_filter = SimilarityIndex(use_ast=True, use_minhash=False, seed=seed,
                                    use_prompt_containment=True)
    for task in config["tasks"]:
        for row in json.loads((source / f"task/sketches/{task}_{seed}.json").read_text())["samples"]:
            sketch_prompts.add(row)
            sketch_filter.add(row, prompt=True)
    evaluation_prompts = PromptOverlapIndex()
    evaluation_filter = SimilarityIndex(use_13gram=True, use_ast=True, seed=seed,
                                       use_prompt_containment=True)
    for task in config["tasks"]:
        for row in _read_file(source / f"eval/{task}.jsonl"):
            evaluation_filter.add(row, prompt=True)
            evaluation_prompts.add(row)
    origins = {name: _declared_origins(spec, manifest_path.parent) for name, spec in config["sources"].items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pool-refill-", dir=destination.parent) as temporary, ExitStack() as cleanup:
        staged = Path(temporary)
        retained = staged / "retained.jsonl"
        ids, exact, normalized = set(), set(), set()
        counts, removed, missing = Counter(), [], Counter()
        with retained.open("w") as output:
            for row in _read_file(source / "pool.jsonl"):
                sid, name = row["sample_id"], row["source"]
                meta = row["meta"]
                spec = config["sources"][name]
                revision = spec.get("revision", spec.get("hf", {}).get("revision"))
                if (sid != _identity(row) or sid in ids or meta["origin"] not in origins[name]
                        or meta["revision"] != revision):
                    raise ValueError("source pool has an invalid content ID or upstream binding")
                ids.add(sid)
                counts[name, str(meta["stratum"])] += 1
                # Exclusions remain reserved: another upstream identity must not
                # reintroduce their exact or normalized content during refill.
                a, b = _signatures(row)
                exact.update(a)
                normalized.update(b)
                match = sketch_prompts.match(row) or evaluation_prompts.match(row)
                if sid in excluded or match:
                    removed.append({"sample_id": sid, "source": name, "stratum": str(meta["stratum"]),
                                    "reason": "explicit_exclusion" if sid in excluded else match["reason"],
                                    "upstream": meta})
                    missing[name, str(meta["stratum"])] += 1
                    excluded.add(sid)
                    continue
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        for name in PAPER_SOURCES:
            declared = original["sources"][name]["stratum_retained"]
            actual = {stratum: count for (src, stratum), count in counts.items() if src == name}
            if declared != actual:
                raise ValueError("source stratum counts differ from original provenance")
        if not removed:
            raise ValueError("no candidate exclusions were found; preserve the original snapshot")
        chosen, considered, rejected = [], set(), Counter()
        additions_index = ExactJaccardIndex(staged / "additions.sqlite")
        cleanup.callback(additions_index.close)
        batch_count, largest_batch, largest_batch_bytes = 0, 0, 0
        streams, pass_progress, exhausted_sources, passes = {}, Counter(), set(), Counter()
        while missing:
            batch, exhausted = [], set()
            batch_bytes = 0
            wanted = {key: max(8, value * candidate_multiplier) for key, value in missing.items()}
            collected = Counter()
            for name in PAPER_SOURCES:
                source_needs = {key: value for key, value in wanted.items() if key[0] == name}
                if not source_needs:
                    continue
                if name in exhausted_sources:
                    exhausted.update(source_needs)
                    continue
                if name not in streams:
                    streams[name] = iter(_source_records(name, config["sources"][name], manifest_path.parent, cache))
                    cleanup.callback(streams[name].close)
                    passes[name] += 1
                for row in streams[name]:
                    key = name, str(row["meta"]["stratum"])
                    if key not in source_needs or collected[key] >= source_needs[key]:
                        continue
                    sid = _identity(row)
                    if sid in ids or sid in excluded or sid in considered:
                        continue
                    considered.add(sid)
                    pass_progress[name] += 1
                    reason = evaluation_filter.reason(row, prompt=True)
                    if reason:
                        rejected[f"{name}:eval:{reason}"] += 1
                        continue
                    reason = sketch_filter.reason(row, prompt=True)
                    if reason:
                        rejected[f"{name}:sketch:{reason}"] += 1
                        continue
                    a, b = _signatures(row)
                    if a & exact or b & normalized:
                        rejected[f"{name}:pool:exact_or_normalized"] += 1
                        continue
                    row["sample_id"] = sid
                    batch.append(row)
                    batch_bytes += len(json.dumps(row, ensure_ascii=False).encode())
                    collected[key] += 1
                    if len(batch) >= max_candidate_batch or batch_bytes >= max_candidate_bytes:
                        break
                    if all(collected[k] >= quota for k, quota in source_needs.items()):
                        break
                else:
                    del streams[name]
                    # A previous full batch may have skipped excess candidates
                    # for a stratum which still needs replacements after exact
                    # filtering. Revisit them only after reaching the source EOF.
                    if pass_progress[name]:
                        pass_progress[name] = 0
                    else:
                        exhausted_sources.add(name)
                        exhausted.update(source_needs)
                if len(batch) >= max_candidate_batch or batch_bytes >= max_candidate_bytes:
                    break
            if not batch:
                if not any(key in exhausted for key in missing):
                    continue
                raise ValueError(f"same-stratum refill exhausted; unmet quotas: {dict(missing)}")
            batch_count += 1
            largest_batch = max(largest_batch, len(batch))
            largest_batch_bytes = max(largest_batch_bytes, batch_bytes)
            near = reject_near_pool(batch, source / "pool.jsonl")
            for index, row in enumerate(batch):
                key = row["source"], str(row["meta"]["stratum"])
                if key not in missing:
                    continue
                if index in near or additions_index.matches(row):
                    rejected[f"{key[0]}:pool:jaccard"] += 1
                    continue
                a, b = _signatures(row)
                if a & exact or b & normalized:
                    rejected[f"{key[0]}:pool:exact_or_normalized"] += 1
                    continue
                chosen.append(row)
                additions_index.add(row)
                exact.update(a)
                normalized.update(b)
                missing[key] -= 1
                if not missing[key]:
                    del missing[key]
            if any(key in exhausted for key in missing):
                raise ValueError(f"same-stratum refill exhausted; unmet quotas: {dict(missing)}")
        additions_index.close()
        (staged / "additions.sqlite").unlink()
        # Preserve all retained rows' order, then append same-stratum replacements
        # at the end of their original source block.
        additions = defaultdict(list)
        for row in chosen:
            additions[row["source"]].append(row)
        with (staged / "pool.jsonl").open("w") as output:
            last_source = None
            for row in _read_file(retained):
                if last_source is not None and row["source"] != last_source:
                    for addition in additions.pop(last_source, []):
                        output.write(json.dumps(addition, ensure_ascii=False) + "\n")
                last_source = row["source"]
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            for rows in additions.values():
                for addition in rows:
                    output.write(json.dumps(addition, ensure_ascii=False) + "\n")
        retained.unlink()
        for name in original["artifacts_sha256"]:
            if name == "pool.jsonl":
                continue
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target)
        config["semantic_exclusion_ids"] = sorted(excluded)
        manifest = staged / "protocol_manifest.json"
        _write_json(manifest, config)
        if input_fingerprints(config, staged) != original["inputs_sha256"]:
            raise ValueError("new bound manifest would change local raw input resolution")
        revised = deepcopy(original)
        revision = {"operation": "same_stratum_exclusion_refill_v1",
                    "parent_provenance_sha256": original_provenance_hash,
                    "parent_pool_sha256": original["pool_sha256"],
                    "parent_manifest_sha256": original["manifest_sha256"],
                    "previous_semantic_review": original.get("benchmark_neighbor_audit"),
                    "removed": removed,
                    "added": [{"sample_id": r["sample_id"], "source": r["source"],
                               "stratum": str(r["meta"]["stratum"]), "upstream": r["meta"]} for r in chosen],
                    "candidate_order": "fixed source file order; first eligible candidate within each deficient stratum",
                    "pool_similarity": "exact and normalized equality; exact 5-shingle Jaccard >= 0.8",
                    "candidate_batches": {"count": batch_count, "max_rows": max_candidate_batch,
                        "target_bytes": max_candidate_bytes, "largest_rows": largest_batch,
                        "largest_bytes": largest_batch_bytes,
                        "source_passes": dict(passes),
                        "byte_limit_rule": "a single row may exceed the target; otherwise stop after crossing it",
                        "accepted_index": "disk-backed exact Jaccard prefix join"},
                    "rejected": dict(rejected)}
        revised.setdefault("revisions", []).append(revision)
        revised.update(manifest_sha256=sha256_file(manifest),
                       pool_sha256=sha256_file(staged / "pool.jsonl"),
                       semantic_exclusion_ids=sorted(excluded),
                       benchmark_neighbor_audit={"status": "pending", "neighbors_per_item": 20,
                                                 "encoder": "sentence-transformers/all-mpnet-base-v2"})
        revised["artifacts_sha256"]["pool.jsonl"] = revised["pool_sha256"]
        mapping_path = staged / "replacement_map.json"
        _write_json(mapping_path, replacement_mapping(removed, revision["added"],
                                                      original["pool_sha256"], revised["pool_sha256"]))
        revision["replacement_map_sha256"] = sha256_file(mapping_path)
        _write_json(staged / "provenance.json", revised)
        validate_snapshot(staged, manifest, strict_paper=strict_paper, require_review=False)
        if sha256_file(provenance_path) != original_provenance_hash:
            raise ValueError("source provenance changed while the revision was being built")
        staged.replace(destination)
    return {"directory": str(destination), "removed": len(removed), "added": len(chosen),
            "pool_sha256": revised["pool_sha256"], "semantic_review_status": "pending",
            "replacement_map": str(destination / "replacement_map.json")}
