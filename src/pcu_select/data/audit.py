"""Export and record the paper's top-20 semantic decontamination review.

Nearest-neighbor search is evidence for review, not an automatic assertion that
semantic overlap is absent. A review must cover every exported benchmark item.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
from collections import Counter

import numpy as np

from pcu_select.data.paper_pool import PAPER_SOURCES, PAPER_TASKS, _content, _read_file
from pcu_select.features.semantic import SemanticEncoder, SemanticEncoderConfig
from pcu_select.data.semantic_cache import (
    EmbeddingCache, canonical_sha256, materialize_embeddings, write_json_atomic,
)
from pcu_select.data.semantic_search import replay_exact_topk
from pcu_select.utils.seeding import stable_hash

SEMANTIC_MODEL = "sentence-transformers/all-mpnet-base-v2"
PAPER_EVAL_COUNTS = {"gsm8k": 1319, "humaneval": 164, "mmlu": 14042, "tydiqa": 5077}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(directory):
    evaluations = sorted((directory / "eval").glob("*.jsonl"))
    if not evaluations:
        raise ValueError("semantic audit requires benchmark evaluation files")
    files = [directory / "pool.jsonl", *evaluations]
    return {str(path.relative_to(directory)): _sha256(path) for path in files}


def _unit(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("semantic embeddings must be a finite matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("semantic audit requires nonzero embeddings")
    return values / norms


def top_neighbors(pool_embeddings, query_embeddings, *, k=20, normalized_pool=False):
    """Exact cosine neighbors; stable index ordering resolves score ties."""
    pool = pool_embeddings if normalized_pool else _unit(pool_embeddings)
    queries = _unit(query_embeddings)
    if k <= 0 or len(pool) < k:
        raise ValueError(f"semantic audit requires at least {k} pool rows")
    for scores in queries @ pool.T:
        threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
        candidates = np.flatnonzero(scores >= threshold)
        # Include all cutoff ties before sorting so platform partition order
        # cannot change which equally similar examples enter the review.
        indices = candidates[np.lexsort((candidates, -scores[candidates]))[:k]]
        yield indices, scores[indices]


def export_semantic_audit(data_dir, *, device="cpu", batch_size=64, encoder=None,
                          revision=None, dtype="float32", cache_dir=None, chunk_size=1024):
    """Write every test item's 20 nearest pool examples and a blank review form."""
    directory = Path(data_dir)
    provenance_path = directory / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    fingerprint = _fingerprint(directory)
    if fingerprint["pool.jsonl"] != provenance["pool_sha256"]:
        raise ValueError("pool content differs from its preparation provenance")
    pool = list(_read_file(directory / "pool.jsonl"))
    if len(pool) < 20:
        raise ValueError("top-20 audit requires at least 20 candidate examples")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    encoder = encoder or SemanticEncoder(SemanticEncoderConfig(
        model_name=SEMANTIC_MODEL, device=device, batch_size=batch_size, revision=revision, dtype=dtype))
    if encoder.cfg.model_name != SEMANTIC_MODEL:
        raise ValueError(f"paper audit requires frozen {SEMANTIC_MODEL}")
    audit_dir = directory / "audit"
    audit_dir.mkdir(exist_ok=True)
    encoder_fingerprint = encoder.fingerprint()
    encoder_sha256 = canonical_sha256(encoder_fingerprint)
    cache = EmbeddingCache(Path(cache_dir) if cache_dir else directory.parent / "semantic-cache",
                           encoder_fingerprint)
    provenance["benchmark_neighbor_audit"] = {
        "status": "embedding_in_progress", "encoder": SEMANTIC_MODEL,
        "encoder_fingerprint": encoder_fingerprint, "encoder_sha256": encoder_sha256,
        "data_sha256": fingerprint,
    }
    write_json_atomic(provenance_path, provenance)
    embeddings_path = audit_dir / "pool_embeddings.npy"
    embeddings, _ = materialize_embeddings(pool, [row["sample_id"] for row in pool], _content,
        encoder, cache, embeddings_path, dataset_sha256=fingerprint["pool.jsonl"], chunk_size=chunk_size)
    output = audit_dir / "semantic_neighbors.jsonl"
    item_count = 0
    temporary_output = output.with_suffix(".jsonl.pending")
    embedding_manifests = {"pool_embeddings.json": _sha256(embeddings_path.with_suffix(".json"))}
    with temporary_output.open("w") as stream:
        for eval_path in sorted((directory / "eval").glob("*.jsonl")):
            task, rows = eval_path.stem, list(_read_file(eval_path))
            if not rows:
                raise ValueError(f"{task}: semantic audit requires a nonempty evaluation split")
            eval_ids = [stable_hash({"task": task, "index": i, "content": _content(row)})
                        for i, row in enumerate(rows)]
            query_path = audit_dir / f"{task}_embeddings.npy"
            queries, _ = materialize_embeddings(rows, eval_ids, _content, encoder, cache, query_path,
                dataset_sha256=fingerprint[f"eval/{task}.jsonl"], chunk_size=chunk_size)
            embedding_manifests[query_path.with_suffix(".json").name] = _sha256(query_path.with_suffix(".json"))
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                for offset, (row, (indices, scores)) in enumerate(zip(batch, top_neighbors(
                        embeddings, queries[start:start + len(batch)], normalized_pool=True))):
                    eval_id = eval_ids[start + offset]
                    neighbors = [{"sample_id": pool[int(i)]["sample_id"],
                                  "cosine": float(score), "instruction": pool[int(i)]["instruction"],
                                  "response": pool[int(i)]["response"]} for i, score in zip(indices, scores)]
                    stream.write(json.dumps({"task": task, "eval_id": eval_id,
                        "instruction": row["instruction"], "response": row["response"],
                        "neighbors": neighbors}, ensure_ascii=False) + "\n")
                    item_count += 1
                print(json.dumps({"neighbors": task, "completed": start + len(batch),
                                  "items": len(rows)}), flush=True)
    cache.close()
    temporary_output.replace(output)
    audit_hash = _sha256(output)
    metadata = {"schema_version": 2, "status": "awaiting_review", "neighbors_per_item": 20, "encoder": SEMANTIC_MODEL,
                "neighbor_query_batch_size": batch_size,
                "encoder_fingerprint": encoder_fingerprint, "encoder_sha256": encoder_sha256,
                "embedding_manifests_sha256": embedding_manifests,
                "audit_sha256": audit_hash, "data_sha256": fingerprint, "items": item_count}
    (audit_dir / "semantic_audit.json").write_text(json.dumps(metadata, indent=2))
    _write_review_template(audit_dir / "semantic_review_template.json", output,
                           audit_hash=audit_hash, encoder_sha256=encoder_sha256)
    provenance["benchmark_neighbor_audit"] = metadata
    provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    return metadata


def _write_review_template(path, audit_path, *, audit_hash, encoder_sha256):
    """Stream bound pair inputs into a schema-2 form, leaving every verdict unfilled."""
    header = {"schema_version": 2, "audit_sha256": audit_hash, "encoder_sha256": encoder_sha256,
              "reviewer": "", "review_method": {"kind": "", "protocol": "",
                  "protocol_file": "review_protocol.json", "protocol_sha256": "", "model": ""}}
    temporary = path.with_suffix(".json.pending")
    with temporary.open("w") as stream:
        stream.write(json.dumps(header, ensure_ascii=False)[:-1] + ', "decisions": [\n')
        for index, item in enumerate(_read_file(audit_path)):
            pairs = []
            for neighbor in item["neighbors"]:
                evidence = semantic_pair_evidence(item, neighbor)
                pairs.append({"sample_id": neighbor["sample_id"], "pair_sha256": evidence["input_sha256"],
                              "evidence": evidence, "decision": None, "reason": "", "method": ""})
            decision = {"task": item["task"], "eval_id": item["eval_id"],
                        "overlap_candidate_ids": None, "pair_decisions": pairs}
            if index:
                stream.write(",\n")
            stream.write(json.dumps(decision, ensure_ascii=False))
        stream.write("\n]}\n")
    temporary.replace(path)


def _canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def _hex_digest(value, length=64):
    return isinstance(value, str) and len(value) == length and all(c in "0123456789abcdef" for c in value)


def _validate_encoder(metadata):
    fingerprint = metadata.get("encoder_fingerprint", {})
    if not isinstance(fingerprint, dict):
        raise ValueError("semantic audit requires a complete hash-bound encoder fingerprint")
    files = fingerprint.get("files_sha256", {})
    if (metadata.get("schema_version") != 2 or metadata.get("encoder") != SEMANTIC_MODEL
            or fingerprint.get("model_name") != SEMANTIC_MODEL
            or not _hex_digest(fingerprint.get("revision"), 40)
            or not isinstance(fingerprint.get("max_seq_length"), int) or fingerprint["max_seq_length"] <= 0
            or not isinstance(fingerprint.get("dimension"), int) or fingerprint["dimension"] <= 0
            or fingerprint.get("normalize_embeddings") is not True
            or not isinstance(files, dict) or not files
            or any(Path(name).is_absolute() or ".." in Path(name).parts or not _hex_digest(digest)
                   for name, digest in files.items())
            or metadata.get("encoder_sha256") != _canonical_sha256(fingerprint)):
        raise ValueError("semantic audit requires a complete hash-bound encoder fingerprint")


def semantic_pair_evidence(item, neighbor):
    """Compute reproducible screening evidence; these features are not a semantic verdict."""
    def normalized(text):
        return unicodedata.normalize("NFKC", text).casefold()

    query, candidate = normalized(item["instruction"]), normalized(neighbor["instruction"])
    query_tokens, candidate_tokens = set(re.findall(r"\w+", query)), set(re.findall(r"\w+", candidate))
    query_response_tokens = set(re.findall(r"\w+", normalized(item["response"])))
    candidate_response_tokens = set(re.findall(r"\w+", normalized(neighbor["response"])))
    common = len(query_tokens & candidate_tokens)
    response_common = len(query_response_tokens & candidate_response_tokens)
    query_compact = "".join(c for c in query if c.isalnum())
    candidate_compact = "".join(c for c in candidate if c.isalnum())
    def numbers(text):
        return set(re.findall(r"\d+(?:[.,]\d+)*", text))
    payload = {"task": item["task"], "eval_id": item["eval_id"], "sample_id": neighbor["sample_id"],
               "evaluation": {key: item[key] for key in ("instruction", "response")},
               "candidate": {key: neighbor[key] for key in ("instruction", "response")}}
    return {"input_sha256": _canonical_sha256(payload), "cosine": float(neighbor["cosine"]),
            "prompt_exact": bool(query_compact) and query_compact == candidate_compact,
            "candidate_contains_eval_prompt": bool(query_compact) and query_compact in candidate_compact,
            "response_exact": normalized(item["response"]).strip() == normalized(neighbor["response"]).strip(),
            "prompt_token_jaccard": common / max(len(query_tokens | candidate_tokens), 1),
            "prompt_token_containment": common / max(len(query_tokens), 1),
            "shared_token_count": common, "eval_prompt_tokens": len(query_tokens),
            "candidate_prompt_tokens": len(candidate_tokens),
            "eval_response_tokens": len(query_response_tokens),
            "candidate_response_tokens": len(candidate_response_tokens),
            "response_token_jaccard": response_common / max(len(query_response_tokens | candidate_response_tokens), 1),
            "response_token_containment": response_common / max(len(query_response_tokens), 1),
            "shared_number_count": len(numbers(query) & numbers(candidate)),
            "eval_number_count": len(numbers(query)), "candidate_number_count": len(numbers(candidate))}


def _review_protocol(audit_dir, review):
    method = review.get("review_method", {})
    allowed = {"human": {"human_review"}, "ai": {"ai_review"},
               "machine_screen_and_ai_review": {"machine_screen", "ai_review"}}
    if method.get("kind") not in allowed:
        raise ValueError("semantic review requires an explicit supported review_method")
    if method["kind"] != "human" and (not isinstance(method.get("model"), str) or not method["model"].strip()):
        raise ValueError("AI review requires an identified model, separate from the screening algorithm")
    name = method.get("protocol_file")
    if not isinstance(name, str):
        raise ValueError("semantic review requires a retained protocol file")
    path = (audit_dir / name).resolve()
    if not path.is_relative_to(audit_dir.resolve()) or not path.is_file():
        raise ValueError("semantic review protocol must exist inside its audit directory")
    if _sha256(path) != method.get("protocol_sha256"):
        raise ValueError("semantic review protocol checksum differs")
    protocol = json.loads(path.read_text())
    if (protocol.get("schema_version") != 1 or protocol.get("id") != method.get("protocol")
            or protocol.get("kind") != method["kind"]):
        raise ValueError("semantic review method differs from its retained protocol")
    return method, protocol, allowed[method["kind"]]


def _check_machine_decision(pair, evidence, protocol):
    rule_id = pair.get("rule_id")
    rule = protocol.get("machine_rules", {}).get(rule_id, {})
    predicates = rule.get("all", [])
    if not isinstance(rule_id, str) or not rule_id or rule.get("decision") != pair["decision"] or not predicates:
        raise ValueError("machine screening requires a retained matching rule and nonempty predicates")
    if pair["decision"] == "clear" and (evidence["prompt_exact"] or evidence["candidate_contains_eval_prompt"]):
        raise ValueError("machine screening cannot clear an exact or embedded benchmark prompt")
    for predicate in predicates:
        field, operator, expected = predicate.get("field"), predicate.get("op"), predicate.get("value")
        if field not in evidence or field == "input_sha256" or operator not in {"<=", ">=", "==", "<", ">"}:
            raise ValueError("machine screening rule uses an unsupported evidence predicate")
        actual = evidence[field]
        if not isinstance(expected, (int, float, bool)) or not math.isfinite(expected):
            raise ValueError("machine screening predicate must contain a finite numeric/bool value")
        matches = {"<=": lambda: actual <= expected, ">=": lambda: actual >= expected,
                   "==": lambda: actual == expected, "<": lambda: actual < expected,
                   ">": lambda: actual > expected}[operator]()
        if not matches:
            raise ValueError(f"machine screening rule {rule_id} is not supported by pair evidence")


def _validate_embedding_records(audit_dir, metadata, identities):
    declarations = metadata.get("embedding_manifests_sha256", {})
    names = {f"{name}_embeddings.json" for name in identities}
    if set(declarations) != names:
        raise ValueError("semantic audit requires pool and all four evaluation embedding manifests")
    matrices = {}
    for name, ids in identities.items():
        path = audit_dir / f"{name}_embeddings.json"
        if _sha256(path) != declarations[path.name]:
            raise ValueError("semantic embedding manifest checksum differs")
        manifest = json.loads(path.read_text())
        data_key = "pool.jsonl" if name == "pool" else f"eval/{name}.jsonl"
        if (manifest.get("encoder_sha256") != metadata["encoder_sha256"]
                or manifest.get("data_sha256") != metadata["data_sha256"][data_key]
                or manifest.get("identity_sha256") != canonical_sha256(ids)
                or manifest.get("rows") != len(ids) or manifest.get("completed_rows") != len(ids)
                or manifest.get("status") != "complete"
                or manifest.get("dimension") != metadata["encoder_fingerprint"]["dimension"]):
            raise ValueError("semantic embedding manifest data, identities or encoder differ")
        payload = path.with_suffix(".npy")
        if _sha256(payload) != manifest.get("embeddings_sha256"):
            raise ValueError("semantic embedding payload checksum differs")
        matrix = np.load(payload, mmap_mode="r", allow_pickle=False)
        if matrix.shape != (len(ids), manifest["dimension"]) or matrix.dtype != np.float32:
            raise ValueError("semantic embedding payload dimensions or dtype differ")
        for start in range(0, len(ids), 4096):
            batch = matrix[start:start + 4096]
            if not np.isfinite(batch).all() or not np.allclose(np.linalg.norm(batch, axis=1), 1, atol=2e-5):
                raise ValueError("semantic embeddings must be finite normalized vectors")
        matrices[name] = matrix
    return matrices


def validate_semantic_review_evidence(directory, metadata, review, *, pool_path=None, eval_dir=None):
    """Validate complete item/pair coverage against actual frozen input files, without writes."""
    directory = Path(directory)
    pool_path, eval_dir = Path(pool_path or directory / "pool.jsonl"), Path(eval_dir or directory / "eval")
    audit_dir = directory / "audit"
    _validate_encoder(metadata)
    if metadata.get("neighbors_per_item") != 20:
        raise ValueError("semantic audit requires exactly 20 neighbors per benchmark item")
    actual = {"pool.jsonl": _sha256(pool_path),
              **{f"eval/{task}.jsonl": _sha256(eval_dir / f"{task}.jsonl") for task in sorted(PAPER_TASKS)}}
    if actual != metadata.get("data_sha256"):
        raise ValueError("prepared data changed after exporting semantic audit; hashes differ")
    audit_path = audit_dir / "semantic_neighbors.jsonl"
    if review.get("audit_sha256") != metadata.get("audit_sha256") or _sha256(audit_path) != metadata["audit_sha256"]:
        raise ValueError("review does not match the exported semantic audit")
    if review.get("encoder_sha256") != metadata["encoder_sha256"]:
        raise ValueError("semantic review encoder fingerprint differs")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise ValueError("semantic audit requires an identified reviewer")
    method, protocol, allowed_methods = _review_protocol(audit_dir, review)
    if {path.stem for path in eval_dir.glob("*.jsonl")} != set(PAPER_TASKS):
        raise ValueError("semantic audit requires exactly all four benchmark evaluation files")
    expected, task_counts, task_ids, positions = {}, Counter(), {}, {}
    for task in sorted(PAPER_TASKS):
        task_ids[task] = []
        for index, row in enumerate(_read_file(eval_dir / f"{task}.jsonl")):
            identity = stable_hash({"task": task, "index": index, "content": _content(row)})
            expected[task, identity] = (row["instruction"], row["response"])
            positions[task, identity] = index
            task_ids[task].append(identity)
            task_counts[task] += 1
        if not task_counts[task]:
            raise ValueError("semantic audit requires nonempty evaluation files for every benchmark")
    if metadata.get("items") != len(expected):
        raise ValueError("semantic audit item count differs from full benchmark coverage")
    decisions = review.get("decisions", [])
    by_key = {}
    for decision in decisions:
        key = (decision["task"], decision["eval_id"])
        if key not in expected or key in by_key:
            raise ValueError("review contains an unknown or duplicate benchmark item")
        by_key[key] = decision
    if set(by_key) != set(expected):
        raise ValueError("semantic review must cover every benchmark item")
    pool = {}
    for index, row in enumerate(_read_file(pool_path)):
        identity = row["sample_id"]
        if identity in pool:
            raise ValueError("semantic audit pool contains duplicate candidate IDs")
        pool[identity] = (row["instruction"], row["response"], index)
    embeddings = _validate_embedding_records(audit_dir, metadata, {"pool": list(pool), **task_ids})
    search_batch_size = metadata.get("neighbor_query_batch_size", 64)
    exact_neighbors = {task: replay_exact_topk(embeddings["pool"], embeddings[task],
                                               k=20, batch_size=search_batch_size)[0]
                       for task in task_ids}
    seen, overlaps, unresolved = set(), set(), set()
    methods, pair_counts = Counter(), Counter()
    for item in _read_file(audit_path):
        key = item["task"], item["eval_id"]
        if key not in expected or key in seen:
            raise ValueError("semantic audit contains an unknown or duplicate benchmark item")
        if (item["instruction"], item["response"]) != expected[key]:
            raise ValueError("semantic audit benchmark text differs from frozen evaluation")
        neighbors = item.get("neighbors", [])
        identifiers = [row.get("sample_id") for row in neighbors]
        if len(identifiers) != 20 or len(set(identifiers)) != 20 or not all(sid in pool for sid in identifiers):
            raise ValueError("semantic audit requires 20 distinct legal neighbors per item")
        decision = by_key[key]
        found = decision.get("overlap_candidate_ids")
        if not isinstance(found, list) or not all(isinstance(sid, str) for sid in found):
            raise ValueError("every top-20 group requires an explicit overlap list (empty if clean)")
        if len(found) != len(set(found)) or not set(found) <= set(identifiers):
            raise ValueError("review names a duplicate candidate or one outside the exported neighbors")
        pair_rows = decision.get("pair_decisions", [])
        pairs = {row["sample_id"]: row for row in pair_rows}
        if len(pair_rows) != 20 or set(pairs) != set(identifiers):
            raise ValueError("semantic review requires complete distinct pair decision coverage")
        pair_overlaps, previous = set(), None
        query = _unit(embeddings[item["task"]][positions[key]:positions[key] + 1])[0]
        actual_cosines = embeddings["pool"][[pool[sid][2] for sid in identifiers]] @ query
        for neighbor, actual_cosine in zip(neighbors, actual_cosines):
            sid, score = neighbor["sample_id"], neighbor["cosine"]
            instruction, response, pool_index = pool[sid]
            if (neighbor["instruction"], neighbor["response"]) != (instruction, response):
                raise ValueError("semantic audit neighbor text differs from candidate pool")
            if (isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
                    or not -1.000001 <= score <= 1.000001):
                raise ValueError("semantic audit cosine must be finite and in [-1, 1]")
            if abs(score - float(actual_cosine)) > 1e-5:
                raise ValueError("semantic audit cosine differs from retained embeddings")
            order = (-score, pool_index)
            if previous is not None and order < previous:
                raise ValueError("semantic audit neighbors must be sorted by cosine and stable pool order")
            previous = order
            pair = pairs[sid]
            if pair.get("decision") not in {"clear", "overlap", "unresolved"} or pair.get("method") not in allowed_methods:
                raise ValueError("pair decision or reviewer method differs from declared protocol")
            if not isinstance(pair.get("reason"), str) or not pair["reason"].strip():
                raise ValueError("each pair decision requires a nonempty review reason")
            evidence = semantic_pair_evidence(item, neighbor)
            if pair.get("pair_sha256") != evidence["input_sha256"] or pair.get("evidence") != evidence:
                raise ValueError("pair evidence differs from the reviewed input text or cosine")
            if pair["method"] == "machine_screen":
                _check_machine_decision(pair, evidence, protocol)
            if pair["decision"] == "overlap":
                pair_overlaps.add(sid)
            elif pair["decision"] == "unresolved":
                unresolved.add(sid)
            methods[pair["method"]] += 1
            pair_counts[pair["decision"]] += 1
        if set(found) != pair_overlaps:
            raise ValueError("item overlap list differs from individual pair decisions")
        actual_indices = np.asarray([pool[sid][2] for sid in identifiers])
        if not np.array_equal(actual_indices, exact_neighbors[item["task"]][positions[key]]):
            raise ValueError("semantic audit neighbors differ from complete exact top-20 search")
        seen.add(key)
        overlaps.update(pair_overlaps)
    if seen != set(expected):
        raise ValueError("semantic audit must cover every benchmark item from the actual evaluation files")
    return {"items": len(expected), "pairs": sum(pair_counts.values()), "task_counts": dict(task_counts),
            "pair_decisions": dict(pair_counts), "pair_methods": dict(methods),
            "overlap_candidate_ids": sorted(overlaps), "unresolved_candidate_ids": sorted(unresolved),
            "exact_neighbor_search": {"status": "passed", "pool_rows": len(pool),
                "query_rows": len(expected), "k": 20, "query_batch_size": search_batch_size,
                "algorithm": "exhaustive_float32_cosine", "tie_break": "stable_pool_order"},
            "review_method": method}


def record_semantic_review(data_dir, review_path):
    """Accept complete per-pair evidence using its explicitly recorded review method."""
    directory = Path(data_dir)
    audit_dir = directory / "audit"
    metadata = json.loads((audit_dir / "semantic_audit.json").read_text())
    review = json.loads(Path(review_path).read_text())
    checked = validate_semantic_review_evidence(directory, metadata, review)
    overlaps, unresolved = checked["overlap_candidate_ids"], checked["unresolved_candidate_ids"]
    status = "contamination_found" if overlaps else "review_incomplete" if unresolved else "reviewed_clean"
    metadata.update(status=status, reviewer=review["reviewer"], overlap_candidate_ids=overlaps,
                    unresolved_candidate_ids=unresolved, review_sha256=_sha256(review_path),
                    review_method=checked["review_method"], review_summary=checked)
    (audit_dir / "semantic_review.json").write_bytes(Path(review_path).read_bytes())
    (audit_dir / "semantic_audit.json").write_text(json.dumps(metadata, indent=2))
    provenance_path = directory / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["benchmark_neighbor_audit"] = metadata
    provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    return metadata


def validate_paper_data_artifacts(pool_path, eval_dir, *, strict_paper=True, manifest_path=None,
                                  review_policy="adjudicated"):
    """Validate a complete neighbor screen, optionally requiring all pairs resolved.

    Evaluation files may live in another directory, but every one of the four
    benchmark exports must match the files reviewed alongside the prepared pool.
    ``screened`` retains unresolved pairs as diagnostics; ``adjudicated`` requires
    their resolution. Neither policy accepts a known overlap candidate.
    """
    if review_policy not in {"screened", "adjudicated"}:
        raise ValueError("semantic review policy must be screened or adjudicated")
    if strict_paper and review_policy != "adjudicated":
        raise ValueError("strict paper runs require adjudicated semantic review")
    pool_path, eval_dir = Path(pool_path), Path(eval_dir)
    directory = pool_path.parent
    try:
        provenance = json.loads((directory / "provenance.json").read_text())
        if set(provenance.get("sources", {})) != set(PAPER_SOURCES):
            raise ValueError("paper provenance must include all seven source contributions")
        metadata = provenance["benchmark_neighbor_audit"]
        accepted = {"reviewed_clean", "review_incomplete"} if review_policy == "screened" else {"reviewed_clean"}
        if (metadata.get("status") not in accepted or metadata.get("overlap_candidate_ids") != []
                or metadata.get("neighbors_per_item") != 20 or metadata.get("encoder") != SEMANTIC_MODEL):
            requirement = ("completed top-20 semantic neighbor screening without confirmed overlap"
                           if review_policy == "screened" else "completed, clean top-20 semantic neighbor review")
            raise ValueError(f"paper run requires the {requirement}")
        actual = {"pool.jsonl": _sha256(pool_path),
                  **{f"eval/{task}.jsonl": _sha256(eval_dir / f"{task}.jsonl") for task in sorted(PAPER_TASKS)}}
        if actual != metadata["data_sha256"] or actual["pool.jsonl"] != provenance["pool_sha256"]:
            raise ValueError("pool/evaluation hashes differ from the completed semantic review")
        audit_dir = directory / "audit"
        audit_path, review_path = audit_dir / "semantic_neighbors.jsonl", audit_dir / "semantic_review.json"
        if (_sha256(audit_path) != metadata["audit_sha256"]
                or _sha256(review_path) != metadata["review_sha256"]):
            raise ValueError("semantic audit/review content changed after completion")
        if json.loads((audit_dir / "semantic_audit.json").read_text()) != metadata:
            raise ValueError("semantic audit metadata differs from preparation provenance")
        review = json.loads(review_path.read_text())
        if (review.get("audit_sha256") != metadata["audit_sha256"]
                or not review.get("reviewer") or review["reviewer"] != metadata.get("reviewer")):
            raise ValueError("semantic review identity does not match its provenance")
        checked = validate_semantic_review_evidence(directory, metadata, review,
                                                   pool_path=pool_path, eval_dir=eval_dir)
        if (checked["overlap_candidate_ids"]
                or metadata.get("unresolved_candidate_ids") != checked["unresolved_candidate_ids"]
                or metadata.get("review_method") != checked["review_method"]
                or metadata.get("review_summary") != checked):
            raise ValueError("semantic review summary must match every recorded pair decision")
        if review_policy == "adjudicated" and checked["unresolved_candidate_ids"]:
            raise ValueError("adjudicated semantic review must resolve every pair clean")
        expected_status = "review_incomplete" if checked["unresolved_candidate_ids"] else "reviewed_clean"
        if metadata.get("status") != expected_status:
            raise ValueError("semantic review status differs from its recorded pair decisions")
        if strict_paper:
            # Preparation history is immutable; present compliance is rechecked
            # from a hash-bound manifest and the actual snapshot on every call.
            # protocol_revalidation.json is deliberately not consulted here.
            from pcu_select.pipeline.data import validate_snapshot
            bound_manifest = Path(manifest_path) if manifest_path is not None else directory / "protocol_manifest.json"
            if not bound_manifest.is_file():
                raise ValueError("strict paper validation requires a hash-bound protocol manifest")
            if checked["task_counts"] != PAPER_EVAL_COUNTS:
                raise ValueError(f"strict paper evaluation counts differ: expected {PAPER_EVAL_COUNTS}, "
                                 f"received {checked['task_counts']}")
            validate_snapshot(directory, bound_manifest, strict_paper=True, require_review=False)
        return provenance
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"missing or invalid paper data provenance/audit: {exc}") from exc
