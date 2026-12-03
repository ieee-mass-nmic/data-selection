"""A rehashed review cannot hide missing benchmark items, pairs or source bindings."""
import hashlib
import json

import pytest

from pcu_select.data.audit import (
    export_semantic_audit, record_semantic_review, validate_paper_data_artifacts,
)
from pcu_select.data.paper_pool import PAPER_SOURCES, PAPER_TASKS
from pcu_select.data.semantic_cache import canonical_sha256
from test_data_protocol import AuditEncoder, fill_pair_decisions, set_review_protocol


def write_json(path, value):
    path.write_text(json.dumps(value))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def snapshot(tmp_path):
    rows = [{"sample_id": str(index), "instruction": f"candidate story {index}",
             "response": f"candidate explanation {index}"} for index in range(24)]
    pool = tmp_path / "pool.jsonl"
    pool.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "eval").mkdir()
    for task in PAPER_TASKS:
        (tmp_path / "eval" / f"{task}.jsonl").write_text("".join(json.dumps({
            "instruction": f"held out {task} benchmark problem {index}", "response": f"solution {index}"})
            + "\n" for index in range(2)))
    write_json(tmp_path / "provenance.json", {"pool_sha256": digest(pool),
                                             "sources": {name: {} for name in PAPER_SOURCES}})
    export_semantic_audit(tmp_path, encoder=AuditEncoder(), batch_size=8)
    review = json.loads((tmp_path / "audit/semantic_review_template.json").read_text())
    review["reviewer"] = "fixture reviewer"
    for decision in review["decisions"]:
        decision["overlap_candidate_ids"] = []
    set_review_protocol(tmp_path, review)
    fill_pair_decisions(tmp_path, review)
    return tmp_path, review


def rehash_audit(directory, review, items, *, count=None):
    path = directory / "audit/semantic_neighbors.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in items))
    metadata = json.loads((directory / "audit/semantic_audit.json").read_text())
    metadata["audit_sha256"] = review["audit_sha256"] = digest(path)
    if count is not None:
        metadata["items"] = count
    write_json(directory / "audit/semantic_audit.json", metadata)
    provenance = json.loads((directory / "provenance.json").read_text())
    provenance["benchmark_neighbor_audit"] = metadata
    write_json(directory / "provenance.json", provenance)


def record(directory, review):
    path = directory / "audit/review.json"
    write_json(path, review)
    return record_semantic_review(directory, path)


@pytest.mark.parametrize("missing", ["all", "one"])
def test_empty_or_incomplete_audit_cannot_define_its_own_coverage(snapshot, missing):
    directory, review = snapshot
    items = [json.loads(line) for line in (directory / "audit/semantic_neighbors.jsonl").read_text().splitlines()]
    items = [] if missing == "all" else items[:-1]
    review["decisions"] = [] if missing == "all" else review["decisions"][:-1]
    rehash_audit(directory, review, items, count=len(items))
    with pytest.raises(ValueError, match="full benchmark coverage"):
        record(directory, review)


@pytest.mark.parametrize("mutation,message", [
    ("duplicate_item", "duplicate benchmark"),
    ("missing_neighbor", "20 distinct legal"),
    ("duplicate_neighbor", "20 distinct legal"),
    ("unknown_neighbor", "20 distinct legal"),
    ("neighbor_text", "neighbor text differs"),
    ("benchmark_text", "benchmark text differs"),
    ("cosine", "cosine differs"),
])
def test_rehashed_audit_must_still_match_real_sources_and_embeddings(snapshot, mutation, message):
    directory, review = snapshot
    items = [json.loads(line) for line in (directory / "audit/semantic_neighbors.jsonl").read_text().splitlines()]
    if mutation == "duplicate_item":
        items[1] = items[0]
    elif mutation == "missing_neighbor":
        items[0]["neighbors"].pop()
    elif mutation == "duplicate_neighbor":
        items[0]["neighbors"][1] = items[0]["neighbors"][0]
    elif mutation == "unknown_neighbor":
        items[0]["neighbors"][0]["sample_id"] = "not-a-pool-id"
    elif mutation == "neighbor_text":
        items[0]["neighbors"][0]["instruction"] = "changed candidate"
    elif mutation == "benchmark_text":
        items[0]["instruction"] = "changed benchmark"
    else:
        items[0]["neighbors"][0]["cosine"] = 0.13
    rehash_audit(directory, review, items)
    with pytest.raises(ValueError, match=message):
        record(directory, review)


def test_rehashed_encoder_claim_cannot_reuse_prior_embeddings(snapshot):
    directory, review = snapshot
    path = directory / "audit/semantic_audit.json"
    metadata = json.loads(path.read_text())
    metadata["encoder_fingerprint"]["revision"] = "b" * 40
    metadata["encoder_sha256"] = review["encoder_sha256"] = canonical_sha256(metadata["encoder_fingerprint"])
    write_json(path, metadata)
    with pytest.raises(ValueError, match="embedding manifest.*encoder differ"):
        record(directory, review)


def test_every_pair_requires_its_own_bound_decision(snapshot):
    directory, review = snapshot
    review["decisions"][0]["pair_decisions"].pop()
    with pytest.raises(ValueError, match="complete distinct pair"):
        record(directory, review)


def test_empty_overlap_lists_do_not_replace_pair_evidence(snapshot):
    directory, review = snapshot
    for decision in review["decisions"]:
        decision.pop("pair_decisions")
    with pytest.raises(ValueError, match="complete distinct pair"):
        record(directory, review)


def test_changed_protocol_is_rejected_and_machine_rules_are_replayed(snapshot):
    directory, review = snapshot
    rules = {"bounded_score": {"decision": "clear", "all": [{"field": "cosine", "op": "<=", "value": 1.0}]}}
    set_review_protocol(directory, review, kind="machine_screen_and_ai_review", rules=rules)
    fill_pair_decisions(directory, review, method="machine_screen")
    for decision in review["decisions"]:
        for pair in decision["pair_decisions"]:
            pair["rule_id"] = "bounded_score"
    result = record(directory, review)
    assert result["review_method"]["kind"] == "machine_screen_and_ai_review"
    assert result["review_summary"]["pair_methods"] == {"machine_screen": 160}
    path = directory / "audit/review_protocol.json"
    protocol = json.loads(path.read_text())
    protocol["machine_rules"]["bounded_score"]["all"][0]["value"] = -0.5
    write_json(path, protocol)
    with pytest.raises(ValueError, match="protocol checksum"):
        record(directory, review)
    review["review_method"]["protocol_sha256"] = digest(path)
    with pytest.raises(ValueError, match="not supported by pair evidence"):
        record(directory, review)


def test_unresolved_pair_never_produces_a_clean_review(snapshot):
    directory, review = snapshot
    review["decisions"][0]["pair_decisions"][0]["decision"] = "unresolved"
    assert record(directory, review)["status"] == "review_incomplete"
    with pytest.raises(ValueError, match="completed, clean"):
        validate_paper_data_artifacts(directory / "pool.jsonl", directory / "eval", strict_paper=False)
    screened = validate_paper_data_artifacts(directory / "pool.jsonl", directory / "eval",
                                             strict_paper=False, review_policy="screened")
    assert screened["benchmark_neighbor_audit"]["status"] == "review_incomplete"
    assert screened["benchmark_neighbor_audit"]["unresolved_candidate_ids"]


def test_forged_clean_status_and_summary_cannot_bypass_pair_validation(snapshot):
    directory, review = snapshot
    assert record(directory, review)["status"] == "reviewed_clean"
    validate_paper_data_artifacts(directory / "pool.jsonl", directory / "eval", strict_paper=False)
    review["decisions"][0]["pair_decisions"] = []
    path = directory / "audit/semantic_review.json"
    write_json(path, review)
    metadata = json.loads((directory / "audit/semantic_audit.json").read_text())
    metadata["review_sha256"] = digest(path)
    write_json(directory / "audit/semantic_audit.json", metadata)
    provenance = json.loads((directory / "provenance.json").read_text())
    provenance["benchmark_neighbor_audit"] = metadata
    write_json(directory / "provenance.json", provenance)
    with pytest.raises(ValueError, match="complete distinct pair"):
        validate_paper_data_artifacts(directory / "pool.jsonl", directory / "eval", strict_paper=False)


def test_strict_paper_review_requires_all_official_evaluation_rows(snapshot):
    from pcu_select.data.audit import PAPER_EVAL_COUNTS
    assert PAPER_EVAL_COUNTS == {"gsm8k": 1319, "humaneval": 164, "mmlu": 14042, "tydiqa": 5077}
    directory, review = snapshot
    record(directory, review)
    validate_paper_data_artifacts(directory / "pool.jsonl", directory / "eval", strict_paper=False)
    (directory / "protocol_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="strict paper evaluation counts differ"):
        validate_paper_data_artifacts(directory / "pool.jsonl", directory / "eval", strict_paper=True)
