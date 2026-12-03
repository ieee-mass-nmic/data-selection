"""Screening and AI judgments retain provenance, conservative fallbacks and atomic validation."""
import importlib.util
import json
from pathlib import Path

import pytest

from pcu_select.data.audit import semantic_pair_evidence

SPEC = importlib.util.spec_from_file_location(
    "semantic_screening", Path(__file__).resolve().parents[1] / "scripts/paper/review_semantic_neighbors.py")
screening = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(screening)


def protocol():
    # The fallback deliberately appears first, including under sorted-key JSON.
    return {"schema_version": 1, "id": "pair_review_v1", "kind": "machine_screen_and_ai_review",
            "fallback_rule": "aaa_requires_adjudication", "machine_rules": {
                "aaa_requires_adjudication": {"decision": "unresolved", "reason": "Requires AI reading.",
                    "all": [{"field": "cosine", "op": ">=", "value": -1.000001}]},
                "low_similarity": {"decision": "clear", "reason": "Declared low-similarity fixture rule.",
                    "all": [{"field": "cosine", "op": "<=", "value": 0.3}]}}}


def item():
    return {"task": "gsm8k", "eval_id": "q1", "instruction": "How many apples remain after a sale?",
            "response": "There are twelve apples left.", "neighbors": [
                {"sample_id": "c1", "instruction": "Explain a musical chord.",
                 "response": "A chord combines notes.", "cosine": 0.2},
                {"sample_id": "c2", "instruction": "Count oranges sold in a different shop.",
                 "response": "Eleven oranges were sold.", "cosine": 0.8}]}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def bundle(tmp_path):
    directory = tmp_path / "data"
    audit = directory / "audit"
    audit.mkdir(parents=True)
    neighbors = audit / "semantic_neighbors.jsonl"
    write_rows(neighbors, [item()])
    (audit / "semantic_audit.json").write_text(json.dumps({"schema_version": 2,
        "audit_sha256": screening.digest(neighbors), "encoder_sha256": "e" * 64}))
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol(), sort_keys=True))
    return directory, path, tmp_path / "output"


def judgment(neighbor_index=1, *, decision="clear", reason="Different objects, quantities and question."):
    query = item()
    neighbor = query["neighbors"][neighbor_index]
    return {"pair_sha256": semantic_pair_evidence(query, neighbor)["input_sha256"],
            "sample_id": neighbor["sample_id"], "decision": decision, "reason": reason}


def saved_outputs(bundle):
    directory, _, output = bundle
    output.mkdir(exist_ok=True)
    paths = [directory / "audit/review_protocol.json", *(output / name for name in
             ("pending_pairs.jsonl", "semantic_review.json", "screening_summary.json"))]
    for index, path in enumerate(paths):
        path.write_text(f"old artifact {index}")
    return {path: path.read_bytes() for path in paths}


def test_fallback_order_never_hides_matching_clearance_rule(bundle):
    directory, path, output = bundle
    report = screening.build(directory, path, output)
    review = json.loads(Path(report["review_file"]).read_text())
    pairs = review["decisions"][0]["pair_decisions"]
    assert [(pair["method"], pair["decision"]) for pair in pairs] == [
        ("machine_screen", "clear"), ("machine_screen", "unresolved")]
    assert report["candidate_exclusion_ids"] == ["c2"]
    pending = [json.loads(line) for line in Path(report["pending_file"]).read_text().splitlines()]
    assert len(pending) == 1 and pending[0]["sample_id"] == "c2"
    assert review["review_method"]["protocol_sha256"] == screening.digest(path)
    assert (directory / "audit/review_protocol.json").read_bytes() == path.read_bytes()
    assert Path(report["review_file"]) == output / "semantic_review.json"


def test_actual_bound_ai_judgment_replaces_only_its_pair(bundle, tmp_path):
    directory, path, output = bundle
    judgments = tmp_path / "judgments.jsonl"
    write_rows(judgments, [judgment()])
    report = screening.build(directory, path, output, adjudication_paths=[judgments],
                             reviewer="review agent", model="test-session-model")
    review = json.loads(Path(report["review_file"]).read_text())
    first, second = review["decisions"][0]["pair_decisions"]
    assert first["method"] == "machine_screen"
    assert second["method"] == "ai_review" and second["reason"] == judgment()["reason"]
    assert second["pair_sha256"] == judgment()["pair_sha256"]
    assert review["review_method"]["model"] == "test-session-model"
    assert report["candidate_exclusion_ids"] == []
    assert Path(report["pending_file"]).read_bytes() == b""


@pytest.mark.parametrize("decision", ["overlap", "unresolved"])
def test_ai_risk_decisions_remain_in_exclusion_set(bundle, tmp_path, decision):
    directory, path, output = bundle
    judgments = tmp_path / "judgments.jsonl"
    write_rows(judgments, [judgment(decision=decision)])
    report = screening.build(directory, path, output, adjudication_paths=[judgments])
    assert report["candidate_exclusion_ids"] == ["c2"]
    review = json.loads(Path(report["review_file"]).read_text())
    assert review["decisions"][0]["overlap_candidate_ids"] == (["c2"] if decision == "overlap" else [])


@pytest.mark.parametrize("mode,message", [
    ("unused", "do not refer to this exact audit"),
    ("conflict", "conflicting judgments"),
    ("wrong_candidate", "different candidate"),
    ("blank_reason", "decision and its reason"),
])
def test_bad_judgments_preserve_all_previous_outputs(bundle, tmp_path, mode, message):
    directory, path, output = bundle
    previous = saved_outputs(bundle)
    entries = [judgment()]
    if mode == "unused":
        entries[0]["pair_sha256"] = "f" * 64
    elif mode == "conflict":
        entries.append(judgment(decision="overlap"))
    elif mode == "wrong_candidate":
        entries[0]["sample_id"] = "different"
    else:
        entries[0]["reason"] = "  \n "
    judgments = tmp_path / "judgments.jsonl"
    write_rows(judgments, entries)
    with pytest.raises(ValueError, match=message):
        screening.build(directory, path, output, adjudication_paths=[judgments])
    assert previous == {saved: saved.read_bytes() for saved in previous}
    assert not list(output.glob(".semantic-review-*"))


def test_identical_duplicate_judgments_are_idempotent(bundle, tmp_path):
    directory, path, output = bundle
    first, second = tmp_path / "one.jsonl", tmp_path / "two.jsonl"
    write_rows(first, [judgment()])
    write_rows(second, [judgment()])
    report = screening.build(directory, path, output, adjudication_paths=[first, second])
    assert report["pairs"] == 2
    assert sum(row["pairs"] for row in report["counts"] if row["method"] == "ai_review") == 1


@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("method", ["ai", "machine"])
def test_exact_or_embedded_prompt_cannot_be_cleared(embedded, method):
    query = item()
    neighbor = {**query["neighbors"][0], "instruction": (
        "Training example: " + query["instruction"] + " More context." if embedded else query["instruction"])}
    adjudications = {}
    if method == "ai":
        key = semantic_pair_evidence(query, neighbor)["input_sha256"]
        adjudications[key] = {"decision": "clear", "reason": "Would be an incorrect clearance."}
    with pytest.raises(ValueError, match="exact or embedded benchmark prompt"):
        screening.decide(query, neighbor, protocol(), adjudications)


@pytest.mark.parametrize("mutation", ["missing_id", "fallback_clear", "blank_rule_reason", "missing_fallback"])
def test_invalid_protocol_is_rejected_before_committing_anything(bundle, mutation):
    directory, path, output = bundle
    previous = saved_outputs(bundle)
    config = protocol()
    if mutation == "missing_id":
        config.pop("id")
    elif mutation == "fallback_clear":
        config["machine_rules"][config["fallback_rule"]]["decision"] = "clear"
    elif mutation == "blank_rule_reason":
        config["machine_rules"]["low_similarity"]["reason"] = " "
    else:
        config.pop("fallback_rule")
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        screening.build(directory, path, output)
    assert previous == {saved: saved.read_bytes() for saved in previous}


def test_protocol_bytes_are_frozen_at_start_of_review(bundle, monkeypatch):
    directory, path, output = bundle
    original = path.read_bytes()
    decide = screening.decide

    def changed_source(*args):
        path.write_text('{"changed_after_read":true}')
        return decide(*args)

    monkeypatch.setattr(screening, "decide", changed_source)
    report = screening.build(directory, path, output)
    assert (directory / "audit/review_protocol.json").read_bytes() == original
    review = json.loads(Path(report["review_file"]).read_text())
    assert review["review_method"]["protocol_sha256"] == screening.digest(directory / "audit/review_protocol.json")
