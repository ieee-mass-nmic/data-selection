"""Current snapshot criteria are recomputed independently of historical flags."""
import json
from pathlib import Path
import pytest

from pcu_select.data.paper_pool import prepare_paper_data
from pcu_select.data.provenance import sha256_file
from pcu_select.pipeline import data
from pcu_select.utils.seeding import sample_id_of
from test_paper_pool import make_fixture
from test_data_protocol import AuditEncoder, fill_pair_decisions, set_review_protocol


def prepared(tmp_path):
    manifest = make_fixture(tmp_path / "exports")
    directory = tmp_path / "prepared"
    prepare_paper_data(manifest, directory)
    return directory, manifest


def write_report(directory, report):
    (directory / "provenance.json").write_text(json.dumps(report))


def test_current_rules_reject_historical_strict_and_forged_revalidation(tmp_path):
    directory, manifest = prepared(tmp_path)
    report = json.loads((directory / "provenance.json").read_text())
    report["paper_protocol"] = {"strict": True, "deviations": []}
    write_report(directory, report)
    (directory / "protocol_revalidation.json").write_text('{"passed":true}')
    with pytest.raises(ValueError, match="current paper data protocol mismatch"):
        data.validate_snapshot(directory, manifest, strict_paper=True)


def test_revalidation_preserves_history_and_rechecks_contents(tmp_path, monkeypatch):
    directory, manifest = prepared(tmp_path)
    original = (directory / "provenance.json").read_bytes()
    # This miniature fixture exercises content validation; canonical paper
    # manifest rules are tested independently and on the delivered 300K pool.
    monkeypatch.setattr(data, "paper_protocol_deviations", lambda config: [])
    result = data.revalidate_snapshot(directory, manifest)
    assert result["original_preparation"]["strict"] is False
    assert result["semantic_review_status"] == "pending"
    assert (directory / "provenance.json").read_bytes() == original
    assert (directory / "protocol_manifest.json").read_bytes() == manifest.read_bytes()
    assert data.revalidate_snapshot(directory, manifest) == result
    with pytest.raises(ValueError, match="completed, clean"):
        data.validate_snapshot(directory, manifest, strict_paper=True, require_review=True)
    target = directory / "pool.jsonl"
    target.write_text(target.read_text() + "\n")
    with pytest.raises(ValueError, match="prepared artifact changed"):
        data.validate_snapshot(directory, manifest, strict_paper=True)


@pytest.mark.parametrize("change,expected", [
    ("origin", "row origin"), ("sketch", "actual sketch contents"),
    ("source_input", "source declarations"), ("allocation", "allocation/backfill"),
])
def test_rehashed_inconsistent_content_still_fails(tmp_path, monkeypatch, change, expected):
    directory, manifest = prepared(tmp_path)
    monkeypatch.setattr(data, "paper_protocol_deviations", lambda config: [])
    report = json.loads((directory / "provenance.json").read_text())
    if change == "origin":
        path = directory / "pool.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["meta"]["origin"] = "unlisted-release-shard"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report["pool_sha256"] = report["artifacts_sha256"]["pool.jsonl"] = sha256_file(path)
    elif change == "sketch":
        name = "task/sketches/gsm8k_0.json"
        path = directory / name
        sketch = json.loads(path.read_text())
        sketch["samples"][0]["response"] = "changed"
        path.write_text(json.dumps(sketch))
        report["artifacts_sha256"][name] = sha256_file(path)
    elif change == "source_input":
        report["sources"]["flan"]["input"]["quota"] += 1
    else:
        report["sources"]["flan"]["stratum_targets"]["0"] += 1
    write_report(directory, report)
    with pytest.raises(ValueError, match=expected):
        data.validate_snapshot(directory, manifest, strict_paper=True)


def test_audit_rechecks_bound_manifest_after_clean_review(tmp_path, monkeypatch):
    """A clean human review is insufficient if its input protocol is stale."""
    from pcu_select.data.audit import (
        export_semantic_audit, record_semantic_review,
        validate_paper_data_artifacts,
    )
    manifest = make_fixture(tmp_path / "exports")
    config = json.loads(manifest.read_text())
    for source in config["sources"].values():
        source["quota"] = 4
    manifest.write_text(json.dumps(config))
    directory = tmp_path / "prepared"
    prepare_paper_data(manifest, directory)
    monkeypatch.setattr(data, "paper_protocol_deviations", lambda config: [])
    from pcu_select.data import audit as audit_module
    # This miniature fixture isolates the bound-manifest check. Production task
    # denominators are separately asserted in test_semantic_review_integrity.py.
    monkeypatch.setattr(audit_module, "PAPER_EVAL_COUNTS", {
        path.stem: len(path.read_text().splitlines()) for path in (directory / "eval").glob("*.jsonl")})
    data.revalidate_snapshot(directory, manifest)

    export_semantic_audit(directory, encoder=AuditEncoder())
    review_path = directory / "audit/semantic_review_template.json"
    review = json.loads(review_path.read_text())
    review["reviewer"] = "test reviewer"
    for decision in review["decisions"]:
        decision["overlap_candidate_ids"] = []
    set_review_protocol(directory, review)
    fill_pair_decisions(directory, review)
    review_path.write_text(json.dumps(review))
    record_semantic_review(directory, review_path)
    validate_paper_data_artifacts(directory / "pool.jsonl", directory / "eval")
    bound = directory / "protocol_manifest.json"
    bound.write_text(bound.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest changed"):
        validate_paper_data_artifacts(directory / "pool.jsonl", directory / "eval")


def test_first_work_requests_current_strict_validation():
    path = Path(__file__).resolve().parents[1] / "configs/pipeline/first_work.json"
    config = json.loads(path.read_text())["data"]
    assert config["strict_paper"] is True
    assert config["require_semantic_review"] is True


@pytest.mark.parametrize("strict", [False, True])
def test_rehashed_pool_cannot_reuse_a_sketch_prompt(tmp_path, monkeypatch, strict):
    directory, manifest = prepared(tmp_path)
    monkeypatch.setattr(data, "paper_protocol_deviations", lambda config: [])
    report = json.loads((directory / "provenance.json").read_text())
    sketch = json.loads((directory / "task/sketches/gsm8k_0.json").read_text())
    pool_path = directory / "pool.jsonl"
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    rows[0]["instruction"] = sketch["samples"][0]["instruction"]
    rows[0]["sample_id"] = sample_id_of(rows[0]["instruction"], rows[0]["response"], rows[0]["source"])
    pool_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report["pool_sha256"] = report["artifacts_sha256"]["pool.jsonl"] = sha256_file(pool_path)
    write_report(directory, report)
    with pytest.raises(ValueError, match="pool/sketch prompt overlap"):
        data.validate_snapshot(directory, manifest, strict_paper=strict)


def test_unicode_separators_inside_sketch_jsonl_are_not_record_boundaries(tmp_path, monkeypatch):
    manifest = make_fixture(tmp_path / "exports")
    config = json.loads(manifest.read_text())
    raw = Path(config["tasks"]["gsm8k"]["train"]["path"])
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    for row in rows:
        row["response"] += " unicode\u0085next\u2028line\u2029paragraph"
    raw.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    directory = tmp_path / "prepared"
    prepare_paper_data(manifest, directory)
    monkeypatch.setattr(data, "paper_protocol_deviations", lambda config: [])
    data.validate_snapshot(directory, manifest, strict_paper=True)


@pytest.mark.parametrize("strict", [False, True])
def test_rehashed_pool_cannot_embed_a_complete_evaluation_prompt(tmp_path, monkeypatch, strict):
    directory, manifest = prepared(tmp_path)
    monkeypatch.setattr(data, "paper_protocol_deviations", lambda config: [])
    report = json.loads((directory / "provenance.json").read_text())
    prompt = "A market sells twelve apples every morning and five more every evening how many apples are sold daily"
    evaluation = directory / "eval/gsm8k.jsonl"
    evaluation.write_text(json.dumps({"instruction": prompt, "response": "17"}) + "\n")
    pool_path = directory / "pool.jsonl"
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    rows[0]["response"] = " ".join(f"padding{i}" for i in range(300)) + " " + prompt
    rows[0]["sample_id"] = sample_id_of(rows[0]["instruction"], rows[0]["response"], rows[0]["source"])
    pool_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report["pool_sha256"] = report["artifacts_sha256"]["pool.jsonl"] = sha256_file(pool_path)
    report["artifacts_sha256"]["eval/gsm8k.jsonl"] = sha256_file(evaluation)
    write_report(directory, report)
    with pytest.raises(ValueError, match="pool/evaluation prompt overlap"):
        data.validate_snapshot(directory, manifest, strict_paper=strict)


@pytest.mark.parametrize("field", ["response", "source_id"])
def test_rehashed_evaluation_must_match_upstream_content_and_ids(tmp_path, monkeypatch, field):
    directory, manifest = prepared(tmp_path)
    monkeypatch.setattr(data, "paper_protocol_deviations", lambda config: [])
    report = json.loads((directory / "provenance.json").read_text())
    path = directory / "eval/gsm8k.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if field == "source_id":
        rows[0]["meta"][field] = "invented upstream id"
    else:
        rows[0][field] = "invented answer"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report["artifacts_sha256"]["eval/gsm8k.jsonl"] = sha256_file(path)
    write_report(directory, report)
    with pytest.raises(ValueError, match="evaluation content or upstream row identity"):
        data.validate_snapshot(directory, manifest, strict_paper=True)


def test_strict_review_cannot_use_screened_policy(tmp_path):
    with pytest.raises(ValueError, match="require adjudicated"):
        data.validate_snapshot(tmp_path, tmp_path / "manifest.json", strict_paper=True,
                               require_review=True, review_policy="screened")
