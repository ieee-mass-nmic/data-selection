"""Readiness depends on current content and review evidence, without writes."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from pcu_select.data.paper_pool import prepare_paper_data
from pcu_select.data.provenance import sha256_file
from pcu_select.pipeline import data
from test_paper_pool import make_fixture


SPEC = importlib.util.spec_from_file_location(
    "check_data_readiness", Path(__file__).resolve().parents[1] / "scripts/paper/check_data_readiness.py")
readiness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(readiness)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    manifest = make_fixture(tmp_path / "exports")
    directory = tmp_path / "prepared"
    prepare_paper_data(manifest, directory)
    monkeypatch.setattr(data, "paper_protocol_deviations", lambda config: [])
    return directory, manifest


def test_content_pass_does_not_hide_pending_review_or_change_snapshot(snapshot):
    directory, manifest = snapshot
    before = {p: (p.stat().st_mtime_ns, sha256_file(p)) for p in directory.rglob("*") if p.is_file()}
    report = readiness.check_snapshot(directory, manifest)
    assert report["checks"]["snapshot_content"]["status"] == "passed"
    assert report["checks"]["semantic_review"]["status"] == "failed"
    assert report["declared_semantic_status"] == "pending"
    assert report["paper_ready"] is False
    assert report["artifacts_sha256"]["pool.jsonl"] == sha256_file(directory / "pool.jsonl")
    assert before == {p: (p.stat().st_mtime_ns, sha256_file(p))
                      for p in directory.rglob("*") if p.is_file()}


def test_declaring_clean_does_not_substitute_for_review_evidence(snapshot):
    directory, manifest = snapshot
    path = directory / "provenance.json"
    provenance = json.loads(path.read_text())
    provenance["benchmark_neighbor_audit"].update(status="reviewed_clean", overlap_candidate_ids=[])
    path.write_text(json.dumps(provenance))
    report = readiness.check_snapshot(directory, manifest)
    assert report["declared_semantic_status"] == "reviewed_clean"
    assert report["checks"]["snapshot_content"]["status"] == "passed"
    assert report["checks"]["semantic_review"]["status"] == "failed"
    assert report["paper_ready"] is False


def test_changed_content_and_pending_review_are_both_reported(snapshot):
    directory, manifest = snapshot
    target = directory / "pool.jsonl"
    target.write_text(target.read_text() + "\n")
    report = readiness.check_snapshot(directory, manifest)
    assert "prepared artifact changed" in report["checks"]["snapshot_content"]["error"]
    assert "completed, clean" in report["checks"]["semantic_review"]["error"]
    assert report["status"] == "blocked"


def test_missing_snapshot_is_a_blocked_readiness_report(tmp_path):
    report = readiness.check_snapshot(tmp_path / "missing", tmp_path / "missing.json")
    assert report["paper_ready"] is False
    assert all(check["status"] == "failed" for check in report["checks"].values())


@pytest.mark.parametrize("policy", ["screened", "adjudicated"])
def test_snapshot_passes_the_selected_policy_to_review_validation(snapshot, monkeypatch, policy):
    directory, manifest = snapshot
    received = []

    def validate(*args, **kwargs):
        received.append(kwargs["review_policy"])
        if kwargs["review_policy"] == "adjudicated":
            raise ValueError("unresolved pairs")

    monkeypatch.setattr(readiness, "validate_paper_data_artifacts", validate)
    if policy == "screened":
        with pytest.raises(ValueError, match="requires adjudicated"):
            readiness.check_snapshot(directory, manifest, review_policy=policy)
        assert not received
        return
    report = readiness.check_snapshot(directory, manifest, review_policy=policy)
    assert received == [policy]
    assert report["semantic_review_policy"] == policy
    assert report["paper_ready"] is (policy == "screened")


@pytest.mark.parametrize("override,expected", [(None, "screened"), ("adjudicated", "adjudicated")])
def test_cli_uses_configured_snapshot_policy_without_legacy_results(
        snapshot, tmp_path, monkeypatch, capsys, override, expected):
    directory, manifest = snapshot
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"data": {"manifest": str(manifest), "output_dir": str(directory),
                                          "semantic_review_policy": "screened"}}))
    received = []

    def check(path, manifest_path, *, review_policy, strict_paper, require_review):
        received.append((path, manifest_path, review_policy))
        return {"paper_ready": False, "ready": True}

    monkeypatch.setattr(readiness, "check_snapshot", check)
    argv = ["check_data_readiness.py", "--config", str(config)]
    if override:
        argv += ["--semantic-review-policy", override]
    monkeypatch.setattr(sys, "argv", argv)
    assert readiness.main() == 0
    assert received == [(directory.resolve(), manifest.resolve(), expected)]
    assert json.loads(capsys.readouterr().out)["semantic_review_policy"] == expected


def test_exploratory_readiness_allows_pending_review_but_not_changed_inputs(snapshot):
    directory, manifest = snapshot
    result = readiness.check_snapshot(directory, manifest, strict_paper=False, require_review=False)
    assert result['ready'] is True and result['paper_ready'] is False
    assert result['checks']['semantic_review']['status'] == 'not_required'
    path = directory / 'pool.jsonl'
    path.write_text(path.read_text() + '\n')
    result = readiness.check_snapshot(directory, manifest, strict_paper=False, require_review=False)
    assert result['ready'] is False


def test_screening_policy_is_available_outside_paper_mode(snapshot, monkeypatch):
    directory, manifest = snapshot
    received = []
    monkeypatch.setattr(readiness, 'validate_paper_data_artifacts',
        lambda *args, **kwargs: received.append(kwargs['review_policy']))
    report = readiness.check_snapshot(directory, manifest, strict_paper=False,
                                       require_review=True, review_policy='screened')
    assert report['ready'] and not report['paper_ready']
    assert received == ['screened']
