"""Staging keeps the active data and score identities unchanged."""
import importlib.util
import json
from pathlib import Path

import pytest

from pcu_select.data.paper_pool import prepare_paper_data
from pcu_select.data.provenance import sha256_file
from test_paper_pool import make_fixture


SPEC = importlib.util.spec_from_file_location(
    "replace_pool_snapshot", Path(__file__).resolve().parents[1] / "scripts/paper/replace_pool_snapshot.py")
transfer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(transfer)


def test_staging_copies_data_without_activating_pending_review(tmp_path):
    manifest = make_fixture(tmp_path / "exports")
    source = tmp_path / "source"
    prepare_paper_data(manifest, source)
    staged = tmp_path / "staged"
    report = transfer.stage_snapshot(source, staged, manifest, strict_paper=False)
    assert report["active_changed"] is False and report["semantic_review"] == "pending"
    assert sha256_file(source / "pool.jsonl") == sha256_file(staged / "pool.jsonl")
    with pytest.raises(ValueError, match="completed, clean"):
        transfer.activate_snapshot(staged, tmp_path / "active", tmp_path / "backup", strict_paper=False)
    assert not (tmp_path / "active").exists()


def test_prospective_selection_binding_does_not_relabel_existing_scores(tmp_path):
    snapshot = tmp_path / "data"
    snapshot.mkdir()
    (snapshot / "pool.jsonl").write_text('{"sample_id":"first"}\n{"sample_id":"second"}\n')
    run_dir = tmp_path / "runs"
    (run_dir / "selection").mkdir(parents=True)
    index = run_dir / "selection/index.json"
    index.write_text(json.dumps({"pool": {"path": "result/pool/pool.jsonl", "sha256": "old",
        "count": 2, "ids_file": "selection/pool_ids.txt", "ids_sha256": "old-ids"}}))
    original = index.read_bytes()
    report = transfer.selection_binding(snapshot, run_dir, tmp_path / "binding")
    assert report["active_index_changed"] is False
    assert report["score_and_feature_rebuild_required"] is True
    assert index.read_bytes() == original
    assert Path(report["pool_ids"]).read_text() == "first\nsecond\n"


def test_backup_is_complete_and_cannot_live_inside_source(tmp_path):
    active = tmp_path / "active"
    active.mkdir()
    (active / "pool.jsonl").write_text("data")
    (active / "provenance.json").write_text("{}")
    (active / "README.md").write_text("keep this")
    backup = tmp_path / "backup"
    transfer.backup_snapshot(active, backup)
    assert (backup / "README.md").read_text() == "keep this"
    with pytest.raises(ValueError, match="outside"):
        transfer.backup_snapshot(active, active / "backup")


def test_documentation_backup_is_completed_without_overwriting_its_history(tmp_path):
    active, backup = tmp_path / "active", tmp_path / "backup"
    active.mkdir()
    backup.mkdir()
    (active / "pool.jsonl").write_text("data")
    (active / "provenance.json").write_text("{}")
    (active / "README.md").write_text("current")
    (backup / "README.md").write_text("original")
    transfer.backup_snapshot(active, backup)
    assert (backup / "README.md").read_text() == "original"
    assert (backup / "pool.jsonl").read_bytes() == (active / "pool.jsonl").read_bytes()


def test_direct_mapping_covers_complete_source_and_final_differences(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    for path, identity in ((old, "old-id"), (new, "new-id")):
        path.mkdir()
        rows = [{"sample_id": "shared", "source": "flan", "meta": {"stratum": "same"}},
                {"sample_id": identity, "source": "flan", "meta": {"stratum": "changed"}}]
        (path / "pool.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "mapping.json"
    transfer.map_replacements(old, new, output)
    value = json.loads(output.read_text())
    assert value["replacements"] == [{"old_sample_id": "old-id", "new_sample_id": "new-id",
                                      "source": "flan", "stratum": "changed"}]
    assert value["old_pool_sha256"] == sha256_file(old / "pool.jsonl")
    rows[-1]["meta"]["stratum"] = "other"
    (new / "pool.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="each source/stratum"):
        transfer.map_replacements(old, new, output)


@pytest.mark.parametrize("target", ["source/pool.jsonl", "destination/provenance.json", "existing.json"])
def test_mapping_cannot_overwrite_snapshot_contents_or_previous_outputs(tmp_path, target):
    source, destination = tmp_path / "source", tmp_path / "destination"
    for folder, sid in ((source, "a"), (destination, "b")):
        folder.mkdir()
        (folder / "pool.jsonl").write_text(json.dumps({"sample_id": sid, "source": "flan",
                                                      "meta": {"stratum": "x"}}) + "\n")
    output = tmp_path / target
    if not output.exists():
        output.write_text("original")
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="outside|new file"):
        transfer.map_replacements(source, destination, output)
    assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
