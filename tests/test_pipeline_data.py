"""The real seven-source builder is the pipeline's data boundary."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from pcu_select.pipeline.data import prepare_pipeline_data, validate_snapshot
from test_paper_pool import make_fixture

ROOT = Path(__file__).resolve().parents[1]


def request(tmp_path):
    manifest = make_fixture(tmp_path / "exports")
    return {"model": "must-not-load-a-model-for-data-preparation", "data": {
        "manifest": str(manifest), "output_dir": str(tmp_path / "prepared"),
        "cache_dir": str(tmp_path / "cache"), "strict_paper": False,
        "require_semantic_review": False}}


def test_cli_builds_and_reuses_all_seven_sources_without_model_access(tmp_path):
    config = request(tmp_path)
    config["data"]["semantic_review_policy"] = "screened"
    path = tmp_path / "request.json"
    path.write_text(json.dumps(config))
    subprocess.run([sys.executable, str(ROOT / "scripts/run_pipeline.py"), "--config", str(path),
                    "--prepare-only", "--resolved-config", str(tmp_path / "resolved.json")], check=True, capture_output=True, text=True,
                   env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    output = tmp_path / "prepared"
    resolved = json.loads((tmp_path / "resolved.json").read_text())
    report = json.loads((output / "provenance.json").read_text())
    assert report["pool_rows"] == 14 and len(report["sources"]) == 7
    assert resolved["prepared_data"]["pool_sha256"] == report["pool_sha256"]
    assert resolved["prepared_data"]["semantic_review_policy"] == "screened"
    assert len(resolved["tasks"]) == 4
    assert all(Path(t[k]).is_file() for t in resolved["tasks"] for k in ("train", "eval", "sketch"))
    assert not (output / "resolved_request.json").exists()
    before = {p: p.stat().st_mtime_ns for p in output.rglob("*") if p.is_file()}
    subprocess.run([sys.executable, str(ROOT / "scripts/run_pipeline.py"), "--config", str(path),
                    "--prepare-only"], check=True, capture_output=True, text=True,
                   env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    assert prepare_pipeline_data(config) == resolved
    assert prepare_pipeline_data(resolved) == resolved
    assert before == {p: p.stat().st_mtime_ns for p in before}
    changed = json.loads(json.dumps(resolved))
    changed["pool"]["path"] = "unverified.jsonl"
    with pytest.raises(ValueError, match="differ from the verified"):
        prepare_pipeline_data(changed)


@pytest.mark.parametrize("artifact", ["pool.jsonl", "eval/gsm8k.jsonl", "task/sketches/gsm8k_0.json"])
def test_changed_prepared_content_is_rejected_before_reuse(tmp_path, artifact):
    config = request(tmp_path)
    prepare_pipeline_data(config)
    target = tmp_path / "prepared" / artifact
    target.write_text(target.read_text() + "\n")
    with pytest.raises(ValueError, match="prepared artifact changed"):
        prepare_pipeline_data(config)


def test_changed_manifest_and_raw_export_require_new_snapshot(tmp_path):
    config = request(tmp_path)
    prepare_pipeline_data(config)
    manifest = Path(config["data"]["manifest"])
    raw = json.loads(manifest.read_text())
    path = Path(raw["sources"]["dolly"]["path"])
    original = path.read_text()
    path.write_text(original + "\n")
    with pytest.raises(ValueError, match="raw input contents changed"):
        prepare_pipeline_data(config)
    path.write_text(original)
    raw["sources"]["flan"]["quota"] += 1
    manifest.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="manifest changed"):
        prepare_pipeline_data(config)


def test_count_only_pool_and_missing_review_do_not_pass_as_verified_data(tmp_path):
    config = request(tmp_path)
    directory = Path(config["data"]["output_dir"])
    directory.mkdir()
    (directory / "pool.jsonl").write_text('{"instruction":"Compute 0 + 17.","response":"17"}\n')
    with pytest.raises(ValueError, match="nonempty without provenance"):
        prepare_pipeline_data(config)
    (directory / "pool.jsonl").unlink()
    resolved = prepare_pipeline_data(config)
    resolved["prepared_data"]["require_semantic_review"] = True
    with pytest.raises(ValueError, match="completed, clean"):
        prepare_pipeline_data(resolved)


def test_hf_partitions_preserve_origin_ids_and_declared_strata(tmp_path, monkeypatch):
    from pcu_select.data.paper_pool import _raw_records
    import huggingface_hub

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for name in ["gpt4.jsonl", "gpt35.jsonl"]:
        (snapshot / name).write_text('{"question":"question","response":"answer"}\n')
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kwargs: str(snapshot / kwargs["filename"]))
    spec = {"partitions": [{"stratum": stratum, "hf": {
        "path": "Open-Orca/OpenOrca", "revision": "aaeb6859", "files": [name]}}
        for stratum, name in [("gpt4", "gpt4.jsonl"), ("gpt35", "gpt35.jsonl")]]}
    rows = list(_raw_records(spec, tmp_path, tmp_path))
    assert [r[2] for r in rows] == ["gpt4", "gpt35"]
    assert rows[0][1] != rows[1][1]
    assert all("@aaeb6859/" in r[3] for r in rows)


def test_quota_failure_does_not_publish_partial_pool(tmp_path):
    config = request(tmp_path)
    manifest = Path(config["data"]["manifest"])
    raw = json.loads(manifest.read_text())
    raw["sources"]["oasst1"]["quota"] = 50
    manifest.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="quota shortfall"):
        prepare_pipeline_data(config)
    assert not (Path(config["data"]["output_dir"]) / "pool.jsonl").exists()


def test_explicit_backfill_uses_same_source_and_never_reintroduces_contamination(tmp_path):
    config = request(tmp_path)
    manifest = Path(config["data"]["manifest"])
    raw = json.loads(manifest.read_text())
    source = Path(raw["sources"]["flan"]["path"])
    evaluation = json.loads(Path(raw["tasks"]["gsm8k"]["eval"]["path"]).read_text())
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    for row in rows:
        if row["task"] == "0":
            row.update(inputs=evaluation["instruction"], targets=evaluation["response"])
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="quota shortfall"):
        prepare_pipeline_data(config)
    raw["sources"]["flan"]["on_stratum_shortfall"] = "redistribute"
    manifest.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="keep fixed stratum quotas"):
        prepare_pipeline_data(config)
    assert not Path(config["data"]["output_dir"]).exists()


def test_upstream_tydi_goldp_fields_keep_all_reference_answers():
    from pcu_select.data.prepare import normalize_record
    result = normalize_record({"passage_text": "passage", "question_text": "question",
        "answers": [{"text": "one"}, {"text": "two"}], "language": "english"}, "tydiqa")
    assert result["instruction"] == "passage\nQuestion: question\nAnswer:"
    assert result["response"] == "one" and result["meta"]["answers"] == ["one", "two"]


def test_seven_source_snapshot_reaches_actual_full_training(tmp_path):
    import torch
    from pcu_select.pipeline.smoke import make_smoke_request
    from pcu_select.pipeline.full import run_full_pipeline

    torch.set_num_threads(1)
    config = make_smoke_request(tmp_path / "models")
    data = request(tmp_path / "seven")
    manifest = Path(data["data"]["manifest"])
    raw = json.loads(manifest.read_text())
    raw["tasks"] = {"gsm8k": raw["tasks"]["gsm8k"]}
    manifest.write_text(json.dumps(raw))
    config.pop("pool")
    config.pop("tasks")
    config["data"] = data["data"]
    wd = tmp_path / "run"
    run_full_pipeline(config, wd)
    completed = json.loads((wd / "completed.json").read_text())
    report = json.loads((wd / "data_provenance.json").read_text())
    assert completed["runs"] == 2 and report["pool_rows"] == 14
    assert completed["prepared_data"]["pool_sha256"] == report["pool_sha256"]
    cost = json.loads((wd / "cost/report.json").read_text())["stages"]["data_snapshot_prepare"]
    assert cost["wall_time_sec"] > 0 and cost["gpu_hours"] == 0
    assert all(row["metric_name"] == "exact_match" for row in
               map(json.loads, (wd / "results.jsonl").read_text().splitlines()))
    validate_snapshot(Path(data["data"]["output_dir"]), manifest)


def test_relaxed_protocol_still_rejects_confirmed_semantic_overlap(tmp_path):
    config = request(tmp_path)
    prepare_pipeline_data(config)
    path = Path(config['data']['output_dir']) / 'provenance.json'
    provenance = json.loads(path.read_text())
    provenance['benchmark_neighbor_audit']['overlap_candidate_ids'] = ['confirmed-candidate']
    path.write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match='confirmed benchmark overlaps'):
        prepare_pipeline_data(config)
