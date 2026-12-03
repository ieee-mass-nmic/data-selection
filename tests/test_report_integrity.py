"""Reporting must reject incomplete measurements and preserve undefined statistics."""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = load_script("report_supplementary_integrity", ROOT / "scripts/experiments/report_supplementary.py")
aggregate_quality, planned_cells, result_frame = report.aggregate_quality, report.planned_cells, report.result_frame


@pytest.fixture(autouse=True)
def experiment_import_path(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/experiments"))


def measured_grid():
    plan = planned_cells("E1", {"model": "local-model", "methods": ["less", "pcu"],
        "pefts": [f"p{i}" for i in range(5)], "tasks": [f"t{i}" for i in range(4)],
        "budgets": [.1], "seeds": [0, 1, 2]})
    rows = [{**cell, "metric_name": "accuracy", "metric": [20., 40., 60.][cell["seed"]]}
            for cell in plan]
    return plan, rows


def write_rows(tmp_path, rows):
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


@pytest.mark.parametrize("invalid", [None, "not-a-score", float("nan"), float("inf")])
def test_report_rejects_invalid_metric(tmp_path, invalid):
    plan, rows = measured_grid()
    rows[-1]["metric"] = invalid
    with pytest.raises(ValueError, match="finite metric"):
        result_frame([write_rows(tmp_path, rows)], expected_grid=plan)


@pytest.mark.parametrize("drop", [
    lambda r: r["method"] == "pcu" and r["seed"] == 0,
    lambda r: r["task"] == "t0",
    lambda r: r["method"] == "pcu",
    lambda r: r["peft"] == "p0" and r["seed"] == 1,
])
def test_report_rejects_missing_planned_cells(tmp_path, drop):
    plan, rows = measured_grid()
    with pytest.raises(ValueError, match="incomplete result matrix"):
        result_frame([write_rows(tmp_path, [r for r in rows if not drop(r)])], expected_grid=plan)


def test_report_pairs_same_seeds_before_aggregating(tmp_path):
    plan, rows = measured_grid()
    frame = result_frame([write_rows(tmp_path, rows)], expected_grid=plan)
    cells, quality = aggregate_quality(frame, baseline="less", n_bootstrap=20)
    pcu = quality[quality.method == "pcu"].iloc[0]
    assert len(cells) == 40 and pcu.conditions == pcu.paired_conditions == 20
    assert pcu.gap_to_baseline == pcu.gap_ci_low == pcu.gap_ci_high == pcu.wins == 0
    assert pcu.seed_sd == 20


def test_declared_seed_mismatch_is_rejected_even_when_counts_match(tmp_path):
    plan, rows = measured_grid()
    for row in rows:
        if row["method"] == "pcu" and row["seed"] == 0:
            row["seed"] = 3
    with pytest.raises(ValueError, match="incomplete result matrix"):
        result_frame([write_rows(tmp_path, rows)], expected_grid=plan)


def test_report_uses_launch_grid_not_surviving_result_rows(tmp_path):
    args = {"model": "local-model", "methods": ["less", "pcu"], "pefts": ["p0"],
            "tasks": ["t0"], "budgets": [.1], "seeds": [0, 1, 2]}
    manifest = tmp_path / "launch.json"
    manifest.write_text(json.dumps({"command": {"arguments": args}}))
    launch = {"manifest": str(manifest),
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    rows = [{**cell, "experiment": "E1", "metric_name": "accuracy", "metric": 10.,
             "extra": {"launch": launch}} for cell in planned_cells("E1", args)]
    frame = result_frame([write_rows(tmp_path, rows)])
    assert len(frame) == 6
    with pytest.raises(ValueError, match="incomplete result matrix"):
        result_frame([write_rows(tmp_path, rows[1:])])


def test_external_results_require_explicit_plan(tmp_path):
    _, rows = measured_grid()
    with pytest.raises(ValueError, match="supply --expected-grid"):
        result_frame([write_rows(tmp_path, rows)])


def test_pipeline_grid_uses_target_pefts_and_task_names():
    rows = planned_cells("PIPELINE", {"config": {"model": "local", "pefts": ["p0"],
        "target_pefts": ["p1", "p2"], "tasks": [{"name": "gsm8k"}], "seeds": [7]}})
    assert len(rows) == 2 and {r["peft"] for r in rows} == {"p1", "p2"}
    assert all(r["task"] == "gsm8k" and r["seed"] == 7 for r in rows)


@pytest.mark.parametrize("all_constant", [False, True])
def test_motivation_average_counts_defined_tasks_per_cell(tmp_path, monkeypatch, all_constant):
    plot = load_script("plot_motivation_integrity", ROOT / "scripts/plots/plot_motivation_f1.py")

    rows = []
    pefts = ["L-r8-qv", "L-r16-qkvo"]
    for task, peft, seed, sample in itertools.product(range(2), pefts, range(2), range(3)):
        value = 1. if all_constant or task == 1 else float(sample)
        rows.append({"task_id": str(task), "peft_name": peft, "anchor_id": "warm",
                     "seed": seed, "sample_id": str(sample), "value": value, "signal": "u_hi"})
    path = tmp_path / "values.parquet"
    pd.DataFrame(rows).to_parquet(path)
    monkeypatch.setattr(sys, "argv", ["plot_motivation_f1.py", "--values", str(path),
                                     "--out-dir", str(tmp_path / "figs")])
    plot.main()
    scores = pd.read_csv(tmp_path / "figs/F1_spearman_u_hi.csv", index_col=0).to_numpy()
    counts = pd.read_csv(tmp_path / "figs/F1_spearman_valid_tasks_u_hi.csv", index_col=0).to_numpy()
    if all_constant:
        assert np.isnan(scores).all() and (counts == 0).all()
    else:
        assert np.allclose(scores, 1.) and (counts == 1).all()


def test_pipeline_plan_accepts_runtime_route_and_absolute_budget(tmp_path, monkeypatch):
    args = {"config": {"model": "local", "pefts": ["p0"], "tasks": [{"name": "gsm8k"}],
                       "budgets": [10], "seeds": [0, 1, 2]}}
    manifest = tmp_path / "launch.json"
    manifest.write_text(json.dumps({"command": {"arguments": args}}))
    launch = {"manifest": str(manifest),
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    rows = [{**cell, "experiment": "PIPELINE", "method": "pcu_calibrated", "budget": .1,
             "metric": 10., "metric_name": "accuracy",
             "extra": {"launch": launch, "budget_request": 10}}
            for cell in planned_cells("PIPELINE", args)]
    results = write_rows(tmp_path, rows)
    frame = result_frame([results])
    assert set(frame.method) == {"pcu_calibrated"} and set(frame.budget) == {.1}
    first, second = tmp_path / "automatic", tmp_path / "explicit"
    monkeypatch.setattr(sys, "argv", ["report_supplementary.py", "--results", str(results),
                                     "--out-dir", str(first)])
    report.main()
    monkeypatch.setattr(sys, "argv", ["report_supplementary.py", "--results", str(results),
        "--expected-grid", str(first / "expected_grid.json"), "--out-dir", str(second)])
    report.main()
    assert (first / "quality_cells.csv").read_bytes() == (second / "quality_cells.csv").read_bytes()
    with pytest.raises(ValueError, match="incomplete result matrix"):
        result_frame([write_rows(tmp_path, rows[1:])])


def test_even_explicit_plans_cannot_pair_different_seed_sets(tmp_path):
    plan, rows = measured_grid()
    plan = [r for r in plan if r["method"] != "pcu" or r["seed"] != 0]
    rows = [r for r in rows if r["method"] != "pcu" or r["seed"] != 0]
    frame = result_frame([write_rows(tmp_path, rows)], expected_grid=plan)
    with pytest.raises(ValueError, match="identical seed sets"):
        aggregate_quality(frame, baseline="less", n_bootstrap=20)


@pytest.mark.parametrize("experiment, extra, expected", [
    ("E2", {"methods": ["pcu", "less"]}, 12),
    ("E3", {"scorer_variants": []}, 60),
    ("E4", {"perf_methods": ["pcu", "less"]}, 24),
    ("E5", {"reference_methods": ["less"], "calib_labels": "labels.parquet",
            "calib_sizes": [200, 500]}, 24),
    ("HF_BUDGET", {"label_budgets": [2500, 5000, 10000]}, 18),
    ("REUSE_LESS", {"compare_methods": ["pcu", "less"], "source_peft": "p0"}, 18),
    ("MOT_F2", {}, 24),
])
def test_supplementary_launch_grid_expansion(experiment, extra, expected):
    args = {"model": "local", "pefts": ["p0", "p1"], "tasks": ["gsm8k"],
            "budgets": [.1], "seeds": [0, 1, 2], **extra}
    assert len(planned_cells(experiment, args)) == expected


def test_manifest_only_pipeline_records_task_plan_without_loading_data(tmp_path, monkeypatch):
    import pcu_select.pipeline.full as full
    from pcu_select.experiments.results import ResultRow, write_result

    manifest = tmp_path / "data_manifest.json"
    manifest.write_text(json.dumps({"tasks": {"gsm8k": {"train": "unread", "eval": "unread"}}}))
    config = {"model": "unloaded", "data": {"manifest": str(manifest)},
              "pefts": ["p0"], "seeds": [0, 1, 2], "budgets": [.1]}

    def finish_declared_cells(config, workdir, *, started):
        for seed in config["seeds"]:
            write_result(workdir / "results.jsonl", ResultRow(experiment="PIPELINE", method="pcu",
                peft="p0", task="gsm8k", budget=.1, seed=seed, model="unloaded",
                metric_name="exact_match", metric=10.))
        return workdir / "completed.json"

    monkeypatch.setattr(full, "_run_full_pipeline", finish_declared_cells)
    directory = tmp_path / "pipeline"
    full.run_full_pipeline(config, directory)
    launch = json.loads((directory / "launch.json").read_text())
    arguments = launch["command"]["arguments"]
    assert arguments["planned_tasks"] == ["gsm8k"]
    assert arguments["data_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    # The saved plan is sufficient after transporting results and their launch.
    manifest.unlink()
    frame = result_frame([directory / "results.jsonl"])
    assert len(frame) == 3 and set(frame.task) == {"gsm8k"}
    cells, summary = aggregate_quality(frame, baseline="pcu", n_bootstrap=10)
    assert len(cells) == len(summary) == 1


@pytest.mark.parametrize("script", ["plot_e1.py", "plot_e2.py", "plot_e3.py", "plot_e4.py",
                                     "plot_e4_report.py", "plot_e5.py", "plot_motivation_f2.py"])
def test_quality_plot_cli_rejects_missing_seeds_before_writing_tables(tmp_path, script):
    plan, rows = measured_grid()
    rows = [r for r in rows if r["method"] != "pcu" or r["seed"] == 2]
    results = write_rows(tmp_path, rows)
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps(plan))
    out = tmp_path / "figures"
    command = [sys.executable, str(ROOT / "scripts/plots" / script), "--results", str(results),
               "--expected-grid", str(expected), "--out-dir", str(out)]
    if script == "plot_e2.py":
        command += ["--cost-model", str(tmp_path / "cost.json")]
    if script in {"plot_e4.py", "plot_e4_report.py"}:
        overlap = tmp_path / "overlap.json"
        overlap.write_text('{"budget": 0.1}')
        command += ["--overlap", str(overlap)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and "incomplete result matrix" in result.stderr
    assert not out.exists() or not list(out.iterdir())


@pytest.mark.parametrize("script", ["plot_e1.py", "plot_e3.py"])
def test_quality_plot_cli_rejects_nonfinite_metrics(tmp_path, script):
    plan, rows = measured_grid()
    rows[-1]["metric"] = None
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps(plan))
    result = subprocess.run([sys.executable, str(ROOT / "scripts/plots" / script),
        "--results", str(write_rows(tmp_path, rows)), "--expected-grid", str(expected),
        "--out-dir", str(tmp_path / "figures")], capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and "finite metric" in result.stderr


def test_e2_cost_only_cli_accepts_complete_selection_measurements(tmp_path):
    plan, rows = measured_grid()
    for row in rows:
        row.update(metric=None, select_gpu_h=.01)
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps(plan))
    costs = tmp_path / "cost.json"
    costs.write_text(json.dumps({"offline_gpu_h": 0., "per_peft_recompute_gpu_h": .1,
                                 "influence_methods": ["less"]}))
    out = tmp_path / "figures"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/plots/plot_e2.py"),
        "--results", str(write_rows(tmp_path, rows)), "--expected-grid", str(expected),
        "--cost-model", str(costs), "--cost-only", "--out-dir", str(out)],
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert (out / "F2_break_even.png").is_file()
    assert not (out / "F3_pareto.png").exists()
