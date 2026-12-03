"""Execute supplementary experiment CLIs with real tiny model updates and metrics."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from pcu_select.pipeline.smoke import make_smoke_request

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
        cwd=ROOT, check=True, capture_output=True, text=True, timeout=180,
        env={**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
             "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})


@pytest.fixture(scope="module")
def supplementary_run(tmp_path_factory):
    torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("supplementary")
    config = make_smoke_request(root / "fixtures")
    source = root / "source"
    run("scripts/run_pipeline.py", "--config", root / "fixtures/request.json", "--workdir", source)
    evaluation = root / "eval"
    evaluation.mkdir()
    shutil.copy(source / "data/gsm8k_eval.jsonl", evaluation / "gsm8k.jsonl")
    return root, source, evaluation, config


def common(source, evaluation, config):
    return ["--workdir", source, "--pool", source / "data/pool.jsonl", "--eval-dir", evaluation,
            "--model", config["model"], "--tasks", "gsm8k", "--device", "cpu",
            "--pefts", *config["pefts"], "--budgets", "0.25", "--seeds", "0",
            "--max-steps", "1", "--target-batch-size", "2", "--gradient-accumulation-steps", "1",
            "--max-new-tokens", "4", "--max-len", "64"]


def test_hf_budget_relabels_each_budget_without_mutating_source(supplementary_run):
    root, source, evaluation, config = supplementary_run
    ledger = (source / "cost/accounting.jsonl").read_bytes()
    output = root / "hf"
    run("scripts/experiments/run_hf_budget.py", *common(source, evaluation, config),
        "--label-budgets", "12", "20", "--output-root", output)
    assert (source / "cost/accounting.jsonl").read_bytes() == ledger
    rows = pd.read_json(output / "HF_BUDGET.jsonl", lines=True)
    assert len(rows) == 4 and np.isfinite(rows.metric).all()
    for count in (12, 20):
        branch = output / str(count)
        train = pd.read_parquet(branch / "labels/hi_fidelity.parquet")
        heldout = pd.read_parquet(branch / "labels/hi_eval.parquet")
        key = ["sample_id", "peft_id", "task_id"]
        assert len(train) == count
        assert not set(train[key].itertuples(index=False, name=None)) & set(heldout[key].itertuples(index=False, name=None))
        assert (branch / "features").is_symlink()
        assert (branch / "scorer/ckpt_b.pt").exists()
    run("scripts/experiments/report_supplementary.py", "--results", output / "HF_BUDGET.jsonl",
        "--hf-manifest", output / "manifest.json", "--out-dir", root / "hf_report")
    summary = pd.read_csv(root / "hf_report/hf_budget.csv")
    assert summary.label_budget.tolist() == [12, 20]
    assert (summary.offline_gpu_h == 0).all()


def test_pool_scaling_extracts_nested_real_features_and_measures_cpu(supplementary_run):
    root, source, _, config = supplementary_run
    ledger = (source / "cost/accounting.jsonl").read_bytes()
    output = root / "pool"
    run("scripts/experiments/run_pool_scaling.py", "--workdir", source,
        "--pool", source / "data/pool.jsonl", "--model", config["model"],
        "--tasks", "gsm8k", "--pefts", *config["pefts"], "--pool-sizes", "8", "16",
        "--device", "cpu", "--budgets", "0.25", "--repeats", "1", "--output-root", output)
    assert (source / "cost/accounting.jsonl").read_bytes() == ledger
    rows = pd.read_csv(output / "POOL_SCALING.csv")
    assert rows.n_selected.tolist() == [2, 2, 4, 4]
    assert (rows.online_wall_sec > 0).all() and (rows.online_gpu_h == 0).all()
    assert np.allclose(rows.online_wall_sec,
        rows.scorer_wall_sec + rows.clustering_wall_sec + rows.residual_wall_sec)
    small = pd.read_json(output / "8/pool.jsonl", lines=True)
    large = pd.read_json(output / "16/pool.jsonl", lines=True)
    assert set(small.sample_id) < set(large.sample_id)
    run("scripts/experiments/report_supplementary.py", "--pool-timings", output / "POOL_SCALING.jsonl",
        "--out-dir", root / "pool_report")
    assert len(pd.read_csv(root / "pool_report/pool_scaling.csv")) == 2


def test_reuse_less_trains_targets_on_identical_source_subset(supplementary_run):
    root, source, evaluation, config = supplementary_run
    clone = root / "reuse"
    shutil.copytree(source, clone)
    run("scripts/experiments/build_influence.py", "--workdir", clone,
        "--pool", clone / "data/pool.jsonl", "--model", config["model"], "--method", "less",
        "--tasks", "gsm8k", "--pefts", *config["pefts"], "--device", "cpu", "--warmup-steps", "2",
        "--checkpoint-steps", "1", "2", "--d-proj", "8", "--batch-size", "2", "--max-len", "64")
    run("scripts/experiments/run_reuse_less.py", *common(clone, evaluation, config))
    rows = [json.loads(line) for line in (clone / "results/REUSE_LESS.jsonl").read_text().splitlines()]
    reuse = [row for row in rows if row["method"] == "reuse_one_less"]
    assert len(rows) == 6 and len(reuse) == 2
    selections = [json.loads((Path(row["extra"]["target_output_dir"]) / "training.json").read_text())["selected_ids"]
                  for row in reuse]
    assert selections[0] == selections[1]
    run("scripts/experiments/report_supplementary.py", "--results", clone / "results/REUSE_LESS.jsonl",
        "--out-dir", root / "reuse_report")
    report = pd.read_csv(root / "reuse_report/quality_summary.csv")
    assert len(report) == 3 and (report.paired_conditions == 2).all()
    assert report.gap_to_baseline.notna().all()
