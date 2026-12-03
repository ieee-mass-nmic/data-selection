"""Experiment selections retain real cached scores independently of target seeds."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

from pcu_select.baselines import score_baseline
from pcu_select.experiments.registry import resolve_peft
from pcu_select.pipeline.smoke import make_smoke_request

ROOT = Path(__file__).resolve().parents[1]


def test_experiment_records_retain_candidate_order_scores_and_reused_sources(tmp_path):
    torch.set_num_threads(1)
    config = make_smoke_request(tmp_path / "fixtures")
    workdir = tmp_path / "run"
    subprocess.run([sys.executable, str(ROOT / "scripts/run_pipeline.py"), "--config",
        str(tmp_path / "fixtures/request.json"), "--workdir", str(workdir)],
        cwd=ROOT, check=True, capture_output=True, text=True, timeout=180,
        env={**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
             "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    sys.path.insert(0, str(ROOT / "scripts/experiments"))
    from _common import RunContext, add_common_args, evaluate_selection, run_cell, select

    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    shutil.copy(workdir / "data/gsm8k_eval.jsonl", eval_dir / "gsm8k.jsonl")
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join((workdir / "data/pool.jsonl").read_text().splitlines()[::-1]) + "\n")
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args(["--workdir", str(workdir), "--pool", str(pool),
        "--eval-dir", str(eval_dir), "--model", config["model"], "--tasks", "gsm8k",
        "--device", "cpu", "--selection-only"])
    ctx = RunContext(args, "E1")
    tc = ctx.task("gsm8k")
    peft = resolve_peft("L-r8-qv", config["model"])
    directories = set()
    for method in ("random", "rds_plus", "pcu"):
        row = run_cell(ctx, method=method, peft_name="L-r8-qv", task_name="gsm8k", budget=.25, seed=0)
        repeated = run_cell(ctx, method=method, peft_name="L-r8-qv", task_name="gsm8k", budget=.25, seed=1)
        assert repeated.extra["selection_dir"] == row.extra["selection_dir"]
        directories.add(row.extra["selection_dir"])
        assert "target_output_dir" not in row.extra
        selected = Path(row.extra["selected_file"]).read_text().splitlines()
        assert len(selected) == 4 and set(selected) <= set(tc.inp.sample_ids)
        request = json.loads(Path(row.extra["selection_request_file"]).read_text())
        assert request["method"] == method and request["selection_seed"] == args.selection_seed
        assert request["feature_dir"] == str(workdir / "features")
        assert request["source"]["peft_id"] == peft.peft_id
        scores = np.load(row.extra["scores_file"], allow_pickle=False)
        assert scores["sample_ids"].tolist() == tc.inp.sample_ids
        if method == "random":
            assert "dense" not in scores and not request["dense_available"]
            assert request["source"]["dense_score_role"] == "none"
        elif method == "rds_plus":
            np.testing.assert_array_equal(scores["dense"], score_baseline(method, tc.inp, peft))
            expected = [tc.inp.sample_ids[i] for i in np.argsort(-scores["dense"])[:4]]
            assert selected == expected
        else:
            source = Path(request["source"]["selection_dir"])
            original = np.load(source / "scores.npz", allow_pickle=False)
            np.testing.assert_array_equal(scores["dense"], original["mu"])
            assert selected == (source / "selected.txt").read_text().splitlines()
            assert request["source"]["dense_score_role"] == "scorer_mean"
            assert request["source"]["scorer_checkpoint"] == str(workdir / "scorer/ckpt_b.pt")
    assert len(directories) == 3

    ids, _, _ = select(ctx, "pcu", "L-r8-qv", tc, .25, 0)
    reused = evaluate_selection(ctx, peft_name="IA3-attnmlp", task_name="gsm8k", budget=.25,
        seed=2, ids=ids, method_tag="pcu_mismatch", extra={"src_peft": "L-r8-qv"})
    request = json.loads(Path(reused.extra["selection_request_file"]).read_text())
    assert request["source"]["peft_id"] == peft.peft_id != request["peft_id"]
    assert Path(request["source"]["selection_dir"], "scores.npz").is_file()
    assert not request["dense_available"]
