"""PCU selection charges its allocated device across scoring and CPU clustering."""
from __future__ import annotations

import json
import importlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from pcu_select.cost.accounting import CostAccountant
from pcu_select.data import JsonlPool
from pcu_select.experiments import PEFT_REGISTRY, resolve_peft
from pcu_select.features.cache import FeatureCache
from pcu_select.peft_space.encoder import encode_peft
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.scorer.inference import InferenceConfig, ScorerInference, save_scorer_config
from pcu_select.scorer.model import PCUScorer, ScorerConfig
from pcu_select.types import (ActivationSignature, ApplyConfig, DifficultyStats, Sample,
                              SampleFeatures, SemanticEmbedding, TaskConfig, ValidationSketch)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/experiments"))


def allocated_device(monkeypatch, device):
    if device.startswith("cuda"):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_: None)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 0)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "test device")


def test_experiment_never_labels_less_fallback_as_pcu(tmp_path, monkeypatch):
    import _common
    context = SimpleNamespace(args=SimpleNamespace(model="llama2-7b", device="cpu", workdir=tmp_path),
        accountant=CostAccountant(tmp_path / "cost.jsonl"), pool=[], scorer_ckpt=tmp_path / "scorer.pt",
        n_layers=32, n_layers_sig=8)
    sketch = ValidationSketch("task", [], 0)
    task = SimpleNamespace(name="gsm8k", task_id="task", sketch=sketch)

    def fallback(**kwargs):
        kwargs["scores_out"].update(route="less", mu=np.zeros(1))
        return ["s"]

    monkeypatch.setattr(_common, "run_apply", fallback)
    with pytest.raises(ValueError, match="resolved to 'less'"):
        _common.select(context, "pcu", "LN", task, .1, 0)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_apply_charges_both_stages_to_allocated_device(tmp_path, monkeypatch, device):
    apply = importlib.import_module("pcu_select.pipeline.apply")
    rng = np.random.default_rng(0)
    samples = [Sample(f"s{i}", str(i), "answer") for i in range(4)]
    cache = FeatureCache(tmp_path / "features")
    cache.write_features([SampleFeatures(sample.sample_id,
        SemanticEmbedding(rng.normal(size=4), rng.normal(size=4), rng.normal(size=4)),
        DifficultyStats(np.zeros(16)), ActivationSignature(np.zeros(16))) for sample in samples])
    cache.write_sample_id_index([sample.sample_id for sample in samples])
    (tmp_path / "task").mkdir()
    np.save(tmp_path / "task/z_t_task.npy", np.zeros(36, dtype=np.float32))
    task = TaskConfig("gsm8k", "task", ValidationSketch("task", [samples[0]], 0))
    config = ScorerConfig(z_x_dim=36, z_p_dim=56, z_t_dim=36, semantic_dim=4)
    scorer_dir = tmp_path / "scorer"
    scorer_dir.mkdir()
    save_scorer_config(config, scorer_dir)
    checkpoint = scorer_dir / "ckpt_b.pt"
    scorer = PCUScorer(config)
    # This test measures accounting, so provide a feasible positive-score pool
    # independent of the RNG state left by preceding model tests.
    with torch.no_grad():
        scorer.mu_head.weight.zero_()
        scorer.mu_head.bias.fill_(2.)
        scorer.sigma_head.weight.zero_()
        scorer.sigma_head.bias.zero_()
    torch.save(scorer.state_dict(), checkpoint)
    support_peft = PEFT_REGISTRY["L-r8-qv"].materialize(2)
    (scorer_dir / "support.json").write_text(json.dumps({"schema_version": 1,
        "peft_ids": [support_peft.peft_id],
        "z_p": [encode_peft(support_peft, SiteSpace.uniform(2, 2)).tolist()]}))
    # Exercise actual CPU inference and clustering while simulating the allocated
    # CUDA device solely at the accounting boundary.
    monkeypatch.setattr(apply, "ScorerInference", lambda ckpt, cfg: ScorerInference(
        ckpt, cfg=InferenceConfig(device="cpu", bf16=False)))
    allocated_device(monkeypatch, device)
    save = np.savez_compressed

    def delayed_save(*args, **kwargs):
        time.sleep(.02)
        return save(*args, **kwargs)

    monkeypatch.setattr(apply.np, "savez_compressed", delayed_save)
    apply.run_apply(candidate_pool=JsonlPool(samples), peft_target=PEFT_REGISTRY["L-r8-qv"].materialize(2),
        task_target=task, budget=2, scorer_ckpt=checkpoint,
        cfg=ApplyConfig(device=device, n_layers_total=2, n_layers_signature=2), workdir=tmp_path)
    events = CostAccountant(tmp_path / "cost/accounting.jsonl").read_events()
    assert [event.stage for event in events] == ["apply_score", "apply_select", "apply_overhead"]
    assert all(event.device == device and event.wall_time_sec > 0 for event in events)
    for event in events:
        assert event.gpu_hours == pytest.approx(event.wall_time_sec / 3600 if device.startswith("cuda") else 0.)
        assert event.extra["allocated_gpus"] == (1 if device.startswith("cuda") else 0)
    total, = CostAccountant(tmp_path / "cost/online_totals.jsonl").read_events()
    assert total.wall_time_sec == pytest.approx(sum(event.wall_time_sec for event in events))
    assert total.gpu_hours == pytest.approx(sum(event.gpu_hours for event in events))
    assert events[-1].wall_time_sec >= .02


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("strategy", ["global_topk", "adaptive"])
def test_variant_records_cost_after_selection(tmp_path, monkeypatch, device, strategy):
    import _common
    allocated_device(monkeypatch, device)
    ids = ["a", "b", "c", "d"]
    mu, sigma = np.arange(4, dtype=np.float32), np.ones(4, dtype=np.float32)
    task = SimpleNamespace(name="gsm8k", task_id="task",
                           inp=SimpleNamespace(joint=np.eye(4, dtype=np.float32)))
    context = SimpleNamespace(accountant=CostAccountant(tmp_path / "cost.jsonl", device=device),
                              task=lambda _: task, scorer_ckpt=None, _selection_sources={})
    monkeypatch.setattr(_common, "_pcu_dense", lambda *_: (ids, mu, sigma))
    selected, _ = _common.pcu_variant_select(context, SimpleNamespace(peft_id="p"), task, 2,
                                            strategy=strategy)
    events = context.accountant.read_events()
    assert len(selected) == 2 and len(events) == 2
    assert all(event.device == device for event in events)
    assert context.last_selection_gpu_h == sum(event.gpu_hours for event in events)
    if device.startswith("cuda"):
        assert context.last_selection_gpu_h > events[0].gpu_hours
    else:
        assert context.last_selection_gpu_h == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("measured", [False, True])
def test_e5_charges_complete_calibrated_scenario_once(tmp_path, monkeypatch, device, measured):
    import run_e5
    allocated_device(monkeypatch, device)
    ids = ["a", "b", "c", "d"]
    sites = SiteSpace.uniform(32, 2)
    peft = resolve_peft("LN", "llama2-7b")
    peft_dim = len(encode_peft(peft, sites))
    task = SimpleNamespace(name="gsm8k", task_id="task", z_t=np.zeros(4),
                           inp=SimpleNamespace(joint=np.eye(4, dtype=np.float32)))
    mu = np.arange(4, dtype=np.float32)
    context = SimpleNamespace(accountant=CostAccountant(tmp_path / "cost.jsonl", device=device),
        sites=sites, task=lambda _: task, layout=SimpleNamespace(root=tmp_path),
        scorer=lambda: SimpleNamespace(score=lambda *_: (mu, np.ones(4))),
        scorer_ckpt=tmp_path / "scorer.pt")
    context.scorer_ckpt.write_bytes(b"checkpoint")
    args = SimpleNamespace(tasks=["gsm8k"], test_pefts=["LN"], model="llama2-7b", seeds=[0, 1],
        calib_sizes=[2], allow_uncalibrated_only=False, reference_methods=[], device=device)
    label_gpu_h = .1 if device.startswith("cuda") else 0.0
    if measured:
        args.calibration_cost_metadata = {"schema_version": 1,
            "setup": {"gpu_hours": label_gpu_h}, "overhead_per_label": {"gpu_hours": 0.0},
            "labels": [{"sample_id": sid, "peft_id": peft.peft_id, "task_id": "task",
                        "gpu_hours": label_gpu_h} for sid in ids[:2]]}
    ood = SimpleNamespace(mu=np.zeros(peft_dim), sigma_inv=np.eye(peft_dim), threshold=1.)
    calib = pd.DataFrame({"sample_id": ids[:2], "peft_id": peft.peft_id,
                          "task_id": "task", "u_hi": [0., 1.]})
    rows = []
    monkeypatch.setattr(run_e5, "evaluate_selection", lambda _, **row: rows.append(row))
    monkeypatch.setattr(run_e5, "_calibrate", lambda *args, **kwargs: mu + 0.1)
    run_e5.run_budget(context, args, 2, ood, calib, ids, np.eye(4, dtype=np.float32))
    events = context.accountant.read_events()
    assert [event.stage for event in events] == ["apply_score", "apply_select", "calibration_fit", "apply_select"]
    assert all(event.device == device for event in events)
    assert rows[0]["select_gpu_h"] == sum(event.gpu_hours for event in events[:2])
    if measured:
        assert rows[2]["select_gpu_h"] == pytest.approx(
            events[0].gpu_hours + sum(event.gpu_hours for event in events[2:]) + 3 * label_gpu_h)
    else:
        assert np.isnan(rows[2]["select_gpu_h"])
    assert rows[2]["extra"]["selection_cost_complete"] == measured
    assert rows[2]["extra"]["incremental_selection_gpu_h"] == sum(event.gpu_hours for event in events[2:])
    assert rows[1]["select_gpu_h"] == rows[3]["select_gpu_h"] == 0
