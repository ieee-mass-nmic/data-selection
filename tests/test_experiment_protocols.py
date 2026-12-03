"""Regression checks for the paper's label-fidelity and transfer protocols."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch


@pytest.fixture
def transfer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    return importlib.import_module("run_motivation_transfer")


def test_transfer_truth_and_controls_share_the_labeled_pool(transfer):
    from pcu_select.baselines import BaselineInputs
    from pcu_select.peft_space.site_mask import SiteSpace

    sample_ids = [f"s{i}" for i in range(6)]
    values = pd.DataFrame({"sample_id": sample_ids, "value": [9., 8., 7., 6., 5., 4.],
                           "signal": "u_hi", "peft_name": "p", "task_id": "t"})
    inp = BaselineInputs(cache=None, d_x=np.zeros((6, 16)), sample_ids=sample_ids,
                         joint=np.arange(18, dtype=np.float32).reshape(6, 3),
                         task_query_joint=np.array([1., 2., 3.], dtype=np.float32),
                         sites=SiteSpace.uniform(2, 2))
    tc = SimpleNamespace(task_id="t", inp=inp)
    eligible = {"s2", "s3", "s4", "s5"}
    chosen = transfer._select_by_uhi(values, "p", tc, 2.0, eligible)
    assert chosen == ["s2", "s3"]
    for method in ("random", "rds_plus"):
        ids, _, _ = transfer._control_select(None, method, "p", tc, .5, 0, eligible)
        assert len(ids) == 2 and set(ids) <= eligible


def test_hi_only_trains_without_proxy_and_ignores_any_proxy_labels(tmp_path):
    from pcu_select.features.cache import FeatureCache
    from pcu_select.pipeline.offline import run_scorer_training
    from pcu_select.types import (ActivationSignature, DifficultyStats, OfflineConfig,
                                 SampleFeatures, SemanticEmbedding, WorkDirLayout)

    torch.set_num_threads(1)
    layout = WorkDirLayout(tmp_path)
    for directory in (layout.labels, layout.peft, layout.task):
        directory.mkdir(parents=True, exist_ok=True)
    cache = FeatureCache(layout.features)
    rng = np.random.default_rng(0)
    features = [SampleFeatures(str(i), SemanticEmbedding(rng.normal(size=4), rng.normal(size=4),
                               rng.normal(size=4)), DifficultyStats(rng.normal(size=16)),
                               ActivationSignature(rng.normal(size=8))) for i in range(4)]
    cache.write_features(features)
    np.save(layout.peft / "z_p_p.npy", rng.normal(size=56).astype(np.float32))
    np.save(layout.task / "z_t_t.npy", rng.normal(size=28).astype(np.float32))
    rows = [{"sample_id": str(i), "peft_id": "p", "task_id": "t", "u_hi": i / 3}
            for i in range(4)]
    pd.DataFrame(rows).to_parquet(layout.labels / "hi_fidelity.parquet")
    cfg = OfflineConfig(device="cpu", scorer_epochs_phase_a=3, scorer_epochs_phase_b=1,
                        scorer_batch_size=4)
    first = run_scorer_training(cache=cache, layout=layout, cfg=cfg,
                               variant="hi_only", output_dir=tmp_path / "first")
    pd.DataFrame([{**r, "u_lo": 1000 - i} for i, r in enumerate(rows)]).to_parquet(
        layout.labels / "lo_fidelity.parquet")
    second = run_scorer_training(cache=cache, layout=layout, cfg=cfg,
                                variant="hi_only", output_dir=tmp_path / "second")
    state_a = torch.load(first, weights_only=True)
    state_b = torch.load(second, weights_only=True)
    initial = torch.load(first.with_name("ckpt_a.pt"), weights_only=True)
    assert all(torch.equal(state_a[k], state_b[k]) for k in state_a)
    assert any(not torch.equal(initial[k], state_a[k]) for k in state_a)


def test_transfer_plot_averages_seeds_before_normalizing_each_task():
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("plot_helpers", Path(__file__).resolve().parents[1] / "scripts/plots/_common.py")
    helpers = module_from_spec(spec)
    spec.loader.exec_module(helpers)
    rows = []
    for task, diagonal, mismatch in [("a", [1., 9.], [1., 1.]), ("b", [100., 100.], [50., 50.])]:
        for seed in range(2):
            rows.extend([{"task": task, "src_peft": "p", "tgt_peft": "p", "seed": seed,
                          "metric": diagonal[seed]},
                         {"task": task, "src_peft": "q", "tgt_peft": "p", "seed": seed,
                          "metric": mismatch[seed]}])
    normalized = helpers.normalized_transfer(pd.DataFrame(rows))
    assert normalized[normalized.src_peft == "q"].normalized.mean() == pytest.approx(.35)
    normalized = helpers.normalized_transfer(pd.DataFrame(rows).assign(metric=0.))
    assert normalized.normalized.isna().all()
