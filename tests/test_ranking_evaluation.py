"""Independent ranking evaluation and regression-uncertainty calibration."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
from evaluate_ranking import evaluate, ranking_k, reliability, validate_independent


def test_e3_ranking_uses_final_policy_and_preserves_scorer_diagnostics(tmp_path, monkeypatch):
    import _common
    import pcu_select.selection.selector as selector
    from pcu_select.cost.accounting import CostAccountant
    from pcu_select.selection.cluster import ClusterAssignment

    ids = ["a", "b", "c", "d"]
    mu, sigma = np.array([9., 8., 7., 6.]), np.array([0., 20., 0., 0.])
    task = SimpleNamespace(name="gsm8k", task_id="t",
        inp=SimpleNamespace(sample_ids=ids, joint=np.eye(4)),
        hi_labels=pd.DataFrame({"sample_id": ids, "peft_id": "p", "u_hi": [4., 3., 2., 1.]}))
    ctx = SimpleNamespace(accountant=CostAccountant(tmp_path / "cost.jsonl"),
        task=lambda _: task, scorer_ckpt=None, _selection_sources={}, args=SimpleNamespace())
    monkeypatch.setattr(_common, "_pcu_dense", lambda *_: (ids, mu, sigma))
    monkeypatch.setattr(selector, "cluster_samples", lambda **_: ClusterAssignment(
        ids, np.array([0, 0, 1, 1]), np.zeros((2, 4))))
    rankings, metrics = [], []
    for strategy, penalty in (("global_topk", 0.), ("global_topk", .2), ("uniform_cluster", 0.)):
        picked, dense = _common.pcu_variant_select(ctx, SimpleNamespace(peft_id="p"), task,
                                                  2, strategy=strategy, lambda_unc=penalty)
        source = ctx._selection_sources[id(picked)][1]
        assert source["dense_score_role"] == "final_policy_ranking"
        np.testing.assert_array_equal(source["ranking_scores"]["mu"], mu)
        assert set(np.array(ids)[np.argsort(-dense)[:2]]) == set(picked)
        rankings.append(dense)
        metrics.append(_common.ranking_metrics(ctx, task, SimpleNamespace(peft_id="p"), dense))
    assert not np.array_equal(rankings[0], rankings[1])
    assert not np.array_equal(rankings[0], rankings[2])
    assert metrics[0]["spearman"] > metrics[1]["spearman"]


def test_final_policy_ranking_keeps_ties_in_candidate_order():
    from pcu_select.selection.selector import selection_ranking
    ranks = selection_ranking(["a", "b", "c", "d"], ["c", "b"], np.ones(4))
    assert np.argsort(-ranks).tolist() == [1, 2, 0, 3]


def test_top_fraction_rejects_full_set_cutoffs_and_detects_reversed_ranking():
    from pcu_select.eval.metrics import topk_hit_rate
    for n in (4, 10, 19, 100, 101):
        k = ranking_k(n)
        assert 1 <= k < n
        truth = np.arange(n, dtype=float)
        assert topk_hit_rate(-truth, truth, k) == 0
    for n in (1, 4, 100):
        with pytest.raises(ValueError, match="condition"):
            ranking_k(n, k=100)
    assert ranking_k(101, k=100) == 100
    for fraction in (0, 1, float("nan")):
        with pytest.raises(ValueError, match="top_fraction"):
            ranking_k(10, top_fraction=fraction)


@pytest.mark.parametrize("n", [10, 100, 101])
def test_common_experiment_ranking_detects_reversal_and_persists_cutoff(tmp_path, n):
    import json
    from _common import evaluate_selection
    from pcu_select.experiments import resolve_peft
    from pcu_select.types import WorkDirLayout

    peft = resolve_peft("L-r8-qv", "llama2-7b")
    ids = [f"s{i}" for i in range(n)]
    truth = np.arange(n, dtype=float)
    labels = pd.DataFrame({"sample_id": ids, "peft_id": peft.peft_id, "u_hi": truth})
    # Labels absent from the scored pool must not inflate the effective cutoff.
    labels = pd.concat([labels, pd.DataFrame([{"sample_id": "outside_pool",
                                             "peft_id": peft.peft_id, "u_hi": n}])])
    task = SimpleNamespace(name="gsm8k", task_id="task",
                           inp=SimpleNamespace(sample_ids=ids), hi_labels=labels)
    context = SimpleNamespace(args=SimpleNamespace(model="llama2-7b", selection_only=True,
        selection_seed=0, sketch_seed=0, pool=tmp_path / "pool.jsonl"),
                              experiment="E1", task=lambda _: task,
                              results_path=tmp_path / "results.jsonl", _selection_sources={},
                              layout=WorkDirLayout(tmp_path),
                              cache=SimpleNamespace(paths=SimpleNamespace(root=tmp_path / "features")))
    for dense, expected in ((-truth, 0.), (truth, 1.)):
        row = evaluate_selection(context, peft_name="L-r8-qv", task_name="gsm8k",
                                 budget=.1, seed=0, ids=ids[:1], method_tag="pcu", dense=dense)
        assert row.topk_hit_rate == expected
        assert row.extra["ranking"]["n"] == n
        assert row.extra["ranking"]["k"] == ranking_k(n)
        assert row.extra["ranking"]["k_fraction"] == ranking_k(n) / n
        assert row.extra["ranking"]["k_policy"] == "ceil_fraction_capped_below_n"
    saved = [json.loads(line) for line in context.results_path.read_text().splitlines()]
    assert [row["topk_hit_rate"] for row in saved] == [0., 1.]
    assert all(row["extra"]["ranking"]["k"] < row["extra"]["ranking"]["n"] for row in saved)


def test_common_ranking_rejects_full_set_absolute_cutoff():
    from _common import ranking_metrics
    context = SimpleNamespace(args=SimpleNamespace(ranking_k=10))
    task = SimpleNamespace(inp=SimpleNamespace(sample_ids=list(range(10))),
                           hi_labels=pd.DataFrame({"sample_id": range(10), "peft_id": "p",
                                                   "u_hi": np.arange(10)}))
    with pytest.raises(ValueError, match="absolute k=10"):
        ranking_metrics(context, task, SimpleNamespace(peft_id="p"), np.arange(10))


def test_common_ranking_with_one_label_is_unavailable():
    from _common import ranking_metrics
    context = SimpleNamespace(args=SimpleNamespace())
    task = SimpleNamespace(inp=SimpleNamespace(sample_ids=["s"]),
                           hi_labels=pd.DataFrame({"sample_id": ["s"], "peft_id": ["p"],
                                                   "u_hi": [.5]}))
    info = {}
    result = ranking_metrics(context, task, SimpleNamespace(peft_id="p"), np.array([.5]),
                             metadata=info)
    assert all(np.isnan(value) for value in result.values())
    assert info["n"] == 1 and info["k"] is None
    assert info["status"] == "insufficient_labels"


def test_rmse_calibration_formula_and_empty_bins():
    table, ece = reliability([0, 0, 0, 0], [.1, .1, .9, .9], [.1, -.1, .9, -.9], bins=10)
    assert ece == pytest.approx(0)
    assert table["count"].sum() == 4 and len(table) == 10
    assert sum(table["count"] == 0) == 8
    assert table.loc[table["count"] == 0, "ece_contribution"].sum() == 0
    _, ece = reliability([0, 0], [1, 1], [0, 2])
    assert ece == pytest.approx(np.sqrt(2) - 1)


def test_training_overlap_and_nonfinite_uncertainty_rejected():
    labels = pd.DataFrame({"sample_id": ["s"], "peft_id": ["p"], "task_id": ["t"], "u_hi": [.5]})
    with pytest.raises(ValueError, match="overlaps"):
        validate_independent(labels, labels.copy())
    with pytest.raises(ValueError, match="nonnegative"):
        reliability([0], [-1], [1])
    with pytest.raises(ValueError, match="finite"):
        reliability([float("nan")], [1], [1])


def test_evaluation_reads_real_scorer_and_independent_artifacts(tmp_path):
    from pcu_select.scorer.inference import save_scorer_config
    from pcu_select.scorer.model import PCUScorer, ScorerConfig
    for name in ("features", "peft", "task", "scorer", "labels"):
        (tmp_path / name).mkdir()
    features, labels = [], []
    for i in range(6):
        features.append({"sample_id": f"s{i}", "e_x_joint": [i, i / 2, i / 3, i / 4],
                         "d_x": [i / 5, i / 6], "a_x": [i / 7, i / 8]})
        labels.append({"sample_id": f"s{i}", "peft_id": f"p{i // 3}", "task_id": "t0", "u_hi": (i % 3) / 2})
    pd.DataFrame(features).to_parquet(tmp_path / "features/sample_features.parquet", index=False)
    pd.DataFrame(labels).to_parquet(tmp_path / "labels/hi_eval.parquet", index=False)
    pd.DataFrame([{**labels[0], "sample_id": "training"}]).to_parquet(tmp_path / "labels/hi_fidelity.parquet", index=False)
    for pid in ("p0", "p1"):
        np.save(tmp_path / "peft" / f"z_p_{pid}.npy", np.ones(4, dtype=np.float32))
    np.save(tmp_path / "task/z_t_t0.npy", np.ones(8, dtype=np.float32))
    config = ScorerConfig(z_x_dim=8, z_p_dim=4, z_t_dim=8, h_dim=8, p_dim=4, bilin_dim=2,
                          semantic_dim=4, difficulty_dim=2)
    save_scorer_config(config, tmp_path / "scorer")
    torch.save(PCUScorer(config).state_dict(), tmp_path / "scorer/ckpt_b.pt")
    report = evaluate(workdir=tmp_path, output_dir=tmp_path / "out", k=2)
    assert report["n_triples"] == 6 and report["n_conditions"] == 2
    assert report["training_overlap_triples"] == 0
    assert len(report["ranking"]) == 4 and len(report["reliability"]) == 10
    assert report["ece"] >= 0 and np.isfinite(report["ece"])
    assert "NaN" not in (tmp_path / "out/evaluation.json").read_text()
    assert len(pd.read_csv(tmp_path / "out/reliability_by_condition.csv")) == 20
    report = evaluate(workdir=tmp_path, output_dir=tmp_path / "fraction")
    assert report["k_policy"] == "ceil_fraction_capped_below_n"
    assert all(row["k"] == 1 and row["n"] == 3 for row in report["ranking"])
    with pytest.raises(ValueError, match="absolute k=100"):
        evaluate(workdir=tmp_path, output_dir=tmp_path / "invalid", k=100)
    assert not (tmp_path / "invalid").exists()
