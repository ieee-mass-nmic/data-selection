"""Condition-held-out checkpoint selection and bounded feature decoding."""
from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from pcu_select.eval.metrics import ndcg_at_k
from pcu_select.experiments import resolve_peft
from pcu_select.features.cache import FeatureCache
from pcu_select.features.stats import PER_LAYER_DIM
from pcu_select.peft_space.encoder import encode_peft
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.pipeline.offline import _split_scorer_validation
from pcu_select.scorer.model import PCUScorer, ScorerConfig
from pcu_select.scorer.trainer import TrainerConfig, TripletDataset, make_loader, train_scorer
from pcu_select.baselines.selectors import BaselineInputs


def test_condition_split_reserves_two_pefts_and_one_task():
    rows = [{"sample_id": str(s), "peft_id": f"p{p}", "task_id": f"t{t}"}
            for p in range(5) for t in range(4) for s in range(3)]
    training, validation, metadata = _split_scorer_validation(rows, peft_count=2, task_count=1)
    assert len(training) == 27 and len(validation) == 33
    assert metadata["heldout_peft_ids"] == ["p3", "p4"]
    assert metadata["heldout_task_ids"] == ["t3"]
    assert all(row["peft_id"] not in {"p3", "p4"} and row["task_id"] != "t3" for row in training)
    tiny, validation, metadata = _split_scorer_validation(rows[:3], peft_count=2, task_count=1)
    assert len(tiny) == 3 and validation == []
    assert metadata["heldout_peft_ids"] == metadata["heldout_task_ids"] == []


def test_best_checkpoint_matches_heldout_ndcg(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(9)
    rng = np.random.default_rng(9)
    features = {str(i): rng.normal(size=4).astype(np.float32) for i in range(12)}
    rows = [{"sample_id": str(i), "peft_id": "p", "task_id": "t",
             "u_lo": i / 12, "u_hi": i / 12} for i in range(12)]

    def dataset(part):
        return TripletDataset(rows=part, z_x_by_id=features,
                              z_p_by_id={"p": np.ones(2, dtype=np.float32)},
                              z_t_by_id={"t": np.ones(3, dtype=np.float32)})

    model = PCUScorer(ScorerConfig(z_x_dim=4, z_p_dim=2, z_t_dim=3, h_dim=16, p_dim=8, bilin_dim=4))
    trained = train_scorer(model=model, phase_a_loader=make_loader(dataset(rows[:8]), 4),
        phase_b_loader=make_loader(dataset(rows[:8]), 4), validation_loader=make_loader(dataset(rows[8:]), 4, False),
        cfg=TrainerConfig(epochs_phase_a=1, epochs_phase_b=3, device="cpu"), ckpt_dir=tmp_path)
    history = json.loads((tmp_path / "training_history.json").read_text())
    scores = [entry["validation_ndcg_at_100"] for entry in history["phase_b"]]
    assert history["selected_epoch"] == int(np.argmax(scores))
    assert history["selected_validation_ndcg_at_100"] == max(scores)
    state = torch.load(trained, weights_only=True)
    assert all(torch.equal(value, state[name]) for name, value in model.state_dict().items())
    with torch.no_grad():
        mu, _ = model(torch.from_numpy(np.stack([features[str(i)] for i in range(8, 12)])),
                      torch.ones(1, 2), torch.ones(1, 3))
    assert ndcg_at_k(mu.numpy(), np.array([i / 12 for i in range(8, 12)]), 100) == pytest.approx(max(scores))


def test_scorer_proxy_targets_are_rank_normalized_per_condition(tmp_path):
    import pandas as pd
    from pcu_select.pipeline.offline import _label_rows
    from pcu_select.types import WorkDirLayout

    layout = WorkDirLayout(tmp_path)
    layout.labels.mkdir()
    pd.DataFrame([
        {"sample_id": str(i), "peft_id": p, "task_id": "t", "u_lo": value}
        for p, values in (("a", [-0.9, -0.5, -0.5, 0.7]), ("b", [0.9, 0.2, 0.2, -0.7]))
        for i, value in enumerate(values)
    ]).to_parquet(layout.labels / "lo_fidelity.parquet")
    pd.DataFrame([{"sample_id": "1", "peft_id": "a", "task_id": "t", "u_hi": 0.6}]).to_parquet(
        layout.labels / "hi_fidelity.parquet")
    lo, hi = _label_rows(layout)
    assert [r["u_lo"] for r in lo[:4]] == [0, 0.5, 0.5, 1]
    assert [r["u_lo"] for r in lo[4:]] == [1, 0.5, 0.5, 0]
    assert hi[0]["u_lo"] == 0.5
    # Raw artifacts keep the measured cosines rather than rewriting observations.
    assert pd.read_parquet(layout.labels / "lo_fidelity.parquet").u_lo.iloc[0] == -0.9


def test_boundary_sampling_emphasizes_disagreements_at_the_cutoff():
    from pcu_select.hi_fidelity.sampler import boundary_rank_priority, cutoff_proximity
    predicted = np.arange(1, 101, dtype=float)
    observed = predicted.copy()
    observed[[0, 9, 89]] += 2
    priority = boundary_rank_priority(predicted, observed)
    assert priority[9] > priority[0] > priority[89]
    assert int(np.argmax(cutoff_proximity(predicted, 100))) == 9


def test_streaming_reads_legacy_float64_and_matches_paper_dimensions(tmp_path):
    cache = FeatureCache(tmp_path)
    values = {"sample_id": ["a", "b", "c"],
              **{name: [np.arange(768, dtype=np.float64)] * 3 for name in ("e_x_instr", "e_x_resp", "e_x_joint")},
              "d_x": [np.zeros(16)] * 3, "a_x": [np.zeros(8 * PER_LAYER_DIM)] * 3}
    pq.write_table(pa.table(values), cache.paths.parquet)
    streamed = list(cache.iter_features(batch_size=1))
    assert [item.sample_id for item in streamed] == ["a", "b", "c"]
    assert streamed[0].as_z_x().dtype == np.float32
    assert streamed[0].as_z_x().shape == (848,)
    assert cache.feature_dimensions() == {"semantic": 768, "difficulty": 16, "activation": 64}
    sites = SiteSpace.uniform(n_layers_total=32, k=8)
    assert encode_peft(resolve_peft("L-r8-qv", "llama2-7b"), sites).shape == (128,)


def test_baseline_streamed_cosines_preserve_candidate_order(tmp_path):
    cache = FeatureCache(tmp_path)
    ids = ["a", "b", "c"]
    values = {"sample_id": ids,
              **{name: [np.full(4, index) for index in range(3)]
                 for name in ("e_x_instr", "e_x_resp", "e_x_joint")},
              "d_x": [np.zeros(16)] * 3, "a_x": [np.zeros(16)] * 3}
    pq.write_table(pa.table(values), cache.paths.parquet)
    cache.write_sample_id_index(ids)
    sites = SiteSpace.uniform(n_layers_total=2, k=2)
    rng = np.random.default_rng(42)
    gradients = rng.normal(size=(3, len(sites.all_sites), 8)).astype(np.float32)
    query = rng.normal(size=(len(sites.all_sites), 8)).astype(np.float32)
    for column, site in enumerate(sites.all_sites):
        cache.write_grad_signature(site, gradients[:, column])
    inp = BaselineInputs.from_cache(cache, sites, sample_ids=["c", "a"], task_grad=query)
    assert np.array_equal(inp.joint[:, 0], [2, 0])
    quantized = torch.from_numpy(gradients).to(torch.bfloat16).float().numpy()
    expected = np.einsum("noi,oi->no", quantized[[2, 0]], query)
    assert np.allclose(inp.gradient_cosines(), expected, atol=1e-6)
    assert inp._grads is None
