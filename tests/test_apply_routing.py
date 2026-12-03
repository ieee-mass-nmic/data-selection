"""Deployment must enforce target support even when no OOD object is supplied."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch

from pcu_select.data import JsonlPool
from pcu_select.experiments.registry import PEFT_REGISTRY
from pcu_select.features.cache import FeatureCache
from pcu_select.ood.calibration import (
    CalibrationHead, OODStats, save_calibration, structural_support_level,
)
from pcu_select.peft_space.encoder import encode_peft
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.pipeline.apply import run_apply
from pcu_select.scorer.inference import save_scorer_config
from pcu_select.scorer.model import PCUScorer, ScorerConfig
from pcu_select.types import (
    ActivationSignature, ApplyConfig, DifficultyStats, Sample, SampleFeatures,
    SemanticEmbedding, TaskConfig, ValidationSketch,
)


@pytest.fixture
def apply_request(tmp_path):
    sites = SiteSpace.uniform(2, 2)
    seen = [PEFT_REGISTRY[name].materialize(2) for name in
            ("L-r8-qv", "L-r16-qkvo", "L-r8-mlp", "IA3-attnmlp", "AD-b64")]
    support = np.stack([encode_peft(peft, sites) for peft in seen])
    root = tmp_path / "scorer"
    root.mkdir()
    (root / "support.json").write_text(json.dumps({"schema_version": 1,
        "peft_ids": [peft.peft_id for peft in seen], "z_p": support.tolist()}))
    config = ScorerConfig(z_x_dim=36, z_p_dim=56, z_t_dim=36, semantic_dim=4)
    save_scorer_config(config, root)
    model = PCUScorer(config)
    with torch.no_grad():
        model.mu_head.weight.zero_()
        model.mu_head.bias.fill_(2.)
    torch.save(model.state_dict(), root / "ckpt_b.pt")
    samples = [Sample(f"s{i}", str(i), "answer") for i in range(4)]
    cache = FeatureCache(tmp_path / "features")
    cache.write_features([SampleFeatures(sample.sample_id,
        SemanticEmbedding(np.ones(4), np.ones(4), np.full(4, i)),
        DifficultyStats(np.zeros(16)), ActivationSignature(np.zeros(16)))
        for i, sample in enumerate(samples)])
    cache.write_sample_id_index([sample.sample_id for sample in samples])
    (tmp_path / "task").mkdir()
    np.save(tmp_path / "task/z_t_t.npy", np.zeros(36, dtype=np.float32))
    return dict(candidate_pool=JsonlPool(samples), peft_target=seen[0],
        task_target=TaskConfig("gsm8k", "t", ValidationSketch("t", [samples[0]], 0)),
        budget=2, scorer_ckpt=root / "ckpt_b.pt",
        cfg=ApplyConfig(n_layers_total=2, n_layers_signature=2), workdir=tmp_path)


def test_structural_levels_are_defined_by_actual_support(apply_request):
    from pcu_select.ood.calibration import load_support
    support = load_support(apply_request["scorer_ckpt"])
    sites = SiteSpace.uniform(2, 2)
    for name, expected in (("L-r8-qv", "seen"), ("L-r32-qkvo", "L0"),
                           ("AD-b16", "L0"), ("L-r64-all", "L1"), ("LN", "L2")):
        assert structural_support_level(PEFT_REGISTRY[name].materialize(2), sites, support) == expected


def test_missing_support_and_missing_target_evidence_fail_closed(apply_request):
    apply_request["peft_target"] = PEFT_REGISTRY["L-r64-all"].materialize(2)
    with pytest.raises(ValueError, match="L1 target requires"):
        run_apply(**apply_request)
    apply_request["cfg"].enable_calibration = False
    with pytest.raises(ValueError, match="L1 target requires"):
        run_apply(**apply_request)
    apply_request["scorer_ckpt"].with_name("support.json").unlink()
    with pytest.raises(ValueError, match="missing scorer structural support"):
        run_apply(**apply_request)


def test_l0_uses_scorer_even_with_large_mahalanobis_diagnostic(apply_request):
    apply_request["peft_target"] = PEFT_REGISTRY["L-r32-qkvo"].materialize(2)
    details = {}
    run_apply(**apply_request, scores_out=details,
              ood_stats=OODStats(np.zeros(56), np.eye(56), 0.0))
    assert details["route"] == "pcu" and details["support_level"] == "L0"


def test_unseen_family_uses_verified_less_and_preserves_topk(apply_request):
    peft = PEFT_REGISTRY["LN"].materialize(2)
    apply_request["peft_target"] = peft
    root = apply_request["workdir"] / "baselines/less" / peft.peft_id / "t"
    root.mkdir(parents=True)
    scores = root / "scores.parquet"
    pd.DataFrame({"sample_id": ["s3", "s1", "s0", "s2"],
                  "score": [4., 3., 2., 1.]}).to_parquet(scores, index=False)
    (root / "metadata.json").write_text(json.dumps({"method": "less",
        "peft_id": peft.peft_id, "task_id": "t", "scores_sha256": hashlib.sha256(scores.read_bytes()).hexdigest(),
        "gpu_hours": 0., "wall_time_sec": 1., "source_revision": "fixture", "command": "fixture"}))
    details = {}
    assert run_apply(**apply_request, scores_out=details) == ["s3", "s1"]
    assert details["route"] == "less" and details["support_level"] == "L2"
    assert json.loads((details["output_dir"] / "routing.json").read_text())["route"] == "less"
    scores.write_bytes(scores.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        run_apply(**apply_request)


def test_calibration_is_bound_to_target_and_scorer(apply_request):
    apply_request["peft_target"] = PEFT_REGISTRY["L-r64-all"].materialize(2)
    head = CalibrationHead(36 + 56 + 36)
    path = apply_request["workdir"] / "head.pt"
    metadata = {"peft_id": apply_request["peft_target"].peft_id, "task_id": "t",
                "scorer_sha256": hashlib.sha256(apply_request["scorer_ckpt"].read_bytes()).hexdigest()}
    save_calibration(head, path, metadata=metadata)
    details = {}
    run_apply(**apply_request, calibration_ckpt=path, scores_out=details)
    assert details["route"] == "pcu_calibrated"
    save_calibration(head, path, metadata={**metadata, "task_id": "wrong"})
    with pytest.raises(ValueError, match="not bound"):
        run_apply(**apply_request, calibration_ckpt=path)


@pytest.mark.parametrize("name", ["L-r4-qv", "L-r8-qv", "L-r16-qkvo", "L-r32-qkvo",
                                  "L-r64-all", "L-r8-lowlayers", "L-r8-highlayers"])
def test_explicit_zero_shot_scores_all_e4_targets_without_less(apply_request, name):
    apply_request["peft_target"] = PEFT_REGISTRY[name].materialize(2)
    details = {}
    selected = run_apply(**apply_request, support_policy="zero_shot", scores_out=details)
    assert len(selected) == 2
    assert details["route"] == "pcu_zero_shot"
    assert details["prerequisite_costs"] is None
    routing = json.loads((details["output_dir"] / "routing.json").read_text())
    assert routing["support_policy"] == "zero_shot"
    with pytest.raises(ValueError, match="cannot use a calibration head"):
        run_apply(**apply_request, support_policy="zero_shot", calibration_ckpt="absent.pt")


def test_e4_all_subexperiments_use_explicit_zero_shot(apply_request, monkeypatch):
    import importlib
    from pathlib import Path
    from types import SimpleNamespace
    from pcu_select.baselines import BaselineInputs
    from pcu_select.cost.accounting import CostAccountant

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    e4 = importlib.import_module("run_e4")
    common = importlib.import_module("_common")
    monkeypatch.setattr(common, "resolve_peft", lambda name, model: PEFT_REGISTRY[name].materialize(2))
    root = apply_request["workdir"]
    tc = SimpleNamespace(name="gsm8k", task_id="t", sketch=apply_request["task_target"].sketch,
        inp=BaselineInputs(cache=None, sample_ids=["s0", "s1", "s2", "s3"],
            d_x=np.zeros((4, 16)), joint=np.ones((4, 4)), task_query_joint=np.ones(4),
            sites=SiteSpace.uniform(2, 2)))
    args = SimpleNamespace(model="llama2-7b", device="cpu", workdir=root, selection_seed=0,
        tasks=["gsm8k"], seeds=[0, 1], budgets=[.5], configs=e4.DEFAULT_CONFIGS, perf_methods=["pcu"])
    ctx = SimpleNamespace(args=args, pool=apply_request["candidate_pool"],
        scorer_ckpt=apply_request["scorer_ckpt"], n_layers=2, n_layers_sig=2,
        accountant=CostAccountant(root / "cost/accounting.jsonl", device="cpu"),
        task=lambda name: tc, results_path=root / "E4.jsonl", _selection_sources={})
    evaluated = []
    monkeypatch.setattr(e4, "evaluate_selection", lambda ctx, **kwargs: evaluated.append(kwargs))
    e4.run_budget(ctx, args, .5)
    assert len(evaluated) == (7 + 7 * 7) * 2
    assert all(row["extra"]["selection_route"] == "pcu_zero_shot" for row in evaluated)
    overlap = json.loads((root / "E4_overlap.json").read_text())
    assert overlap["pcu_support_policy"] == "zero_shot"
    assert set(overlap["overlap"]["pcu"]) == set(e4.DEFAULT_CONFIGS)
