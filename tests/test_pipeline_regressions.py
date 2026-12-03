import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from pcu_select.selection.budget import resolve_budget
from pcu_select.types import Sample, ValidationSketch, TaskConfig


@pytest.mark.parametrize("budget,n,expected", [(1.0, 10, 10), (1, 10, 1), (0.1, 3, 1), (3.0, 10, 3)])
def test_budget_units(budget, n, expected):
    assert resolve_budget(budget, n) == expected


@pytest.mark.parametrize("budget", [0, -1, 1.5, float("nan"), 11])
def test_invalid_budget_fails(budget):
    with pytest.raises(ValueError):
        resolve_budget(budget, 10)


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128))
    class Tokenizer:
        eos_token_id = 1
        pad_token_id = 0
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": ([2] if add_special_tokens else []) + [3 + ord(c) % 29 for c in text]}
    return model.eval(), Tokenizer()


@pytest.mark.parametrize("family", ["PRE-l16", "PT-l32", "AD-b64", "LN"])
def test_all_extra_families_support_real_short_updates_and_restore(family):
    from pcu_select.experiments.registry import PEFT_REGISTRY
    from pcu_select.hi_fidelity.short_update import ShortUpdater
    model, tok = tiny_model()
    sample = Sample("x", "sum", "two")
    ids = torch.tensor([[2, 3, 4]])
    with torch.no_grad():
        before = model(input_ids=ids).logits.clone()
    updater = ShortUpdater(model, tok, device="cpu", max_len=32)
    delta = updater.delta(peft=PEFT_REGISTRY[family].materialize(2), sample=sample,
                          sketch=ValidationSketch("t", [sample], 0), horizon=2)
    assert np.isfinite(delta) and abs(delta) > 0
    with torch.no_grad():
        after = model(input_ids=ids).logits
    assert torch.allclose(before, after, atol=1e-6)


def test_parameter_gradient_baseline_is_measured_and_restores_model(tmp_path):
    from pcu_select.baselines.influence import build_peft_gradient_scores, load_influence, score_path
    from pcu_select.experiments.registry import PEFT_REGISTRY
    from pcu_select.data import JsonlPool
    model, tok = tiny_model()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    samples = [Sample(str(i), f"sum{i}", str(i + 2)) for i in range(4)]
    task = TaskConfig("gsm8k", "t", ValidationSketch("t", samples[:2], 0))
    peft = PEFT_REGISTRY["L-r8-qv"].materialize(2)
    build_peft_gradient_scores(model=model, tokenizer=tok, pool=JsonlPool(samples), peft=peft,
                              tasks=[task], workdir=tmp_path, warmup_steps=2, d_proj=8)
    scores, metadata = load_influence(tmp_path, "peft_grad", peft.peft_id, "t", [s.sample_id for s in samples])
    assert np.isfinite(scores).all() and np.ptp(scores) > 0
    assert metadata["wall_time_sec"] > 0 and metadata["gpu_hours"] == 0
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())
    path = score_path(tmp_path, "peft_grad", peft.peft_id, "t") / "scores.parquet"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_influence(tmp_path, "peft_grad", peft.peft_id, "t", [s.sample_id for s in samples])


@pytest.mark.parametrize("variant", ["no_zp", "no_zt", "no_difficulty", "no_activation"])
def test_ablations_remove_the_declared_input(variant):
    from pcu_select.scorer.model import PCUScorer, ScorerConfig
    cfg = ScorerConfig(z_x_dim=24, z_p_dim=56, z_t_dim=24, variant=variant, semantic_dim=4)
    scorer = PCUScorer(cfg).eval()
    x, p, t = torch.randn(2, 24), torch.randn(2, 56), torch.randn(2, 24)
    before = scorer(x, p, t)[0]
    x2, p2, t2 = x.clone(), p.clone(), t.clone()
    if variant == "no_zp":
        p2 *= 10
    if variant == "no_zt":
        t2 *= 10
    if variant == "no_difficulty":
        x2[:, 4:20] *= 10
    if variant == "no_activation":
        x2[:, 20:] *= 10
    assert torch.equal(before, scorer(x2, p2, t2)[0])


def test_e2_missing_accounting_is_an_error(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    from run_e2 import offline_gpu_h
    with pytest.raises(ValueError, match="missing measured"):
        offline_gpu_h(tmp_path)


def test_result_json_does_not_emit_nan():
    from pcu_select.experiments.results import ResultRow
    row = ResultRow("E1", "random", "p", "t", 0.1, 0, "tiny")
    text = row.to_json()
    assert "NaN" not in text and json.loads(text)["spearman"] is None


def test_calibration_never_misreports_label_budget():
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    from run_e5 import _calibrate
    with pytest.raises(ValueError, match="requires 500"):
        _calibrate(np.ones((2, 8)), np.ones((1, 4)), np.ones((1, 8)), np.ones(2),
                   pd.DataFrame({"sample_id": ["s0", "s1"], "u_hi": [0., 1.]}),
                   ["s0", "s1"], 500, "cpu")
