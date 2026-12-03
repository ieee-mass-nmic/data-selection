"""Real tiny-transformer coverage for LESS extraction, reuse, and accounting."""
from pathlib import Path

import numpy as np
import pytest
import torch

from pcu_select.baselines.influence import (
    _checkpoint_schedule, _project_gradient, build_less_scores, load_influence,
)
from pcu_select.cost.accounting import CostAccountant
from pcu_select.data import JsonlPool
from pcu_select.experiments import PEFT_REGISTRY
from pcu_select.types import Sample, TaskConfig, ValidationSketch


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=128))

    class Tokenizer:
        eos_token_id = 1
        pad_token_id = 0

        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": ([2] if add_special_tokens else []) + [3 + ord(c) % 29 for c in text]}

    return model.eval(), Tokenizer()


@pytest.mark.parametrize("name", ["L-r8-qv", "L-r16-qkvo", "L-r8-mlp", "IA3-attnmlp",
                                  "AD-b64", "PRE-l16", "PT-l32", "LN"])
def test_less_real_gradients_and_reusable_datastore(tmp_path, name):
    model, tokenizer = tiny_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    flags = [p.requires_grad for p in model.parameters()]
    samples = [Sample(str(i), f"sum{i}", str(i + 2)) for i in range(4)]
    task = TaskConfig("gsm8k", "task", ValidationSketch("task", samples[:2], 0))
    peft = PEFT_REGISTRY[name].materialize(2)
    kwargs = dict(model=model, tokenizer=tokenizer, pool=JsonlPool(samples), peft=peft,
                  tasks=[task], workdir=tmp_path, warmup_steps=2, checkpoint_steps=[1, 2],
                  d_proj=8, batch_size=2, max_len=32)
    build_less_scores(**kwargs, checkpoint_weights=[1, 0])
    first, meta = load_influence(tmp_path, "less", peft.peft_id, "task", [s.sample_id for s in samples])
    assert meta["candidate_gradient"] == "adam" and meta["checkpoint_steps"] == [1, 2]
    assert meta["wall_time_sec"] > meta["query_wall_time_sec"] > 0
    assert meta["gpu_hours"] == 0
    build_less_scores(**kwargs, checkpoint_weights=[0, 1])
    second, _ = load_influence(tmp_path, "less", peft.peft_id, "task", [s.sample_id for s in samples])
    build_less_scores(**kwargs, checkpoint_weights=[1, 3])
    mixed, _ = load_influence(tmp_path, "less", peft.peft_id, "task", [s.sample_id for s in samples])
    assert np.allclose(mixed, .25 * first + .75 * second, atol=1e-6)
    assert np.isfinite(mixed).all() and np.ptp(mixed) > 0
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert flags == [p.requires_grad for p in model.parameters()]
    assert not model.training
    events = CostAccountant(tmp_path / "cost/accounting.jsonl").read_events()
    assert sum(e.stage == "baseline_recompute" for e in events) == 2
    assert sum(e.stage == "baseline_query" for e in events) == 3
    bad_kwargs = dict(kwargs, max_len=31)
    with pytest.raises(ValueError, match="protocol differs"):
        build_less_scores(**bad_kwargs)


def test_adam_preconditioner_uses_frozen_moments():
    param = torch.nn.Parameter(torch.tensor([1., 2.]))
    opt = torch.optim.AdamW([param])
    param.grad = torch.tensor([.4, -.2])
    opt.step()
    avg = opt.state[param]["exp_avg"].clone()
    avg_sq = opt.state[param]["exp_avg_sq"].clone()
    param.grad = torch.tensor([.7, .3])
    expected = (.9 * avg + .1 * param.grad) / torch.sqrt(.999 * avg_sq + .001 * param.grad.square() + 1e-8)
    expected /= torch.linalg.vector_norm(expected)
    projected = _project_gradient([param], [(np.arange(2), np.ones(2))], 2, opt)
    assert np.allclose(projected, expected.numpy())
    assert torch.equal(opt.state[param]["exp_avg"], avg)
    assert torch.equal(opt.state[param]["exp_avg_sq"], avg_sq)


@pytest.mark.parametrize("steps,weights", [([2, 1], None), ([1], None), ([1, 2], [1]),
                                           ([1, 2], [-1, 1]), ([1, 2], [0, 0])])
def test_invalid_checkpoint_schedule(steps, weights):
    with pytest.raises(ValueError):
        _checkpoint_schedule(2, steps, weights)


def test_influence_cost_counts_shared_datastore_once(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    from run_e2 import influence_recompute_gpu_h
    rows = [{"task_id": str(i), "cost_group": "shared", "datastore_gpu_hours": 3.,
             "query_gpu_hours": .5, "gpu_hours": 3.5} for i in range(2)]
    assert influence_recompute_gpu_h(rows) == 4.
    assert influence_recompute_gpu_h(rows + rows) == 4.
    legacy = [{"task_id": str(i), "cost_group": "shared", "gpu_hours": 4.} for i in range(2)]
    assert influence_recompute_gpu_h(legacy) == 4.
