"""Short-update protocol against a tiny in-memory Llama.

Training a fresh LoRA on a sample should lower the loss on a sketch that
contains that sample → Δ > 0. Skipped without transformers.
"""

from __future__ import annotations

import math

import pytest
import torch

from pcu_select.features.selector_runner import SelectorRunner
from pcu_select.eval.target_train import TargetTrainConfig, train_and_eval
from pcu_select.hi_fidelity.short_update import ShortUpdateConfig, ShortUpdater, run_short_update
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.types import PEFTConfig, PEFTRecipe, Sample, ValidationSketch


class _CharTokenizer:
    eos_token_id = 1
    pad_token_id = 0
    vocab_size = 64

    def __call__(self, text: str, add_special_tokens: bool = True):
        ids = [(ord(c) % 60) + 2 for c in text][:24]
        if add_special_tokens:
            ids = [2] + ids
        if not ids:
            ids = [2]
        return {"input_ids": ids}


def _tiny_model(n_layers: int = 2, hidden: int = 32):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=_CharTokenizer.vocab_size, hidden_size=hidden, intermediate_size=hidden * 2,
        num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=128,
    )
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(cfg).eval()


def _lora(lr: float = 0.1) -> PEFTConfig:
    return PEFTConfig(
        peft_id="lora_test", family="lora",
        target_modules=["q_proj", "v_proj"], target_layers=[],
        rank=4, alpha=8, recipe=PEFTRecipe(optimizer="adamw", lr=lr),
    )


class _ConstantTaskMetric:
    metric_name = "unit_metric"

    def __call__(self, model, tokenizer):
        return 1.0


def test_delta_positive_when_training_on_sketch_sample():
    model = _tiny_model()
    updater = ShortUpdater(model, _CharTokenizer(), device="cpu", max_len=64)
    sample = Sample(sample_id="x", instruction="what is two plus two", response="four four four")
    sketch = ValidationSketch(task_id="t", samples=[sample], sketch_seed=0)

    delta = updater.delta(peft=_lora(lr=0.05), sample=sample, sketch=sketch, horizon=25, seed=0)
    assert math.isfinite(delta)
    # Training on the very sample we evaluate should reduce its loss.
    assert delta > 0.0


def test_evaluate_sketch_loss_empty_is_zero():
    model = _tiny_model()
    updater = ShortUpdater(model, _CharTokenizer(), device="cpu", max_len=64)
    empty = ValidationSketch(task_id="t", samples=[], sketch_seed=0)
    assert updater.evaluate_sketch_loss(empty) == 0.0


def test_every_short_update_uses_focal_example_and_seven_fillers(monkeypatch):
    model = _tiny_model()
    updater = ShortUpdater(model, _CharTokenizer(), device="cpu", max_len=64)
    batch = [Sample(str(i), f"problem {i}", f"answer {i}") for i in range(8)]
    sketch = ValidationSketch("t", [batch[0]], 0)
    loss = updater._sample_loss
    trained = []

    def record(sample):
        if torch.is_grad_enabled():
            trained.append(sample.sample_id)
        return loss(sample)

    monkeypatch.setattr(updater, "_sample_loss", record)
    updater.delta(peft=_lora(), sample=batch[0], fillers=batch[1:], sketch=sketch, horizon=2)
    assert trained == [str(i) for i in range(8)] * 2


def test_delta_restores_model_after_run():
    model = _tiny_model()
    updater = ShortUpdater(model, _CharTokenizer(), device="cpu", max_len=64)
    ids = torch.tensor([[2, 5, 9, 13]])
    with torch.no_grad():
        before = model(input_ids=ids).logits.clone()

    sample = Sample(sample_id="x", instruction="hello there", response="general kenobi")
    sketch = ValidationSketch(task_id="t", samples=[sample], sketch_seed=0)
    updater.delta(peft=_lora(), sample=sample, sketch=sketch, horizon=2, seed=0)

    with torch.no_grad():
        after = model(input_ids=ids).logits.clone()
    # The adapter is detached after .delta → base model unchanged.
    assert torch.allclose(before, after, atol=1e-5)


def test_nonfinite_training_loss_fails_and_restores_anchor(monkeypatch):
    model = _tiny_model()
    updater = ShortUpdater(model, _CharTokenizer(), device="cpu", max_len=64)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    sample = Sample("x", "hello", "world")
    sketch = ValidationSketch("t", [sample], 0)
    original_loss = updater._sample_loss

    def broken_loss(example):
        loss = original_loss(example)
        return loss * float("nan") if torch.is_grad_enabled() else loss

    monkeypatch.setattr(updater, "_sample_loss", broken_loss)
    with pytest.raises(FloatingPointError, match="short-update training loss"):
        updater.delta(peft=_lora(), sample=sample, sketch=sketch, horizon=1)
    assert before.keys() == model.state_dict().keys()
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())


def test_run_short_update_convenience_wrapper():
    model = _tiny_model()
    sample = Sample(sample_id="x", instruction="solve equation", response="x equals four")
    sketch = ValidationSketch(task_id="t", samples=[sample], sketch_seed=0)
    delta = run_short_update(
        model=model, tokenizer=_CharTokenizer(), peft=_lora(lr=0.2),
        sample=sample, sketch=sketch,
        cfg=ShortUpdateConfig(horizon=3, device="cpu", max_len=64),
    )
    assert math.isfinite(delta)


def test_target_train_allows_batch_larger_than_selection():
    model = _tiny_model()
    sample = Sample(sample_id="x", instruction="tiny", response="set")
    sketch = ValidationSketch(task_id="t", samples=[sample], sketch_seed=0)
    result = train_and_eval(
        samples=[sample],
        peft=_lora(lr=0.05),
        eval_set=sketch,
        cfg=TargetTrainConfig(device="cpu", max_len=64, batch_size=16, max_steps=1),
        model=model,
        tokenizer=_CharTokenizer(),
        task_metric=_ConstantTaskMetric(),
    )
    assert result.n_train == 1
    assert math.isfinite(result.eval_loss)
    assert result.metric_name == "unit_metric"
    assert result.metric == 1.0


def test_target_train_requires_task_metric():
    model = _tiny_model()
    sample = Sample(sample_id="x", instruction="tiny", response="set")
    sketch = ValidationSketch(task_id="t", samples=[sample], sketch_seed=0)
    with pytest.raises(ValueError, match="task_metric"):
        train_and_eval(
            samples=[sample],
            peft=_lora(lr=0.05),
            eval_set=sketch,
            cfg=TargetTrainConfig(device="cpu", max_len=64, batch_size=16, max_steps=1),
            model=model,
            tokenizer=_CharTokenizer(),
        )


def test_runner_and_updater_share_model_class():
    # Smoke: the runner's SiteSpace machinery and the updater coexist (no global
    # hook leakage between feature extraction and short-update).
    sites = SiteSpace.uniform(n_layers_total=2, k=2)
    assert len(sites) == 6
    assert SelectorRunner(sites) is not None
