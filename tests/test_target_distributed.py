"""Target adaptation follows the paper's global batch and device allocation."""
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from pcu_select.eval.target_train import TargetTrainConfig, _epoch_order, load_backbone, train_and_eval
from pcu_select.experiments import resolve_peft
from pcu_select.pipeline.smoke import make_smoke_request
from pcu_select.types import Sample, ValidationSketch


def test_length_buckets_shuffle_full_epochs_without_dropping_examples():
    lengths = np.arange(101) * 7 % 101
    first = _epoch_order(lengths, np.random.default_rng(0), 4, length_bucketing=True)
    second = _epoch_order(lengths, np.random.default_rng(1), 4, length_bucketing=True)
    assert sorted(first) == sorted(second) == list(range(101))
    assert not np.array_equal(first, second)
    # All full buckets have adjacent lengths; the short last bucket is retained.
    chunks = np.split(first, np.flatnonzero(np.abs(np.diff(lengths[first])) > 3) + 1)
    assert all(np.ptp(lengths[chunk]) <= 7 for chunk in chunks)


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("name", ["LN", "PRE-l16", "PT-l32"])
def test_ddp_matches_global_batch_and_restores_parent_backbone(tmp_path, monkeypatch, name):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(1)
    checkpoint = make_smoke_request(tmp_path / "fixtures")["model"]
    peft = resolve_peft(name, checkpoint)
    samples = [Sample(str(i), f"What is {i} plus 1 ?", f"#### {i + 1}") for i in range(5)]
    evaluation = ValidationSketch("t", [Sample("e", "What is 8 plus 3 ?", "#### 11")], 0)
    cfg = TargetTrainConfig(backbone_model=checkpoint, device="cpu", dtype="float32",
                            max_len=64, max_steps=2, batch_size=4, length_bucketing=False,
                            gradient_checkpointing=True, output_dir=tmp_path / "single")
    # The evaluator intentionally closes over local state: it stays in the parent,
    # so custom metric factories do not need to be pickleable for distributed runs.
    expected = 7.0
    def metric(model, tok):
        return "test_metric", expected
    single = train_and_eval(samples=samples, peft=peft, eval_set=evaluation,
                            cfg=cfg, task_metric=metric)
    backbone, tokenizer = load_backbone(checkpoint, device="cpu")
    original = {name: value.clone() for name, value in backbone.state_dict().items()}
    distributed = train_and_eval(samples=samples, peft=peft, eval_set=evaluation,
        cfg=replace(cfg, batch_size=2, world_size=2, output_dir=tmp_path / "ddp"),
        model=backbone, tokenizer=tokenizer, task_metric=metric)
    assert distributed.metric == expected
    assert distributed.eval_loss == pytest.approx(single.eval_loss, abs=1e-6)
    if name == "LN":
        a = torch.load(tmp_path / "single/adapter.pt", weights_only=True)
        b = torch.load(tmp_path / "ddp/adapter.pt", weights_only=True)
    else:
        from safetensors.torch import load_file

        a = load_file(tmp_path / "single/adapter_model.safetensors")
        b = load_file(tmp_path / "ddp/adapter_model.safetensors")
    assert a.keys() == b.keys()
    assert all(torch.allclose(a[key], b[key], atol=1e-6) for key in a)
    assert all(torch.equal(original[key], value) for key, value in backbone.state_dict().items())
    saved = json.loads((tmp_path / "ddp/training.json").read_text())
    assert saved["effective_batch_size"] == 4 and saved["examples_seen"] == 8
    assert distributed.extra["train_world_size"] == 2
    assert distributed.extra["target_train_eval_gpu_hours"] == 0


def test_unavailable_distributed_devices_fail_before_spawn(monkeypatch):
    from pcu_select.eval.target_train import _distributed_train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="world_size=8"):
        _distributed_train([], None, TargetTrainConfig(world_size=8), None)


@pytest.mark.parametrize("name", ["PRE-l16", "PT-l32", "AD-b64"])
def test_checkpointed_training_covers_heldout_prompt_and_adapter_families(tmp_path, name):
    torch.set_num_threads(1)
    checkpoint = make_smoke_request(tmp_path / "fixtures")["model"]
    sample = Sample("x", "What is 1 plus 2 ?", "#### 3")
    result = train_and_eval(samples=[sample], peft=resolve_peft(name, checkpoint),
        eval_set=ValidationSketch("t", [sample], 0),
        cfg=TargetTrainConfig(backbone_model=checkpoint, device="cpu", max_len=64,
                              max_steps=1, batch_size=1, gradient_checkpointing=True),
        task_metric=lambda model, tok: 1.0)
    assert np.isfinite(result.eval_loss)
