"""Paper-specific evaluation, update-batch and RMSNorm contracts."""
import json

import pytest
import torch

from pcu_select.eval.target_train import TargetTrainConfig, train_and_eval, load_backbone
from pcu_select.eval.task_metrics import BuiltinTaskMetric
from pcu_select.experiments import resolve_model, resolve_peft
from pcu_select.hi_fidelity.native_peft import attach_peft
from pcu_select.pipeline.smoke import make_smoke_request
from pcu_select.types import Sample, ValidationSketch


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    torch.set_num_threads(1)
    return make_smoke_request(tmp_path_factory.mktemp("protocol"))["model"]


def test_local_model_and_ln_scales_restore_exactly(tiny_checkpoint):
    assert resolve_model(tiny_checkpoint).n_layers == 2
    model, tok = load_backbone(tiny_checkpoint, device="cpu")
    for param in model.parameters():
        param.requires_grad_(False)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    peft = resolve_peft("LN", tiny_checkpoint)
    handle = attach_peft(model, peft)
    assert len(handle.parameters()) == 4
    assert handle.num_trainable() == 2 * 2 * 32
    assert all("model.norm" not in key for key in handle.state_dict())
    inputs = tok("What is 1 plus 2 ?", return_tensors="pt")
    loss = model(input_ids=inputs.input_ids).logits.square().mean()
    loss.backward()
    torch.optim.SGD(handle.parameters(), lr=1).step()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in handle.parameters())
    handle.remove()
    assert all(torch.equal(state[k], value) for k, value in model.state_dict().items())


def test_accumulated_batch_and_checkpointing_execute(tiny_checkpoint, tmp_path):
    samples = [Sample(str(i), f"What is {i} plus 1 ?", f"#### {i + 1}") for i in range(3)]
    evaluation = ValidationSketch("t", [Sample("e", "What is 8 plus 3 ?", "#### 11")], 0)
    result = train_and_eval(samples=samples, peft=resolve_peft("LN", tiny_checkpoint),
        eval_set=evaluation, cfg=TargetTrainConfig(backbone_model=tiny_checkpoint, device="cpu",
        max_len=64, max_steps=2, batch_size=2, gradient_accumulation_steps=3,
        gradient_checkpointing=True, output_dir=tmp_path),
        task_metric=BuiltinTaskMetric("gsm8k", evaluation, max_new_tokens=4, max_len=64))
    assert 0 <= result.metric <= 100
    saved = json.loads((tmp_path / "training.json").read_text())
    assert saved["effective_batch_size"] == 6 and saved["examples_seen"] == 12


def test_humaneval_samples_twenty_real_completions(tiny_checkpoint, monkeypatch):
    from pcu_select.eval import task_metrics
    model, tok = load_backbone(tiny_checkpoint, device="cpu")
    item = Sample("e", "What is 2 plus 3 ?", "5", meta={
        "test": "def check(f): pass", "entry_point": "f"})
    metric = BuiltinTaskMetric("humaneval", ValidationSketch("t", [item], 0),
                               max_new_tokens=2, max_len=32)
    monkeypatch.setattr(task_metrics, "inspect_code_image", lambda image: {
        "runtime": "docker", "requested_image": image, "image_id": "local-image"})
    calls = []
    def isolated_executor(code, **kwargs):
        calls.append(code)
        passed = len(calls) % 2 == 0
        return {"status": "passed" if passed else "failed", "passed": passed,
                "returncode": 0 if passed else 1, "stdout": "", "stderr": "",
                "program": code, "image": kwargs["image"]}
    monkeypatch.setattr(task_metrics, "execute_humaneval_result", isolated_executor)
    name, value = metric(model, tok)
    assert name == "pass@1" and value == 50
    assert len(calls) == 20 and metric.predictions[0]["n"] == 20
    assert len(metric.predictions[0]["completions"]) == 20
