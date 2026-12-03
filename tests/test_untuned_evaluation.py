"""Untuned evaluation calls the shared metric without a training step."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


SPEC = importlib.util.spec_from_file_location(
    "evaluate_untuned", Path(__file__).resolve().parents[1] / "scripts/evaluate_untuned.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_untuned_cli_retains_predictions_and_pinned_revision(tmp_path, monkeypatch):
    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 1
        def __call__(self, text, **kwargs):
            return {"input_ids": [2, 3]}
        def decode(self, tokens, **kwargs):
            return "#### 42"

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.config = SimpleNamespace(max_position_embeddings=128)
        def generate(self, **kwargs):
            return torch.tensor([[2, 3, 4]])

    loaded = []
    def load(model, **kwargs):
        loaded.append((model, kwargs))
        return Model(), Tokenizer()
    monkeypatch.setattr(module, "load_backbone", load)
    data = tmp_path / "data/eval"
    data.mkdir(parents=True)
    (data / "gsm8k.jsonl").write_text(json.dumps({"instruction": "q", "response": "#### 42"}) + "\n")
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["evaluate_untuned.py", "--model", "org/model",
        "--model-revision", "a" * 40, "--data-dir", str(data.parent), "--tasks", "gsm8k",
        "--device", "cpu", "--max-new-tokens", "16", "--output-dir", str(output)])
    module.main()
    assert loaded[0][0] == "org/model" and loaded[0][1]["revision"] == "a" * 40
    result = json.loads((output / "results.jsonl").read_text())
    assert result["method"] == "untuned" and result["metric"] == 100.
    assert result["extra"]["training_steps"] == 0
    assert result["extra"]["model_revision"] == "a" * 40
    assert (output / "gsm8k/predictions.jsonl").exists()
    assert json.loads((output / "gsm8k/evaluation.json").read_text())["metric"] == 100.
    assert (output / "launch.json").exists()


def test_untuned_cli_rejects_mutable_model_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate_untuned.py", "--model-revision", "main",
        "--data-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        module.main()
    assert not (tmp_path / "out").exists()
