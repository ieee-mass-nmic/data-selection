"""Container outcome records, their aggregation, and incomplete-run persistence."""
import json
from types import SimpleNamespace

import pytest
import torch

from pcu_select.eval import completions, task_metrics
from pcu_select.types import Sample, ValidationSketch


def example():
    return Sample("one", "def answer():\n", "    return 1\n",
                  meta={"test": "def check(f): assert f() == 1", "entry_point": "answer"})


def runtime(_image):
    return {"runtime": "docker", "requested_image": "python:3.11-slim", "image_id": "local-image"}


def test_saved_completions_are_scored_from_new_execution_results(tmp_path, monkeypatch):
    sample = example()
    source = tmp_path / "input.jsonl"
    likelihood = {"response_token_probability": .5, "response_lm_loss": 0.6931471805599453,
                  "response_token_log_probs": [-0.6931471805599453],
                  "response_token_ids": [7], "response_token_count": 1,
                  "loss_source": "model_response_log_likelihood", "loss_token_scope": "response"}
    source.write_text(json.dumps({"sample_id": sample.sample_id, "prompt": sample.instruction,
        "completions": ["    return 1\n", "    return 0\n"], "temperature": .2,
        "passed": [False, True], "score": .9, **likelihood}) + "\n")
    monkeypatch.setattr(completions, "inspect_code_image", runtime)
    def execute(code, **kwargs):
        passed = "return 1" in code
        return {"status": "passed" if passed else "failed", "passed": passed,
                "program": code, "stdout": "", "stderr": "" if passed else "AssertionError"}
    monkeypatch.setattr(completions, "execute_humaneval_result", execute)
    report = completions.evaluate_completions([sample], source, tmp_path / "output", expected_completions=2)
    record = json.loads((tmp_path / "output/predictions.jsonl").read_text())
    assert report["status"] == "complete" and report["metric"] == 50
    assert report["completions_executed"] == 2 and report["passed_completions"] == 1
    assert record["passed"] == [True, False] and record["score"] == .5
    assert "check(answer)" in record["execution_results"][1]["program"]
    assert record["execution_results"][1]["stderr"] == "AssertionError"
    assert {key: record[key] for key in likelihood} == likelihood
    from pcu_select.experiments.prediction_validation import verify_predictions
    verified = verify_predictions("humaneval", [sample], tmp_path / "output/predictions.jsonl")
    assert verified["metric"] == 50 and verified["eval_loss"] == likelihood["response_lm_loss"]


def test_missing_runtime_records_preflight_failure(tmp_path, monkeypatch):
    def unavailable(_image):
        raise RuntimeError("Docker unavailable")
    monkeypatch.setattr(completions, "inspect_code_image", unavailable)
    with pytest.raises(RuntimeError, match="Docker unavailable"):
        completions.evaluate_completions([example()], tmp_path / "input.jsonl", tmp_path / "output")
    report = json.loads((tmp_path / "output/evaluation.json").read_text())
    assert report["status"] == "failed" and report["code_execution"] == "not_started"
    assert report["completions_executed"] == 0 and "metric" not in report


def test_builtin_metric_retains_completions_and_execution_records(tmp_path, monkeypatch):
    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 1
        def __call__(self, text, **kwargs):
            return {"input_ids": [2, 3]}
        def decode(self, tokens, **kwargs):
            return "    return 1\n"

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.config = SimpleNamespace(max_position_embeddings=128)
        def generate(self, **kwargs):
            assert kwargs["temperature"] == .2 and kwargs["do_sample"]
            return torch.tensor([[2, 3, 4]])

    monkeypatch.setattr(task_metrics, "inspect_code_image", runtime)
    def execute(code, **kwargs):
        return {"status": "passed", "passed": True, "returncode": 0,
                "stdout": "", "stderr": "", "program": code, "image": kwargs["image"]}
    monkeypatch.setattr(task_metrics, "execute_humaneval_result", execute)
    metric = task_metrics.BuiltinTaskMetric("humaneval", ValidationSketch("task", [example()], 0),
                                          max_new_tokens=16, max_len=64)
    assert metric(Model(), Tokenizer()) == ("pass@1", 100.)
    metric.save_predictions(tmp_path / "predictions.jsonl")
    row = json.loads((tmp_path / "predictions.jsonl").read_text())
    assert row["n"] == len(row["execution_results"]) == len(row["completions"]) == 20
    assert row["status"] == "complete" and row["passed"] == [True] * 20
    assert row["runtime"]["image_id"] == "local-image"
