"""Read-only per-example metric and record validation."""
from __future__ import annotations

import json

import numpy as np
import pytest

from pcu_select.experiments import prediction_validation as m
from pcu_select.types import Sample


def sample(index, response, instruction="Question", meta=None):
    return Sample(sample_id=f"s{index}", instruction=instruction, response=response, meta=meta or {})


def write_records(path, rows):
    for row in rows:
        row.update(response_token_probability=.25, response_lm_loss=float(-np.log(.25)))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("task,answers,predictions", [
    ("gsm8k", ["#### 10", "#### -2"], ["Answer: 10", "Answer: 0"]),
    ("mmlu", ["A", "D"], ["A", "B"]),
    ("tydiqa", ["red fox", "blue sky"], ["red fox", "green tree"]),
])
def test_discrete_predictions_score_against_reference(tmp_path, task, answers, predictions):
    samples = [sample(i, answer) for i, answer in enumerate(answers)]
    if task == "tydiqa":
        for item in samples:
            item.language = "arabic"
    rows = [m.prediction_row(task, item, prediction) for item, prediction in zip(samples, predictions)]
    path = tmp_path / "predictions.jsonl"
    write_records(path, rows)
    before = path.read_bytes()
    checked = m.verify_predictions(task, samples, path)
    assert checked["metric"] == 50.
    assert checked["eval_loss"] == pytest.approx(-np.log(.25))
    assert path.read_bytes() == before
    rows[0]["score"] = 0
    write_records(path, rows)
    with pytest.raises(ValueError, match="per-example score"):
        m.verify_predictions(task, samples, path)


def test_tydi_recomputation_uses_non_english_language_macro_average(tmp_path):
    samples = [Sample("ar", "Q", "answer", language="arabic")]
    samples += [Sample(f"bn{i}", "Q", "answer", language="bengali") for i in range(9)]
    samples += [Sample(f"en{i}", "Q", "answer", language="english") for i in range(10)]
    rows = [m.prediction_row("tydiqa", item, "wrong" if item.language == "bengali" else "answer")
            for item in samples]
    path = tmp_path / "predictions.jsonl"
    write_records(path, rows)
    report = m.verify_predictions("tydiqa", samples, path)
    assert report["metric"] == 50.
    assert report["language_f1"] == {"arabic": 100., "bengali": 0., "english": 100.}


def test_humaneval_validates_flags_without_claiming_execution(tmp_path):
    samples = [sample(0, "    return 1\n", "def answer():\n")]
    rows = [{"sample_id": "s0", "prompt": samples[0].instruction,
             "completions": ["    return 2 - 1\n"] * 20,
             "passed": [True] * 7 + [False] * 13, "n": 20, "temperature": .2, "score": .35}]
    path = tmp_path / "predictions.jsonl"
    write_records(path, rows)
    checked = m.verify_predictions("humaneval", samples, path)
    assert checked["passed_completions"] == 7 and checked["completions"] == 20
    assert checked["metric"] == 35.
    assert checked["code_execution"] == "not_verified"
    assert checked["passed_source"] == "recorded_flags"
    rows[0]["passed"][0] = 1
    write_records(path, rows)
    with pytest.raises(ValueError, match="completion contract"):
        m.verify_predictions("humaneval", samples, path)


@pytest.mark.parametrize("mutation", ["nan_score", "count", "loss"])
def test_prediction_verifier_rejects_invalid_records(tmp_path, mutation):
    samples = [sample(0, "A")]
    rows = [m.prediction_row("mmlu", samples[0], "A")]
    path = tmp_path / "predictions.jsonl"
    write_records(path, rows)
    if mutation == "nan_score":
        rows[0]["score"] = float("nan")
    elif mutation == "loss":
        rows[0]["response_lm_loss"] += 1
    else:
        rows.append(rows[0].copy())
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        m.verify_predictions("mmlu", samples, path)
