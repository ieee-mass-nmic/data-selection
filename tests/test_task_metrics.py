from decimal import Decimal
import json
from types import SimpleNamespace
import subprocess
import sys

import pytest
import torch

from pcu_select.data import JsonlPool, build_sketch, save_sketch, load_sketch
from pcu_select.data.prepare import prepare_jsonl, normalize_record
from pcu_select.eval.task_metrics import numeric_answer, token_f1, execute_humaneval, BuiltinTaskMetric
from pcu_select.eval import code_execution
from pcu_select.types import Sample, ValidationSketch


@pytest.mark.parametrize("text,expected", [
    ("2 + 3 = 5. #### 5", Decimal(5)), ("$1,250.00", Decimal(1250)),
    ("answer: -0.25", Decimal("-0.25")), ("no answer", None),
])
def test_gsm8k_numeric_extraction(text, expected):
    assert numeric_answer(text) == expected


def test_f1_matches_squad11_normalization_and_duplicates():
    assert token_f1("北京。", "北京") == 0
    assert token_f1("The red-fox", "redfox") == 1
    assert token_f1("a", "a") == 0
    assert token_f1("cat cat dog", "cat dog") == 0.8
    assert token_f1("", "hello") == 0


def test_raw_metadata_survives_pool_and_sketch_roundtrip(tmp_path):
    raw = {"prompt": "def f(x):\n", "canonical_solution": "    return x\n",
           "test": "def check(f): assert f(1) == 1", "entry_point": "f"}
    source, out = tmp_path / "raw.jsonl", tmp_path / "normalized.jsonl"
    source.write_text(json.dumps(raw) + "\n")
    prepare_jsonl(source, out, "humaneval")
    samples = list(JsonlPool.from_jsonl(out))
    sketch = build_sketch(samples, task_name="humaneval", n=1)
    save_sketch(sketch, tmp_path / "sketch.json")
    restored = load_sketch(tmp_path / "sketch.json")
    assert restored.samples[0].meta == {"test": raw["test"], "entry_point": "f"}
    changed = build_sketch([Sample("different", "def g():", "pass")], task_name="humaneval", n=1)
    assert changed.task_id != sketch.task_id


def test_mmlu_and_tydi_raw_conversion():
    row = normalize_record({"question": "Q?", "choices": ["a", "b", "c", "d"], "answer": 2}, "mmlu")
    assert row["response"] == "C" and "D. d" in row["instruction"]
    row = normalize_record({"question": "Q?", "context": "ctx", "answers": {"text": ["a", "b"]}}, "tydiqa")
    assert row["meta"]["answers"] == ["a", "b"]


def test_tydi_native_id_and_language_survive_normalization(tmp_path):
    source, output = tmp_path / "source.jsonl", tmp_path / "eval.jsonl"
    source.write_text(json.dumps({"id": "arabic-123", "question": "Q?", "context": "ctx",
                                  "answers": {"text": ["answer"]}}) + "\n")
    prepare_jsonl(source, output, "tydiqa", identity="record")
    item = list(JsonlPool.from_jsonl(output, identity="record"))[0]
    assert item.language == "arabic" and item.meta["native_id"] == "arabic-123"


def test_humaneval_uses_restricted_container_and_cleans_up(monkeypatch):
    calls = []
    real_run = subprocess.run
    def run(command, **kwargs):
        calls.append((command, kwargs))
        if command[1] == "run":
            return real_run([sys.executable, "-I", "-S", "-"], **kwargs)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", run)
    assert execute_humaneval("assert True", image="python:3.11-slim", timeout=2)
    command = calls[0][0]
    assert "--network=none" in command and "--read-only" in command
    assert "--cap-drop=ALL" in command and "--user=65534:65534" in command
    assert calls[-1][0][:3] == ["docker", "rm", "-f"]


@pytest.mark.parametrize("returncode,status", [(0, "passed"), (1, "failed"), (125, "runtime_error")])
def test_humaneval_retains_process_output_and_distinguishes_runtime_failure(monkeypatch, returncode, status):
    real_run = subprocess.run
    def run(command, **kwargs):
        if command[1] == "run":
            if returncode == 0:
                return real_run([sys.executable, "-I", "-S", "-"], **kwargs)
            kwargs["stdout"].write("test output\n")
            kwargs["stderr"].write("traceback or runtime detail\n")
            return SimpleNamespace(returncode=returncode)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", run)
    program = "import sys\nprint('test output')\nprint('traceback or runtime detail', file=sys.stderr)"
    record = code_execution.execute_humaneval_result(program, image="sha256:local", timeout=2)
    assert record["status"] == status and record["passed"] == (returncode == 0)
    assert record["returncode"] == returncode
    assert record["stdout"] == "test output\n"
    assert record["stderr"] == "traceback or runtime detail\n"
    assert record["program"] == program and record["image"] == "sha256:local"
    assert record["elapsed_sec"] >= 0


@pytest.mark.parametrize("completion,passed", [
    ("    return 0\n", False),
    ("    return 0\nimport sys; sys.exit(0)\n", False),
    ("    return 0\nimport os; os._exit(0)\n", False),
    ("    return 42\n", True),
])
def test_humaneval_requires_test_completion(monkeypatch, completion, passed):
    real_run = subprocess.run
    def run(command, **kwargs):
        if command[1] == "run":
            # Only these fixed test programs run locally; production uses Docker.
            return real_run([sys.executable, "-I", "-S", "-"], **kwargs)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", run)
    program = code_execution.humaneval_program("def answer():\n", completion,
                                               "def check(f): assert f() == 42", "answer")
    result = code_execution.execute_humaneval_result(program, image="local", timeout=2)
    assert result["passed"] is passed
    assert result["test_completed"] is passed


def test_humaneval_zero_exit_without_marker_fails(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    result = code_execution.execute_humaneval_result("assert True", image="local", timeout=2)
    assert result["status"] == "failed" and not result["test_completed"]


def test_humaneval_timeout_retains_partial_logs(monkeypatch):
    def run(command, **kwargs):
        if command[1] == "run":
            kwargs["stdout"].write("before timeout\n")
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", run)
    record = code_execution.execute_humaneval_result("while True: pass", image="local", timeout=2)
    assert record["status"] == "timeout" and record["passed"] is False
    assert record["returncode"] is None and record["stdout"] == "before timeout\n"


def test_bad_reference_fails_before_training():
    metric = BuiltinTaskMetric("gsm8k", ValidationSketch("t", [Sample("x", "q", "no number")], 0))
    with pytest.raises(ValueError, match="numeric answer"):
        metric.validate()


@pytest.mark.parametrize("references", [[], "answer", [None]])
def test_tydi_invalid_reference_list_fails_before_training(references):
    metric = BuiltinTaskMetric("tydiqa", ValidationSketch("t", [
        Sample("x", "q", "answer", meta={"answers": references})], 0))
    with pytest.raises(ValueError, match="reference answers"):
        metric.validate()


def test_gsm8k_greedy_cot_prompt_is_used_and_recorded():
    prompts, generations = [], []

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, text, **kwargs):
            prompts.append(text)
            return {"input_ids": [2, 3]}

        def decode(self, tokens, **kwargs):
            return "2 + 3 = 5. #### 5"

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.config = SimpleNamespace(max_position_embeddings=128)

        def generate(self, **kwargs):
            generations.append(kwargs)
            return torch.tensor([[2, 3, 4]])

    sketch = ValidationSketch("t", [Sample("x", "What is 2 plus 3?", "#### 5")], 0)
    metric = BuiltinTaskMetric("gsm8k", sketch, max_new_tokens=16, max_len=64)
    assert metric(Model(), Tokenizer()) == ("exact_match", 100.0)
    assert prompts == ["What is 2 plus 3?\nLet's think step by step.\n"]
    assert generations[0]["do_sample"] is False
    assert metric.predictions[0]["prompt"] == prompts[0]


def test_tydi_builtin_scores_language_macro_and_keeps_references():
    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 1
        def __call__(self, text, **kwargs):
            return {"input_ids": [2, 3]}
        def decode(self, tokens, **kwargs):
            return "answer"

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.config = SimpleNamespace(max_position_embeddings=128)
        def generate(self, **kwargs):
            return torch.tensor([[2, 3, 4]])

    samples = [Sample("ar", "q", "answer", language="arabic", meta={"native_id": "arabic-1"})]
    samples += [Sample(f"bn{i}", "q", "wrong", language="bengali") for i in range(9)]
    samples += [Sample(f"en{i}", "q", "answer", language="english") for i in range(10)]
    metric = BuiltinTaskMetric("tydiqa", ValidationSketch("t", samples, 0), max_new_tokens=16)
    assert metric(Model(), Tokenizer()) == ("f1", 50.)
    assert metric.predictions[0]["native_id"] == "arabic-1"
    assert metric.predictions[0]["references"] == ["answer"]
