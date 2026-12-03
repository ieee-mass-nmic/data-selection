"""Complete benchmark prompts are found in long wrappers and response demonstrations."""
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "benchmark_overlap", Path(__file__).resolve().parents[1] / "scripts/check_benchmark_overlap.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)
PROMPT = "A market sells twelve apples every morning and sells five more apples in the evening how many apples are sold daily"


def indexed(prompt=PROMPT):
    index = module.BenchmarkPromptIndex()
    index.add({"instruction": prompt, "response": "17"}, task="gsm8k", index=0)
    return index


@pytest.mark.parametrize("field", ["instruction", "response"])
def test_full_prompt_in_long_wrapper_or_answer_is_found(field):
    row = {"instruction": "Different instruction", "response": "Different response"}
    row[field] = "padding " * 2000 + PROMPT + " trailing example " * 2000
    found = indexed().matches(row)
    assert len(found) == 1
    assert found[0]["reason"] == "prompt_containment" and found[0]["field"] == field


def test_match_across_instruction_response_boundary_and_unicode_normalization():
    words = PROMPT.split()
    row = {"instruction": "Wrapper " + " ".join(words[:10]),
           "response": " ".join(words[10:]).upper() + "! More context."}
    assert indexed().matches(row)[0]["field"] == "instruction_response_boundary"
    assert indexed("What is Ａ plus Ｂ?").matches({"instruction": "what is a PLUS b", "response": "value"})


def test_short_prompts_require_complete_instruction_equality():
    index = indexed("What is two plus two?")
    assert index.matches({"instruction": "what IS TWO plus two!", "response": "4"})
    assert not index.matches({"instruction": "Wrapper what is two plus two?", "response": "4"})
    assert not index.matches({"instruction": "Answer the example", "response": "What is two plus two? 4"})


def test_duplicate_benchmark_identities_are_all_reported():
    index = indexed()
    index.add({"instruction": PROMPT, "response": "same"}, task="gsm8k", index=1)
    index.add({"instruction": PROMPT, "response": "same"}, task="mmlu", index=0)
    matches = index.matches({"instruction": PROMPT, "response": "17"})
    assert {(row["task"], row["benchmark_index"]) for row in matches} == {
        ("gsm8k", 0), ("gsm8k", 1), ("mmlu", 0)}


def test_shared_prefix_does_not_match_an_incomplete_or_changed_full_prompt():
    words = PROMPT.split()
    assert not indexed().matches({"instruction": " ".join(words[:13]) + " unrelated ending", "response": "0"})
    assert not indexed().matches({"instruction": " ".join(words[:-1]), "response": "different"})


def test_scan_binds_every_input_and_match_text_without_mutating_data(tmp_path):
    (tmp_path / "eval").mkdir()
    for task in module.PAPER_TASKS:
        (tmp_path / "eval" / f"{task}.jsonl").write_text(json.dumps({
            "instruction": PROMPT if task == "gsm8k" else f"A unique {task} prompt", "response": "17"}) + "\n")
    row = {"sample_id": "candidate", "source": "flan", "instruction": "Read this example",
           "response": "Example: " + PROMPT + " Answer: 17"}
    (tmp_path / "pool.jsonl").write_text(json.dumps(row) + "\n")
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    report = module.scan(tmp_path)
    assert report["pool_rows"] == 1 and report["benchmark_rows"] == 4
    assert report["semantic_exclusion_ids"] == ["candidate"]
    match = report["overlaps"][0]
    assert match["candidate_response_sha256"] == module.text_sha256(row["response"])
    assert match["benchmark_instruction_sha256"] == module.text_sha256(PROMPT)
    assert set(report["data_sha256"]) == {"pool.jsonl", *(f"eval/{task}.jsonl" for task in module.PAPER_TASKS)}
    assert before == {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
