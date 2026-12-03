"""JSONL record boundaries and source-independent warm-anchor sampling."""
import json

import pytest

from pcu_select.data import JsonlPool
from pcu_select.data.paper_pool import PAPER_SOURCES
from pcu_select.data.prepare import prepare_jsonl
from pcu_select.pipeline.offline import _warm_anchor_slice
from pcu_select.types import Sample


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
@pytest.mark.parametrize("task", ["pool", "mmlu"])
def test_jsonl_preserves_unicode_inside_one_physical_record(tmp_path, separator, task):
    row = ({"instruction": "before" + separator + "after", "output": "answer"} if task == "pool"
           else {"question": "before" + separator + "after", "choices": ["a", "b", "c", "d"], "answer": 0})
    source, destination = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    prepare_jsonl(source, destination, task)
    pool = JsonlPool.from_jsonl(destination)
    assert len(pool) == 1
    assert "before" + separator + "after" in next(iter(pool)).instruction


def test_failed_jsonl_normalization_preserves_previous_destination(tmp_path):
    source, destination = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    source.write_text('{"instruction":"valid","output":"answer"}\n{"broken":\n')
    destination.write_text("previous result\n")
    with pytest.raises(json.JSONDecodeError):
        prepare_jsonl(source, destination, "pool")
    assert destination.read_text() == "previous result\n"
    assert not destination.with_suffix(".jsonl.tmp").exists()


def test_evaluation_retains_duplicate_text_as_distinct_records(tmp_path):
    row = {"question": "Repeated benchmark item", "choices": ["a", "b", "c", "d"], "answer": 0}
    source, destination = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    source.write_text((json.dumps(row) + "\n") * 2)
    prepare_jsonl(source, destination, "mmlu", identity="record")
    with pytest.raises(ValueError, match="duplicate sample_id"):
        JsonlPool.from_jsonl(destination)
    first = list(JsonlPool.from_jsonl(destination, identity="record"))
    second = list(JsonlPool.from_jsonl(destination, identity="record"))
    assert len(first) == 2
    assert first[0].instruction == first[1].instruction
    assert first[0].sample_id != first[1].sample_id
    assert first == second


def test_warm_anchor_first_steps_cover_source_ordered_pool():
    samples = [Sample(str(i), "prompt", "answer", source=source)
               for source, (_, _, quota) in PAPER_SOURCES.items()
               for i in range(quota)]
    # Iteration and length are the only pool capabilities needed by the sampler.
    chosen = _warm_anchor_slice(samples, 1000, 0)
    assert len(chosen) == 1000
    assert len({id(sample) for sample in chosen}) == 1000
    assert chosen == _warm_anchor_slice(samples, 1000, 0)
    assert chosen != _warm_anchor_slice(samples, 1000, 1)
    assert {sample.source for sample in chosen[:200]} == set(PAPER_SOURCES)
    assert 60 < sum(sample.source == "flan" for sample in chosen[:200]) < 120


def test_warm_anchor_keeps_all_members_for_small_pool():
    samples = [Sample(str(i), "prompt", "answer") for i in range(8)]
    chosen = _warm_anchor_slice(JsonlPool(samples), 1000, 0)
    assert sorted(sample.sample_id for sample in chosen) == [str(i) for i in range(8)]
    assert chosen != samples
