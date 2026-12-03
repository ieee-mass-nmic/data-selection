"""Pool revisions retain source identity, strict strata, and input history."""
import json
from pathlib import Path

import pytest

from pcu_select.data.paper_pool import prepare_paper_data
from pcu_select.data.provenance import sha256_file
from pcu_select.data.refill import ExactJaccardIndex, _jaccard_duplicate, refill_snapshot, reject_near_pool
from pcu_select.data import refill
from pcu_select.pipeline.data import validate_snapshot
from test_paper_pool import make_fixture


def test_lossless_prefix_filter_matches_exhaustive_jaccard(tmp_path):
    originals = [{"instruction": " ".join(f"word{i}" for i in range(30)), "response": "answer"},
                 {"instruction": "alpha beta gamma", "response": "delta"}]
    candidates = [
        {"instruction": originals[0]["instruction"] + " final", "response": "answer"},
        {"instruction": "unrelated fresh vocabulary", "response": "new"},
        originals[1],
        {"instruction": "different", "response": "answer", "meta": {"test": originals[0]["instruction"] + " answer"}},
    ]
    retained = tmp_path / "retained.jsonl"
    retained.write_text("".join(json.dumps(row) + "\n" for row in originals))
    expected = {i for i, row in enumerate(candidates) if any(_jaccard_duplicate(row, old) for old in originals)}
    assert reject_near_pool(candidates, retained) == expected


def test_disk_prefix_index_matches_exhaustive_jaccard(tmp_path):
    original = {"instruction": " ".join(f"word{i}" for i in range(30)), "response": "answer"}
    rows = [original,
            {"instruction": "unrelated fresh vocabulary", "response": "new"},
            {"instruction": original["instruction"] + " final", "response": "answer"},
            {"instruction": "different", "response": "new", "meta": {"test": original["instruction"] + " answer"}},
            {"instruction": "", "response": ""}]
    index = ExactJaccardIndex(tmp_path / "index.sqlite")
    try:
        previous = []
        for row in rows:
            assert index.matches(row) == any(_jaccard_duplicate(row, old) for old in previous)
            index.add(row)
            previous.append(row)
    finally:
        index.close()


def prepare(tmp_path, *, flan_quota=2):
    manifest = make_fixture(tmp_path / "exports")
    config = json.loads(manifest.read_text())
    config["sources"]["flan"]["quota"] = flan_quota
    manifest.write_text(json.dumps(config))
    source = tmp_path / "original"
    prepare_paper_data(manifest, source)
    return source, manifest


def test_refill_preserves_strata_upstream_ids_and_original_preparation(tmp_path):
    source, manifest = prepare(tmp_path)
    before = {p.relative_to(source): sha256_file(p) for p in source.rglob("*") if p.is_file()}
    old = json.loads((source / "provenance.json").read_text())
    rows = [json.loads(line) for line in (source / "pool.jsonl").read_text().splitlines()]
    removed = next(row for row in rows if row["source"] == "flan")
    destination = tmp_path / "revised"
    report = refill_snapshot(source, destination, manifest, [removed["sample_id"]], strict_paper=False)
    revised = json.loads((destination / "provenance.json").read_text())
    assert report["removed"] == report["added"] == 1
    assert revised["paper_protocol"] == old["paper_protocol"]
    assert revised["sources"] == old["sources"]
    assert revised["benchmark_neighbor_audit"]["status"] == "pending"
    assert before == {p.relative_to(source): sha256_file(p) for p in source.rglob("*") if p.is_file()}
    new_rows = [json.loads(line) for line in (destination / "pool.jsonl").read_text().splitlines()]
    old_ids = {row["sample_id"] for row in rows}
    added = next(row for row in new_rows if row["sample_id"] not in old_ids)
    assert added["source"] == removed["source"]
    assert added["meta"]["stratum"] == removed["meta"]["stratum"]
    assert added["meta"]["source_id"] != removed["meta"]["source_id"]
    assert added["meta"]["revision"] == removed["meta"]["revision"]
    mapping = json.loads((destination / "replacement_map.json").read_text())
    assert mapping["old_pool_sha256"] == old["pool_sha256"]
    assert mapping["new_pool_sha256"] == revised["pool_sha256"]
    assert mapping["replacements"] == [{"old_sample_id": removed["sample_id"],
        "new_sample_id": added["sample_id"], "source": removed["source"],
        "stratum": removed["meta"]["stratum"]}]
    assert revised["revisions"][-1]["replacement_map_sha256"] == sha256_file(destination / "replacement_map.json")
    validate_snapshot(destination, destination / "protocol_manifest.json", require_review=False)


def test_exhausted_stratum_does_not_publish_or_cross_fill(tmp_path):
    source, manifest = prepare(tmp_path, flan_quota=12)
    row = next(json.loads(line) for line in (source / "pool.jsonl").read_text().splitlines()
               if json.loads(line)["source"] == "flan")
    with pytest.raises(ValueError, match="same-stratum refill exhausted"):
        refill_snapshot(source, tmp_path / "revised", manifest, [row["sample_id"]], strict_paper=False)
    assert not (tmp_path / "revised").exists()


def test_changed_raw_source_cannot_be_rebound_as_the_same_input(tmp_path):
    source, manifest = prepare(tmp_path)
    config = json.loads(manifest.read_text())
    raw = Path(config["sources"]["flan"]["path"])
    raw.write_text(raw.read_text() + "\n")
    with pytest.raises(ValueError, match="raw source input fingerprints changed"):
        refill_snapshot(source, tmp_path / "revised", manifest, [], strict_paper=False)


def test_refill_cannot_reintroduce_normalized_excluded_content(tmp_path, monkeypatch):
    source, manifest = prepare(tmp_path)
    removed = next(json.loads(line) for line in (source / "pool.jsonl").read_text().splitlines()
                   if json.loads(line)["source"] == "flan")
    original_records = refill._source_records

    def records(name, *args):
        if name == "flan":
            candidate = {**removed, "response": removed["response"].upper()}
            yield candidate
        yield from original_records(name, *args)

    monkeypatch.setattr(refill, "_source_records", records)
    destination = tmp_path / "revised"
    refill_snapshot(source, destination, manifest, [removed["sample_id"]], strict_paper=False)
    revision = json.loads((destination / "provenance.json").read_text())["revisions"][-1]
    assert revision["rejected"]["flan:pool:exact_or_normalized"] >= 1
    assert all(row["sample_id"] != refill._identity({**removed, "response": removed["response"].upper()})
               for row in revision["added"])


def test_bounded_refill_preserves_choices_and_cleans_scratch_index(tmp_path):
    source, manifest = prepare(tmp_path)
    ids = [json.loads(line)["sample_id"] for line in (source / "pool.jsonl").read_text().splitlines()
           if json.loads(line)["source"] == "flan"]
    small, large = tmp_path / "small", tmp_path / "large"
    refill_snapshot(source, small, manifest, ids, strict_paper=False,
                    max_candidate_batch=1, max_candidate_bytes=1)
    refill_snapshot(source, large, manifest, ids, strict_paper=False)
    assert (small / "pool.jsonl").read_bytes() == (large / "pool.jsonl").read_bytes()
    stats = json.loads((small / "provenance.json").read_text())["revisions"][-1]["candidate_batches"]
    assert stats["largest_rows"] == 1 and stats["count"] >= 2
    assert not list(small.glob("*.sqlite*"))


def test_refill_rejects_complete_benchmark_inside_long_wrapper(tmp_path, monkeypatch):
    manifest = make_fixture(tmp_path / "exports")
    config = json.loads(manifest.read_text())
    prompt = "A market sells twelve apples every morning and five more every evening how many apples are sold daily"
    Path(config["tasks"]["gsm8k"]["eval"]["path"]).write_text(json.dumps({
        "instruction": prompt, "response": "17"}) + "\n")
    source = tmp_path / "original"
    prepare_paper_data(manifest, source)
    removed = next(json.loads(line) for line in (source / "pool.jsonl").read_text().splitlines()
                   if json.loads(line)["source"] == "flan")
    original_records = refill._source_records

    def records(name, *args):
        if name == "flan":
            yield {**removed, "instruction": " ".join(f"padding{i}" for i in range(300)) + " " + prompt,
                   "response": "another answer", "meta": {**removed["meta"], "source_id": "injected"}}
        yield from original_records(name, *args)

    monkeypatch.setattr(refill, "_source_records", records)
    destination = tmp_path / "revised"
    refill_snapshot(source, destination, manifest, [removed["sample_id"]], strict_paper=False)
    revision = json.loads((destination / "provenance.json").read_text())["revisions"][-1]
    assert revision["rejected"]["flan:eval:prompt_containment"] >= 1
