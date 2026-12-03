"""Regression checks for fixed sketches and auditable semantic decontamination."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pcu_select.data.audit import (
    SEMANTIC_MODEL, export_semantic_audit, record_semantic_review, top_neighbors,
    validate_paper_data_artifacts, semantic_pair_evidence,
)
from pcu_select.data.paper_pool import PAPER_SOURCES, PAPER_TASKS
from pcu_select.data.sketch import build_sketch
from pcu_select.types import Sample


class AuditEncoder:
    cfg = SimpleNamespace(model_name=SEMANTIC_MODEL)

    def fingerprint(self):
        return {"model_name": SEMANTIC_MODEL, "revision": "a" * 40, "max_seq_length": 512,
                "dimension": 2, "normalize_embeddings": True,
                "files_sha256": {"model.safetensors": "0" * 64}}

    def encode_batch(self, texts):
        return np.array([[1, len(text) % 7] for text in texts], dtype=np.float32)


def set_review_protocol(directory, review, *, kind="human", rules=None):
    protocol = {"schema_version": 1, "id": "test_pair_review_v1", "kind": kind,
                "machine_rules": rules or {}}
    path = directory / "audit/review_protocol.json"
    path.write_text(json.dumps(protocol))
    review["review_method"] = {"kind": kind, "protocol": protocol["id"],
        "protocol_file": path.name, "protocol_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if kind != "human":
        review["review_method"]["model"] = "test-review-model"


def fill_pair_decisions(directory, review, *, method="human_review"):
    items = {(item["task"], item["eval_id"]): item for item in
             map(json.loads, (directory / "audit/semantic_neighbors.jsonl").read_text().splitlines())}
    for decision in review["decisions"]:
        item = items[decision["task"], decision["eval_id"]]
        found = decision["overlap_candidate_ids"]
        decision["pair_decisions"] = []
        for neighbor in item["neighbors"]:
            evidence = semantic_pair_evidence(item, neighbor)
            decision["pair_decisions"].append({"sample_id": neighbor["sample_id"],
                "decision": "overlap" if neighbor["sample_id"] in found else "clear", "method": method,
                "pair_sha256": evidence["input_sha256"], "reason": "Reviewed fixture pair contents.",
                "evidence": evidence})


def test_small_eligible_split_still_uses_eleven_eleven_ten_terciles():
    samples = [Sample(str(i), "question", "x" * (i + 1)) for i in range(60)]
    sketch = build_sketch(samples, task_name="gsm8k")
    assert [sum(lo <= int(s.sample_id) < hi for s in sketch.samples)
            for lo, hi in [(0, 20), (20, 40), (40, 60)]] == [11, 11, 10]
    assert sketch == build_sketch(samples, task_name="gsm8k")
    with pytest.raises(ValueError, match="requires 32"):
        build_sketch(samples[:31], task_name="gsm8k")
    with pytest.raises(ValueError, match="length tercile 0"):
        build_sketch(samples[:32], task_name="gsm8k")


def test_cosine_neighbor_cutoff_ties_have_stable_order():
    pool = np.array([[1, 0], [10, 0], [1, 1], [0, 1]], dtype=np.float32)
    indices, scores = next(top_neighbors(pool, np.array([[2, 0]]), k=2))
    assert indices.tolist() == [0, 1]
    np.testing.assert_allclose(scores, [1, 1])


def test_semantic_review_requires_every_item_and_exact_data(tmp_path):
    rows = [{"instruction": f"question {i}", "response": f"answer {i}", "sample_id": str(i)}
            for i in range(24)]
    pool = tmp_path / "pool.jsonl"
    pool.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "eval").mkdir()
    for task in PAPER_TASKS:
        (tmp_path / "eval" / f"{task}.jsonl").write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[1]) + "\n")
    (tmp_path / "provenance.json").write_text(json.dumps({
        "pool_sha256": hashlib.sha256(pool.read_bytes()).hexdigest(),
        # The outer experiment preflight checks actual pool size; this fixture
        # isolates provenance, review completeness and content binding.
        "paper_protocol": {"strict": True, "deviations": []}, "seed": 0, "pool_rows": 300_000,
        "sources": {name: {"input": {"revision": revision}, "quota": quota}
                    for name, (_, revision, quota) in PAPER_SOURCES.items()},
        "sketches": {task: {"size": 32} for task in PAPER_TASKS}}))

    metadata = export_semantic_audit(tmp_path, encoder=AuditEncoder(), batch_size=5)
    assert metadata["status"] == "awaiting_review"
    audit = [json.loads(line) for line in (tmp_path / "audit/semantic_neighbors.jsonl").read_text().splitlines()]
    assert len(audit) == 8 and all(len(r["neighbors"]) == 20 for r in audit)
    with pytest.raises(ValueError, match="completed, clean"):
        validate_paper_data_artifacts(pool, tmp_path / "eval")
    review_path = tmp_path / "audit/semantic_review_template.json"
    review = json.loads(review_path.read_text())
    assert review["schema_version"] == 2
    assert review["reviewer"] == "" and review["review_method"]["kind"] == ""
    assert review["audit_sha256"] == metadata["audit_sha256"]
    assert review["encoder_sha256"] == metadata["encoder_sha256"]
    exported = {(item["task"], item["eval_id"]): item for item in audit}
    for decision in review["decisions"]:
        assert decision["overlap_candidate_ids"] is None
        neighbors = exported[decision["task"], decision["eval_id"]]["neighbors"]
        assert len(decision["pair_decisions"]) == len(neighbors) == 20
        for pair, neighbor in zip(decision["pair_decisions"], neighbors):
            evidence = semantic_pair_evidence(exported[decision["task"], decision["eval_id"]], neighbor)
            assert pair["pair_sha256"] == evidence["input_sha256"] and pair["evidence"] == evidence
            assert pair["decision"] is None and pair["reason"] == "" and pair["method"] == ""
    with pytest.raises(ValueError, match="identified reviewer"):
        record_semantic_review(tmp_path, review_path)
    review["reviewer"] = "reviewer"
    set_review_protocol(tmp_path, review)
    review_path.write_text(json.dumps(review))
    with pytest.raises(ValueError, match="explicit overlap list"):
        record_semantic_review(tmp_path, review_path)
    for decision in review["decisions"]:
        decision["overlap_candidate_ids"] = []
    fill_pair_decisions(tmp_path, review)
    review_path.write_text(json.dumps({**review, "decisions": review["decisions"][:-1]}))
    with pytest.raises(ValueError, match="every benchmark item"):
        record_semantic_review(tmp_path, review_path)
    review_path.write_text(json.dumps(review))
    assert record_semantic_review(tmp_path, review_path)["status"] == "reviewed_clean"
    validate_paper_data_artifacts(pool, tmp_path / "eval", strict_paper=False)
    with pytest.raises(ValueError, match="hash-bound protocol manifest"):
        validate_paper_data_artifacts(pool, tmp_path / "eval")
    eval_path = tmp_path / "eval/gsm8k.jsonl"
    original_eval = eval_path.read_text()
    eval_path.write_text(original_eval + "\n")
    with pytest.raises(ValueError, match="hashes differ"):
        validate_paper_data_artifacts(pool, tmp_path / "eval")
    eval_path.write_text(original_eval)
    provenance_path = tmp_path / "provenance.json"
    original_provenance = provenance_path.read_text()
    changed = json.loads(original_provenance)
    changed["paper_protocol"]["strict"] = False
    provenance_path.write_text(json.dumps(changed))
    validate_paper_data_artifacts(pool, tmp_path / "eval", strict_paper=False)
    with pytest.raises(ValueError, match="hash-bound protocol manifest"):
        validate_paper_data_artifacts(pool, tmp_path / "eval")
    provenance_path.write_text(original_provenance)
    review["decisions"][0]["overlap_candidate_ids"] = [audit[0]["neighbors"][0]["sample_id"]]
    fill_pair_decisions(tmp_path, review)
    review_path.write_text(json.dumps(review))
    assert record_semantic_review(tmp_path, review_path)["status"] == "contamination_found"
    with pytest.raises(ValueError, match="completed, clean"):
        validate_paper_data_artifacts(pool, tmp_path / "eval")
    with pytest.raises(ValueError, match="without confirmed overlap"):
        validate_paper_data_artifacts(pool, tmp_path / "eval", strict_paper=False, review_policy="screened")
    pool.write_text(pool.read_text() + "\n")
    with pytest.raises(ValueError, match="changed after"):
        record_semantic_review(tmp_path, review_path)


def test_experiment_preflight_rejects_missing_data_review(tmp_path, monkeypatch):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    common = importlib.import_module("_common")
    args = SimpleNamespace(model="llama2-7b", pool=tmp_path / "pool.jsonl", eval_dir=tmp_path / "eval")
    cache = SimpleNamespace(feature_dimensions=lambda: {"semantic": 768, "difficulty": 16, "activation": 64},
                            read_sample_id_index=lambda: [], paths=SimpleNamespace(parquet=tmp_path / "missing.parquet"))
    with pytest.raises(ValueError, match="missing or invalid paper data provenance/audit"):
        common.validate_paper_run(args, [], cache, {})


def test_experiment_preflight_binds_sketch_and_feature_cache_to_pool(tmp_path, monkeypatch):
    import argparse
    from dataclasses import asdict
    import importlib
    from pathlib import Path
    import pandas as pd
    from pcu_select.data import audit
    from pcu_select.data.sketch import save_sketch
    from pcu_select.types import OfflineConfig, ValidationSketch
    from pcu_select.utils.seeding import stable_hash

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    common = importlib.import_module("_common")
    parser = argparse.ArgumentParser()
    common.add_common_args(parser)
    args = parser.parse_args(["--workdir", str(tmp_path), "--pool", str(tmp_path / "pool.jsonl"),
        "--eval-dir", str(tmp_path / "eval"), "--target-world-size", "8",
        "--gradient-accumulation-steps", "1", "--attn-implementation", "flash_attention_2",
        "--gradient-checkpointing", "--tasks", "gsm8k"])
    samples = [Sample(str(i), "question", f"response {i}") for i in range(32)]
    tid = stable_hash({"name": "gsm8k", "samples": [asdict(s) for s in samples]})
    sketch = ValidationSketch(tid, samples, 0)
    sketch_path = tmp_path / "task/sketches/gsm8k_0.json"
    save_sketch(sketch, sketch_path)
    monkeypatch.setattr(audit, "validate_paper_data_artifacts", lambda *args, **kwargs: {
        "sketches": {"gsm8k": {"task_id": tid, "sample_ids": [s.sample_id for s in samples]}}})
    parquet = tmp_path / "features.parquet"
    pd.DataFrame({"sample_id": ["candidate"]}).to_parquet(parquet)
    cache = SimpleNamespace(feature_dimensions=lambda: {"semantic": 768, "difficulty": 16, "activation": 64},
        read_sample_id_index=lambda: ["candidate"], paths=SimpleNamespace(parquet=parquet))

    class Pool(list):
        def __len__(self):
            return 300_000

    pool = Pool([Sample("candidate", "training prompt", "answer")])
    protocol = {**asdict(OfflineConfig()), "gradient_storage_dtype": "bfloat16"}
    common.validate_paper_run(args, pool, cache, protocol)
    samples[0].response = "silently replaced content"
    save_sketch(sketch, sketch_path)
    with pytest.raises(ValueError, match="task sketch differs"):
        common.validate_paper_run(args, pool, cache, protocol)
    samples[0].response = "response 0"
    save_sketch(sketch, sketch_path)
    cache.read_sample_id_index = lambda: ["stale"]
    with pytest.raises(ValueError, match="gradient-cache sample IDs/order differ"):
        common.validate_paper_run(args, pool, cache, protocol)
    cache.read_sample_id_index = lambda: ["candidate"]
    pd.DataFrame({"sample_id": ["stale"]}).to_parquet(parquet)
    with pytest.raises(ValueError, match="feature-cache sample IDs/order differ"):
        common.validate_paper_run(args, pool, cache, protocol)
