"""Full-pool replay rejects legal, correctly scored candidates outside the top-20."""
import hashlib
import json
import re

import numpy as np
import pytest

from pcu_select.data.audit import export_semantic_audit
from pcu_select.data.paper_pool import PAPER_SOURCES, PAPER_TASKS
from pcu_select.data.semantic_search import replay_exact_topk
from test_data_protocol import AuditEncoder, fill_pair_decisions, set_review_protocol
from test_semantic_review_integrity import record, rehash_audit


def test_blocked_replay_matches_full_sort_with_cutoff_ties():
    rng = np.random.default_rng(3)
    pool = rng.normal(size=(71, 9)).astype(np.float32)
    pool /= np.linalg.norm(pool, axis=1, keepdims=True)
    pool[20:40] = pool[0]
    queries = np.stack([pool[0], pool[55], pool[62]])
    indices, values = replay_exact_topk(pool, queries, k=20, batch_size=2)
    for start in range(0, len(queries), 2):
        block = queries[start:start + 2]
        scores = (block / np.linalg.norm(block, axis=1, keepdims=True)) @ pool.T
        for offset, row in enumerate(scores):
            expected = np.lexsort((np.arange(len(pool)), -row))[:20]
            np.testing.assert_array_equal(indices[start + offset], expected)
            np.testing.assert_array_equal(values[start + offset], row[expected])
    assert indices[0].tolist() == [0, *range(20, 39)]


@pytest.mark.parametrize("batch_size", [0, 513, 1.5])
def test_replay_rejects_unbounded_or_invalid_batch_sizes(batch_size):
    with pytest.raises(ValueError, match="valid k/batch_size"):
        replay_exact_topk(np.ones((21, 2), dtype=np.float32), np.ones((1, 2)), batch_size=batch_size)


@pytest.fixture(params=["lower_score", "cutoff_tie"])
def diverse_snapshot(tmp_path, request):
    mode = request.param

    class Encoder(AuditEncoder):
        def fingerprint(self):
            return {**super().fingerprint(), "files_sha256": {
                "model.safetensors": hashlib.sha256(mode.encode()).hexdigest()}}

        def encode_batch(self, texts):
            values = []
            for text in texts:
                match = re.search(r"candidate (\d+)", text)
                angle = int(match.group(1)) * .02 if match and mode == "lower_score" else 0.
                values.append([np.cos(angle), np.sin(angle)])
            return np.asarray(values, dtype=np.float32)

    pool = [{"sample_id": str(i), "instruction": f"candidate {i}", "response": f"answer {i}"}
            for i in range(64)]
    pool_path = tmp_path / "pool.jsonl"
    pool_path.write_text("".join(json.dumps(row) + "\n" for row in pool))
    (tmp_path / "eval").mkdir()
    for task in PAPER_TASKS:
        (tmp_path / f"eval/{task}.jsonl").write_text(json.dumps({
            "instruction": f"held out question for {task}", "response": "solution"}) + "\n")
    (tmp_path / "provenance.json").write_text(json.dumps({
        "pool_sha256": hashlib.sha256(pool_path.read_bytes()).hexdigest(),
        "sources": {name: {} for name in PAPER_SOURCES}}))
    export_semantic_audit(tmp_path, encoder=Encoder(), batch_size=8)
    review = json.loads((tmp_path / "audit/semantic_review_template.json").read_text())
    review["reviewer"] = "fixture reviewer"
    for item in review["decisions"]:
        item["overlap_candidate_ids"] = []
    set_review_protocol(tmp_path, review)
    fill_pair_decisions(tmp_path, review)
    return tmp_path, review, pool, mode


def test_rehashing_legal_low_rank_neighbor_and_pair_evidence_cannot_hide_substitution(diverse_snapshot):
    directory, review, pool, mode = diverse_snapshot
    passed = record(directory, review)
    assert passed["review_summary"]["exact_neighbor_search"]["query_rows"] == 4
    path = directory / "audit/semantic_neighbors.jsonl"
    items = [json.loads(line) for line in path.read_text().splitlines()]
    item = items[0]
    assert [neighbor["sample_id"] for neighbor in item["neighbors"]] == list(map(str, range(20)))
    embeddings = np.load(directory / "audit/pool_embeddings.npy")
    query = np.load(directory / f"audit/{item['task']}_embeddings.npy")[0]
    query /= np.linalg.norm(query)
    replacement = {**pool[63], "cosine": float(embeddings[63] @ query)}
    if mode == "lower_score":
        assert replacement["cosine"] < item["neighbors"][-1]["cosine"]
    else:
        assert replacement["cosine"] == item["neighbors"][-1]["cosine"]
    item["neighbors"][-1] = replacement
    rehash_audit(directory, review, items)
    fill_pair_decisions(directory, review)
    with pytest.raises(ValueError, match="complete exact top-20 search"):
        record(directory, review)
