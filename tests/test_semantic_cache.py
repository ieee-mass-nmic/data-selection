"""Semantic caches resume by content identity and reject changed cached vectors."""
import hashlib
import json

import numpy as np
import pytest

from pcu_select.data.semantic_cache import EmbeddingCache, materialize_embeddings


class Encoder:
    def __init__(self):
        self.calls = []

    def encode_batch(self, texts):
        self.calls.extend(texts)
        return np.asarray([[len(text), 1] for text in texts], dtype=np.float32)


def descriptor(revision="a" * 40):
    return {"model_name": "sentence-transformers/all-mpnet-base-v2", "revision": revision,
            "max_seq_length": 512, "dimension": 2, "normalize_embeddings": True,
            "compute_dtype": "float32", "files_sha256": {"model.safetensors": "0" * 64}}


def test_cached_rows_resume_reorder_and_encode_only_changed_content(tmp_path):
    encoder = Encoder()
    cache = EmbeddingCache(tmp_path, descriptor())
    first, count = cache.encode(["a", "b"], ["hello", "world!"], encoder)
    assert count == 2
    cache.close()
    cache = EmbeddingCache(tmp_path, descriptor())
    again, count = cache.encode(["b", "a"], ["world!", "hello"], encoder)
    np.testing.assert_array_equal(again, first[::-1])
    assert count == 0 and len(encoder.calls) == 2
    changed, count = cache.encode(["a", "c"], ["new", "fresh"], encoder)
    assert count == 2 and not np.array_equal(changed[0], first[0])
    cache.close()


def test_model_revision_and_compute_precision_use_separate_caches(tmp_path):
    encoder = Encoder()
    first = EmbeddingCache(tmp_path, descriptor())
    first.encode(["a"], ["text"], encoder)
    first.close()
    second = EmbeddingCache(tmp_path, descriptor("b" * 40))
    assert second.encode(["a"], ["text"], encoder)[1] == 1
    second.close()
    third = EmbeddingCache(tmp_path, {**descriptor(), "compute_dtype": "float16"})
    assert third.encode(["a"], ["text"], encoder)[1] == 1
    third.close()


def test_corrupt_vector_is_rejected(tmp_path):
    encoder, cache = Encoder(), EmbeddingCache(tmp_path, descriptor())
    cache.encode(["a"], ["text"], encoder)
    cache.connection.execute("UPDATE embeddings SET vector=?", (b"corrupt",))
    cache.connection.commit()
    with pytest.raises(ValueError, match="checksum"):
        cache.encode(["a"], ["text"], encoder)
    cache.close()


def test_ordered_embedding_manifest_binds_data_encoder_and_payload(tmp_path):
    encoder, cache = Encoder(), EmbeddingCache(tmp_path / "cache", descriptor())
    path = tmp_path / "pool_embeddings.npy"
    rows = [{"text": "a"}, {"text": "bb"}, {"text": "ccc"}]
    output, manifest = materialize_embeddings(rows, ["1", "2", "3"], lambda row: row["text"],
        encoder, cache, path, dataset_sha256="d" * 64, chunk_size=2)
    assert manifest["data_sha256"] == "d" * 64 and manifest["encoder_sha256"] == cache.encoder_sha256
    assert manifest["encoded_rows"] == 3 and manifest["completed_rows"] == 3
    assert manifest["embeddings_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    saved = output.copy()
    output, resumed = materialize_embeddings(rows, ["1", "2", "3"], lambda row: row["text"],
        encoder, cache, path, dataset_sha256="d" * 64, chunk_size=2)
    np.testing.assert_array_equal(output, saved)
    assert resumed["encoded_rows"] == 0 and resumed["cache_hits"] == 3
    assert json.loads(path.with_suffix(".json").read_text())["status"] == "complete"
    cache.close()
