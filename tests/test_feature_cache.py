"""FeatureCache + JsonlPool round-trip (pure numpy/pandas, no torch)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pcu_select.data import JsonlPool
from pcu_select.features.cache import GRADIENT_POOLING, FeatureCache
from pcu_select.types import (
    ActivationSignature,
    DifficultyStats,
    SampleFeatures,
    SemanticEmbedding,
)


def _feature_batch_fixture(n: int, d_sem: int = 8, d_diff: int = 16, d_act: int = 64):
    rng = np.random.default_rng(0)
    feats = []
    for i in range(n):
        e = SemanticEmbedding(
            instr=rng.normal(size=d_sem).astype(np.float32),
            resp=rng.normal(size=d_sem).astype(np.float32),
            joint=rng.normal(size=d_sem).astype(np.float32),
        )
        feats.append(
            SampleFeatures(
                sample_id=f"s{i}",
                e_x=e,
                d_x=DifficultyStats(vector=rng.normal(size=d_diff).astype(np.float32)),
                a_x=ActivationSignature(vector=rng.normal(size=d_act).astype(np.float32)),
            )
        )
    return feats


def test_feature_roundtrip_preserves_vectors(tmp_path):
    feats = _feature_batch_fixture(4)
    cache = FeatureCache(tmp_path)
    cache.write_features(feats)
    cache.write_sample_id_index([f.sample_id for f in feats])

    loaded = cache.read_features()
    assert set(loaded) == {f.sample_id for f in feats}
    for f in feats:
        g = loaded[f.sample_id]
        assert np.allclose(g.e_x.joint, f.e_x.joint, atol=1e-6)
        assert np.allclose(g.d_x.vector, f.d_x.vector, atol=1e-6)
        # as_z_x concatenation length is stable.
        assert g.as_z_x().shape[0] == f.e_x.joint.shape[0] + 16 + 64


def test_grad_signature_roundtrip(tmp_path):
    cache = FeatureCache(tmp_path)
    site = (3, "attn_out")
    mat = np.arange(12, dtype=np.float32).reshape(3, 4)
    cache.write_grad_signature(site, mat)
    back = np.asarray(cache.read_grad_signature(site))
    assert np.array_equal(back, mat)


def test_gradient_store_is_bfloat16_and_decodes_bounded_rows(tmp_path):
    import torch
    from pcu_select.features.cache import BFloat16Memmap

    cache = FeatureCache(tmp_path)
    matrix = np.random.default_rng(7).normal(size=(8200, 4)).astype(np.float32)
    cache.write_grad_signature((3, "attn_out"), matrix)
    stored = np.load(cache.grad_path((3, "attn_out")), mmap_mode="r")
    assert stored.dtype == np.uint16 and stored.nbytes == matrix.size * 2
    decoded = cache.read_grad_signature((3, "attn_out"))
    assert isinstance(decoded, BFloat16Memmap) and isinstance(decoded.bits, np.memmap)
    expected = torch.from_numpy(matrix).to(torch.bfloat16).float().numpy()
    assert np.array_equal(decoded[4094:4098], expected[4094:4098])
    query = np.array([0.1, 0.2, -0.3, 0.4], dtype=np.float32)
    np.testing.assert_allclose(decoded @ query, expected @ query, atol=2e-7)


def test_legacy_float32_gradient_store_remains_readable(tmp_path):
    cache = FeatureCache(tmp_path)
    values = np.array([[0.125, 0.0625]], dtype=np.float32)
    np.save(cache.grad_path((3, "attn_out")), values)
    np.testing.assert_array_equal(cache.read_grad_signature((3, "attn_out")), values)


@pytest.mark.parametrize("pooling", [None, "response_token_mean"])
def test_model_gradient_cache_rejects_unshifted_protocol(tmp_path, pooling):
    cache = FeatureCache(tmp_path)
    protocol = {"selector_model": "tiny"}
    if pooling is not None:
        protocol["gradient_pooling"] = pooling
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    cache.write_grad_signature((0, "attn_out"), np.ones((1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="rebuild sample features"):
        cache.read_grad_signature((0, "attn_out"))


def test_rebuilt_sample_cache_requires_rebuilt_task_gradients(tmp_path):
    cache = FeatureCache(tmp_path / "features")
    (cache.paths.root / "protocol.json").write_text(json.dumps({
        "gradient_pooling": GRADIENT_POOLING,
    }))
    cache.write_grad_signature((0, "attn_out"), np.ones((1, 2), dtype=np.float32))
    np.testing.assert_array_equal(cache.read_grad_signature((0, "attn_out")), [[1., 1.]])
    task_path = tmp_path / "task_grad_t.npy"
    values = np.array([[0.6, 0.8]], dtype=np.float32)
    np.save(task_path, values)
    with pytest.raises(ValueError, match="rebuild task gradients"):
        cache.read_task_grad_signature(task_path)
    task_path.with_suffix(".json").write_text(json.dumps({
        "gradient_pooling": "response_token_mean",
    }))
    with pytest.raises(ValueError, match="rebuild task gradients"):
        cache.read_task_grad_signature(task_path)
    task_path.with_suffix(".json").write_text(json.dumps({
        "gradient_pooling": GRADIENT_POOLING,
    }))
    np.testing.assert_array_equal(cache.read_task_grad_signature(task_path), values)


def test_sample_id_index_roundtrip(tmp_path):
    cache = FeatureCache(tmp_path)
    ids = ["a", "b", "c"]
    cache.write_sample_id_index(ids)
    assert cache.read_sample_id_index() == ids


def test_jsonl_pool_roundtrip(tmp_path):
    src = tmp_path / "pool.jsonl"
    src.write_text(
        '{"instruction": "1+1?", "response": "2"}\n'
        '{"instruction": "capital of France?", "response": "Paris"}\n'
    )
    pool = JsonlPool.from_jsonl(src)
    assert len(pool) == 2
    ids = [s.sample_id for s in pool]
    # content hashing yields stable, distinct ids.
    assert len(set(ids)) == 2
    taken = pool.take([ids[1]])
    assert taken[0].instruction == "capital of France?"
