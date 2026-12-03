"""Fresh motivation measurements have replayable IDs, not historical score targets."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from pcu_select.data import JsonlPool
from pcu_select.data.sketch import build_sketch, save_sketch
from pcu_select.features.cache import FeatureCache
from pcu_select.types import ActivationSignature, DifficultyStats, SampleFeatures, SemanticEmbedding


@pytest.fixture
def motivation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    return importlib.import_module("build_motivation_values")


def test_sampling_is_invariant_to_pool_and_cache_order(motivation):
    ids = [f"id{i}" for i in range(100)]
    first, first_info = motivation.estimation_sample(ids, ids, n_val=20, seed=7)
    second, second_info = motivation.estimation_sample(ids[::-1], ids[30:] + ids[:30], n_val=20, seed=7)
    assert first == second
    assert first_info == second_info
    assert len(set(first)) == 20


def test_fixed_ids_replay_in_exact_order_and_ignore_sampling_seed(motivation, tmp_path):
    ids = ["c", "a", "b", "d"]
    path = tmp_path / "ids.txt"
    path.write_text("d\nb\na\n")
    selected, info = motivation.estimation_sample(ids, ids, n_val=None, seed=999, sample_ids_path=path)
    assert selected == ["d", "b", "a"]
    assert info["algorithm"] == "fixed_ids"
    with pytest.raises(ValueError, match="--n-val must equal"):
        motivation.estimation_sample(ids, ids, n_val=2, seed=0, sample_ids_path=path)


@pytest.mark.parametrize("text", ["", "a\na\n", "a\nunknown\n", " a\n", "a\n\n"])
def test_fixed_ids_reject_invalid_or_ambiguous_membership(motivation, tmp_path, text):
    path = tmp_path / "ids.txt"
    path.write_text(text)
    with pytest.raises(ValueError):
        motivation.estimation_sample(["a", "b"], ["a", "b"], n_val=None, seed=0, sample_ids_path=path)


@pytest.mark.parametrize("cached,pool,size", [(["a"], ["b"], 1), (["a", "a"], ["a"], 1),
                                           (["a"], ["a"], 2), (["a"], ["a"], 0)])
def test_sampling_rejects_cache_mismatch_and_silent_size_reduction(motivation, cached, pool, size):
    with pytest.raises(ValueError):
        motivation.estimation_sample(cached, pool, n_val=size, seed=0)


def test_rds_run_persists_and_replays_selected_samples(motivation, tmp_path, monkeypatch):
    workdir = tmp_path / "run"
    pool_path = tmp_path / "pool.jsonl"
    pool_path.write_text("".join(json.dumps({"instruction": f"Question {i}", "response": f"Answer {i}"})
                                 + "\n" for i in range(8)))
    samples = list(JsonlPool.from_jsonl(pool_path))
    cache = FeatureCache(workdir / "features")
    cache.write_sample_id_index([sample.sample_id for sample in samples])
    features = [SampleFeatures(sample.sample_id, SemanticEmbedding(np.ones(4), np.ones(4),
                              np.arange(4) + i), DifficultyStats(np.zeros(16)),
                              ActivationSignature(np.zeros(64))) for i, sample in enumerate(samples)]
    cache.write_features(features)
    sketch = build_sketch(samples[:2], task_name="gsm8k", n=2)
    save_sketch(sketch, workdir / "task/sketches/gsm8k_0.json")
    np.save(workdir / f"task/z_t_{sketch.task_id}.npy", np.ones(84, dtype=np.float32))
    argv = ["build_motivation_values.py", "--workdir", str(workdir), "--pool", str(pool_path),
            "--tasks", "gsm8k", "--signals", "u_rds", "--n-val", "3", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    motivation.main()
    out = workdir / "motivation/values.parquet"
    ids_path = out.with_suffix(".samples.txt")
    info = json.loads(out.with_suffix(".sampling.json").read_text())
    rows = pd.read_parquet(out)
    assert rows.sample_id.tolist() == ids_path.read_text().splitlines()
    assert len(rows) == info["sample_count"] == 3
    assert rows.value.between(-1, 1).all()
    replay = tmp_path / "replay.parquet"
    monkeypatch.setattr(sys, "argv", argv + ["--sample-ids", str(ids_path), "--sample-seed", "100",
                                            "--out", str(replay)])
    motivation.main()
    pd.testing.assert_frame_equal(rows, pd.read_parquet(replay))
    with pytest.raises(ValueError, match="already exist"):
        motivation.main()
