"""Reject paper runs with debug settings and preserve sample-SD semantics."""
import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pcu_select.experiments.results import ResultRow, aggregate


@pytest.mark.parametrize("case", ["local", "wrong_architecture", "different_selector"])
def test_paper_model_paths_need_only_basic_architecture_configs(tmp_path, monkeypatch, case):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    common = importlib.import_module("_common")
    backbone, semantic = tmp_path / "llama", tmp_path / "mpnet"
    backbone.mkdir()
    semantic.mkdir()
    (backbone / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 4096}))
    (semantic / "config.json").write_text(json.dumps({"model_type": "mpnet", "hidden_size": 768}))
    protocol = {"selector_model": str(backbone), "semantic_model": str(semantic)}
    if case == "wrong_architecture":
        (semantic / "config.json").write_text(json.dumps({"model_type": "bert", "hidden_size": 768}))
    elif case == "different_selector":
        protocol["selector_model"] = str(tmp_path / "different-llama")
    errors = common._paper_model_errors(str(backbone), protocol)
    assert bool(errors) == (case != "local")


def test_paper_preflight_rejects_single_device_substitute(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    common = importlib.import_module("_common")
    parser = argparse.ArgumentParser()
    common.add_common_args(parser)
    args = parser.parse_args(["--workdir", ".", "--pool", "pool", "--eval-dir", "eval"])
    cache = SimpleNamespace(feature_dimensions=lambda: {"semantic": 768, "difficulty": 16, "activation": 64})
    with pytest.raises(ValueError, match="target_world_size=1, expected 8"):
        common.validate_paper_run(args, range(300000), cache, {})


def test_result_aggregation_uses_sample_standard_deviation():
    rows = [ResultRow("E1", "pcu", "L-r8-qv", "gsm8k", .1, seed, "llama2-7b", metric=value)
            for seed, value in enumerate([1., 2., 3.])]
    result, = aggregate(rows).values()
    assert result == {"mean": 2., "std": 1., "n": 3.}


def test_calibration_prefix_does_not_use_unpurchased_label_values(monkeypatch):
    import numpy as np
    import pandas as pd
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    e5 = importlib.import_module("run_e5")
    observed = []
    monkeypatch.setattr(e5, "fit_calibration", lambda **kw: observed.append(kw["u_hi"].copy()))
    labels = pd.DataFrame({"sample_id": ["a", "b", "c", "d"],
                           "delta_raw": [3., 1., 2., 4.], "u_hi": [2 / 3, 0., 1 / 3, 1.]})
    inputs = (np.zeros((4, 2), dtype=np.float32), np.zeros((1, 2), dtype=np.float32),
              np.zeros((1, 2), dtype=np.float32), np.zeros(4, dtype=np.float32))
    e5._calibrate(*inputs, labels, ["a", "b", "c", "d"], 2, "cpu")
    labels.loc[2:, "delta_raw"] = [-100., -200.]
    e5._calibrate(*inputs, labels, ["a", "b", "c", "d"], 2, "cpu")
    for actual in observed:
        np.testing.assert_array_equal(actual, [1., 0.])
