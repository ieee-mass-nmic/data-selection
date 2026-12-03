"""Standalone calibration budgets and source-LESS reuse retain all required work."""
import importlib
from pathlib import Path

import pandas as pd
import pytest


def test_calibration_cost_uses_only_purchased_seed_prefix(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    module = importlib.import_module("run_e5")
    labels = pd.DataFrame({"sample_id": ["b", "a", "c"], "peft_id": "p", "task_id": "t"})
    costs = {"schema_version": 1, "setup": {"gpu_hours": .5},
             "overhead_per_label": {"gpu_hours": .01},
             "labels": [{"sample_id": sid, "peft_id": "p", "task_id": "t", "gpu_hours": cost}
                        for sid, cost in [("a", .2), ("b", .1), ("c", 1000.)]]}
    assert module._calibration_prefix_cost(labels, ["a", "b", "c"], 2, costs) == pytest.approx(.82)
    assert module._calibration_prefix_cost(labels, ["a", "b", "c"], 3, costs) == pytest.approx(1000.83)
    assert module._calibration_prefix_cost(labels, ["a", "b", "c"], 2, None) is None
    costs["labels"].pop(0)
    with pytest.raises(ValueError, match="omit a purchased label"):
        module._calibration_prefix_cost(labels, ["a", "b", "c"], 2, costs)


def test_reuse_less_includes_all_task_queries_and_one_datastore(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    module = importlib.import_module("run_reuse_less")
    rows = [{"task_id": str(i), "cost_group": "source", "device": "cuda:0",
             "datastore_gpu_hours": 62., "query_gpu_hours": .3, "gpu_hours": 62.3,
             "datastore_wall_time_sec": 620., "query_wall_time_sec": 3., "wall_time_sec": 623.}
            for i in range(4)]
    summary = module.source_cost_summary(rows + rows)
    assert summary["source"]["gpu_hours"] == pytest.approx(63.2)
    assert summary["source"]["wall_time_sec"] == 632.
    assert summary["source"]["task_ids"] == ["0", "1", "2", "3"]
