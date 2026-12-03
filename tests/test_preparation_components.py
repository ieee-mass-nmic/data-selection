import json

import numpy as np
import pytest
import torch

from pcu_select.cost.components import PreparationTimer
from pcu_select.features.semantic import SemanticEncoder
from pcu_select.types import Sample


@pytest.mark.parametrize("device", ["cpu", "cuda:3"])
def test_component_costs_partition_synchronized_device_time(tmp_path, monkeypatch, device):
    from pcu_select.cost import components

    ticks = iter([0, 1, 3, 4, 9, 12])
    monkeypatch.setattr(components.time, "perf_counter", lambda: next(ticks))
    syncs = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda target: syncs.append(target))
    timer = PreparationTimer(device)
    with timer.measure("semantic"):
        pass
    with timer.measure("gradient"):
        pass
    path = tmp_path / "preparation_costs.json"
    report = timer.save(path, scope="test")
    assert report == json.loads(path.read_text())
    assert report["semantic_wall_time_sec"] == 2
    assert report["gradient_wall_time_sec"] == 5
    assert report["overhead_wall_time_sec"] == 5
    assert report["total_wall_time_sec"] == 12
    expected_gpu = 12 / 3600 if device.startswith("cuda") else 0
    assert report["total_gpu_hours"] == pytest.approx(expected_gpu)
    assert sum(report[f"{part}_gpu_hours"] for part in ("semantic", "gradient", "overhead")) == pytest.approx(expected_gpu)
    assert syncs == ([device] * 6 if device.startswith("cuda") else [])
    assert not (tmp_path / "accounting.jsonl").exists()


def test_joint_only_embedding_runs_one_pass_and_leaves_unused_fields_empty(monkeypatch):
    encoder = SemanticEncoder()
    calls = []

    def encode(texts):
        calls.append(texts)
        return np.arange(len(texts) * 3, dtype=np.float32).reshape(len(texts), 3)

    monkeypatch.setattr(encoder, "encode_batch", encode)
    values = encoder.encode_joint_samples([Sample("a", "question", "answer"), Sample("b", "x", "y")])
    assert calls == [["question\nanswer", "x\ny"]]
    assert all(row.instr.size == row.resp.size == 0 for row in values)
    assert np.array_equal(values[1].joint, [3, 4, 5])
    assert encoder.encode_joint_samples([]) == []
    assert len(calls) == 1


def test_component_timer_rejects_overlapping_measurements(tmp_path):
    timer = PreparationTimer("cpu")
    with timer.measure("semantic"):
        with pytest.raises(ValueError, match="nonoverlapping"):
            with timer.measure("gradient"):
                pass
        with pytest.raises(ValueError, match="active component"):
            timer.save(tmp_path / "costs.json", scope="test")
