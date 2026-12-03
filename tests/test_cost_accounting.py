import json
import pytest
from pcu_select.cost.accounting import CostAccountant, write_cost_report


def test_cpu_and_failed_stages_are_measured(tmp_path):
    acc = CostAccountant(tmp_path / "cost/accounting.jsonl", device="cpu")
    with acc.stage("prepare"):
        sum(range(1000))
    with pytest.raises(RuntimeError):
        with acc.stage("train"):
            raise RuntimeError("expected")
    report = json.loads(write_cost_report(tmp_path, required_stages={"prepare"}).read_text())
    assert report["total_gpu_hours"] == 0
    assert report["total_wall_time_sec"] > 0
    assert report["stages"]["train"]["failed_calls"] == 1
    with pytest.raises(ValueError, match="missing successful"):
        write_cost_report(tmp_path, required_stages={"train"})


def test_missing_costs_are_not_zero(tmp_path):
    with pytest.raises(ValueError, match="no measured cost"):
        write_cost_report(tmp_path)


def test_distributed_training_and_serial_eval_use_their_measured_allocations(tmp_path):
    acc = CostAccountant(tmp_path / "cost.jsonl", device="cpu")
    with acc.stage("target_train_eval") as meta:
        meta["gpu_phase_hours"] = {"training": 90 * 8 / 3600, "evaluation": 30 / 3600}
    event, = acc.read_events()
    assert event.gpu_hours == pytest.approx((90 * 8 + 30) / 3600)
    assert event.extra["gpu_phase_hours"]["training"] == pytest.approx(.2)


def test_selection_cost_excludes_target_training_and_seed_replication():
    from pcu_select.cost.accounting import selection_marginal_costs
    rows = [{"method": "pcu", "peft": p, "task": t, "budget": .1, "model": "m",
             "select_gpu_h": .38 if seed == 0 else 0., "target_train_gpu_h": 12.8}
            for p in ("p1", "p2") for t in range(4) for seed in range(3)]
    assert selection_marginal_costs(rows) == {"pcu": pytest.approx(1.52)}
    rows[0]["select_gpu_h"] = None
    with pytest.raises(ValueError, match="unknown cost"):
        selection_marginal_costs(rows)


def test_baselines_pay_only_their_preparation_component(tmp_path, monkeypatch):
    import importlib
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    e2 = importlib.import_module("run_e2")
    for name in ("features", "task"):
        (tmp_path / name).mkdir()
    (tmp_path / "features/preparation_costs.json").write_text(json.dumps({
        "semantic_gpu_hours": 1., "gradient_gpu_hours": 40., "overhead_gpu_hours": .1}))
    (tmp_path / "task/preparation_costs_t.json").write_text(json.dumps({
        "semantic_gpu_hours": .01, "gradient_gpu_hours": .4, "overhead_gpu_hours": .001}))
    assert e2.shared_preparation_gpu_h(tmp_path, ["t", "t"], "semantic") == pytest.approx(1.111)
    assert e2.shared_preparation_gpu_h(tmp_path, ["t"], "gradient") == pytest.approx(40.501)
    with pytest.raises(ValueError, match="missing component preparation"):
        e2.shared_preparation_gpu_h(tmp_path, ["missing"], "semantic")


def test_offline_cost_excludes_ablation_training_and_rejects_ambiguous_rebuilds(tmp_path, monkeypatch):
    import importlib
    from pathlib import Path
    from pcu_select.cost.accounting import CostEvent
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    e2 = importlib.import_module("run_e2")
    acc = CostAccountant(tmp_path / "cost/accounting.jsonl")
    for stage in ("feat", "lo", "hi", "scorer_train"):
        acc.log(CostEvent(stage, 1., 1.))
    acc.log(CostEvent("scorer_train", 10., 10., extra={"variant": "no_zp"}))
    assert e2.offline_gpu_h(tmp_path) == 4.
    acc.log(CostEvent("scorer_train", 1., 1., extra={"variant": "full"}))
    with pytest.raises(ValueError, match="ambiguous repeated scorer_train"):
        e2.offline_gpu_h(tmp_path)
