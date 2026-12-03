"""GPU-hours and break-even accounting. See design doc §16."""

from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass
class CostEvent:
    stage: str  # feat / lo / hi / scorer_train / apply_score / apply_select / target_train
    wall_time_sec: float
    gpu_hours: float
    peak_mem_mb: float = 0.0
    disk_written_mb: float = 0.0
    n_samples: int = 0
    peft_id: str | None = None
    task_id: str | None = None
    extra: dict = field(default_factory=dict)
    device: str = "unknown"
    status: str = "ok"
    cpu_time_sec: float = 0.0


class CostAccountant:
    def __init__(self, path: Path | str, *, device: str = "cpu"):
        self.path = Path(path)
        self.device = device
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: CostEvent) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(event)) + "\n")

    @contextmanager
    def stage(self, name: str, *, n_samples: int = 0, peft_id: str | None = None,
              task_id: str | None = None) -> Iterator[dict]:
        meta: dict = {}
        import torch

        cuda = self.device.startswith("cuda")
        if cuda and not torch.cuda.is_available():
            raise RuntimeError(f"cost stage {name}: CUDA requested but unavailable")
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        status = "ok"
        try:
            yield meta
        except BaseException as exc:
            status = "failed"
            meta.setdefault("extra", {})["error_type"] = type(exc).__name__
            raise
        finally:
            if cuda:
                torch.cuda.synchronize(self.device)
            t1 = time.perf_counter()
            wall = t1 - t0
            gpu_hours = wall / 3600.0 if cuda else 0.0
            # Distributed training and serial evaluation have different GPU
            # allocations; accept their separately synchronized measurements.
            phases = meta.get("gpu_phase_hours")
            if phases is not None:
                if not isinstance(phases, dict) or not phases or any(
                    not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
                    for value in phases.values()
                ):
                    raise ValueError("gpu_phase_hours must contain finite nonnegative measured costs")
                gpu_hours = sum(phases.values())
                meta.setdefault("extra", {})["gpu_phase_hours"] = phases
            if phases is None:
                meta.setdefault("extra", {}).setdefault("allocated_gpus", 1 if cuda else 0)
            if cuda:
                meta["extra"]["gpu_model"] = torch.cuda.get_device_name(self.device)
            self.log(CostEvent(
                stage=name,
                wall_time_sec=wall,
                gpu_hours=gpu_hours,
                peak_mem_mb=(torch.cuda.max_memory_allocated(self.device) / 2**20
                             if cuda else 0.0),
                disk_written_mb=meta.get("disk_written_mb", 0.0),
                n_samples=n_samples,
                peft_id=peft_id,
                task_id=task_id,
                extra=meta.get("extra", {}),
                device=self.device, status=status, cpu_time_sec=time.process_time() - cpu0,
            ))

    @contextmanager
    def operation(self, name: str, *, n_samples: int = 0, peft_id: str | None = None,
                  task_id: str | None = None) -> Iterator[None]:
        """Measure an outer operation and charge only its residual to the stage ledger.

        The separate outer ledger contains inclusive durations. The main ledger
        partitions them into components plus overhead, so summing it never counts
        the same reserved-device interval twice.
        """
        start = len(self.read_events())
        outer = CostAccountant(self.path.with_name("online_totals.jsonl"), device=self.device)
        outer_start = len(outer.read_events())
        try:
            with outer.stage(f"{name}_total", n_samples=n_samples, peft_id=peft_id,
                             task_id=task_id):
                yield
        finally:
            totals = outer.read_events()
            if len(totals) > outer_start:
                total = totals[-1]
                components = self.read_events()[start:]
                self.log(CostEvent(
                    stage=f"{name}_overhead",
                    wall_time_sec=max(0., total.wall_time_sec - sum(e.wall_time_sec for e in components)),
                    gpu_hours=max(0., total.gpu_hours - sum(e.gpu_hours for e in components)),
                    cpu_time_sec=max(0., total.cpu_time_sec - sum(e.cpu_time_sec for e in components)),
                    device=self.device, status=total.status, n_samples=n_samples,
                    peft_id=peft_id, task_id=task_id,
                    extra={**total.extra, "timing_scope": "outer operation minus measured components"},
                ))

    def read_events(self) -> list[CostEvent]:
        if not self.path.exists():
            return []
        events: list[CostEvent] = []
        for line in self.path.read_text().splitlines():
            d = json.loads(line)
            events.append(CostEvent(**d))
        return events


def break_even_T(C_offline: float, C_apply: float, C_specific: float) -> float:
    """Return the number of target PEFTs T at which PCU-Select breaks even."""
    denom = C_specific - C_apply
    if denom <= 1e-9:
        return float("inf")
    return C_offline / denom


def total_cost(events: list[CostEvent]) -> float:
    return sum(e.gpu_hours for e in events)


def selection_marginal_costs(rows: list[dict]) -> dict[str, float]:
    """Average per-PEFT selection cost; seed replicas reuse the selected subset.

    New result bundles charge selection to the first seed and zero to its
    replicas. Never mix target training or independent budget/model panels.
    """
    if len({(row["budget"], row["model"]) for row in rows}) != 1:
        raise ValueError("selection costs require one budget and one model")
    totals: dict[str, dict[str, float]] = {}
    for row in rows:
        value = row.get("select_gpu_h")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("selection cost is missing or invalid; unknown cost cannot be treated as zero")
        costs = totals.setdefault(row["method"], {})
        costs[row["peft"]] = costs.get(row["peft"], 0.0) + value
    return {method: sum(costs.values()) / len(costs) for method, costs in totals.items()}


def write_cost_report(workdir: Path | str, *, required_stages: set[str] | None = None) -> Path:
    """Report measured stage costs. Missing/failed work cannot masquerade as zero cost."""
    root = Path(workdir)
    events = CostAccountant(root / "cost" / "accounting.jsonl").read_events()
    if not events:
        raise ValueError("no measured cost events; run the pipeline before reporting costs")
    present = {e.stage for e in events if e.status == "ok"}
    missing = (required_stages or set()) - present
    if missing:
        raise ValueError(f"missing successful cost stages: {sorted(missing)}")
    stages: dict[str, dict] = {}
    for event in events:
        row = stages.setdefault(event.stage, {"calls": 0, "failed_calls": 0,
            "wall_time_sec": 0.0, "cpu_time_sec": 0.0, "gpu_hours": 0.0, "peak_mem_mb": 0.0})
        row["calls"] += 1
        row["failed_calls"] += event.status != "ok"
        for key in ("wall_time_sec", "cpu_time_sec", "gpu_hours"):
            row[key] += getattr(event, key)
        row["peak_mem_mb"] = max(row["peak_mem_mb"], event.peak_mem_mb)
    report = {
        "schema_version": 1,
        "gpu_hours_definition": "sum of synchronized phase wall seconds × allocated GPU count / 3600; CPU/MPS = 0",
        "includes_failed_work": True,
        "devices": sorted({e.device for e in events}),
        "stages": stages,
        "total_wall_time_sec": sum(e.wall_time_sec for e in events),
        "wall_time_definition": "sum of instrumented stage durations; full-run elapsed time is recorded separately",
        "total_gpu_hours": total_cost(events),
    }
    path = root / "cost" / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path
