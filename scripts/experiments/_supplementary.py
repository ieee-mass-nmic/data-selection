"""Artifact isolation and measured-cost helpers for supplementary experiments."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from pcu_select.cost.accounting import CostAccountant
from pcu_select.data import load_sketch
from pcu_select.types import OfflineConfig, TaskConfig, WorkDirLayout


def offline_config(workdir: Path, device: str) -> OfflineConfig:
    cfg = OfflineConfig(**json.loads((workdir / "offline_config.json").read_text()))
    cfg.device = device
    return cfg


def isolated_layout(source: Path, destination: Path, *, share_features: bool = True,
                    share_scorer: bool = False) -> WorkDirLayout:
    """Share immutable inputs; keep costs, labels, selections and training separate."""
    source, destination = source.resolve(), destination.resolve()
    if destination.exists():
        raise FileExistsError(f"use a fresh experiment directory: {destination}")
    names = ["task", "peft"]
    if share_features:
        names.append("features")
    if share_scorer:
        names.append("scorer")
    for name in names:
        if not (source / name).is_dir():
            raise FileNotFoundError(source / name)
    destination.mkdir(parents=True)
    for name in names:
        (destination / name).symlink_to(source / name, target_is_directory=True)
    return WorkDirLayout(destination)


def save_config(layout: WorkDirLayout, cfg: OfflineConfig) -> None:
    (layout.root / "offline_config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")


def load_tasks(layout: WorkDirLayout, names: list[str], seed: int = 0) -> list[TaskConfig]:
    tasks = []
    for name in names:
        sketch = load_sketch(layout.task / "sketches" / f"{name}_{seed}.json")
        tasks.append(TaskConfig(name=name, task_id=sketch.task_id, sketch=sketch))
    return tasks


def stage_costs(workdir: Path, stages: set[str], *, required: set[str] | None = None) -> dict:
    events = CostAccountant(workdir / "cost/accounting.jsonl").read_events()
    events = [event for event in events if event.stage in stages]
    missing = (required or set()) - {event.stage for event in events if event.status == "ok"}
    if missing:
        raise ValueError(f"missing measured stages in {workdir}: {sorted(missing)}")
    if any(event.status != "ok" for event in events):
        raise ValueError(f"failed stage events in {workdir}; use a successful experiment directory")
    return {"gpu_hours": sum(event.gpu_hours for event in events),
            "wall_time_sec": sum(event.wall_time_sec for event in events),
            "devices": sorted({event.device for event in events})}
