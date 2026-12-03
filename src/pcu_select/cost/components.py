"""Nonoverlapping component timings inside an already-accounted preparation stage."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import time


class PreparationTimer:
    """Partition preparation costs without adding nested ledger events."""

    def __init__(self, device: str):
        self.device = device
        self.cuda = device.startswith("cuda")
        self._sync()
        self.started = time.perf_counter()
        self.seconds = {"semantic": 0.0, "gradient": 0.0}
        self._active = False

    def _sync(self):
        if self.cuda:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA preparation timing requested but unavailable")
            torch.cuda.synchronize(self.device)

    @contextmanager
    def measure(self, component: str):
        if component not in self.seconds or self._active:
            raise ValueError("preparation components must be known and nonoverlapping")
        self._active = True
        self._sync()
        started = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.seconds[component] += time.perf_counter() - started
            self._active = False

    def save(self, path: Path, *, scope: str, **metadata) -> dict:
        if self._active:
            raise ValueError("finish the active component before saving preparation costs")
        self._sync()
        elapsed = time.perf_counter() - self.started
        seconds = {**self.seconds, "overhead": max(0.0, elapsed - sum(self.seconds.values()))}
        report = {"schema_version": 1, "device": self.device, "scope": scope,
                  "semantic_representation": "instruction_response_joint_only",
                  "total_wall_time_sec": elapsed,
                  "total_gpu_hours": elapsed / 3600 if self.cuda else 0.0,
                  "ledger_policy": "component decomposition only; do not add to enclosing stage cost",
                  **metadata}
        for name, duration in seconds.items():
            report[f"{name}_wall_time_sec"] = duration
            report[f"{name}_gpu_hours"] = duration / 3600 if self.cuda else 0.0
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return report
