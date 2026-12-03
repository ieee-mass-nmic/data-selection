"""Validate completed measurements against declared experiment grids before reporting."""
from __future__ import annotations

import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from pcu_select.experiments.registry import (
    E3_ALPHAS, E3_SCORER_VARIANTS, E3_STRATEGIES, E5_NEAR_SUPPORT,
)


IDENTITY = ["method", "peft", "task", "budget", "seed", "model", "label_budget", "source_peft"]


def planned_cells(experiment: str, arguments: dict) -> list[dict]:
    """Expand the declared launch grid, independently of completed result rows."""
    args = arguments.get("config", arguments) if experiment == "PIPELINE" else arguments
    pefts = args.get("target_pefts", args.get("pefts", args.get("configs", args.get("test_pefts", []))))
    tasks = (arguments.get("planned_tasks", args.get("tasks"))
             if experiment == "PIPELINE" else args.get("tasks"))
    if tasks is None:
        raise ValueError("launch lacks declared task names; supply --expected-grid")
    tasks = [t["name"] if isinstance(t, dict) else t for t in tasks]
    variants = []  # (method, label budget, source PEFT, target PEFTs)
    if experiment in {"E1", "E2"}:
        variants = [(m, 0, "", pefts) for m in args["methods"]]
    elif experiment == "E3":
        tags = ([entry.split("=", 1)[0] for entry in args["scorer_variants"]]
                if args.get("scorer_variants") is not None else E3_SCORER_VARIANTS)
        methods = ([f"pcu_strat={s}" for s in E3_STRATEGIES] +
                   [f"pcu_alpha={a}" for a in E3_ALPHAS] +
                   ["pcu_lambda=0.0", "pcu_lambda=0.2"] + [f"pcu_{tag}" for tag in tags])
        variants = [(m, 0, "", pefts) for m in methods]
    elif experiment == "E4":
        variants = ([(m, 0, "", pefts) for m in args["perf_methods"]] +
                    [("pcu_mismatch", 0, source, pefts) for source in pefts])
    elif experiment == "E5":
        variants = [(m, 0, "", pefts) for m in [*args["reference_methods"], "pcu_zeroshot"]]
        if args.get("calib_labels"):
            targets = [p for p in pefts if p not in E5_NEAR_SUPPORT]
            variants += [(f"pcu_cal{n}", 0, "", targets) for n in args["calib_sizes"]]
    elif experiment == "REUSE_LESS":
        variants = ([(m, 0, "", pefts) for m in args["compare_methods"]] +
                    [("reuse_one_less", 0, args["source_peft"], pefts)])
    elif experiment == "HF_BUDGET":
        variants = [("pcu", n, "", pefts) for n in args["label_budgets"]]
    elif experiment == "MOT_F2":
        variants = ([(m, 0, "", pefts) for m in ["transfer_random", "transfer_agnostic"]] +
                    [("transfer", 0, source, pefts) for source in pefts])
    elif experiment == "PIPELINE":
        variants = [("pipeline_route", 0, "", pefts or ["L-r8-qv", "IA3-attnmlp"])]
    else:
        raise ValueError(f"no declared grid for {experiment!r}; supply --expected-grid")
    seeds = args.get("seeds", [0] if experiment == "PIPELINE" else [0, 1, 2])
    rows = []
    for method, labels, source, targets in variants:
        for peft, task, budget, seed in product(targets, tasks, args.get("budgets", [0.1]), seeds):
            rows.append(dict(zip(IDENTITY, [method, peft, task, budget, seed,
                                           args["model"], labels, source])))
    return rows


def validate_grid(frame: pd.DataFrame, expected: list[dict], *, allow_partial: bool = False) -> dict:
    actual_frame = frame.assign(
        method=frame.get("_planned_method", frame.method),
        budget=frame.get("_budget_request", frame.budget))
    actual = set(actual_frame[IDENTITY].itertuples(index=False, name=None))
    planned = {tuple(row.get(key, 0 if key == "label_budget" else "") for key in IDENTITY)
               for row in expected}
    if frame.duplicated(IDENTITY).any():
        raise ValueError("duplicate experiment cells")
    missing, unexpected = planned - actual, actual - planned
    if not planned or unexpected or (missing and not allow_partial):
        raise ValueError(f"incomplete result matrix: {len(missing)} missing, "
                         f"{len(unexpected)} unexpected cells; "
                         f"examples: {list(missing)[:2] or list(unexpected)[:2]}")
    return {"status": "partial" if missing else "complete", "planned_cells": len(planned),
            "completed_cells": len(actual), "missing_cells": len(missing),
            "unexpected_cells": len(unexpected)}


def result_frame(paths: list[Path], expected_grid: list[dict] | None = None, *,
                 require_metric: bool = True, allow_partial: bool = False) -> pd.DataFrame:
    records, launches = [], {}
    pipeline_plan = expected_grid is None or any(
        cell.get("method") == "pipeline_route" for cell in expected_grid)
    for path in paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            extra = row.pop("extra", {})
            if expected_grid is None:
                reference = extra.get("launch", {})
                manifest = reference.get("manifest")
                if not manifest:
                    raise ValueError("result rows lack a declared launch grid; supply --expected-grid")
                launches[(row["experiment"], manifest)] = reference
            # PIPELINE chooses its route at application time and serializes an
            # absolute budget as a realized fraction; verify the requested cells.
            row["_planned_method"] = ("pipeline_route" if pipeline_plan and
                                      row.get("experiment") == "PIPELINE" else row["method"])
            row["_budget_request"] = extra.get("budget_request", row["budget"])
            row["label_budget"] = extra.get("label_budget", row.get("label_budget", 0))
            row["offline_gpu_h"] = extra.get("offline_gpu_h", row.get("offline_gpu_h"))
            row["source_peft"] = extra.get("source_peft", extra.get("src_peft", row.get("source_peft", "")))
            row["extra"] = extra
            records.append(row)
    if not records:
        raise ValueError("no result rows supplied")
    frame = pd.DataFrame(records)
    required = {"method", "peft", "task", "budget", "seed", "model", "metric", "metric_name"}
    if missing := required - set(frame.columns):
        raise ValueError(f"result files lack fields: {sorted(missing)}")
    frame["metric"] = pd.to_numeric(frame.metric, errors="coerce")
    if require_metric and not np.isfinite(frame.metric).all():
        raise ValueError("quality reports require a finite metric in every planned cell")
    if frame.duplicated(IDENTITY).any():
        raise ValueError("duplicate experiment cells; supply one result file per measured grid")
    if expected_grid is None:
        expected_grid = []
        for (experiment, path), reference in launches.items():
            raw = Path(path).read_bytes()
            if hashlib.sha256(raw).hexdigest() != reference.get("manifest_sha256"):
                raise ValueError(f"launch manifest changed: {path}")
            expected_grid.extend(planned_cells(experiment, json.loads(raw)["command"]["arguments"]))
    frame.attrs["coverage"] = validate_grid(frame, expected_grid, allow_partial=allow_partial)
    frame.attrs["allow_partial"] = allow_partial
    frame.attrs["expected_grid"] = expected_grid
    return frame


