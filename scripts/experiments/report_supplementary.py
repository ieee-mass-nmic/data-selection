"""Aggregate seed-level quality, paired gaps, budget sweeps and pool timings."""
from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pcu_select.experiments.reporting import (
    planned_cells as planned_cells, result_frame as result_frame, validate_grid,
)


def aggregate_quality(frame: pd.DataFrame, baseline: str, n_bootstrap: int,
                      per_task: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    expected_grid = frame.attrs.get("expected_grid")
    if expected_grid is None:
        raise ValueError("validate the declared result matrix with result_frame before aggregating")
    allow_partial = frame.attrs.get("allow_partial", False)
    validate_grid(frame, expected_grid, allow_partial=allow_partial)
    if not np.isfinite(frame.metric).all():
        raise ValueError("quality reports require a finite metric in every planned cell")
    condition = ["model", "budget", "peft", "task", "metric_name"]
    groups = ["method", "label_budget", "source_peft", *condition]
    cells = frame.groupby(groups, dropna=False).metric.agg(mean="mean", sd="std", seeds="count").reset_index()
    # Pair at the seed level before reducing over conditions. An absent baseline
    # yields quality-only output; partial mode compares only matched seed rows.
    pair_keys = [*condition, "seed"]
    refs = frame[(frame.method == baseline) & (frame.label_budget == 0)]
    if refs.duplicated(pair_keys).any():
        raise ValueError("baseline has duplicate conditions")
    if refs.empty:
        joined = cells.assign(gap=np.nan, paired_seeds=0)
    else:
        counts = refs.groupby(condition, dropna=False).seed.nunique().rename("baseline_seeds")
        compared = cells.merge(counts.reset_index(), on=condition, how="left")
        if not allow_partial and not (compared.seeds == compared.baseline_seeds).all():
            raise ValueError("baseline and compared methods must use identical seed sets")
        refs = refs[pair_keys + ["metric"]].rename(columns={"metric": "baseline_metric"})
        paired = frame.merge(refs, on=pair_keys, how="left", validate="many_to_one")
        if not allow_partial and paired.baseline_metric.isna().any():
            raise ValueError("baseline must cover the same conditions, metrics and seeds")
        paired["gap"] = paired.metric - paired.baseline_metric
        gaps = paired.groupby(groups, dropna=False).gap.agg(gap="mean", paired_seeds="count").reset_index()
        joined = cells.merge(gaps, on=groups, validate="one_to_one")
    rng = np.random.default_rng(0)
    summaries = []
    axes = ["model", "budget", "method", "label_budget", "source_peft"]
    if per_task:
        axes += ["task", "metric_name"]
    for key, data in joined.groupby(axes, dropna=False):
        summary = dict(zip(axes, key))
        gap = data.gap.dropna().to_numpy()
        summary.update(mean_quality=float(data["mean"].mean()), conditions=len(data),
                       paired_conditions=len(gap), gap_to_baseline=float(gap.mean()) if len(gap) else None,
                       paired_seed_rows=int(data.paired_seeds.sum()),
                       wins=int((gap > 0).sum()), coverage=frame.attrs["coverage"]["status"],
                       gap_ci_low=None, gap_ci_high=None,
                       task_grouped_ci_low=None, task_grouped_ci_high=None)
        if len(gap) > 1:
            means = rng.choice(gap, size=(n_bootstrap, len(gap)), replace=True).mean(axis=1)
            summary["gap_ci_low"], summary["gap_ci_high"] = np.quantile(means, [0.025, 0.975])
            task_gaps = data.groupby("task").gap.mean().dropna().to_numpy()
            if len(task_gaps) > 1:
                task_means = rng.choice(task_gaps, size=(n_bootstrap, len(task_gaps)), replace=True).mean(axis=1)
                summary["task_grouped_ci_low"], summary["task_grouped_ci_high"] = np.quantile(task_means, [0.025, 0.975])
        summaries.append(summary)
    seed_means = frame.groupby([*axes, "seed"], dropna=False).metric.mean().reset_index()
    seed_summary = seed_means.groupby(axes, dropna=False).metric.agg(seed_sd="std", seeds="count").reset_index()
    return joined, pd.DataFrame(summaries).merge(seed_summary, on=axes, validate="one_to_one")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="*", type=Path, default=[])
    parser.add_argument("--baseline", default="less")
    parser.add_argument("--expected-grid", type=Path,
                        help="JSON list of planned cells, for external results without launch manifests.")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Report completed cells and matched baseline seeds; save missing-cell counts.")
    parser.add_argument("--pool-timings", type=Path)
    parser.add_argument("--hf-manifest", type=Path)
    parser.add_argument("--baseline-per-peft-gpu-h", type=float,
                        help="Measured LESS datastore plus all task rankings per configuration.")
    parser.add_argument("--pcu-per-peft-gpu-h", type=float,
                        help="Measured PCU online selection cost summed over the same tasks.")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    with launch_scope(args.out_dir, entrypoint=__file__, arguments=vars(args)):
        if not args.results and args.pool_timings is None:
            parser.error("supply --results and/or --pool-timings")
        if args.bootstrap_samples < 1:
            parser.error("--bootstrap-samples must be positive")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.results:
            expected = json.loads(args.expected_grid.read_text()) if args.expected_grid else None
            frame = result_frame(args.results, expected_grid=expected, allow_partial=args.allow_partial)
            (args.out_dir / "coverage.json").write_text(json.dumps(frame.attrs["coverage"], indent=2) + "\n")
            (args.out_dir / "expected_grid.json").write_text(
                json.dumps(frame.attrs["expected_grid"], indent=2) + "\n")
            cells, quality = aggregate_quality(frame, args.baseline, args.bootstrap_samples)
            cells.to_csv(args.out_dir / "quality_cells.csv", index=False)
            quality.to_csv(args.out_dir / "quality_summary.csv", index=False)
            _, per_task = aggregate_quality(frame, args.baseline, args.bootstrap_samples, per_task=True)
            per_task.to_csv(args.out_dir / "per_task.csv", index=False)
            config_axes = ["model", "budget", "method", "label_budget", "source_peft", "peft"]
            config_seeds = frame.groupby([*config_axes, "seed"]).metric.mean().reset_index()
            config_summary = config_seeds.groupby(config_axes).metric.agg(mean="mean", sd="std", seeds="count").reset_index()
            config_summary.to_csv(args.out_dir / "per_configuration.csv", index=False)
            # Baselines are compared on paired PEFT/task cells; no resampling of
            # task-native metrics with different numerical scales is performed.
            comparisons = []
            for baseline in ("less", "rds_plus", "grad_sim"):
                if baseline not in set(frame.method):
                    continue
                _, paired = aggregate_quality(frame, baseline, args.bootstrap_samples, per_task=True)
                paired["baseline"] = baseline
                comparisons.append(paired)
            if comparisons:
                pd.concat(comparisons, ignore_index=True).to_csv(args.out_dir / "per_task_comparisons.csv", index=False)
            if args.hf_manifest:
                manifest = json.loads(args.hf_manifest.read_text())
                costs = {row["label_budget"]: manifest["shared_preparation"]["gpu_hours"] + row["cost"]["gpu_hours"]
                         for row in manifest["runs"]}
                budget = quality[quality.label_budget > 0].copy()
                budget["offline_gpu_h"] = budget.label_budget.map(costs)
                if budget.offline_gpu_h.isna().any():
                    raise ValueError("HF manifest does not cover every quality row")
                if (args.baseline_per_peft_gpu_h is None) != (args.pcu_per_peft_gpu_h is None):
                    parser.error("supply both measured per-PEFT costs to compute break-even")
                if args.baseline_per_peft_gpu_h is not None:
                    delta = args.baseline_per_peft_gpu_h - args.pcu_per_peft_gpu_h
                    budget["break_even_pefts"] = budget.offline_gpu_h / delta if delta > 0 else np.inf
                budget.to_csv(args.out_dir / "hf_budget.csv", index=False)
        if args.pool_timings:
            timings = pd.read_json(args.pool_timings, lines=True)
            timings.groupby("pool_size").mean(numeric_only=True).drop(columns=["repeat"], errors="ignore").to_csv(
                args.out_dir / "pool_scaling.csv")
        print(args.out_dir)


if __name__ == "__main__":
    main()
