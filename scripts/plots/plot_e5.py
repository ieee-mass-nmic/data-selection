"""E5: paired performance gaps by support level and calibration budget.

    python scripts/plots/plot_e5.py --results runs/exp1/results/E5.jsonl --out-dir figs
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _common import load_df, method_label, savefig, seed_errorbars, seed_macro_summary, select_panel


LEVELS = ["L0", "L1", "L2-LN", "L2-Prompt"]


def paired_gaps(df, reference="less"):
    keys = ["peft", "task", "budget", "seed", "model"]
    ref = df[df.method == reference].groupby(keys, as_index=False).metric.mean()
    if ref.empty:
        raise ValueError(f"no {reference} reference rows; run the matching reference cells first")
    pcu = df[df.method.str.startswith("pcu_")].copy()
    pcu["mode"] = pcu.method.str.removeprefix("pcu_")
    pcu["support_group"] = pcu.apply(lambda row: row.support_group or (
        "L2-LN" if row.peft == "LN" else "L2-Prompt" if row.peft in ("PRE-l16", "PT-l32")
        else row.level), axis=1)
    joined = pcu.merge(ref.rename(columns={"metric": "reference_metric"}), on=keys,
                       how="left", validate="many_to_one")
    if joined.reference_metric.isna().any():
        raise ValueError("some PCU cells lack a matching task/PEFT/budget/seed reference result")
    joined["gap"] = joined.reference_metric - joined.metric
    return joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--expected-grid", type=Path, help="Declared cell JSON for external results.")
    parser.add_argument("--out-dir", type=Path, default=Path("figs"))
    parser.add_argument("--budget", type=float)
    parser.add_argument("--model")
    parser.add_argument("--reference-method", default="less")
    args = parser.parse_args()
    df = select_panel(load_df(args.results, expected_grid=args.expected_grid), budget=args.budget, model=args.model)
    joined = paired_gaps(df, args.reference_method)
    summary = seed_macro_summary(joined, ["support_group", "mode"], "gap")
    levels = [level for level in LEVELS if level in set(joined.support_group)]
    levels += sorted(set(joined.support_group) - set(levels))
    modes = sorted(set(joined["mode"]), key=lambda mode: (mode != "zeroshot",
                  int(mode[3:]) if mode.startswith("cal") and mode[3:].isdigit() else 0, mode))
    x, width = np.arange(len(levels)), .8 / max(len(modes), 1)
    fig, ax = plt.subplots(figsize=(max(7, len(levels) * 1.6), 4.5))
    for i, mode in enumerate(modes):
        stats = summary[summary["mode"] == mode].set_index("support_group").reindex(levels)
        positions = x + (i - (len(modes) - 1) / 2) * width
        ax.bar(positions, stats["mean"], width, label=mode)
        seed_errorbars(ax, positions, stats, color="black")
    ax.set_xticks(x, levels)
    ax.axhline(0, color="grey", linewidth=.8)
    ax.set_xlabel("registry-relative structural support")
    reference = method_label(args.reference_method)
    ax.set_ylabel(f"{reference} − PCU-Select (percentage points)")
    ax.set_title("E5: zero-shot and calibrated selection")
    ax.legend()
    savefig(fig, args.out_dir, "F7_levels_modes.png")
    plt.close(fig)
    summary.to_csv(args.out_dir / "E5_support_gaps.csv", index=False)
    joined.to_csv(args.out_dir / "E5_paired_cells.csv", index=False)

    if joined.d2.dropna().empty:
        return
    zero = joined[joined["mode"] == "zeroshot"].groupby("peft", as_index=False).agg(
        d2=("d2", "mean"), gap=("gap", "mean"), is_ood=("is_ood", "first"))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(zero.d2, zero.gap, c=["crimson" if flag else "steelblue" for flag in zero.is_ood])
    for row in zero.itertuples():
        ax.annotate(row.peft, (row.d2, row.gap), fontsize=7, xytext=(3, 3), textcoords="offset points")
    thresholds = joined.ood_threshold.dropna().unique()
    if len(thresholds) == 1:
        ax.axvline(thresholds[0], color="grey", ls=":", label="OOD threshold")
        ax.legend()
    ax.set_xlabel("Mahalanobis squared distance")
    ax.set_ylabel(f"{reference} − zero-shot PCU (percentage points)")
    ax.set_title("E5: structural distance and zero-shot gap")
    savefig(fig, args.out_dir, "F8_d2_vs_degradation.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
