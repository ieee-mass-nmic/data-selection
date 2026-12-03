"""E4 figures from measured configuration, overlap, and mismatch results.

    python scripts/plots/plot_e4.py --results runs/exp1/results/E4.jsonl \
        --overlap runs/exp1/results/E4_overlap.json --out-dir figs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import (load_df, method_label, normalized_transfer, savefig, seed_errorbars,
                     seed_macro_summary, select_panel)
from pcu_select.experiments import PEFT_REGISTRY


def _config_distance(a: str, b: str) -> float:
    """The paper's log-rank, placement, and module-set distance."""
    first, second = PEFT_REGISTRY[a], PEFT_REGISTRY[b]
    return float(abs(np.log2(max(first.rank or 1, 1)) - np.log2(max(second.rank or 1, 1)))
                 + (first.layer_range != second.layer_range)
                 + (first.modules_key != second.modules_key))


def draw_mismatch(df, out_dir, name="F5_mismatch.png"):
    rows = df[df.method == "pcu_mismatch"]
    if rows.empty:
        return
    normalized = normalized_transfer(rows)
    configs = [p for p in PEFT_REGISTRY if p in set(rows.src_peft) | set(rows.tgt_peft)]
    table = normalized.pivot_table(index="src_peft", columns="tgt_peft", values="normalized",
                                    aggfunc="mean").reindex(index=configs, columns=configs)
    matrix = table.to_numpy()
    finite = matrix[np.isfinite(matrix)]
    low, high = (min(float(finite.min()), 1.), max(float(finite.max()), 1.)) if finite.size else (0., 1.)
    fig, ax = plt.subplots(figsize=(len(configs) + 2, len(configs) + 1))
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap="RdYlGn", vmin=low,
                   vmax=high if high > low else low + .01, aspect="auto")
    ax.set_xticks(range(len(configs)), configs, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(configs)), configs, fontsize=7)
    ax.set_xlabel("target config (trained)")
    ax.set_ylabel("source config (selection)")
    for i, j in np.ndindex(matrix.shape):
        label = f"{matrix[i, j]:.2f}" if np.isfinite(matrix[i, j]) else "—"
        ax.text(j, i, label, ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="metric / matched diagonal")
    ax.set_title("E4: configuration mismatch")
    savefig(fig, out_dir, name)
    plt.close(fig)
    table.to_csv(Path(out_dir) / "E4_mismatch_normalized.csv", index_label="source\\target")
    normalized.to_csv(Path(out_dir) / "E4_mismatch_by_task.csv", index=False)


def draw_overlap(overlap, out_dir, name="F6_config_vs_selection.png"):
    from scipy.stats import spearmanr
    fig, ax = plt.subplots(figsize=(6, 4))
    pairs = []
    correlations = []
    for method, matrix in overlap["overlap"].items():
        configs = list(matrix)
        xs, ys = [], []
        for i, source in enumerate(configs):
            for target in configs[i + 1:]:
                distance = _config_distance(source, target)
                difference = 1. - matrix[source][target]
                xs.append(distance)
                ys.append(difference)
                pairs.append({"method": method, "source": source, "target": target,
                              "distance": distance, "selection_difference": difference})
        rho = float(spearmanr(xs, ys).statistic) if len(xs) > 1 and np.ptp(xs) and np.ptp(ys) else float("nan")
        leave_one = []
        for held_out in configs:
            subset = [pair for pair in pairs if pair["method"] == method
                      and held_out not in (pair["source"], pair["target"])]
            distances = [pair["distance"] for pair in subset]
            differences = [pair["selection_difference"] for pair in subset]
            if len(subset) > 1 and np.ptp(distances) and np.ptp(differences):
                leave_one.append(float(spearmanr(distances, differences).statistic))
        correlations.append({"method": method, "rho": rho, "n_pairs": len(xs),
                             "leave_one_config_min": min(leave_one) if leave_one else float("nan"),
                             "leave_one_config_max": max(leave_one) if leave_one else float("nan")})
        label = method_label(method) + (f" (ρ={rho:.3f})" if np.isfinite(rho) else "")
        ax.scatter(xs, ys, label=label, alpha=.7, s=60 if method == "pcu" else 30)
    ax.set_xlabel("configuration distance (rank / placement / modules)")
    ax.set_ylabel("selection difference (1 − Jaccard)")
    ax.set_title("E4: configuration and selection difference")
    ax.legend()
    savefig(fig, out_dir, name)
    plt.close(fig)
    pd.DataFrame(pairs).to_csv(Path(out_dir) / "E4_selection_pairs.csv", index=False)
    pd.DataFrame(correlations).to_csv(Path(out_dir) / "E4_selection_correlations.csv", index=False)


def draw_performance(df, out_dir, name="E4b_per_config_perf.png"):
    rows = df[df["sub"] == "E4b"]
    if rows.empty:
        return
    stats = seed_macro_summary(rows, ["peft", "method"])
    configs = [p for p in PEFT_REGISTRY if p in set(rows.peft)]
    methods = list(rows.method.unique())
    x, width = np.arange(len(configs)), .8 / len(methods)
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(configs)), 5))
    for i, method in enumerate(methods):
        values = stats[stats.method == method].set_index("peft").reindex(configs)
        positions = x + (i - (len(methods) - 1) / 2) * width
        ax.bar(positions, values["mean"], width, label=method_label(method))
        seed_errorbars(ax, positions, values, color="black", capsize=2)
    ax.set_xticks(x, configs, rotation=25, ha="right")
    ax.set_ylabel("task-native metric (%)")
    ax.set_title("E4: per-configuration performance")
    ax.legend(ncol=min(4, len(methods)), fontsize=8)
    savefig(fig, out_dir, name)
    plt.close(fig)
    stats.to_csv(Path(out_dir) / "E4_per_config_performance.csv", index=False)


def create_figures(results, overlap_path, out_dir, *, budget=None, model=None,
                   report_names=False, expected_grid=None):
    overlap = json.loads(Path(overlap_path).read_text())
    selected_budget = overlap["budget"] if budget is None else budget
    if not np.isclose(selected_budget, overlap["budget"]):
        raise ValueError("--budget and overlap artifact budget differ")
    df = select_panel(load_df(results, expected_grid=expected_grid), budget=selected_budget, model=model)
    names = (("E4c_mismatch_heatmap.png", "E4a_config_vs_selection.png") if report_names else
             ("F5_mismatch.png", "F6_config_vs_selection.png"))
    draw_mismatch(df, out_dir, names[0])
    draw_overlap(overlap, out_dir, names[1])
    draw_performance(df, out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--expected-grid", type=Path, help="Declared cell JSON for external results.")
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("figs"))
    parser.add_argument("--budget", type=float)
    parser.add_argument("--model")
    args = parser.parse_args()
    create_figures(args.results, args.overlap, args.out_dir, budget=args.budget, model=args.model,
                   expected_grid=args.expected_grid)


if __name__ == "__main__":
    main()
