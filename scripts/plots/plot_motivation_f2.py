"""Plot the measured cross-PEFT transfer matrix, source rows and target columns.

Each task's seed-averaged metric is divided by its matched target diagonal,
then the ratios are macro-averaged over tasks. Random and RDS+ controls share
that normalization. Run with --results MOT_F2.jsonl --out-dir figs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _common import load_df, normalized_transfer, savefig, select_panel
from pcu_select.experiments import PEFT_REGISTRY


def _heatmap(ax, matrix, pefts, title):
    finite = matrix[np.isfinite(matrix)]
    lower = min(float(finite.min()), 1.) if finite.size else 0.
    upper = max(float(finite.max()), 1.) if finite.size else 1.
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap="RdYlGn", vmin=lower,
                   vmax=upper if upper > lower else lower + .01, aspect="auto")
    ax.set_xticks(range(len(pefts)), pefts, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(pefts)), pefts, fontsize=7)
    ax.set_xlabel("target PEFT (trained)")
    ax.set_ylabel("source PEFT (selection)")
    for i, j in np.ndindex(matrix.shape):
        text = f"{matrix[i, j]:.2f}" if np.isfinite(matrix[i, j]) else "—"
        ax.text(j, i, text, ha="center", va="center", fontsize=7)
    ax.set_title(title)
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--expected-grid", type=Path, help="Declared cell JSON for external results.")
    parser.add_argument("--out-dir", type=Path, default=Path("figs"))
    parser.add_argument("--budget", type=float)
    parser.add_argument("--model")
    parser.add_argument("--select-signal", choices=["peft_grad", "less", "u_hi"])
    args = parser.parse_args()
    df = select_panel(load_df(args.results, expected_grid=args.expected_grid), budget=args.budget, model=args.model)
    if args.select_signal:
        df = df[df.select_signal.isna() | (df.select_signal == args.select_signal)]
    transfer = df[df.method == "transfer"]
    if transfer.empty:
        raise ValueError("no transfer rows match the requested signal")
    if transfer.select_signal.nunique() > 1:
        raise ValueError("multiple selection signals; choose --select-signal")
    pefts = [p for p in PEFT_REGISTRY if p in set(transfer.src_peft) | set(transfer.tgt_peft)]
    normalized = normalized_transfer(transfer)
    raw = normalized.pivot_table(index="src_peft", columns="tgt_peft", values="metric", aggfunc="mean").reindex(index=pefts, columns=pefts)
    matrix = normalized.pivot_table(index="src_peft", columns="tgt_peft", values="normalized", aggfunc="mean").reindex(index=pefts, columns=pefts)
    diagonal = normalized[normalized.src_peft == normalized.tgt_peft][["task", "tgt_peft", "diagonal"]]
    controls = df[df.method.isin(["transfer_random", "transfer_agnostic"])].groupby(
        ["method", "task", "tgt_peft"], as_index=False).metric.mean().merge(
            diagonal, on=["task", "tgt_peft"], how="left", validate="many_to_one")
    controls["normalized"] = controls.metric / controls.diagonal.where(controls.diagonal.abs() > 1e-12)
    agnostic = controls[controls.method == "transfer_agnostic"].groupby("tgt_peft").normalized.mean().reindex(pefts)
    control_matrix = np.repeat(agnostic.to_numpy()[None, :], len(pefts), axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(2.2 * len(pefts) + 2, len(pefts) + 2))
    for ax, values, title in ((axes[0], matrix.to_numpy(), "PEFT-specific source"),
                               (axes[1], control_matrix, "RDS+ source")):
        im = _heatmap(ax, values, pefts, title)
        fig.colorbar(im, ax=ax, fraction=.046, pad=.04, label="metric / matched diagonal")
    fig.tight_layout()
    savefig(fig, args.out_dir, "F2_transfer.png")
    plt.close(fig)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out_dir / "F2_transfer_raw.csv", index_label="source\\target")
    matrix.to_csv(args.out_dir / "F2_transfer_normalized.csv", index_label="source\\target")
    controls.to_csv(args.out_dir / "F2_transfer_controls.csv", index=False)


if __name__ == "__main__":
    main()
