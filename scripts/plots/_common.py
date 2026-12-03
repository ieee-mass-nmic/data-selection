"""Shared helpers for the figure scripts (design §9 figure templates).

Every plot script reads the flat ResultRow JSONL written by the runners, so the
figures never touch heavy artifacts. matplotlib is an optional dependency:
    pip install -e ".[viz]"
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pcu_select.experiments.reporting import result_frame

# A stable, colorblind-friendly order/label for the methods we plot repeatedly.
METHOD_LABELS = {
    "random": "Random", "balanced_random": "Balanced-Random", "length": "Length",
    "loss": "Loss", "perplexity": "PPL", "ifd": "IFD", "s2l": "S2L",
    "embedding_nn": "Emb-NN", "rds_plus": "RDS+", "diversity": "Diversity",
    "grad_sim": "Influence", "site_proxy": "Site-weighted proxy",
    "peft_grad": "PEFT parameter-gradient", "less": "LESS", "pcu": "PCU-Select (ours)",
}


def load_df(results_path: Path | str, *, expected_grid: Path | None = None,
            require_metric: bool = True, allow_partial: bool = False) -> pd.DataFrame:
    plan = json.loads(expected_grid.read_text()) if expected_grid is not None else None
    df = result_frame([Path(results_path)], expected_grid=plan, require_metric=require_metric,
                      allow_partial=allow_partial)
    # explode commonly-used extra fields into columns for convenience
    for key in ("axis", "sub", "src_peft", "tgt_peft", "level", "d2", "mode",
                "is_ood", "n_selected", "support_group", "ood_threshold", "select_signal"):
        df[key] = df["extra"].map(lambda e, k=key: e.get(k))
    return df


def savefig(fig, out_dir: Path | str, name: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, bbox_inches="tight", dpi=150)
    print(f"wrote {path}")
    return path


def method_label(m: str) -> str:
    return METHOD_LABELS.get(m, m)


def select_panel(df: pd.DataFrame, *, budget=None, model=None) -> pd.DataFrame:
    """Keep one budget/backbone panel so unrelated experiment axes stay separate."""
    import numpy as np
    if budget is not None:
        df = df[np.isclose(df["budget"], budget)]
    if model is not None:
        df = df[df["model"] == model]
    if df.empty:
        raise ValueError("no result rows match the requested budget/model")
    for column in ("budget", "model"):
        if df[column].nunique() != 1:
            raise ValueError(f"multiple {column} values; select one with --{column}")
    return df.copy()


def seed_macro_summary(df: pd.DataFrame, groups: list[str], value: str = "metric") -> pd.DataFrame:
    """Macro-average conditions per seed, then report mean and sample SD over seeds."""
    per_seed = df.groupby([*groups, "seed"], dropna=False)[value].mean().reset_index()
    return per_seed.groupby(groups, dropna=False)[value].agg(["mean", "std", "count"]).reset_index()


def seed_errorbars(ax, x, summary: pd.DataFrame, *, color=None, capsize=3) -> None:
    """Draw sample-SD bars only where at least two seeds were measured."""
    import numpy as np

    measured = (summary["count"] > 1) & np.isfinite(summary["std"])
    if measured.any():
        ax.errorbar(np.asarray(x)[measured], summary.loc[measured, "mean"],
                    yerr=summary.loc[measured, "std"], fmt="none", color=color, capsize=capsize)


def normalized_transfer(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize seed-averaged source/target cells by each task's matched target."""
    import numpy as np
    means = df.groupby(["task", "src_peft", "tgt_peft"], as_index=False)["metric"].mean()
    diagonal = means[means["src_peft"] == means["tgt_peft"]][["task", "tgt_peft", "metric"]]
    diagonal = diagonal.rename(columns={"metric": "diagonal"})
    means = means.merge(diagonal, on=["task", "tgt_peft"], how="left", validate="many_to_one")
    means["normalized"] = means["metric"] / means["diagonal"].where(means["diagonal"].abs() > 1e-12)
    means["normalized"] = means["normalized"].replace([np.inf, -np.inf], np.nan)
    return means
