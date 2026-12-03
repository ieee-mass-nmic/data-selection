"""Condition-matched rank targets used by scorer training and active sampling."""

import numpy as np
import pandas as pd


def rank_normalize_proxy(labels: pd.DataFrame) -> pd.DataFrame:
    """Convert raw gradient cosines to [0, 1] ranks within each (PEFT, task)."""
    labels = labels.copy()
    if labels.duplicated(["sample_id", "peft_id", "task_id"]).any():
        raise ValueError("proxy labels must contain each triple exactly once")
    if not np.isfinite(labels.u_lo.to_numpy()).all():
        raise ValueError("proxy labels must be finite")
    buckets = labels.groupby(["peft_id", "task_id"])["u_lo"]
    labels["u_lo"] = (buckets.rank(method="average") - 1) / (buckets.transform("size") - 1).clip(lower=1)
    return labels
