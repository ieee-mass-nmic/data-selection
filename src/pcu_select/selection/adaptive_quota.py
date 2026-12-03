"""Adaptive cluster budget allocation. See design doc §12.3, §12.4."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class QuotaConfig:
    alpha: float = 0.6
    top_pct_for_cluster_value: float = 0.10
    min_cluster_size: int | None = None


def compute_cluster_values(
    *,
    q_scores: np.ndarray,
    cluster_ids: np.ndarray,
    top_pct: float,
) -> dict[int, float]:
    """v_k = mean of top-pct fraction of q in cluster k."""
    out: dict[int, float] = {}
    for k in np.unique(cluster_ids):
        mask = cluster_ids == k
        qs = q_scores[mask]
        if qs.size == 0:
            out[int(k)] = 0.0
            continue
        m = max(1, int(math.ceil(qs.size * top_pct)))
        top_m = np.partition(qs, -m)[-m:]
        out[int(k)] = float(np.mean(top_m))
    return out


def allocate_cluster_budgets(
    *,
    cluster_values: dict[int, float],
    cluster_sizes: dict[int, int],
    total_budget: int,
    alpha: float,
    min_cluster_size: int | None = None,
) -> dict[int, int]:
    """Apply the paper's positive-part weights and deterministic remainders.

    Nonpositive clusters receive no allocation. If their exclusion makes B
    infeasible, fail explicitly instead of silently shifting scores or selecting
    lower-quality clusters. Alpha zero is the explicit size-only ablation.
    Optional floors apply only to eligible clusters and are not used in the
    paper's default protocol.
    """
    if set(cluster_values) != set(cluster_sizes):
        raise ValueError("cluster values and sizes must have identical keys")
    if not 0 <= alpha <= 1 or total_budget < 0 or int(total_budget) != total_budget:
        raise ValueError("alpha must be in [0, 1] and total_budget a nonnegative integer")
    keys = sorted(cluster_values)
    raw_values = np.array([cluster_values[k] for k in keys], dtype=np.float64)
    sizes_arr = np.array([cluster_sizes[k] for k in keys], dtype=np.float64)
    if not np.isfinite(raw_values).all() or np.any(sizes_arr < 0) or np.any(sizes_arr != np.floor(sizes_arr)):
        raise ValueError("cluster values must be finite and sizes nonnegative integers")
    if min_cluster_size is not None and min_cluster_size < 0:
        raise ValueError("min_cluster_size must be nonnegative")
    value_term = np.ones_like(raw_values) if alpha == 0 else np.maximum(raw_values, 0.0) ** alpha
    weights = value_term * sizes_arr ** (1 - alpha)
    weights[sizes_arr == 0] = 0
    capacity = int(sizes_arr[weights > 0].sum())
    if total_budget > capacity:
        raise ValueError(
            f"selection budget {total_budget} exceeds positive-value cluster capacity {capacity}; "
            "the paper quota cannot allocate nonpositive clusters")

    floor = {k: 0 for k in keys}
    if min_cluster_size:
        floor = {k: min(int(min_cluster_size), cluster_sizes[k]) if weights[i] > 0 else 0
                 for i, k in enumerate(keys)}
        over_floor = sum(floor.values()) - total_budget
        if over_floor > 0:
            # too many floors to fit the budget; shed from least-valuable clusters
            for i in np.argsort(weights, kind="stable"):
                if over_floor <= 0:
                    break
                k = keys[i]
                cut = min(floor[k], over_floor)
                floor[k] -= cut
                over_floor -= cut

    z = float(weights.sum()) if np.any(weights > 0) else 1.0
    remaining_budget = max(total_budget - sum(floor.values()), 0)
    raw = remaining_budget * weights / z
    # round + cap by cluster size; redistribute leftover greedily by weight
    b = {k: min(floor[k] + int(round(raw[i])), cluster_sizes[k]) for i, k in enumerate(keys)}
    remaining = total_budget - sum(b.values())
    if remaining > 0:
        order = np.argsort(-weights, kind="stable")
        for i in order:
            if remaining <= 0:
                break
            if weights[i] <= 0:
                continue
            k = keys[i]
            slack = cluster_sizes[k] - b[k]
            take = min(slack, remaining)
            b[k] += take
            remaining -= take
    elif remaining < 0:
        # over-allocated; trim from clusters with smallest weight, never below floor
        order = np.argsort(weights, kind="stable")
        for i in order:
            if remaining >= 0:
                break
            k = keys[i]
            cut = min(b[k] - floor[k], -remaining)
            b[k] -= cut
            remaining += cut
    return b


def pick_top_in_clusters(
    *,
    sample_ids: list[str],
    q_scores: np.ndarray,
    cluster_ids: np.ndarray,
    cluster_budgets: dict[int, int],
) -> list[str]:
    """Within each cluster k, pick top b_k by q. Return list of sample_ids."""
    picked: list[str] = []
    sample_arr = np.array(sample_ids)
    for k, b in cluster_budgets.items():
        if b <= 0:
            continue
        mask = cluster_ids == k
        qs = q_scores[mask]
        ids = sample_arr[mask]
        if qs.size <= b:
            picked.extend(ids.tolist())
            continue
        order = np.argsort(-qs, kind="stable")[:b]
        picked.extend(ids[order].tolist())
    return picked
