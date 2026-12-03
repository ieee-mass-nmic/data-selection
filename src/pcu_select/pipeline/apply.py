"""Apply pipeline: given trained scorer, select subset for target PEFT/task.

See design doc §15.2.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np

from pcu_select.cost.accounting import CostAccountant
from pcu_select.features.cache import FeatureCache
from pcu_select.ood.calibration import (
    OODStats, apply_calibration, is_ood, load_calibration, load_support,
    structural_support_level,
)
from pcu_select.peft_space.encoder import encode_peft
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.scorer.inference import ScorerInference, InferenceConfig
from pcu_select.selection.budget import resolve_budget
from pcu_select.utils.seeding import stable_hash
from pcu_select.selection.adaptive_quota import QuotaConfig
from pcu_select.selection.cluster import ClusterConfig
from pcu_select.selection.selector import SelectorConfig, select
from pcu_select.types import (
    ApplyConfig,
    DatasetLike,
    PEFTConfig,
    TaskConfig,
    WorkDirLayout,
)
from pcu_select.utils import get_logger


def run_apply(
    *,
    candidate_pool: DatasetLike,
    peft_target: PEFTConfig,
    task_target: TaskConfig,
    budget: int | float,
    scorer_ckpt: Path | str,
    cfg: ApplyConfig,
    workdir: Path | str,
    ood_stats: OODStats | None = None,
    calibration_ckpt: Path | str | None = None,
    scores_out: dict | None = None,
    fallback_workdir: Path | str | None = None,
    support_policy: str = "deployment",
) -> list[str]:
    layout = WorkDirLayout(Path(workdir))
    accountant = CostAccountant(layout.cost / "accounting.jsonl", device=cfg.device)
    with accountant.operation("apply", n_samples=len(candidate_pool),
                              peft_id=peft_target.peft_id, task_id=task_target.task_id):
        if support_policy not in {"deployment", "zero_shot"}:
            raise ValueError("support_policy must be deployment or zero_shot")
        if support_policy == "zero_shot" and calibration_ckpt is not None:
            raise ValueError("zero-shot evaluation cannot use a calibration head")
        log = get_logger("pipeline.apply")
        cache = FeatureCache(layout.features)
        cache.validate_protocol({"n_layers_total": cfg.n_layers_total,
                                 "n_layers_signature": cfg.n_layers_signature})

        candidate_ids = [sample.sample_id for sample in candidate_pool]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("candidate_pool contains duplicate sample_id values")
        n = len(candidate_ids)
        budget_int = resolve_budget(budget, n)
        sites = SiteSpace.uniform(n_layers_total=cfg.n_layers_total, k=cfg.n_layers_signature)
        support = load_support(scorer_ckpt)
        level = structural_support_level(peft_target, sites, support)
        route = "pcu_zero_shot" if support_policy == "zero_shot" else "pcu"
        calibration_sha256 = None
        fallback_metadata = None

        with accountant.stage("apply_score", n_samples=n, peft_id=peft_target.peft_id,
                              task_id=task_target.task_id):
            z_p = encode_peft(peft_target, sites)[None, :]
            target_is_ood = ood_stats is not None and is_ood(z_p[0], ood_stats)
            if target_is_ood:
                log.info("Mahalanobis diagnostic is OOD; deployment uses structural level %s", level)
            if (support_policy == "deployment" and level in ("L1", "L2")
                    and not (cfg.enable_calibration and calibration_ckpt is not None)):
                from pcu_select.baselines.influence import load_influence
                route = "less"
                try:
                    mu, fallback_metadata = load_influence(
                        fallback_workdir or layout.root, "less", peft_target.peft_id,
                        task_target.task_id, candidate_ids)
                except FileNotFoundError as error:
                    raise ValueError(
                        f"{level} target requires a compatible calibration head or verified per-target "
                        "LESS artifacts; run build_influence.py --method less for this PEFT/task "
                        "before applying the selector"
                    ) from error
                sigma = np.zeros_like(mu)
            else:
                z_x = _load_z_x(cache, candidate_ids)
                z_t = _load_z_t(layout, task_target)[None, :]
                scorer = ScorerInference(scorer_ckpt, cfg=InferenceConfig(device=cfg.device))
                mu, sigma = scorer.score(z_x, z_p, z_t)
                if cfg.enable_calibration and calibration_ckpt is not None:
                    head = load_calibration(calibration_ckpt, expected_metadata={
                        "peft_id": peft_target.peft_id, "task_id": task_target.task_id,
                        "scorer_sha256": hashlib.sha256(Path(scorer_ckpt).read_bytes()).hexdigest(),
                    })
                    mu = apply_calibration(head, mu=mu, z_x=z_x, z_p=z_p, z_t=z_t)
                    route = "pcu_calibrated"
                    calibration_sha256 = hashlib.sha256(Path(calibration_ckpt).read_bytes()).hexdigest()
                    log.info(f"applied calibration head from {calibration_ckpt}")

        with accountant.stage("apply_select", n_samples=n, peft_id=peft_target.peft_id,
                              task_id=task_target.task_id):
            if route == "less":
                selected_ids = [candidate_ids[i] for i in np.argsort(-mu, kind="stable")[:budget_int]]
            else:
                joint = _load_joint_embeddings(cache, candidate_ids)
                result = select(
                    sample_ids=candidate_ids,
                    mu=mu,
                    sigma=sigma,
                    joint_embeddings=joint,
                    budget=budget_int,
                    cfg=SelectorConfig(
                        lambda_unc=cfg.lambda_unc,
                        quota=QuotaConfig(
                            alpha=cfg.cluster_alpha,
                            min_cluster_size=cfg.min_cluster_size,
                        ),
                        cluster=ClusterConfig(k=cfg.cluster_k),
                    ),
                )
                selected_ids = result.selected_ids
        request_id = stable_hash({"peft": peft_target.peft_id, "task": task_target.task_id,
                                 "ids": candidate_ids, "budget": budget_int,
                                 "scorer": str(Path(scorer_ckpt).resolve()), "config": vars(cfg),
                                 "support_policy": support_policy,
                                 "route": route, "calibration_sha256": calibration_sha256,
                                 "fallback_scores_sha256": (fallback_metadata or {}).get("scores_sha256")})
        out_dir = layout.selection / request_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "selected.txt").write_text("\n".join(selected_ids))
        np.savez_compressed(out_dir / "scores.npz", sample_ids=np.asarray(candidate_ids),
                            mu=mu, sigma=sigma,
                            score=mu if route == "less" else mu - cfg.lambda_unc * sigma)
        (out_dir / "request.json").write_text(json.dumps({
            "peft_id": peft_target.peft_id, "task_id": task_target.task_id,
            "budget": budget_int, "pool_size": len(candidate_ids),
            "scorer_checkpoint": str(scorer_ckpt) if route != "less" else None,
            "calibration_checkpoint": str(calibration_ckpt) if calibration_ckpt else None,
            "config": vars(cfg), "route": route,
            "score_rule": "influence" if route == "less" else "mu - lambda_unc * sigma",
        }, indent=2))
        (out_dir / "routing.json").write_text(json.dumps({
            "support_level": level, "route": route, "mahalanobis_ood": target_is_ood,
            "support_policy": support_policy,
            "calibration_sha256": calibration_sha256, "fallback_metadata": fallback_metadata,
        }, indent=2))
        log.info(f"selected {len(selected_ids)} samples → {out_dir}")
        if scores_out is not None:
            scores_out.update(sample_ids=candidate_ids, mu=mu, sigma=sigma, output_dir=out_dir,
                              support_level=level, route=route, support_policy=support_policy,
                              prerequisite_costs=fallback_metadata)
        return selected_ids


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _load_z_x(cache: FeatureCache, sample_ids: list[str] | None = None) -> np.ndarray:
    feats = cache.read_features()
    ids = sample_ids if sample_ids is not None else cache.read_sample_id_index()
    _ensure_cached(ids, feats)
    if not ids:
        dim = len(next(iter(feats.values())).as_z_x()) if feats else 0
        return np.zeros((0, dim), dtype=np.float32)
    rows = [feats[i].as_z_x() for i in ids]
    return np.stack(rows, axis=0)


def _load_joint_embeddings(cache: FeatureCache, sample_ids: list[str] | None = None) -> np.ndarray:
    feats = cache.read_features()
    ids = sample_ids if sample_ids is not None else cache.read_sample_id_index()
    _ensure_cached(ids, feats)
    if not ids:
        dim = len(next(iter(feats.values())).e_x.joint) if feats else 0
        return np.zeros((0, dim), dtype=np.float32)
    return np.stack([feats[i].e_x.joint for i in ids], axis=0)


def _ensure_cached(ids: list[str], feats: Mapping[str, object]) -> None:
    missing = [sid for sid in ids if sid not in feats]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        raise ValueError(f"candidate_pool has {len(missing)} sample_id(s) missing from feature cache: {preview}{suffix}")


def _load_z_t(layout: WorkDirLayout, task: TaskConfig) -> np.ndarray:
    """Load pre-computed z_t for the task. The offline pipeline persists this
    when sketch features are extracted."""
    p = layout.task / f"z_t_{task.task_id}.npy"
    if not p.exists():
        raise FileNotFoundError(
            f"Pre-computed z_t for task {task.name} not found at {p}. "
            "Run offline pipeline or `scripts/encode_task.py` first."
        )
    return np.load(p)
