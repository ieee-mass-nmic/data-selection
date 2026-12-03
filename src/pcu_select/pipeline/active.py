"""Three-stage labeling with independent held-out triples and cumulative RankNorm.

Phase 3 expands neighborhoods of *already observed* ranking disagreements.
It never reads unqueried high-fidelity truth to decide which examples to label.
"""
from __future__ import annotations

import heapq
import json

import numpy as np
import pandas as pd

from pcu_select.hi_fidelity import phase1_stratified, split_budget
from pcu_select.hi_fidelity.sampler import TripleSample, boundary_rank_priority, cutoff_proximity
from pcu_select.scorer.inference import InferenceConfig, ScorerInference
from pcu_select.scorer.labels import rank_normalize_proxy
from pcu_select.selection.cluster import ClusterConfig, cluster_samples


def triple_key(triple):
    return triple.sample_id, triple.peft_id, triple.task_id


def run_active_labeling(*, meta_pool, pefts, tasks, cache, layout, cfg, labeler):
    from pcu_select.pipeline.offline import _scorer_lookups, run_scorer_training

    sample_ids = cache.read_sample_id_index()
    if set(sample_ids) != {s.sample_id for s in meta_pool}:
        raise ValueError("high-fidelity candidate pool must match the feature cache")
    available = len(sample_ids) * len(pefts) * len(tasks)
    if cfg.q_hi_total <= 0 or cfg.q_hi_eval < 0 or cfg.q_hi_total + cfg.q_hi_eval > available:
        raise ValueError(f"label budget exceeds {available} distinct triples or is nonpositive")
    if not np.isclose(sum(cfg.phase_split), 1) or any(x < 0 for x in cfg.phase_split):
        raise ValueError("phase_split must be nonnegative and sum to one")
    budgets = split_budget(cfg.q_hi_total, cfg.phase_split)
    if budgets.phase1 < 2 * len(pefts) * len(tasks):
        raise ValueError("phase 1 needs at least two labels per PEFT/task; increase q_hi_total")
    zx, zp, zt = _scorer_lookups(cache, layout)
    semantic_dim = cache.feature_dimensions()["semantic"]
    joint = np.stack([zx[sid][:semantic_dim] for sid in sample_ids])
    clusters = cluster_samples(sample_ids=sample_ids, joint_embeddings=joint,
                               cfg=ClusterConfig(seed=cfg.global_seed))
    del joint
    initial = phase1_stratified(sample_ids=sample_ids,
        sample_cluster=dict(zip(sample_ids, map(int, clusters.cluster_ids))), pefts=pefts, tasks=tasks,
        budget=budgets.phase1 + cfg.q_hi_eval, seed=cfg.global_seed)
    n_conditions = len(pefts) * len(tasks)
    if cfg.q_hi_eval and cfg.q_hi_eval < 2 * n_conditions:
        raise ValueError("held-out ranking needs at least two triples per PEFT/task")
    rng = np.random.default_rng(cfg.global_seed)
    phase1, heldout = [], []
    for peft in pefts:
        for task in tasks:
            size = 4 if cfg.q_hi_eval else 2
            if len(sample_ids) < size:
                raise ValueError("not enough samples for disjoint train/eval label coverage")
            ids = rng.choice(sample_ids, size=size, replace=False)
            phase1.extend(TripleSample(str(sid), peft.peft_id, task.task_id, 1) for sid in ids[:2])
            heldout.extend(TripleSample(str(sid), peft.peft_id, task.task_id, 0) for sid in ids[2:])
    excluded = {triple_key(t) for t in phase1 + heldout}
    for tri in initial:
        if triple_key(tri) in excluded:
            continue
        if len(heldout) < cfg.q_hi_eval:
            heldout.append(tri)
        elif len(phase1) < budgets.phase1:
            phase1.append(tri)
        else:
            break
        excluded.add(triple_key(tri))
    lo = pd.read_parquet(layout.labels / "lo_fidelity.parquet")
    lo = lo[lo.peft_id.isin([p.peft_id for p in pefts]) & lo.task_id.isin([t.task_id for t in tasks])]
    if len(lo) != available or lo.duplicated(["sample_id", "peft_id", "task_id"]).any():
        raise ValueError("low-fidelity labels must cover each requested triple exactly once")
    lo = rank_normalize_proxy(lo)
    raw_parts = []
    phases = []
    layout.labels.mkdir(parents=True, exist_ok=True)

    def label_phase(triples, phase):
        raw = labeler._compute_raw_deltas(triples)
        raw["phase"] = phase
        raw_parts.append(raw)
        raw_all = pd.concat(raw_parts, ignore_index=True)
        raw_all.to_parquet(layout.labels / "hi_raw.parquet", index=False)
        labels = labeler._aggregate(labeler._rank_norm_within_bucket(raw_all))
        labeler.save_labels(labels, layout.labels / "hi_fidelity.parquet")
        phases.extend({**vars(t), "phase": phase} for t in triples)
        pd.DataFrame(phases).to_parquet(layout.labels / "queried_triples.parquet", index=False)

    label_phase(phase1, 1)
    for phase, count in ((2, budgets.phase2), (3, budgets.phase3)):
        if not count:
            continue
        ckpt = run_scorer_training(cache=cache, layout=layout, cfg=cfg,
                                  output_dir=layout.scorer / f"active_phase{phase - 1}")
        scorer = ScorerInference(ckpt, cfg=InferenceConfig(device=cfg.device, bf16=False))
        observed = pd.read_parquet(layout.labels / "hi_fidelity.parquet")
        candidates = []
        for (pid, tid), group in lo.groupby(["peft_id", "task_id"], sort=True):
            group = group[[ (sid, pid, tid) not in excluded for sid in group.sample_id ]]
            if group.empty:
                continue
            ids = group.sample_id.tolist()
            mu = np.empty(len(ids), dtype=np.float32)
            sigma = np.empty(len(ids), dtype=np.float32)
            for start in range(0, len(ids), scorer.cfg.batch_size):
                stop = min(start + scorer.cfg.batch_size, len(ids))
                mu[start:stop], sigma[start:stop] = scorer.score(
                    np.stack([zx[s] for s in ids[start:stop]]), zp[pid][None], zt[tid][None])
            priority = sigma * (1 + 0.5 * np.maximum(group.u_lo.to_numpy(), 0))
            if phase == 3:
                truth = observed[(observed.peft_id == pid) & (observed.task_id == tid)]
                if len(truth) < 2:
                    raise ValueError("boundary phase requires observed labels in every condition")
                old_ids = truth.sample_id.tolist()
                pred, _ = scorer.score(np.stack([zx[s] for s in old_ids]), zp[pid][None], zt[tid][None])
                true_rank = truth.u_hi.rank(ascending=False).to_numpy()
                pred_rank = pd.Series(pred).rank(ascending=False).to_numpy()
                gap = boundary_rank_priority(pred_rank, true_rank)
                hard = np.argsort(-gap, kind="stable")[:min(16, len(gap))]
                refs = np.stack([zx[old_ids[i]][:semantic_dim] for i in hard])
                refs /= np.maximum(np.linalg.norm(refs, axis=1, keepdims=True), 1e-8)
                for start in range(0, len(ids), scorer.cfg.batch_size):
                    stop = min(start + scorer.cfg.batch_size, len(ids))
                    embedding = np.stack([zx[s][:semantic_dim] for s in ids[start:stop]])
                    embedding /= np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-8)
                    priority[start:stop] = ((embedding @ refs.T + 1) * (1 + gap[hard])[None]).max(axis=1)
                # Boundary labels must concentrate around the selection cutoff,
                # not simply favor rank 1 or large errors anywhere in the pool.
                candidate_ranks = pd.Series(mu).rank(ascending=False).to_numpy()
                priority *= cutoff_proximity(candidate_ranks, len(ids))
            top = np.argsort(-priority, kind="stable")[:count]
            candidates.extend((float(priority[i]), ids[i], pid, tid) for i in top)
        chosen = heapq.nlargest(count, candidates)
        if len(chosen) != count:
            raise ValueError("insufficient unqueried triples for the requested phase budget")
        triples = [TripleSample(sid, pid, tid, phase) for _, sid, pid, tid in chosen]
        excluded.update(triple_key(t) for t in triples)
        label_phase(triples, phase)
        del scorer

    if heldout:
        raw_eval = labeler._compute_raw_deltas(heldout)
        raw_eval.to_parquet(layout.labels / "hi_eval_raw.parquet", index=False)
        labeler.save_labels(labeler._aggregate(labeler._rank_norm_within_bucket(raw_eval)),
                            layout.labels / "hi_eval.parquet")
    else:
        (layout.labels / "hi_eval.parquet").unlink(missing_ok=True)
        (layout.labels / "hi_eval_raw.parquet").unlink(missing_ok=True)
    (layout.labels / "labeling_report.json").write_text(json.dumps({
        "requested_training_triples": cfg.q_hi_total, "training_triples": len(phases),
        "heldout_triples": len(heldout),
        "phase_counts": {str(p): sum(t["phase"] == p for t in phases) for p in (1, 2, 3)},
        "boundary_policy": "semantic neighborhoods of observed disagreements weighted near the 10% cutoff",
        "boundary_cutoff_fraction": 0.1,
        "short_update_batch_size": 1 + labeler.cfg.filler_count,
        "anchors": [anchor.anchor_id for anchor in labeler.anchors.all()],
        "horizons": list(labeler.cfg.horizons),
        "horizon_weights": list(labeler.cfg.horizon_weights),
        "rank_normalization": "cumulative raw deltas within PEFT/task/anchor/horizon",
    }, indent=2))
    return layout.labels / "hi_fidelity.parquet"
