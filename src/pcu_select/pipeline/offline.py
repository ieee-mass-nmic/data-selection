"""Offline training pipeline. See design doc §15.1 and §10.

Orchestrates the full meta-training: features → low-fidelity proxy → high-
fidelity labels → scorer training. Each step delegates to its module and
writes intermediate artifacts under `workdir`.

The high-fidelity stage includes coverage, uncertainty, and boundary expansion,
with intermediate scorer training and an independent ranking evaluation set.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import asdict
import json
from typing import Sequence

import numpy as np
import pandas as pd

from pcu_select.cost.accounting import CostAccountant
from pcu_select.cost.components import PreparationTimer
from pcu_select.data import JsonlPool, save_sketch
from pcu_select.features.cache import GRADIENT_POOLING, FeatureCache
from pcu_select.features.difficulty import quick_text_stats
from pcu_select.features.selector_runner import SelectorRunner, SelectorRunnerConfig
from pcu_select.features.semantic import SemanticEncoder, SemanticEncoderConfig
from pcu_select.hi_fidelity import AnchorRegistry
from pcu_select.peft_space.encoder import encode_peft
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.proxy.lo_fidelity import LoFidelityScorer
from pcu_select.proxy.projection import ProjectionConfig, ProjectionStore, project
from pcu_select.scorer.inference import save_scorer_config
from pcu_select.scorer.labels import rank_normalize_proxy
from pcu_select.scorer.model import PCUScorer, ScorerConfig
from pcu_select.scorer.trainer import TrainerConfig, TripletDataset, make_loader, train_scorer
from pcu_select.types import (
    ActivationSignature,
    DatasetLike,
    DifficultyStats,
    OfflineConfig,
    PEFTConfig,
    Sample,
    SampleFeatures,
    TaskConfig,
    WorkDirLayout,
)
from pcu_select.utils import get_logger, seed_everything


def run_offline(
    *,
    meta_pool: DatasetLike,
    peft_space: Sequence[PEFTConfig],
    tasks: Sequence[TaskConfig],
    cfg: OfflineConfig,
    workdir: Path | str,
) -> Path:
    """End-to-end offline pipeline. Returns path to the final scorer ckpt.

    Steps (each wrapped in a CostAccountant stage):
      1. extract per-sample features (e_x, d_x, a_x) + grad signatures → cache
      2. compute task grad signatures + z_t, then u^lo for (sample, peft, task)
      3. run three-stage high-fidelity labeling plus held-out ranking labels
      4. iterate scorer pretrain (phase A) + joint train (phase B)  [P3]
    """
    log = get_logger("pipeline.offline")
    seed_everything(cfg.global_seed)
    layout = WorkDirLayout(Path(workdir))
    layout.root.mkdir(parents=True, exist_ok=True)
    (layout.root / "offline_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    accountant = CostAccountant(layout.cost / "accounting.jsonl", device=cfg.device)

    sites = SiteSpace.uniform(n_layers_total=cfg.n_layers_total, k=cfg.n_layers_signature)
    feature_cache = FeatureCache(layout.features)
    anchors = AnchorRegistry(layout.root / "anchors")

    with accountant.stage("feat", n_samples=len(meta_pool)):
        _build_features(meta_pool=meta_pool, cache=feature_cache, sites=sites, cfg=cfg)
    log.info("features done")

    with accountant.stage("lo"):
        _build_lo_labels(pefts=peft_space, tasks=tasks, sites=sites,
                          cache=feature_cache, workdir=layout, cfg=cfg)
    log.info("low-fidelity done")

    with accountant.stage("hi"):
        _build_hi_labels(meta_pool=meta_pool, pefts=peft_space, tasks=tasks,
                         anchors=anchors, cache=feature_cache, workdir=layout, cfg=cfg)
    log.info("high-fidelity done")

    with accountant.stage("scorer_train") as meta:
        meta["extra"] = {"variant": "full"}
        ckpt = run_scorer_training(cache=feature_cache, layout=layout, cfg=cfg)
    log.info(f"scorer trained: {ckpt}")
    return ckpt


# -----------------------------------------------------------------------------
# Feature extraction (design doc §7, §5)
# -----------------------------------------------------------------------------


def _make_runner(sites: SiteSpace, cfg: OfflineConfig) -> SelectorRunner:
    return SelectorRunner(
        sites,
        SelectorRunnerConfig(selector_model=cfg.selector_model, device=cfg.device,
                             dtype=cfg.model_dtype, max_len=cfg.max_len),
    )


def _projection_store(cache: FeatureCache, d_model: int, cfg: OfflineConfig) -> ProjectionStore:
    return ProjectionStore(
        ProjectionConfig(d_model=d_model, d_proj=cfg.d_proj, global_seed=cfg.global_seed),
        cache.paths.root / "projections",
    )


def _difficulty_vector(sample, model_stats: np.ndarray) -> np.ndarray:
    vec = quick_text_stats(sample)
    vec[4 : 4 + model_stats.shape[0]] = model_stats
    return vec


def _build_features(*, meta_pool: DatasetLike, cache: FeatureCache,
                    sites: SiteSpace, cfg: OfflineConfig) -> None:
    """Extract e_x / d_x / a_x and per-site gradient signatures for every sample.

    One forward+backward per sample produces the model-side difficulty stats,
    the activation signature and the raw pooled gradients; the gradients are
    then projected to `d_proj` and persisted as per-site shards.
    """
    log = get_logger("pipeline.offline.features")
    timer = PreparationTimer(cfg.device)
    samples = list(meta_pool)
    sem = SemanticEncoder(SemanticEncoderConfig(model_name=cfg.semantic_model, device=cfg.device,
                                                       batch_size=cfg.feature_batch_size))
    if cfg.feature_batch_size <= 0:
        raise ValueError("feature_batch_size must be positive")
    with timer.measure("gradient"):
        runner = _make_runner(sites, cfg)
        if runner.num_layers != cfg.n_layers_total:
            raise ValueError("n_layers_total must equal selector model depth")
        proj = _projection_store(cache, runner.hidden_size, cfg)
        projections = {site: proj.get(site) for site in sites.all_sites}
    # Only projected rows are persisted. Raw d_model gradients live for one sample.
    shards = {site: np.lib.format.open_memmap(
        str(cache.grad_path(site)) + ".tmp", mode="w+", dtype=np.uint16,
        shape=(len(samples), cfg.d_proj)) for site in sites.all_sites}

    def batches():
        for start in range(0, len(samples), cfg.feature_batch_size):
            chunk = samples[start:start + cfg.feature_batch_size]
            with timer.measure("semantic"):
                embeddings = sem.encode_joint_samples(chunk)
            features = []
            for offset, (sample, embedding) in enumerate(zip(chunk, embeddings)):
                with timer.measure("gradient"):
                    res = runner.process(sample, want_grads=True, want_activations=True)
                    assert res.activation is not None and res.site_grads is not None
                    features.append(SampleFeatures(
                        sample_id=sample.sample_id, e_x=embedding,
                        d_x=DifficultyStats(vector=_difficulty_vector(sample, res.model_stats)),
                        a_x=ActivationSignature(vector=res.activation)))
                    for site in sites.all_sites:
                        from pcu_select.features.cache import pack_bfloat16
                        shards[site][start + offset] = pack_bfloat16(project(
                            res.site_grads[site][None, :], projections[site])[0])
            yield features
            log.info(f"features {min(start + len(chunk), len(samples))}/{len(samples)}")

    try:
        cache.write_feature_batches(batches())
        for site, matrix in shards.items():
            matrix.flush()
            Path(str(cache.grad_path(site)) + ".tmp").replace(cache.grad_path(site))
        cache.write_sample_id_index([s.sample_id for s in samples])
        (cache.paths.root / "protocol.json").write_text(json.dumps({
            "selector_model": cfg.selector_model, "semantic_model": cfg.semantic_model,
            "n_layers_total": cfg.n_layers_total, "n_layers_signature": cfg.n_layers_signature,
            "d_proj": cfg.d_proj, "global_seed": cfg.global_seed, "max_len": cfg.max_len,
            "gradient_storage_dtype": "bfloat16",
            "gradient_pooling": GRADIENT_POOLING,
            "model_dtype": cfg.model_dtype,
        }, indent=2))
    finally:
        shards.clear()
        for site in sites.all_sites:
            Path(str(cache.grad_path(site)) + ".tmp").unlink(missing_ok=True)
    timer.save(cache.paths.root / "preparation_costs.json", n_samples=len(samples),
               selector_model_reused=False, semantic_model_reused=False,
               gradient_is_upper_bound=True,
               scope="Pool: joint semantic encoder load/encode; backbone load, shared difficulty/activation/gradient extraction and projection; remaining cache I/O and orchestration as overhead")


# -----------------------------------------------------------------------------
# Task artifacts + low-fidelity labels (design doc §5.4, §9, §5.5)
# -----------------------------------------------------------------------------


def build_task_artifacts(
    *,
    task: TaskConfig,
    sites: SiteSpace,
    layout: WorkDirLayout,
    cfg: OfflineConfig,
    runner: SelectorRunner,
    sem: SemanticEncoder,
    proj: ProjectionStore | None = None,
) -> np.ndarray:
    """Compute and persist the task grad signature g_t and the task vector z_t.

    Returns g_t with shape (|Ω|, d_proj). z_t is the mean of the per-sketch
    sample representations z_v (= z_x); the set-transformer pool in
    `task_cond.encoder` is an alternative that would be trained jointly with
    the scorer (future work).
    """
    timer = PreparationTimer(cfg.device)
    selector_reused, semantic_reused = runner._model is not None, sem._model is not None
    sketch = task.sketch
    FeatureCache(layout.features).validate_gradient_protocol()
    FeatureCache(layout.features).validate_protocol({
        "selector_model": cfg.selector_model, "semantic_model": cfg.semantic_model,
        "n_layers_total": cfg.n_layers_total, "n_layers_signature": cfg.n_layers_signature,
        "d_proj": cfg.d_proj, "global_seed": cfg.global_seed, "max_len": cfg.max_len,
    })
    if not sketch.samples:
        raise ValueError("cannot encode an empty task sketch")
    with timer.measure("semantic"):
        embeddings = sem.encode_joint_samples(sketch.samples)
    all_sites = sites.all_sites
    pooled_by_site: dict = {s: [] for s in all_sites}
    z_v_rows: list[np.ndarray] = []

    with timer.measure("gradient"):
        if proj is None:
            proj = _projection_store(FeatureCache(layout.features), runner.hidden_size, cfg)
        for i, sample in enumerate(sketch.samples):
            res = runner.process(sample, want_grads=True, want_activations=True)
            assert res.activation is not None and res.site_grads is not None
            d_vec = _difficulty_vector(sample, res.model_stats)
            z_v_rows.append(np.concatenate([embeddings[i].joint, d_vec, res.activation]))
            for s in all_sites:
                pooled_by_site[s].append(res.site_grads[s])

        g_t = np.zeros((len(all_sites), cfg.d_proj), dtype=np.float32)
        for j, s in enumerate(all_sites):
            projected = project(np.stack(pooled_by_site[s], axis=0), proj.get(s))  # (V, d_proj)
            avg = projected.mean(axis=0)
            g_t[j] = avg / max(float(np.linalg.norm(avg)), 1e-8)

    z_t = np.stack(z_v_rows, axis=0).mean(axis=0).astype(np.float32)

    layout.task.mkdir(parents=True, exist_ok=True)
    np.save(layout.task / f"task_grad_{task.task_id}.npy", g_t)
    (layout.task / f"task_grad_{task.task_id}.json").write_text(json.dumps({
        "gradient_pooling": GRADIENT_POOLING,
    }, indent=2))
    np.save(layout.task / f"z_t_{task.task_id}.npy", z_t)
    timer.save(layout.task / f"preparation_costs_{task.task_id}.json", task_id=task.task_id,
               n_samples=len(sketch.samples), selector_model_reused=selector_reused,
               semantic_model_reused=semantic_reused, gradient_is_upper_bound=True,
               scope="Task sketch: joint semantic encoding and any encoder load; shared difficulty/activation/gradient extraction, projection and any backbone load; pooling, I/O and orchestration as overhead")
    return g_t


def _build_lo_labels(*, pefts: Sequence[PEFTConfig], tasks: Sequence[TaskConfig],
                     sites: SiteSpace, cache: FeatureCache,
                     workdir: WorkDirLayout, cfg: OfflineConfig) -> None:
    """Per task compute g_t/z_t, then per PEFT compute u^lo over cached g_x.

    Writes `workdir.labels / 'lo_fidelity.parquet'`."""
    log = get_logger("pipeline.offline.lo")
    runner = _make_runner(sites, cfg)
    sem = SemanticEncoder(SemanticEncoderConfig(model_name=cfg.semantic_model, device=cfg.device,
                                                       batch_size=cfg.feature_batch_size))
    for task in tasks:
        save_sketch(task.sketch, workdir.task / "sketches" / f"{task.name}_{task.sketch.sketch_seed}.json")
        build_task_artifacts(task=task, sites=sites, layout=workdir, cfg=cfg,
                             runner=runner, sem=sem)
    build_cached_lo_labels(pefts=pefts, tasks=tasks, sites=sites, cache=cache, workdir=workdir)
    log.info("task artifacts and low-fidelity labels complete")


def build_cached_lo_labels(*, pefts: Sequence[PEFTConfig], tasks: Sequence[TaskConfig],
                           sites: SiteSpace, cache: FeatureCache, workdir: WorkDirLayout) -> None:
    """Shared CLI/API contract: proxy labels AND condition encodings, without model loading."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not pefts or not tasks:
        raise ValueError("low-fidelity labeling requires PEFT configs and task sketches")
    cache.validate_gradient_protocol()
    scorer = LoFidelityScorer(sites, cache)
    protocol_path = cache.paths.root / "protocol.json"
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text())
        if sites != SiteSpace.uniform(protocol["n_layers_total"], protocol["n_layers_signature"]):
            raise ValueError("low-fidelity site space does not match the feature protocol")
    workdir.peft.mkdir(parents=True, exist_ok=True)
    workdir.labels.mkdir(parents=True, exist_ok=True)
    for peft in pefts:
        np.save(workdir.peft / f"z_p_{peft.peft_id}.npy", encode_peft(peft, sites))
    out = workdir.labels / "lo_fidelity.parquet"
    temp = out.with_suffix(".parquet.tmp")
    writer = None
    try:
        for task in tasks:
            # A missing task is an error, never a silently reduced experiment matrix.
            g_t = cache.read_task_grad_signature(workdir.task / f"task_grad_{task.task_id}.npy")
            if not (workdir.task / f"z_t_{task.task_id}.npy").exists():
                raise FileNotFoundError(f"missing z_t for {task.name}; run encode_task.py")
            for peft in pefts:
                result = scorer.score(peft=peft, g_t_per_site=g_t)
                table = pa.table({"sample_id": result.sample_ids,
                                  "peft_id": [peft.peft_id] * len(result.sample_ids),
                                  "task_id": [task.task_id] * len(result.sample_ids),
                                  "u_lo": result.u_lo})
                if writer is None:
                    writer = pq.ParquetWriter(temp, table.schema)
                writer.write_table(table)
        assert writer is not None
        writer.close()
        writer = None
        temp.replace(out)
    finally:
        if writer is not None:
            writer.close()
        temp.unlink(missing_ok=True)


# -----------------------------------------------------------------------------
# High-fidelity labels (design doc §10) + two-phase scorer training (§11)
# -----------------------------------------------------------------------------


def _warm_anchor_slice(meta_pool: DatasetLike, size: int, seed: int) -> list[Sample]:
    """Sample without replacement, retaining random order for sequential training."""
    if size <= 0:
        raise ValueError("warm anchor slice must contain at least one sample")
    indices = np.random.default_rng(seed).choice(len(meta_pool), size=min(size, len(meta_pool)),
                                                  replace=False).tolist()
    chosen = set(indices)
    samples = {i: sample for i, sample in enumerate(meta_pool) if i in chosen}
    return [samples[i] for i in indices]


def _build_hi_labels(*, meta_pool: DatasetLike, pefts: Sequence[PEFTConfig],
                     tasks: Sequence[TaskConfig], anchors: AnchorRegistry,
                     cache: FeatureCache, workdir: WorkDirLayout, cfg: OfflineConfig) -> None:
    """Build anchors, sample phase-1 triples, run the labeler, persist u^hi.

    All three phases run with intermediate scorers and cumulative raw labels. Writes `workdir.labels / 'hi_fidelity.parquet'`.
    """
    from pcu_select.hi_fidelity import (
        AnchorSpec,
        HiFidelityLabeler,
        LabelerConfig,
        ShortUpdater,
        build_warm_anchor,
        load_anchor_model,
    )
    from pcu_select.pipeline.active import run_active_labeling

    log = get_logger("pipeline.offline.hi")
    backbone = cfg.backbone_model or cfg.selector_model
    available = len(meta_pool) * len(pefts) * len(tasks)
    if cfg.q_hi_total <= 0 or cfg.q_hi_eval < 0 or cfg.q_hi_total + cfg.q_hi_eval > available:
        raise ValueError(f"requested label budget exceeds {available} unique triples or is invalid")
    if not (workdir.labels / "lo_fidelity.parquet").exists():
        raise FileNotFoundError("run compute_lo_fidelity.py before high-fidelity labeling")

    # --- anchors θ_base, θ_warm (design §10.1) -----------------------------
    anchors.register(AnchorSpec(anchor_id="base", checkpoint_path=Path(backbone), note="pretrained"))
    # Design §10.1: warm anchor trains on a RANDOM slice of the meta-pool (not the
    # first N, which biases θ_warm toward whatever sits at the head of the pool).
    # Sampling is seeded for reproducibility.
    slice_samples = _warm_anchor_slice(meta_pool, cfg.anchor_warm_slice, cfg.global_seed)
    slice_path = anchors.root / "warm_slice.jsonl"
    JsonlPool(slice_samples).to_jsonl(slice_path)
    if cfg.anchors not in (1, 2):
        raise ValueError("anchors must be 1 (base) or 2 (base + warm)")
    if cfg.anchors == 2:
        warm = build_warm_anchor(
            base_model_path=backbone, meta_pool_slice_path=slice_path,
            out_path=anchors.root / "warm_lora.pt", steps=cfg.anchor_warm_steps,
            rank=cfg.anchor_lora_rank, device=cfg.device, max_len=cfg.max_len, seed=cfg.global_seed,
            dtype=cfg.model_dtype,
        )
        anchors.register(warm)

    samples_by_id = {s.sample_id: s for s in meta_pool}
    pefts_by_id = {p.peft_id: p for p in pefts}
    sketches_by_id = {t.task_id: t.sketch for t in tasks}

    def _updater_factory(spec: AnchorSpec) -> ShortUpdater:
        model, tok = load_anchor_model(
            spec, base_model_path=backbone, device=cfg.device, rank=cfg.anchor_lora_rank,
            dtype=cfg.model_dtype,
        )
        return ShortUpdater(model, tok, device=cfg.device, max_len=cfg.max_len)

    labeler = HiFidelityLabeler(
        anchors=anchors, samples_by_id=samples_by_id, pefts_by_id=pefts_by_id,
        sketches_by_id=sketches_by_id, updater_factory=_updater_factory,
        cfg=LabelerConfig(horizons=cfg.horizons, horizon_weights=cfg.horizon_weights, seed=cfg.global_seed),
    )
    run_active_labeling(meta_pool=meta_pool, pefts=pefts, tasks=tasks, cache=cache,
                        layout=workdir, cfg=cfg, labeler=labeler)
    log.info("all three high-fidelity phases and held-out labels complete")


def _scorer_lookups(
    cache: FeatureCache, layout: WorkDirLayout
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Assemble (z_x, z_p, z_t) lookup tables from disk artifacts.

    z_x comes from the feature cache (e_x ⊕ d_x ⊕ a_x); z_p / z_t are the
    per-PEFT / per-task vectors persisted by `_build_lo_labels` and
    `build_task_artifacts`.
    """
    z_x_by_id = {sf.sample_id: sf.as_z_x().astype(np.float32, copy=False)
                for sf in cache.iter_features()}
    z_p_by_id: dict[str, np.ndarray] = {}
    for p in sorted(layout.peft.glob("z_p_*.npy")):
        z_p_by_id[p.stem[len("z_p_"):]] = np.load(p).astype(np.float32)
    z_t_by_id: dict[str, np.ndarray] = {}
    for p in sorted(layout.task.glob("z_t_*.npy")):
        z_t_by_id[p.stem[len("z_t_"):]] = np.load(p).astype(np.float32)
    return z_x_by_id, z_p_by_id, z_t_by_id


def _label_rows(layout: WorkDirLayout) -> tuple[list[dict], list[dict]]:
    """Load phase-A (low-fidelity) and phase-B (high-fidelity ⋈ u^lo) rows."""
    lo_path = layout.labels / "lo_fidelity.parquet"
    lo_rows = rank_normalize_proxy(pd.read_parquet(lo_path)).to_dict("records") if lo_path.exists() else []
    hi_path = layout.labels / "hi_fidelity.parquet"
    hi_rows: list[dict] = []
    if hi_path.exists():
        raw_hi = pd.read_parquet(hi_path).to_dict("records")
        needed = {(r["sample_id"], r["peft_id"], r["task_id"]) for r in raw_hi}
        u_lo_by_key = {}
        for row in lo_rows:
            key = (row["sample_id"], row["peft_id"], row["task_id"])
            if key in needed:
                u_lo_by_key[key] = row["u_lo"]
        for r in raw_hi:
            key = (r["sample_id"], r["peft_id"], r["task_id"])
            hi_rows.append({**r, "u_lo": u_lo_by_key.get(key, float("nan"))})
    return lo_rows, hi_rows


def _split_scorer_validation(rows: list[dict], *, peft_count: int, task_count: int
                             ) -> tuple[list[dict], list[dict], dict]:
    """Reserve entire conditions from Phase B, retaining at least one train condition."""
    if peft_count < 0 or task_count < 0:
        raise ValueError("scorer validation condition counts must be nonnegative")
    pefts = sorted({row["peft_id"] for row in rows})
    tasks = sorted({row["task_id"] for row in rows})
    n_pefts, n_tasks = min(peft_count, max(0, len(pefts) - 1)), min(task_count, max(0, len(tasks) - 1))
    held_pefts = set(pefts[-n_pefts:]) if n_pefts else set()
    held_tasks = set(tasks[-n_tasks:]) if n_tasks else set()
    training: list[dict] = []
    validation: list[dict] = []
    for row in rows:
        target = validation if row["peft_id"] in held_pefts or row["task_id"] in held_tasks else training
        target.append(row)
    if not training:
        raise ValueError("scorer validation split leaves no Phase-B training labels")
    return training, validation, {
        "source": "hi_fidelity.parquet", "policy": "last sorted PEFT/task IDs; union of held-out conditions",
        "requested_peft_count": peft_count, "requested_task_count": task_count,
        "heldout_peft_ids": sorted(held_pefts), "heldout_task_ids": sorted(held_tasks),
        "training_triples": len(training), "validation_triples": len(validation),
    }


def run_scorer_training(*, cache: FeatureCache, layout: WorkDirLayout, cfg: OfflineConfig,
                        variant: str = "full", output_dir: Path | None = None) -> Path:
    """Two-phase scorer training from cached labels + feature lookups (§11.4).

    Phase A pretrains on low-fidelity proxy labels; phase B jointly fits the
    rank / regression / proxy / uncertainty objective on high-fidelity labels
    (joined with u^lo). The lo_only and hi_only variants isolate each label
    fidelity; tower dimensions are inferred from the actual vectors.
    """
    log = get_logger("pipeline.offline.train")
    seed_everything(cfg.global_seed)
    variants = {"full", "no_zp", "no_zt", "lo_only", "hi_only", "family_onehot", "no_difficulty", "no_activation"}
    if variant not in variants:
        raise ValueError(f"unknown scorer variant {variant!r}; choose {sorted(variants)}")
    z_x_by_id, z_p_by_id, z_t_by_id = _scorer_lookups(cache, layout)
    lo_rows, hi_rows = _label_rows(layout)
    if variant != "hi_only" and not lo_rows:
        raise RuntimeError(f"scorer variant {variant!r} requires low-fidelity labels")
    if variant != "lo_only" and not hi_rows:
        raise RuntimeError(f"scorer variant {variant!r} requires high-fidelity labels")
    if variant == "hi_only":
        hi_rows = [{**r, "u_lo": float("nan")} for r in hi_rows]
    rows = (lo_rows if variant != "hi_only" else []) + (hi_rows if variant != "lo_only" else [])
    required_p = {r["peft_id"] for r in rows}
    required_t = {r["task_id"] for r in rows}
    required_x = {r["sample_id"] for r in rows}
    if (required_p - z_p_by_id.keys() or required_t - z_t_by_id.keys()
            or required_x - z_x_by_id.keys()):
        raise RuntimeError("missing z_p / z_t / z_x artifacts for label IDs; rebuild matching stages")
    z_p_by_id = {k: z_p_by_id[k] for k in sorted(required_p)}
    z_t_by_id = {k: z_t_by_id[k] for k in sorted(required_t)}
    for name, lookup in (("z_x", z_x_by_id), ("z_p", z_p_by_id), ("z_t", z_t_by_id)):
        if len({len(v) for v in lookup.values()}) != 1 or not all(np.isfinite(v).all() for v in lookup.values()):
            raise ValueError(f"inconsistent or nonfinite {name} artifacts")

    phase_a_rows = hi_rows if variant == "hi_only" else lo_rows
    phase_b_rows = lo_rows if variant == "lo_only" else hi_rows
    z_x_dim = len(next(iter(z_x_by_id.values())))
    z_p_dim = len(next(iter(z_p_by_id.values())))
    z_t_dim = len(next(iter(z_t_by_id.values())))
    semantic_dim = cache.feature_dimensions()["semantic"]
    scorer_cfg = ScorerConfig(z_x_dim=z_x_dim, z_p_dim=z_p_dim, z_t_dim=z_t_dim,
                              variant=variant, semantic_dim=semantic_dim)
    model = PCUScorer(scorer_cfg)
    output_dir = output_dir or (layout.scorer if variant == "full" else layout.scorer / variant)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_scorer_config(scorer_cfg, output_dir)
    validation_rows: list[dict] = []
    if variant != "lo_only":
        phase_b_rows, validation_rows, split = _split_scorer_validation(
            phase_b_rows, peft_count=cfg.scorer_val_peft_count, task_count=cfg.scorer_val_task_count)
        (output_dir / "validation_split.json").write_text(json.dumps(split, indent=2) + "\n")

    def _dataset(rows: list[dict]) -> TripletDataset:
        return TripletDataset(
            rows=rows, z_x_by_id=z_x_by_id, z_p_by_id=z_p_by_id, z_t_by_id=z_t_by_id
        )

    loader_a = make_loader(_dataset(phase_a_rows), batch_size=cfg.scorer_batch_size)
    loader_b = make_loader(_dataset(phase_b_rows), batch_size=cfg.scorer_batch_size)
    validation_loader = (make_loader(_dataset(validation_rows), batch_size=cfg.scorer_batch_size,
                                    shuffle=False) if validation_rows else None)
    trainer_cfg = TrainerConfig(
        epochs_phase_a=0 if variant == "hi_only" else cfg.scorer_epochs_phase_a,
        epochs_phase_b=cfg.scorer_epochs_phase_b,
        lr_phase_a=cfg.scorer_lr_phase_a,
        lr_phase_b=cfg.scorer_lr_phase_b,
        batch_size=cfg.scorer_batch_size,
        weights_phase_b=((0.0, 0.0, 1.0, 0.0) if variant == "lo_only" else
                         (cfg.loss_weights[0], cfg.loss_weights[1], 0.0, cfg.loss_weights[3])
                         if variant == "hi_only" else cfg.loss_weights),
        device=cfg.device,
    )
    log.info(f"training scorer: |A|={len(phase_a_rows)} |B|={len(phase_b_rows)} "
             f"dims=({z_x_dim},{z_p_dim},{z_t_dim})")
    checkpoint = train_scorer(
        model=model, phase_a_loader=loader_a, phase_b_loader=loader_b,
        cfg=trainer_cfg, ckpt_dir=output_dir, validation_loader=validation_loader,
    )
    trained_rows = ((phase_a_rows if trainer_cfg.epochs_phase_a > 0 else [])
                    + (phase_b_rows if trainer_cfg.epochs_phase_b > 0 else []))
    support_ids = sorted({row["peft_id"] for row in trained_rows})
    (output_dir / "support.json").write_text(json.dumps({
        "schema_version": 1, "peft_ids": support_ids,
        "z_p": [z_p_by_id[peft_id].tolist() for peft_id in support_ids],
    }, indent=2) + "\n")
    return checkpoint
