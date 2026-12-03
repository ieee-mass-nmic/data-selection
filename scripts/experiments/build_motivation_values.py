"""Figure 1 labeling — per-PEFT data-value vectors on the estimation pool.

For each (PEFT p, task t), assign every sample in a small estimation pool a data
value, using signals that are **independent of PCU's scorer** (motivation §0.1):

  u_hi   : real short-update Δ = L_V(θ_a) − L_V(θ_a + Adaptʰ_p(x))  — the truth
           (hi_fidelity.short_update). Computed per (anchor, seed) and stored RAW
           so the F1 plot can build the noise floor (§3.3): two independent
           estimates of the SAME PEFT must agree more than two DIFFERENT PEFTs do.
  u_grad : cached actual per-PEFT gradient influence (`peft_grad`) — cross-check.
  u_rds  : RDS+ semantic similarity (PEFT-agnostic) — the "no disagreement"
           control; identical across PEFTs by construction.

u_grad needs build_influence.py outputs; u_rds needs semantic task features.
Reading either cached signal uses no GPU; u_hi needs the
backbone + anchors. Output: <workdir>/motivation/values.parquet with columns
(signal, peft_name, peft_id, task_id, anchor_id, seed, sample_id, value).
Down-stream: scripts/plots/plot_motivation_f1.py.

Example:
    python scripts/experiments/build_motivation_values.py \
        --workdir runs/exp1 --pool data/pool_300k.jsonl --model llama2-7b \
        --tasks gsm8k humaneval --n-val 2000 --seeds 0 1
"""

from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from _motivation import F1_PEFTS

from pcu_select.baselines import BaselineInputs, score_baseline
from pcu_select.data import JsonlPool, load_sketch
from pcu_select.experiments import resolve_model, resolve_peft
from pcu_select.features.cache import FeatureCache
from pcu_select.hi_fidelity import (
    AnchorRegistry,
    AnchorSpec,
    ShortUpdater,
    load_anchor_model,
)
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.types import WorkDirLayout
from pcu_select.utils import get_logger

AGNOSTIC = "<agnostic>"  # peft_name sentinel for the PEFT-independent RDS+ signal


def estimation_sample(all_ids: list[str], pool_ids: list[str], *, n_val: int | None,
                      seed: int, sample_ids_path: Path | None = None) -> tuple[list[str], dict]:
    """Choose a replayable subset independent of cache/pool serialization order."""
    if not all_ids or len(set(all_ids)) != len(all_ids):
        raise ValueError("cached candidate IDs must be nonempty and unique")
    if len(set(pool_ids)) != len(pool_ids) or set(all_ids) != set(pool_ids):
        raise ValueError("feature cache sample IDs do not match the candidate pool")
    frame = sorted(all_ids)
    if sample_ids_path is None:
        size = 2000 if n_val is None else n_val
        if not 0 < size <= len(frame):
            raise ValueError("--n-val must be positive and no larger than the cached candidate pool")
        selected = random.Random(seed).sample(frame, size)
        sampling = {"algorithm": "python_random_sample", "seed": seed}
    else:
        # Preserve exact supplied order; neither truncation nor resampling is a replay.
        selected = sample_ids_path.read_text().splitlines()
        if not selected or any(not sid or sid != sid.strip() for sid in selected):
            raise ValueError("--sample-ids must contain one nonempty candidate ID per line")
        if len(set(selected)) != len(selected):
            raise ValueError("--sample-ids contains duplicate candidate IDs")
        if set(selected) - set(frame):
            raise ValueError("--sample-ids contains IDs outside the candidate pool")
        if n_val is not None and len(selected) != n_val:
            raise ValueError("--n-val must equal the number of supplied sample IDs")
        sampling = {"algorithm": "fixed_ids", "input_path": str(sample_ids_path.resolve())}
    return selected, {"candidate_count": len(frame),
                      "sample_count": len(selected), **sampling}


def _load_task(layout: WorkDirLayout, task: str, sketch_seed: int):
    sk_path = layout.task / "sketches" / f"{task}_{sketch_seed}.json"
    if not sk_path.exists():
        raise SystemExit(f"missing sketch {sk_path}; run encode_task.py for {task} first.")
    sketch = load_sketch(sk_path)
    tg_path = layout.task / f"task_grad_{sketch.task_id}.npy"
    task_grad = (FeatureCache(layout.features).read_task_grad_signature(tg_path)
                 if tg_path.exists() else None)
    z_t_path = layout.task / f"z_t_{sketch.task_id}.npy"
    z_t = np.load(z_t_path).astype(np.float32) if z_t_path.exists() else None
    return sketch, task_grad, z_t


def main() -> None:
    p = argparse.ArgumentParser(description="Build Figure-1 per-PEFT data-value vectors")
    p.add_argument("--workdir", type=Path, required=True,
                   help="Offline run dir (feature cache + per-task sketches/task_grad).")
    p.add_argument("--pool", type=Path, required=True, help="Candidate pool jsonl.")
    p.add_argument("--model", type=str, default="llama2-7b")
    p.add_argument("--tasks", type=str, nargs="+", default=["gsm8k", "humaneval"])
    p.add_argument("--pefts", type=str, nargs="+", default=F1_PEFTS)
    p.add_argument("--signals", type=str, nargs="+", default=["u_hi", "u_grad", "u_rds"],
                   choices=["u_hi", "u_grad", "u_rds"])
    p.add_argument("--n-val", type=int, default=None,
                   help="Estimation-pool size (default: 2000, or all IDs in --sample-ids).")
    p.add_argument("--sample-ids", type=Path,
                   help="Replay these candidate IDs, one per line, in the supplied order.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1],
                   help="Independent u_hi seeds → noise floor (≥2 required for the floor).")
    p.add_argument("--horizon", type=int, default=1, help="Short-update steps for u_hi.")
    p.add_argument("--sketch-seed", type=int, default=0)
    p.add_argument("--sample-seed", type=int, default=0, help="Estimation-pool sampling seed.")
    p.add_argument("--warm-anchor", type=Path, default=None,
                   help="Optional warm-anchor adapter ckpt; adds a 2nd anchor (helps the "
                        "noise floor for deterministic families like IA3).")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default=None)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--out", type=Path, default=None,
                   help="Output parquet (default: <workdir>/motivation/values.parquet).")
    args = p.parse_args()
    out = args.out or (args.workdir / "motivation" / "values.parquet")
    samples_path = out.with_suffix(".samples.txt")
    sampling_path = out.with_suffix(".sampling.json")
    if any(path.exists() for path in (out, samples_path, sampling_path)):
        raise ValueError("motivation outputs already exist; use a fresh --out or workdir")
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):

        log = get_logger("build_motivation_values")
        spec = resolve_model(args.model)
        layout = WorkDirLayout(args.workdir)
        config_path = layout.root / "offline_config.json"
        offline_config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        model_dtype = args.dtype or offline_config.get("model_dtype", "bfloat16")
        cache = FeatureCache(layout.features)
        pool = JsonlPool.from_jsonl(args.pool)
        protocol_path = layout.features / "protocol.json"
        protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
        if protocol.get("n_layers_total", spec.n_layers) != spec.n_layers:
            raise ValueError("feature cache and backbone depth differ")
        sites = SiteSpace.uniform(n_layers_total=spec.n_layers,
                                  k=protocol.get("n_layers_signature", min(8, spec.n_layers)))

        # ---- fixed estimation subset of the cached candidate ids ----
        all_ids = list(cache.read_sample_id_index())
        val_ids, sampling = estimation_sample(
            all_ids, [sample.sample_id for sample in pool], n_val=args.n_val,
            seed=args.sample_seed, sample_ids_path=args.sample_ids)
        n = len(val_ids)
        out.parent.mkdir(parents=True, exist_ok=True)
        samples_path.write_text("\n".join(val_ids) + "\n")
        sampling.update(pool_path=str(args.pool.resolve()), samples_file=samples_path.name,
                        output_path=str(out.resolve()))
        sampling_path.write_text(json.dumps(sampling, indent=2) + "\n")
        log.info(f"estimation pool: {n} samples ({sampling['algorithm']})")

        tasks = {t: _load_task(layout, t, args.sketch_seed) for t in args.tasks}
        pefts = {name: resolve_peft(name, args.model) for name in args.pefts}
        rows: list[dict] = []

        # ---- cached signals (no GPU): u_grad (per-PEFT) + u_rds (PEFT-agnostic) ----
        if "u_grad" in args.signals or "u_rds" in args.signals:
            joint_dim = cache.feature_dimensions()["semantic"]
            for task, (sketch_t, task_grad, z_t) in tasks.items():
                tid = sketch_t.task_id
                # RDS+ query = semantic slice of the pooled task vector (as in _common).
                q_joint = z_t[:joint_dim] if z_t is not None else None
                inp = BaselineInputs.from_cache(cache, sites, task_query_joint=q_joint, task_grad=task_grad)
                inp.task_id = tid
                idx_of = {sid: i for i, sid in enumerate(inp.sample_ids)}
                if set(val_ids) - set(idx_of):
                    raise ValueError("baseline features are missing estimation-pool sample IDs")
                keep = [(sid, idx_of[sid]) for sid in val_ids]
                if "u_rds" in args.signals:
                    s = score_baseline("rds_plus", inp)
                    if s is None:
                        raise ValueError(f"u_rds requires semantic task features for {task}")
                    else:
                        for sid, i in keep:
                            rows.append(dict(signal="u_rds", peft_name=AGNOSTIC, peft_id=AGNOSTIC,
                                             task_id=tid, anchor_id="-", seed=-1,
                                             sample_id=sid, value=float(s[i])))
                if "u_grad" in args.signals:
                    for name, cfg in pefts.items():
                        s = score_baseline("peft_grad", inp, cfg)
                        if s is None:
                            raise ValueError(f"u_grad requires build_influence.py outputs for {task}/{name}")
                        for sid, i in keep:
                            rows.append(dict(signal="u_grad", peft_name=name, peft_id=cfg.peft_id,
                                             task_id=tid, anchor_id="-", seed=-1,
                                             sample_id=sid, value=float(s[i])))

        # ---- truth signal u_hi: real short updates per (anchor, seed) ----
        if "u_hi" in args.signals:
            hi_pefts = pefts
            from pcu_select.hi_fidelity.minibatch import ConditionFillerSampler

            filler_sampler = ConditionFillerSampler({s.sample_id: s for s in pool})
            samples_by_id = {s.sample_id: s for s in pool.take(val_ids)}
            if len(samples_by_id) != n:
                raise ValueError("feature cache sample IDs do not match the estimation pool")

            anchors = AnchorRegistry(layout.root / "anchors")
            anchors.register(AnchorSpec(anchor_id="base", checkpoint_path=layout.root / "anchors" / "base"))
            warm_path = args.warm_anchor or (anchors.root / "warm_lora.pt")
            if args.warm_anchor is not None and not warm_path.is_file():
                raise FileNotFoundError(f"missing warm anchor: {warm_path}")
            if warm_path.is_file():
                anchors.register(AnchorSpec(anchor_id="warm", checkpoint_path=warm_path))

            n_combos = len(anchors.all()) * len(args.seeds)
            if n_combos < 2:
                log.warning(f"only {n_combos} (anchor×seed) replicate(s); the F1 noise floor "
                            f"needs ≥2 — pass more --seeds or a --warm-anchor.")
            total = len(anchors.all()) * len(hi_pefts) * len(args.seeds) * len(tasks) * len(samples_by_id)
            log.info(f"u_hi: {total} short updates "
                     f"[{len(anchors.all())} anchors × {len(hi_pefts)} pefts × "
                     f"{len(args.seeds)} seeds × {len(tasks)} tasks × {len(samples_by_id)} samples]")

            done = 0
            for anchor in anchors.all():
                model, tok = load_anchor_model(anchor, base_model_path=spec.hf_id, device=args.device,
                                              dtype=model_dtype)
                updater = ShortUpdater(model, tok, device=args.device, max_len=args.max_len)
                for task, (sketch, _tg, _zt) in tasks.items():
                    tid = sketch.task_id
                    for name, cfg in hi_pefts.items():
                        for seed in args.seeds:
                            for sid, sample in samples_by_id.items():
                                delta = updater.delta(peft=cfg, sample=sample, sketch=sketch,
                                                      horizon=args.horizon, seed=seed,
                                                      fillers=filler_sampler.sample(
                                                          sid, cfg.peft_id, tid, seed=seed))
                                rows.append(dict(signal="u_hi", peft_name=name, peft_id=cfg.peft_id,
                                                 task_id=tid, anchor_id=anchor.anchor_id, seed=seed,
                                                 sample_id=sid, value=float(delta)))
                                done += 1
                            log.info(f"  u_hi {done}/{total} "
                                     f"(anchor={anchor.anchor_id} task={task} peft={name} seed={seed})")
                del updater, model

        if not rows:
            raise SystemExit("no value rows produced — check --signals and prerequisites.")
        df = pd.DataFrame(rows)
        df.to_parquet(out)
        sampling["value_rows"] = len(df)
        sampling_path.write_text(json.dumps(sampling, indent=2) + "\n")
        log.info(f"wrote {len(df)} value rows ({sorted(df['signal'].unique())}) → {out}")


if __name__ == "__main__":
    main()
