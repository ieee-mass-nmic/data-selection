"""E5 — unseen PEFT, with OOD detection + calibration (design §6).

Stratifies unseen targets into three levels and reports uncalibrated vs
calibrated behaviour for each, plus the Mahalanobis d² that the OOD detector
uses:

  L0 near support : unseen same-family config with a small structural shift
  L1 far support  : unseen same-family config with an extreme/compound shift
  L2 unseen family: prefix / ptuning / LN tuning

Calibration consumes a SMALL pre-computed high-fidelity label set for the target
PEFT (`--calib-labels <parquet>` with columns sample_id, peft_id, task_id,
u_hi). Generate it with scripts/experiments/build_calib_labels.py on 200/500
sampled samples (design §13.2).

Native and prompt families both support short-update calibration labels.
Missing calibration labels fail unless --allow-uncalibrated-only is explicit.

Per design §1.7 each cell repeats over `--seeds` (default 0; pass 0 1 2 for three seeds). OOD stats and
the per-sample features are task/seed-independent and computed once.

Example:
    python scripts/experiments/run_e5.py \
        --workdir runs/exp1 --pool data/pool_300k.jsonl --eval-dir data/eval \
        --tasks gsm8k humaneval mmlu --seeds 0 1 2 \
        --calib-labels runs/exp1/labels/calib.parquet
"""

from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _common import RunContext, add_common_args, evaluate_selection, run_cell

from pcu_select.experiments import peft_specs_by_group, resolve_peft
from pcu_select.ood.calibration import CalibrationHead, fit_calibration, fit_ood_stats, save_calibration
from pcu_select.selection.budget import resolve_budget
from pcu_select.peft_space.encoder import encode_peft
from pcu_select.selection.selector import SelectorConfig, select as cluster_select

# Pre-registered structural strata. Mahalanobis d² is logged only as a
# diagnostic; it does not define these groups.
from pcu_select.experiments.registry import E5_NEAR_SUPPORT as L0
L1 = ["L-r64-all", "AD-b256", "L-r8-highlayers"]
L2 = ["PRE-l16", "PT-l32", "LN"]
LEVEL = {**{n: "L0" for n in L0}, **{n: "L1" for n in L1}, **{n: "L2" for n in L2}}
REFERENCE_METHODS = ["random", "rds_plus", "grad_sim", "less"]


def mahalanobis2(z: np.ndarray, mu: np.ndarray, sinv: np.ndarray) -> float:
    d = z - mu
    return float(d @ sinv @ d.T)


def main() -> None:
    p = argparse.ArgumentParser(description="E5: unseen PEFT generalization")
    add_common_args(p)
    p.add_argument("--test-pefts", type=str, nargs="+", default=L0 + L1 + L2)
    p.add_argument("--reference-methods", nargs="+", default=REFERENCE_METHODS)
    p.add_argument("--calib-labels", type=str, default=None)
    p.add_argument("--allow-uncalibrated-only", action="store_true")
    p.add_argument("--calib-sizes", type=int, nargs="+", default=[200, 500])
    p.set_defaults(tasks=["gsm8k", "humaneval", "mmlu"])
    args = p.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):
        if (args.calib_labels is None and not args.allow_uncalibrated_only
                and any(name not in L0 for name in args.test_pefts)):
            p.error("provide --calib-labels for the full E5 matrix, or explicitly --allow-uncalibrated-only")
        if any(n <= 0 for n in args.calib_sizes):
            p.error("--calib-sizes must be positive")

        ctx = RunContext(args, experiment="E5")

        # ---- OOD stats from the SEEN PEFT support (task/seed-independent) ----
        seen = [resolve_peft(s.name, args.model) for s in peft_specs_by_group("seen")]
        z_p_seen = np.stack([encode_peft(p, ctx.sites) for p in seen], axis=0)
        ood = fit_ood_stats(z_p_seen, quantile=0.95)

        calib = pd.read_parquet(args.calib_labels) if args.calib_labels else None
        metadata = {}
        if calib is not None:
            metadata_path = Path(args.calib_labels).with_suffix(".json")
            metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
            if "costs" in metadata and metadata.get("labels_sha256") != hashlib.sha256(
                Path(args.calib_labels).read_bytes()
            ).hexdigest():
                raise ValueError("calibration costs are not bound to this label artifact; rebuild labels")
        args.calibration_cost_metadata = metadata.get("costs")
        if calib is not None and args.paper_protocol:
            expected = {"anchors": ["warm"], "horizons": [1], "short_update_batch_size": 8,
                        "filler_count": 7}
            if any(metadata.get(key) != value for key, value in expected.items()):
                raise ValueError("paper calibration requires the reduced warm-anchor, horizon-1, batch-8 protocol")
            if "delta_raw" not in calib:
                raise ValueError("paper calibration requires raw deltas for budget-specific rank normalization")
            if args.calibration_cost_metadata is None:
                raise ValueError("paper calibration requires measured per-label cost metadata; rebuild labels")

        # ---- per-sample features z_x (task/seed-independent) ----
        feats = ctx.cache.read_features()
        ids = [s.sample_id for s in ctx.pool]
        z_x = np.stack([feats[i].as_z_x() for i in ids], axis=0)

        for budget in args.budgets:
            run_budget(ctx, args, budget, ood, calib, ids, z_x)
        print(f"E5 done → {ctx.results_path}")


def run_budget(ctx, args, budget, ood, calib, ids, z_x):
    for task in args.tasks:
        tc = ctx.task(task)
        z_t = tc.z_t[None, :]
        for name in args.test_pefts:
            peft = resolve_peft(name, args.model)
            z_p = encode_peft(peft, ctx.sites)[None, :]
            d2 = mahalanobis2(z_p[0], ood.mu, ood.sigma_inv)
            meta = {"level": LEVEL.get(name, "?"), "d2": d2, "ood_threshold": ood.threshold,
                    "is_ood": bool(d2 > ood.threshold),
                    "support_group": ("L2-LN" if name == "LN" else
                                      "L2-Prompt" if name in ("PRE-l16", "PT-l32")
                                      else LEVEL.get(name, "?"))}
            previous = len(ctx.accountant.read_events())
            with ctx.accountant.stage("apply_score", peft_id=peft.peft_id, task_id=tc.task_id):
                mu, sigma = ctx.scorer().score(z_x, z_p, z_t)
            base_score_gpu_h = sum(e.gpu_hours for e in ctx.accountant.read_events()[previous:])

            # Uncalibrated PCU selection, repeated target-train per seed.
            with ctx.accountant.stage("apply_select", peft_id=peft.peft_id, task_id=tc.task_id):
                res = cluster_select(sample_ids=ids, mu=mu, sigma=sigma,
                                     joint_embeddings=tc.inp.joint, budget=_k(budget, len(ids)),
                                     cfg=SelectorConfig())
            ctx.last_selection_gpu_h = sum(e.gpu_hours for e in ctx.accountant.read_events()[previous:])
            select_gpu_h = ctx.last_selection_gpu_h
            for seed in args.seeds:
                evaluate_selection(ctx, peft_name=name, task_name=task, budget=budget,
                                   seed=seed, ids=res.selected_ids, method_tag="pcu_zeroshot",
                                   dense=mu, select_gpu_h=select_gpu_h if seed == args.seeds[0] else 0,
                                   extra={**meta, "mode": "zeroshot", "selection_cost_complete": True,
                                          "scorer_checkpoint": str(ctx.scorer_ckpt),
                                          "base_score_gpu_h": base_score_gpu_h})

            # calibrated modes (only if labels for this peft/task exist)
            sub = calib[(calib["peft_id"] == peft.peft_id) & (calib["task_id"] == tc.task_id)] \
                if calib is not None else None
            if name in L0:
                pass  # Near-support targets use the zero-shot protocol.
            elif sub is None or sub.empty:
                if not args.allow_uncalibrated_only:
                    raise ValueError(f"missing calibration labels for {task}/{name}")
                why = "no calib labels" if calib is not None else "no --calib-labels"
                print(f"  {task}/{name}: {why}; continuing with uncalibrated mode")
            else:
                for n_cal in args.calib_sizes:
                    label_cost = _calibration_prefix_cost(sub, ids, n_cal,
                        getattr(args, "calibration_cost_metadata", None))
                    head_path = ctx.layout.root / "calibration" / f"{peft.peft_id}_{tc.task_id}_{n_cal}.pt"
                    head_path.parent.mkdir(parents=True, exist_ok=True)
                    previous = len(ctx.accountant.read_events())
                    with ctx.accountant.stage("calibration_fit", peft_id=peft.peft_id, task_id=tc.task_id):
                        mu_cal = _calibrate(z_x, z_p, z_t, mu, sub, ids, n_cal, args.device,
                            head_path, metadata={"peft_id": peft.peft_id, "task_id": tc.task_id,
                                "scorer_sha256": hashlib.sha256(ctx.scorer_ckpt.read_bytes()).hexdigest(),
                                "n_labels": n_cal})
                    with ctx.accountant.stage("apply_select", peft_id=peft.peft_id, task_id=tc.task_id):
                        resc = cluster_select(sample_ids=ids, mu=mu_cal, sigma=sigma,
                                              joint_embeddings=tc.inp.joint,
                                              budget=_k(budget, len(ids)), cfg=SelectorConfig())
                    ctx.last_selection_gpu_h = sum(e.gpu_hours for e in ctx.accountant.read_events()[previous:])
                    incremental_gpu_h = ctx.last_selection_gpu_h
                    # Compare independently deployable modes. Reused base scores
                    # and precomputed calibration labels are still prerequisites
                    # of a standalone calibrated selection, not free resources.
                    select_gpu_h = (base_score_gpu_h + incremental_gpu_h + label_cost
                                    if label_cost is not None else float("nan"))
                    for seed in args.seeds:
                        evaluate_selection(ctx, peft_name=name, task_name=task, budget=budget,
                                           seed=seed, ids=resc.selected_ids,
                                           method_tag=f"pcu_cal{n_cal}", dense=mu_cal,
                                           select_gpu_h=select_gpu_h if seed == args.seeds[0] else 0,
                                           extra={**meta, "mode": f"cal{n_cal}",
                                                  "scorer_checkpoint": str(ctx.scorer_ckpt),
                                                  "calibration_checkpoint": str(head_path),
                                                  "selection_cost_complete": label_cost is not None,
                                                  "selection_cost_scope": "standalone calibrated selection",
                                                  "calibration_labels_gpu_h": label_cost,
                                                  "base_score_gpu_h": base_score_gpu_h,
                                                  "incremental_selection_gpu_h": incremental_gpu_h
                                                      if seed == args.seeds[0] else 0.0})

            # Reference baselines are attempted for every target; unsupported
            # signal combinations are reported once per method.
            for m in args.reference_methods:
                for seed in args.seeds:
                    run_cell(ctx, method=m, peft_name=name, task_name=task,
                             budget=budget, seed=seed, extra=meta)


def _k(budget: float, n: int) -> int:
    return resolve_budget(budget, n)


def _calibration_prefix_cost(sub, ids, n_cal, metadata):
    """Cost of exactly the label prefix used by _calibrate, plus one setup."""
    if metadata is None:
        return None
    if metadata.get("schema_version") != 1:
        raise ValueError("unsupported calibration cost metadata")
    candidates = set(ids)
    selected = [(row.sample_id, row.peft_id, row.task_id) for row in sub.itertuples()
                if row.sample_id in candidates][:n_cal]
    if n_cal <= 0 or len(selected) != n_cal or len(set(selected)) != n_cal:
        raise ValueError("calibration cost requires the complete unique label prefix")
    measured = {}
    for row in metadata["labels"]:
        key = row["sample_id"], row["peft_id"], row["task_id"]
        if key in measured:
            raise ValueError("duplicate measured calibration label cost")
        measured[key] = row["gpu_hours"]
    if any(key not in measured for key in selected):
        raise ValueError("calibration costs omit a purchased label")
    values = [metadata["setup"]["gpu_hours"], metadata["overhead_per_label"]["gpu_hours"],
              *(measured[key] for key in selected)]
    if any(not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0
           for value in values):
        raise ValueError("calibration costs must be finite and nonnegative")
    return values[0] + n_cal * values[1] + sum(values[2:])


def _calibrate(z_x, z_p, z_t, mu, sub, ids, n_cal, device, output_path=None,
               metadata=None) -> np.ndarray:
    """Fit a calibration head on n_cal labelled samples, return calibrated μ."""
    id_to_idx = {sid: i for i, sid in enumerate(ids)}
    value_column = "delta_raw" if "delta_raw" in sub else "u_hi"
    rows = [(id_to_idx[s], u) for s, u in zip(sub["sample_id"], sub[value_column]) if s in id_to_idx]
    if n_cal <= 0 or len(rows) < n_cal or sub.sample_id.duplicated().any():
        raise ValueError(f"calibration requires {n_cal} unique matching labels; found {len(rows)}")
    if not np.isfinite(np.asarray([r[1] for r in rows], dtype=float)).all():
        raise ValueError("calibration labels must be finite")
    rows = rows[:n_cal]
    idx = np.array([r[0] for r in rows])
    u_hi = np.array([r[1] for r in rows], dtype=np.float32)
    if value_column == "delta_raw":
        # Reduced labels have one anchor/horizon. Normalize only the purchased
        # prefix: Cal-200 must not use the other 300 measured outcomes in Cal-500.
        u_hi = ((pd.Series(u_hi).rank(method="average").to_numpy() - 1)
                / max(1, len(u_hi) - 1)).astype(np.float32)
    elif len(rows) != len(sub):
        raise ValueError("subsampling normalized calibration labels requires delta_raw; rebuild reduced labels")
    head = CalibrationHead(in_dim=z_x.shape[1] + z_p.shape[1] + z_t.shape[1])
    z_p_b = np.repeat(z_p, len(idx), axis=0)
    z_t_b = np.repeat(z_t, len(idx), axis=0)
    fit_calibration(head=head, mu_hat=mu[idx], u_hi=u_hi, z_x=z_x[idx], z_p=z_p_b,
                    z_t=z_t_b, device=device)
    if output_path is not None:
        save_calibration(head, output_path, metadata=metadata)
    import torch
    with torch.no_grad():
        dev = next(head.parameters()).device
        mu_all = head(torch.as_tensor(mu, device=dev),
                      torch.as_tensor(z_x, device=dev),
                      torch.as_tensor(z_p, device=dev),
                      torch.as_tensor(z_t, device=dev)).cpu().numpy()
    return mu_all


if __name__ == "__main__":
    main()
