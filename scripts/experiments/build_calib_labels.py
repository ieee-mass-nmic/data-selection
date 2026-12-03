"""CLI: build a small high-fidelity calibration label set for E5 (design §13.2).

E5's calibration mode (`run_e5.py --calib-labels`) fits a calibration head on a
SMALL high-fidelity label set for an unseen target PEFT. This script produces
that parquet: for each (target PEFT, task) it samples `--n-calib` candidate
samples and runs the high-fidelity short-update protocol (horizon=1, a single
`warm` anchor ≈ 1/4 of full-fidelity cost) to obtain u_hi.

Output columns match `labels/hi_fidelity.parquet`
(sample_id, peft_id, task_id, u_hi, ...) — exactly what `run_e5._calibrate`
reads back.

This builder labels native and prompt families through the same short-update protocol.
Optional imported labels may also be supplied through an external
parquet with the same schema.

Example:
    python scripts/experiments/build_calib_labels.py \
        --workdir runs/exp1 --pool data/pool_300k.jsonl --model llama2-7b \
        --tasks gsm8k --pefts L-r64-all AD-b256 L-r8-highlayers LN \
        --n-calib 500 --out runs/exp1/labels/calib.parquet
"""

from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from pcu_select.data import JsonlPool, load_sketch
from pcu_select.experiments import resolve_model, resolve_peft
from pcu_select.features.cache import FeatureCache
from pcu_select.hi_fidelity import (
    AnchorRegistry,
    AnchorSpec,
    HiFidelityLabeler,
    LabelerConfig,
    ShortUpdater,
    TripleSample,
    load_anchor_model,
)
from pcu_select.types import WorkDirLayout
from pcu_select.utils import get_logger

# L0 targets are evaluated zero-shot; calibration covers L1 and L2.
DEFAULT_PEFTS = ["L-r64-all", "AD-b256", "L-r8-highlayers", "PRE-l16", "PT-l32", "LN"]


def _measure(call, device):
    import torch

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = call()
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - start
    return result, {"wall_time_sec": wall, "gpu_hours": wall / 3600 if device.startswith("cuda") else 0.0}


class _MeasuredUpdater:
    def __init__(self, updater, device, costs):
        self.updater, self.device, self.costs = updater, device, costs

    def delta(self, **kwargs):
        value, cost = _measure(lambda: self.updater.delta(**kwargs), self.device)
        self.costs.append({"sample_id": kwargs["sample"].sample_id,
                          "peft_id": kwargs["peft"].peft_id,
                          "task_id": kwargs["sketch"].task_id, **cost})
        return value


def main() -> None:
    p = argparse.ArgumentParser(description="Build E5 calibration high-fidelity labels")
    p.add_argument("--workdir", type=Path, required=True,
                   help="Offline run dir (feature cache + task sketches).")
    p.add_argument("--pool", type=Path, required=True, help="Candidate pool jsonl.")
    p.add_argument("--model", type=str, default="llama2-7b",
                   help="Backbone tag from experiments.registry.MODELS.")
    p.add_argument("--tasks", type=str, nargs="+", default=["gsm8k"])
    p.add_argument("--pefts", type=str, nargs="+", default=DEFAULT_PEFTS,
                   help="Target PEFT registry names to calibrate.")
    p.add_argument("--n-calib", type=int, default=500,
                   help="Samples to label per (peft, task); use the largest E5 --calib-size.")
    p.add_argument("--sketch-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0, help="Sampling + short-update seed.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default=None,
                   help="Defaults to the offline model dtype (bfloat16 for paper runs).")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--warm-anchor", type=Path, default=None,
                   help="Warm-anchor adapter checkpoint (default: <workdir>/anchors/warm_lora.pt).")
    p.add_argument("--out", type=Path, default=None,
                   help="Output parquet (default: <workdir>/labels/calib.parquet).")
    args = p.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):

        log = get_logger("build_calib_labels")
        spec = resolve_model(args.model)
        layout = WorkDirLayout(args.workdir)
        config_path = layout.root / "offline_config.json"
        offline_config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        model_dtype = args.dtype or offline_config.get("model_dtype", "bfloat16")
        cache = FeatureCache(layout.features)
        pool = JsonlPool.from_jsonl(args.pool)

        # ---- sample a fixed calibration subset from the cached candidate ids ----
        all_ids = list(cache.read_sample_id_index())
        if not 0 < args.n_calib <= len(all_ids):
            raise ValueError(f"--n-calib must be between 1 and candidate count {len(all_ids)}")
        n = args.n_calib
        sampled_ids = random.Random(args.seed).sample(all_ids, n)
        samples_by_id = {s.sample_id: s for s in pool}
        if set(all_ids) != set(samples_by_id):
            raise ValueError("feature cache sample IDs do not match the calibration pool")
        log.info(f"sampled {n} calibration samples; fillers use the full candidate pool")

        # ---- resolve the target PEFTs the native backend can label ----
        pefts_by_id = {}
        for name in args.pefts:
            peft = resolve_peft(name, args.model)
            pefts_by_id[peft.peft_id] = peft
        if not pefts_by_id:
            raise SystemExit("no target PEFTs selected for native calibration label generation.")

        # ---- per-task selection sketches act as the validation set L_V ----
        sketches_by_id = {}
        task_ids = []
        for task in args.tasks:
            sketch = load_sketch(layout.task / "sketches" / f"{task}_{args.sketch_seed}.json")
            sketches_by_id[sketch.task_id] = sketch
            task_ids.append(sketch.task_id)

        # Reduced calibration uses only the warm anchor and horizon 1.
        anchors = AnchorRegistry(layout.root / "anchors")
        warm_path = args.warm_anchor or (anchors.root / "warm_lora.pt")
        if not warm_path.is_file():
            raise FileNotFoundError(f"missing warm anchor {warm_path}; build offline anchors first")
        anchors.register(AnchorSpec(anchor_id="warm", checkpoint_path=warm_path))

        setup_costs, label_costs = [], []

        def updater_factory(anchor: AnchorSpec):
            def load():
                model, tok = load_anchor_model(anchor, base_model_path=spec.hf_id, device=args.device,
                                              dtype=model_dtype)
                return ShortUpdater(model, tok, device=args.device, max_len=args.max_len)

            updater, cost = _measure(load, args.device)
            setup_costs.append(cost)
            return _MeasuredUpdater(updater, args.device, label_costs)

        labeler = HiFidelityLabeler(
            anchors=anchors,
            samples_by_id=samples_by_id,
            pefts_by_id=pefts_by_id,
            sketches_by_id=sketches_by_id,
            updater_factory=updater_factory,
            cfg=LabelerConfig(horizons=(1,), horizon_weights=(1.0,), seed=args.seed),
        )

        triples = [
            TripleSample(sample_id=sid, peft_id=pid, task_id=tid, phase=1)
            for sid in sampled_ids
            for pid in pefts_by_id
            for tid in task_ids
        ]
        log.info(f"labeling {len(triples)} triples "
                 f"[{len(pefts_by_id)} pefts × {len(task_ids)} tasks × {n} samples]")
        from pcu_select.cost.accounting import CostAccountant
        accountant = CostAccountant(layout.cost / "accounting.jsonl", device=args.device)
        with accountant.stage("calibration_labels"):
            raw = labeler._compute_raw_deltas(triples)
            labels = labeler._aggregate(labeler._rank_norm_within_bucket(raw))
        total_cost = accountant.read_events()[-1]
        # Preserve the seeded sample prefix so Cal-200 is nested within Cal-500.
        sample_order = {sid: i for i, sid in enumerate(sampled_ids)}
        labels.sort(key=lambda label: (label.peft_id, label.task_id, sample_order[label.sample_id]))

        out = args.out or (layout.labels / "calib.parquet")
        out.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(out.with_name(out.stem + "_raw.parquet"), index=False)
        HiFidelityLabeler.save_labels(labels, out)
        # Updates are measured individually so a Cal-200 scenario never pays for
        # or uses the additional 300 outcomes. Shared bookkeeping is explicitly
        # attributed by measured label count; a standalone scenario loads once.
        setup = {unit: sum(row[unit] for row in setup_costs)
                 for unit in ("wall_time_sec", "gpu_hours")}
        overhead = {unit: max(0.0, getattr(total_cost, unit) - setup[unit]
                             - sum(row[unit] for row in label_costs)) / len(label_costs)
                    for unit in setup}
        out.with_suffix(".json").write_text(json.dumps({"n_calib_per_condition": n,
            "anchors": [a.anchor_id for a in anchors.all()], "horizons": [1],
            "short_update_batch_size": 8, "filler_count": 7,
            "sample_order": "seeded prefix", "model_dtype": model_dtype,
            "labels_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "costs": {"schema_version": 1, "device": args.device,
                      "scope": "standalone warm-anchor setup plus purchased label updates; shared bookkeeping allocated per label",
                      "setup": setup, "overhead_per_label": overhead, "labels": label_costs,
                      "measured_total_gpu_hours": total_cost.gpu_hours},
            "families": sorted({p.family for p in pefts_by_id.values()}),
            "labels": len(labels)}, indent=2))
        log.info(f"wrote {len(labels)} calibration labels → {out}")


if __name__ == "__main__":
    main()
