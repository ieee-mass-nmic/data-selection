"""Build all three active-labeling phases, intermediate scorers, and held-out truth."""

from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
from pathlib import Path
import json
from pcu_select.cost.accounting import CostAccountant

from pcu_select.data import JsonlPool, load_sketch
from pcu_select.experiments import resolve_model, peft_specs_by_group, resolve_peft
from pcu_select.features.cache import FeatureCache
from pcu_select.hi_fidelity import AnchorRegistry
from pcu_select.pipeline.offline import _build_hi_labels
from pcu_select.types import OfflineConfig, TaskConfig, WorkDirLayout
from pcu_select.utils import get_logger


def main() -> None:
    p = argparse.ArgumentParser(description="Build offline high-fidelity labels (all three phases)")
    p.add_argument("--workdir", type=Path, required=True,
                   help="Offline run dir (feature cache + per-task sketches).")
    p.add_argument("--pool", type=Path, required=True, help="Meta-pool jsonl (candidate pool).")
    p.add_argument("--model", type=str, default="llama2-7b",
                   help="Backbone tag from experiments.registry.resolve_model.")
    p.add_argument("--pefts", type=str, nargs="+", default=None,
                   help="PEFT registry names for the training support (default: the SEEN group).")
    p.add_argument("--tasks", type=str, nargs="+",
                   default=["gsm8k", "humaneval", "mmlu", "tydiqa"])
    p.add_argument("--sketch-seed", type=int, default=0)
    p.add_argument("--q-hi-total", type=int, default=10000,
                   help="Total high-fidelity triple budget; phase 1 takes half.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--global-seed", type=int, default=0,
                   help="Must match the offline run (anchors / projections / clustering).")
    p.add_argument("--q-hi-eval", type=int, default=200)
    args = p.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):

        log = get_logger("build_hi_fidelity")
        spec = resolve_model(args.model)
        layout = WorkDirLayout(args.workdir)
        cache = FeatureCache(layout.features)
        pool = JsonlPool.from_jsonl(args.pool)

        peft_names = args.pefts or [s.name for s in peft_specs_by_group("seen")]
        pefts = [resolve_peft(name, args.model) for name in peft_names]

        tasks = []
        for name in args.tasks:
            sk_path = layout.task / "sketches" / f"{name}_{args.sketch_seed}.json"
            if not sk_path.exists():
                raise SystemExit(f"missing sketch {sk_path}; run encode_task.py for {name} first.")
            sketch = load_sketch(sk_path)
            tasks.append(TaskConfig(name=name, task_id=sketch.task_id, sketch=sketch))

        config_path = layout.root / "offline_config.json"
        cfg = OfflineConfig(**json.loads(config_path.read_text())) if config_path.exists() else OfflineConfig()
        if cfg.n_layers_total != spec.n_layers:
            raise ValueError("build features on the target backbone depth before high-fidelity labeling")
        cfg.backbone_model = spec.hf_id
        cfg.q_hi_total, cfg.q_hi_eval = args.q_hi_total, args.q_hi_eval
        cfg.device, cfg.global_seed = args.device, args.global_seed
        anchors = AnchorRegistry(layout.root / "anchors")

        log.info(f"high-fidelity labeling: {len(pefts)} pefts × {len(tasks)} tasks, "
                 f"Q_H={args.q_hi_total}, backbone={cfg.backbone_model}")
        with CostAccountant(layout.cost / "accounting.jsonl", device=cfg.device).stage("hi"):
            _build_hi_labels(meta_pool=pool, pefts=pefts, tasks=tasks, anchors=anchors,
                             cache=cache, workdir=layout, cfg=cfg)
        log.info(f"wrote high-fidelity labels → {layout.labels / 'hi_fidelity.parquet'}")


if __name__ == "__main__":
    main()
