"""CLI: build a task sketch, its grad signature g_t and task vector z_t.

The apply pipeline needs a pre-computed `z_t_<task_id>.npy` (see
`pipeline/apply.py`). This script builds it (and the sketch) from a jsonl split
of the target task. Use the same `--global-seed` as the offline run so the
random projection matrices Φ_ω match.

Usage:
    python scripts/encode_task.py \
        --task-jsonl data/gsm8k_train.jsonl \
        --task-name gsm8k \
        --workdir runs/exp1 \
        --selector meta-llama/Llama-2-7b-hf
"""

from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import json
from pathlib import Path
from pcu_select.cost.accounting import CostAccountant

from pcu_select.experiments import resolve_model
from pcu_select.data import JsonlPool, build_sketch, save_sketch, load_sketch
from pcu_select.features.selector_runner import SelectorRunner, SelectorRunnerConfig
from pcu_select.features.semantic import SemanticEncoder, SemanticEncoderConfig
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.pipeline.offline import build_task_artifacts
from pcu_select.types import OfflineConfig, TaskConfig, WorkDirLayout
from pcu_select.utils import get_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--task-jsonl", type=Path)
    source.add_argument("--sketch-file", type=Path,
                        help="Use a precomputed, source-balanced/stratified sketch verbatim.")
    parser.add_argument("--task-name", type=str, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--selector", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--sketch-size", type=int, default=32)
    parser.add_argument("--sketch-seed", type=int, default=0)
    parser.add_argument("--global-seed", type=int, default=None,
                        help="Must match the offline run's global_seed (Φ_ω projections).")
    parser.add_argument("--n-layers-sig", type=int, default=None)
    parser.add_argument("--n-layers-total", type=int, default=None)
    parser.add_argument("--d-proj", type=int, default=None)
    parser.add_argument("--semantic-model", default=None)
    parser.add_argument("--max-len", type=int, default=None)
    args = parser.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):

        log = get_logger("encode_task")
        layout = WorkDirLayout(args.workdir)
        config_path = layout.root / "offline_config.json"
        cfg = OfflineConfig(**json.loads(config_path.read_text())) if config_path.exists() else OfflineConfig()
        overrides = {"selector": "selector_model", "device": "device", "global_seed": "global_seed",
                     "n_layers_total": "n_layers_total", "n_layers_sig": "n_layers_signature",
                     "d_proj": "d_proj", "semantic_model": "semantic_model", "max_len": "max_len"}
        for arg, field in overrides.items():
            value = getattr(args, arg)
            if value is not None:
                setattr(cfg, field, value)
        spec = resolve_model(cfg.selector_model)
        cfg.selector_model = spec.hf_id
        cfg.n_layers_total = spec.n_layers
        cfg.n_layers_signature = min(cfg.n_layers_signature, spec.n_layers)
        for arg, field in overrides.items():
            setattr(args, arg, getattr(cfg, field))


        if args.sketch_file:
            sketch = load_sketch(args.sketch_file)
            if sketch.sketch_seed != args.sketch_seed:
                raise ValueError("--sketch-seed must match the precomputed sketch")
        else:
            pool = JsonlPool.from_jsonl(args.task_jsonl)
            sketch = build_sketch(list(pool), task_name=args.task_name,
                                  n=args.sketch_size, seed=args.sketch_seed)
        (layout.task / "sketches").mkdir(parents=True, exist_ok=True)
        save_sketch(sketch, layout.task / "sketches" / f"{args.task_name}_{args.sketch_seed}.json")
        task = TaskConfig(name=args.task_name, task_id=sketch.task_id, sketch=sketch)
        log.info(f"built sketch for {args.task_name}: {len(sketch.samples)} samples, id={sketch.task_id}")

        sites = SiteSpace.uniform(n_layers_total=args.n_layers_total, k=args.n_layers_sig)
        runner = SelectorRunner(sites, SelectorRunnerConfig(selector_model=args.selector, device=args.device,
                                                           max_len=args.max_len, dtype=cfg.model_dtype))
        sem = SemanticEncoder(SemanticEncoderConfig(model_name=args.semantic_model, device=args.device))

        with CostAccountant(layout.cost / "accounting.jsonl", device=cfg.device).stage("task_encode"):
            build_task_artifacts(task=task, sites=sites, layout=layout, cfg=cfg,
                                 runner=runner, sem=sem)
        log.info(f"wrote task_grad_{task.task_id}.npy and z_t_{task.task_id}.npy → {layout.task}")


if __name__ == "__main__":
    main()
