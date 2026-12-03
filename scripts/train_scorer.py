"""CLI: train scorer from cached lo / hi labels + feature lookups.

Reads everything from a finished offline workdir (feature cache + persisted
z_p / z_t artifacts + lo/hi label parquets) and trains the requested full or
component-ablation scorer. The hi_only variant omits proxy pretraining and
proxy loss; lo_only uses proxy labels in both phases.
"""

from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
from pathlib import Path
import json
from pcu_select.cost.accounting import CostAccountant

from pcu_select.features.cache import FeatureCache
from pcu_select.pipeline.offline import run_scorer_training
from pcu_select.types import OfflineConfig, WorkDirLayout
from pcu_select.utils import get_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--variant", default="full", choices=["full", "no_zp", "no_zt", "lo_only", "hi_only", "family_onehot", "no_difficulty", "no_activation"])
    parser.add_argument("--epochs-a", type=int, default=3)
    parser.add_argument("--epochs-b", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-peft-count", type=int, default=None,
                        help="Number of PEFT configurations reserved from Phase B.")
    parser.add_argument("--val-task-count", type=int, default=None,
                        help="Number of tasks reserved from Phase B.")
    args = parser.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):

        log = get_logger("train_scorer")
        layout = WorkDirLayout(args.workdir)
        cache = FeatureCache(layout.features)
        config_path = layout.root / "offline_config.json"
        cfg = OfflineConfig(**json.loads(config_path.read_text())) if config_path.exists() else OfflineConfig()
        cfg.scorer_batch_size, cfg.device, cfg.global_seed = args.batch_size, args.device, args.seed
        cfg.scorer_epochs_phase_a, cfg.scorer_epochs_phase_b = args.epochs_a, args.epochs_b
        if args.val_peft_count is not None:
            cfg.scorer_val_peft_count = args.val_peft_count
        if args.val_task_count is not None:
            cfg.scorer_val_task_count = args.val_task_count

        with CostAccountant(layout.cost / "accounting.jsonl", device=cfg.device).stage("scorer_train") as meta:
            meta["extra"] = {"variant": args.variant}
            ckpt = run_scorer_training(cache=cache, layout=layout, cfg=cfg, variant=args.variant)
        log.info(f"saved scorer ckpt → {ckpt}")


if __name__ == "__main__":
    main()
