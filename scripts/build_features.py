"""CLI: build sample features (e_x, d_x, a_x) + grad signatures → FeatureCache.

Runs the offline feature stage (`pipeline.offline._build_features`): one
forward+backward per sample on the selector model yields the model-side
difficulty stats, the activation signature and per-site gradient signatures,
which are persisted under `--workdir/features`.

Usage:
    python scripts/build_features.py \
        --pool data/alpaca_100k.jsonl \
        --workdir runs/exp1 \
        --selector meta-llama/Llama-2-7b-hf
"""

from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
from pathlib import Path
from dataclasses import asdict
import json
from pcu_select.cost.accounting import CostAccountant

from pcu_select.experiments import resolve_model
from pcu_select.data import JsonlPool
from pcu_select.features.cache import FeatureCache
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.pipeline.offline import _build_features
from pcu_select.types import OfflineConfig, WorkDirLayout
from pcu_select.utils import get_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--selector", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--n-layers-sig", type=int, default=None)
    parser.add_argument("--n-layers-total", type=int, default=None)
    parser.add_argument("--d-proj", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--semantic-model", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=1024)
    args = parser.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):

        spec = resolve_model(args.selector)
        args.selector = spec.hf_id
        args.n_layers_total = args.n_layers_total or spec.n_layers
        if args.n_layers_total != spec.n_layers:
            raise ValueError("--n-layers-total must match the selector checkpoint")
        args.n_layers_sig = args.n_layers_sig or min(8, spec.n_layers)
        log = get_logger("build_features")
        layout = WorkDirLayout(args.workdir)
        cache = FeatureCache(layout.features)
        pool = JsonlPool.from_jsonl(args.pool)
        log.info(f"loaded {len(pool)} samples from {args.pool}")

        cfg = OfflineConfig(
            selector_model=args.selector, semantic_model=args.semantic_model,
            model_dtype=args.dtype,
            feature_batch_size=args.feature_batch_size, max_len=args.max_len,
            n_layers_total=args.n_layers_total,
            n_layers_signature=args.n_layers_sig,
            d_proj=args.d_proj,
            device=args.device,
            global_seed=args.global_seed,
        )
        sites = SiteSpace.uniform(n_layers_total=args.n_layers_total, k=args.n_layers_sig)

        (layout.root / "offline_config.json").write_text(json.dumps(asdict(cfg), indent=2))
        with CostAccountant(layout.cost / "accounting.jsonl", device=cfg.device).stage("feat"):
            _build_features(meta_pool=pool, cache=cache, sites=sites, cfg=cfg)
        log.info(f"wrote features + grad signatures → {layout.features}")


if __name__ == "__main__":
    main()
