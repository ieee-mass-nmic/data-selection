"""CLI: compute low-fidelity u^lo for all (sample, peft, task) triples.

Assumes:
    - feature cache populated (build_features.py)
    - per-site grad signatures already cached for both samples and sketches
"""

from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import json
from pathlib import Path


from pcu_select.data.sketch import load_sketch
from pcu_select.features.cache import FeatureCache
from pcu_select.peft_space.schema import load_peft_config
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.pipeline.offline import build_cached_lo_labels
from pcu_select.cost.accounting import CostAccountant
from pcu_select.types import TaskConfig, WorkDirLayout
from pcu_select.utils import get_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--peft-configs", type=Path, nargs="+", required=True)
    parser.add_argument("--task-sketches", type=Path, nargs="+", required=True)
    parser.add_argument("--n-layers-total", type=int, default=None,
                        help="backbone depth used to materialize Ω; must match build_features")
    parser.add_argument("--n-layers-sig", type=int, default=None)
    args = parser.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):

        log = get_logger("compute_lo_fidelity")
        layout = WorkDirLayout(args.workdir)
        cache = FeatureCache(layout.features)
        config_path = layout.root / "offline_config.json"
        cfg = json.loads(config_path.read_text()) if config_path.exists() else {}
        depth = args.n_layers_total or cfg.get("n_layers_total", 32)
        signature = args.n_layers_sig or cfg.get("n_layers_signature", min(8, depth))
        sites = SiteSpace.uniform(n_layers_total=depth, k=signature)
        pefts = [load_peft_config(path) for path in args.peft_configs]
        tasks = []
        for path in args.task_sketches:
            sketch = load_sketch(path)
            tasks.append(TaskConfig(name=path.stem, task_id=sketch.task_id, sketch=sketch))
        with CostAccountant(layout.cost / "accounting.jsonl", device=cfg.get("device", "cpu")).stage("lo"):
            build_cached_lo_labels(pefts=pefts, tasks=tasks, sites=sites, cache=cache, workdir=layout)
        log.info(f"wrote proxy labels and PEFT encodings → {layout.root}")


if __name__ == "__main__":
    main()
