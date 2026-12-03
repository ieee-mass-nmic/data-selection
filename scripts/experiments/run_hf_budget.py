"""Retrain active supervision and scorer for each short-update label budget."""
from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from _common import RunContext, add_common_args, run_cell
from _supplementary import isolated_layout, load_tasks, offline_config, save_config, stage_costs
from pcu_select.cost.accounting import CostAccountant
from pcu_select.data import JsonlPool
from pcu_select.experiments import peft_specs_by_group, resolve_model, resolve_peft
from pcu_select.features.cache import FeatureCache
from pcu_select.hi_fidelity import AnchorRegistry
from pcu_select.pipeline.offline import _build_hi_labels, run_scorer_training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--label-budgets", nargs="+", type=int, default=[2500, 5000, 10000])
    parser.add_argument("--pefts", nargs="+", default=[p.name for p in peft_specs_by_group("seen")])
    parser.add_argument("--train-pefts", nargs="+", default=None,
                        help="Offline supervision support (default: --pefts).")
    parser.add_argument("--q-hi-eval", type=int, default=None,
                        help="Held-out ranking labels (default: source offline configuration).")
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):
        if len(set(args.label_budgets)) != len(args.label_budgets) or min(args.label_budgets) <= 0:
            parser.error("--label-budgets must contain distinct positive integers")
        if args.scorer is not None:
            parser.error("the sweep trains its own scorers; omit --scorer")
        for task in args.tasks:
            if not (args.eval_dir / f"{task}.jsonl").exists():
                raise FileNotFoundError(args.eval_dir / f"{task}.jsonl")
        source = args.workdir.resolve()
        cfg = offline_config(source, args.device)
        model = resolve_model(args.model)
        if cfg.n_layers_total != model.n_layers:
            raise ValueError("feature cache and target backbone depths differ")
        cfg.backbone_model = model.hf_id
        if args.q_hi_eval is not None:
            cfg.q_hi_eval = args.q_hi_eval
        pool = JsonlPool.from_jsonl(args.pool)
        train_pefts = [resolve_peft(name, args.model) for name in (args.train_pefts or args.pefts)]
        root = (args.output_root or source / "sweeps/hf_budget").resolve()
        shared = stage_costs(source, {"feat", "lo", "task_encode"}, required={"feat", "lo"})
        shared["source_workdir"] = str(source)
        manifest = {"schema_version": 1, "shared_preparation": shared, "runs": []}
        for count in args.label_budgets:
            cfg.q_hi_total = count
            branch = isolated_layout(source, root / str(count))
            save_config(branch, cfg)
            tasks = load_tasks(branch, args.tasks, args.sketch_seed)
            branch.labels.mkdir()
            lo = pd.read_parquet(source / "labels/lo_fidelity.parquet")
            lo = lo[lo.peft_id.isin([p.peft_id for p in train_pefts]) &
                    lo.task_id.isin([t.task_id for t in tasks])]
            lo.to_parquet(branch.labels / "lo_fidelity.parquet", index=False)
            cache = FeatureCache(branch.features)
            accountant = CostAccountant(branch.cost / "accounting.jsonl", device=args.device)
            with accountant.stage("hi"):
                _build_hi_labels(meta_pool=pool, pefts=train_pefts, tasks=tasks,
                                 anchors=AnchorRegistry(branch.root / "anchors"), cache=cache,
                                 workdir=branch, cfg=cfg)
            with accountant.stage("scorer_train"):
                scorer = run_scorer_training(cache=cache, layout=branch, cfg=cfg)
            branch_args = copy.copy(args)
            branch_args.workdir, branch_args.scorer = branch.root, scorer
            branch_args.results = args.results or root / "HF_BUDGET.jsonl"
            context = RunContext(branch_args, experiment="HF_BUDGET")
            costs = stage_costs(branch.root, {"hi", "scorer_train"}, required={"hi", "scorer_train"})
            for peft in args.pefts:
                for task in args.tasks:
                    for budget in args.budgets:
                        for seed in args.seeds:
                            run_cell(context, method="pcu", peft_name=peft, task_name=task,
                                     budget=budget, seed=seed, extra={"label_budget": count,
                                         "offline_gpu_h": shared["gpu_hours"] + costs["gpu_hours"],
                                         "offline_wall_sec": shared["wall_time_sec"] + costs["wall_time_sec"]})
            manifest["runs"].append({"label_budget": count, "workdir": str(branch.root),
                                     "cost": costs, "results": str(context.results_path)})
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(root / "manifest.json")


if __name__ == "__main__":
    main()
