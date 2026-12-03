"""Measure feature extraction and online selection across nested candidate pools."""
from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from _supplementary import isolated_layout, load_tasks, offline_config, save_config, stage_costs
from pcu_select.cost.accounting import CostAccountant
from pcu_select.data import JsonlPool
from pcu_select.experiments import resolve_model, resolve_peft
from pcu_select.features.cache import FeatureCache
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.pipeline.apply import run_apply
from pcu_select.pipeline.offline import _build_features
from pcu_select.types import ApplyConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True,
                        help="Candidate pool containing at least the largest requested size.")
    parser.add_argument("--model", default="llama2-7b")
    parser.add_argument("--scorer", type=Path)
    parser.add_argument("--tasks", nargs="+", default=["gsm8k", "humaneval", "mmlu", "tydiqa"])
    parser.add_argument("--pefts", nargs="+", default=["L-r8-qv"])
    parser.add_argument("--pool-sizes", nargs="+", type=int, default=[50000, 100000, 300000, 1000000])
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.1])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sketch-seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):
        if args.repeats < 1 or min(args.pool_sizes) < 1 or len(set(args.pool_sizes)) != len(args.pool_sizes):
            parser.error("pool sizes must be distinct positive integers and repeats must be positive")
        source = args.workdir.resolve()
        cfg = offline_config(source, args.device)
        if resolve_model(args.model).n_layers != cfg.n_layers_total:
            raise ValueError("target backbone depth does not match the feature protocol")
        samples = list(JsonlPool.from_jsonl(args.pool))
        if max(args.pool_sizes) > len(samples):
            raise ValueError(f"largest requested pool has {max(args.pool_sizes)} samples; input has {len(samples)}")
        root = (args.output_root or source / "sweeps/pool_scaling").resolve()
        order = np.random.default_rng(cfg.global_seed).permutation(len(samples))
        scorer = args.scorer or source / "scorer/ckpt_b.pt"
        sites = SiteSpace.uniform(n_layers_total=cfg.n_layers_total, k=cfg.n_layers_signature)
        rows = []
        for size in args.pool_sizes:
            branch = isolated_layout(source, root / str(size), share_features=False)
            save_config(branch, cfg)
            pool = JsonlPool([samples[index] for index in order[:size]])
            pool.to_jsonl(branch.root / "pool.jsonl")
            accountant = CostAccountant(branch.cost / "accounting.jsonl", device=args.device)
            online_timer = CostAccountant(branch.cost / "online_totals.jsonl", device=args.device)
            with accountant.stage("feat", n_samples=size):
                _build_features(meta_pool=pool, cache=FeatureCache(branch.features), sites=sites, cfg=cfg)
            feature_cost = stage_costs(branch.root, {"feat"}, required={"feat"})
            for task in load_tasks(branch, args.tasks, args.sketch_seed):
                for peft_name in args.pefts:
                    peft = resolve_peft(peft_name, args.model)
                    for budget in args.budgets:
                        for repeat in range(args.repeats):
                            previous = len(accountant.read_events())
                            selected = run_apply(candidate_pool=pool, peft_target=peft,
                                task_target=task, budget=budget, scorer_ckpt=scorer,
                                cfg=ApplyConfig(device=args.device, n_layers_total=cfg.n_layers_total,
                                                n_layers_signature=cfg.n_layers_signature),
                                workdir=branch.root)
                            events = {event.stage: event for event in accountant.read_events()[previous:]}
                            score, cluster = [events[name] for name in ("apply_score", "apply_select")]
                            total = online_timer.read_events()[-1]
                            residual = max(0., total.wall_time_sec - score.wall_time_sec - cluster.wall_time_sec)
                            # Wall timers partition one reserved accelerator interval. The
                            # clustering implementation itself executes on the CPU.
                            allocation = 1 / 3600 if args.device.startswith("cuda") else 0.
                            row = {"pool_size": size, "peft": peft_name, "task": task.name,
                                "budget": budget, "repeat": repeat, "device": args.device,
                                "n_selected": len(selected),
                                "feature_wall_sec": feature_cost["wall_time_sec"],
                                "feature_gpu_h": feature_cost["gpu_hours"],
                                "scorer_wall_sec": score.wall_time_sec,
                                "clustering_wall_sec": cluster.wall_time_sec,
                                "residual_wall_sec": residual, "online_wall_sec": total.wall_time_sec,
                                "scorer_gpu_h": score.wall_time_sec * allocation,
                                "clustering_allocated_gpu_h": cluster.wall_time_sec * allocation,
                                "residual_allocated_gpu_h": residual * allocation,
                                "online_gpu_h": total.gpu_hours}
                            rows.append(row)
                            with (root / "POOL_SCALING.jsonl").open("a") as stream:
                                stream.write(json.dumps(row, allow_nan=False) + "\n")
        with (root / "POOL_SCALING.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(root / "POOL_SCALING.csv")


if __name__ == "__main__":
    main()
