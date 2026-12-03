"""E2: measured amortized costs. Influence costs come from verified per-PEFT artifacts."""

from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import json

from _common import RunContext, add_common_args, run_cell

from pcu_select.cost.accounting import CostAccountant
from pcu_select.experiments import peft_specs_by_group, resolve_peft
from pcu_select.baselines.influence import load_influence

OFFLINE_STAGES = {"feat", "lo", "hi", "scorer_train", "task_encode"}
INFLUENCE_METHODS = ["less", "peft_grad"]


def offline_gpu_h(workdir) -> float:
    acc = CostAccountant(workdir / "cost" / "accounting.jsonl")
    events = acc.read_events()
    events = [e for e in events if e.stage != "scorer_train" or e.extra.get("variant", "full") == "full"]
    required = {"feat", "lo", "hi", "scorer_train"}
    missing = required - {e.stage for e in events if e.status == "ok"}
    if missing:
        raise ValueError(f"missing measured offline costs: {sorted(missing)}")
    for stage in required:
        if sum(e.stage == stage and e.status == "ok" for e in events) != 1:
            raise ValueError(f"ambiguous repeated {stage} measurements; use a fresh paper workdir")
    if any(e.status != "ok" for e in events if e.stage in OFFLINE_STAGES):
        raise ValueError("failed offline work is present; use a successful fresh paper workdir")
    return sum(e.gpu_hours for e in events if e.stage in OFFLINE_STAGES)


def shared_preparation_gpu_h(workdir, task_ids, component: str) -> float:
    """Charge semantic-only or gradient preparation, never PCU proxy labels.

    Component sidecars are measurements inside feat/task_encode/lo, not extra
    ledger events. Common cache I/O is conservatively included for either
    baseline; gradient extraction also includes its shared forward statistics.
    """
    import math

    if component not in {"semantic", "gradient"}:
        raise ValueError(f"unknown preparation component: {component}")
    paths = [workdir / "features/preparation_costs.json", *[
        workdir / "task" / f"preparation_costs_{tid}.json" for tid in sorted(set(task_ids))]]
    total = 0.0
    for path in paths:
        if not path.is_file():
            raise ValueError(f"missing component preparation measurements at {path}; rebuild features/tasks")
        measured = json.loads(path.read_text())
        for key in (f"{component}_gpu_hours", "overhead_gpu_hours"):
            value = measured.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid measured preparation cost {key} at {path}")
            total += value
    return total


def influence_recompute_gpu_h(metadata_rows) -> float:
    """Charge each datastore once and each requested task query once.

    Legacy imports may describe a single group covering several task queries;
    their total is charged once per cost_group as before.
    """
    groups = {}
    query_cost = 0.0
    tasks = set()
    for metadata in metadata_rows:
        group = metadata.get("cost_group", metadata["task_id"])
        if "datastore_gpu_hours" in metadata:
            cost = metadata["datastore_gpu_hours"]
            task_key = (group, metadata["task_id"])
            if task_key not in tasks:
                query_cost += metadata["query_gpu_hours"]
                tasks.add(task_key)
        else:
            cost = metadata["gpu_hours"]
        if group in groups and groups[group] != cost:
            raise ValueError(f"inconsistent influence costs for shared group {group!r}")
        groups[group] = cost
    return sum(groups.values()) + query_cost


def main() -> None:
    p = argparse.ArgumentParser(description="E2: multi-PEFT total-cost comparison")
    add_common_args(p)
    p.add_argument("--methods", type=str, nargs="+",
                   default=["random", "rds_plus", "grad_sim", "less", "pcu"])
    p.add_argument("--pefts", type=str, nargs="+",
                   default=[s.name for s in peft_specs_by_group("seen")])
    args = p.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):
        if len(args.budgets) != 1:
            p.error("E2 measures one budget per cost model; run each budget in a separate result bundle")

        ctx = RunContext(args, experiment="E2")
        offline = offline_gpu_h(args.workdir) if "pcu" in args.methods else 0.0
        recompute = {}
        for method in set(args.methods) & set(INFLUENCE_METHODS):
            costs = []
            for name in args.pefts:
                metadata_rows = []
                peft = resolve_peft(name, args.model)
                for task in args.tasks:
                    tc = ctx.task(task)
                    _, metadata = load_influence(args.workdir, method, peft.peft_id, tc.task_id, tc.inp.sample_ids)
                    metadata_rows.append(metadata)
                costs.append(influence_recompute_gpu_h(metadata_rows))
            recompute[method] = sum(costs) / len(costs)
        task_ids = [ctx.task(task).task_id for task in args.tasks]
        shared_costs = {}
        for method in args.methods:
            if method in {"rds_plus", "embedding_nn", "diversity"}:
                shared_costs[method] = shared_preparation_gpu_h(args.workdir, task_ids, "semantic")
            elif method in {"grad_sim", "site_proxy", "lo_proxy_quota"}:
                shared_costs[method] = shared_preparation_gpu_h(args.workdir, task_ids, "gradient")
        for peft_name in args.pefts:
            for method in args.methods:
                for task in args.tasks:
                    for seed in args.seeds:
                        run_cell(ctx, method=method, peft_name=peft_name,
                                 task_name=task, budget=args.budgets[0], seed=seed)
        events = CostAccountant(args.workdir / "cost/accounting.jsonl").read_events()
        baseline_load = {m: sum(e.gpu_hours for e in events if e.stage == "baseline_load"
                                and e.extra.get("method", m) == m) for m in INFLUENCE_METHODS}
        offline_by_method = {m: (offline if m == "pcu" else baseline_load[m]
                                if m in INFLUENCE_METHODS else shared_costs.get(m, 0.0))
                             for m in args.methods}
        cost_model = {
            "schema_version": 3,
            "cost_scope": "selection_only",
            "selection_reused_across_training_seeds": True,
            "offline_gpu_h": offline,
            "offline_by_method": offline_by_method,
            "per_peft_recompute_gpu_h": 0.0,
            "recompute_by_method": recompute,
            "influence_methods": sorted(recompute),
            "T_values": [1, 3, 5, 10],
            "tasks_per_peft": len(args.tasks), "training_seeds": len(args.seeds),
            "cost_source": "measured stage ledger and checksum-verified influence metadata",
            "note": "semantic and gradient controls use measured preparation components plus common cache overhead; PCU proxy-label costs are excluded from baselines",
        }
        out = ctx.results_path.with_name("E2_cost_model.json")
        out.write_text(json.dumps(cost_model, indent=2))
        print(f"E2 done → {ctx.results_path}; cost model → {out} "
              f"(offline={cost_model['offline_gpu_h']:.3f} GPU-h)")


if __name__ == "__main__":
    main()
