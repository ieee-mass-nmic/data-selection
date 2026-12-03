"""Reuse one source PEFT's LESS subset across target PEFT configurations."""
from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
import json

from _common import RunContext, add_common_args, evaluate_selection, run_cell, select
from pcu_select.baselines.influence import load_influence
from pcu_select.experiments import peft_specs_by_group, resolve_peft
from run_e2 import influence_recompute_gpu_h


def source_cost_summary(metadata_rows):
    """Count the source datastore once and retain every distinct task query."""
    groups = {}
    for row in metadata_rows:
        groups.setdefault(row.get("cost_group", row["task_id"]), []).append(row)
    summary = {}
    for group, rows in groups.items():
        # Reuse the same verified component accounting for wall seconds.
        wall_rows = [{**row, "gpu_hours": row["wall_time_sec"], **(
            {"datastore_gpu_hours": row["datastore_wall_time_sec"],
             "query_gpu_hours": row["query_wall_time_sec"]}
            if "datastore_gpu_hours" in row else {})} for row in rows]
        summary[group] = {"gpu_hours": influence_recompute_gpu_h(rows),
                          "wall_time_sec": influence_recompute_gpu_h(wall_rows),
                          "devices": sorted({row["device"] for row in rows}),
                          "task_ids": sorted({row["task_id"] for row in rows})}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--source-peft", default="L-r8-qv")
    parser.add_argument("--pefts", nargs="+", default=[p.name for p in peft_specs_by_group("seen")])
    parser.add_argument("--compare-methods", nargs="*", default=["pcu", "less"])
    args = parser.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):
        context = RunContext(args, experiment="REUSE_LESS")
        source = resolve_peft(args.source_peft, args.model)
        metadata_rows, subsets = [], []
        for task in args.tasks:
            task_context = context.task(task)
            _, metadata = load_influence(args.workdir, "less", source.peft_id,
                                         task_context.task_id, task_context.inp.sample_ids)
            metadata_rows.append(metadata)
            for budget in args.budgets:
                ids, seconds, scores = select(context, "less", args.source_peft,
                                              task_context, budget, args.seeds[0])
                subsets.append({"task": task, "budget": budget, "source_peft": args.source_peft,
                                "selected_ids": ids})
                for target_index, target in enumerate(args.pefts):
                    for seed_index, seed in enumerate(args.seeds):
                        evaluate_selection(context, peft_name=target, task_name=task, budget=budget,
                                           seed=seed, ids=ids, method_tag="reuse_one_less", dense=scores,
                                           select_sec=seconds if target_index == seed_index == 0 else 0,
                                           extra={"source_peft": args.source_peft,
                                                  "selection_reused": target_index != 0 or seed_index != 0})
                        for method in args.compare_methods:
                            run_cell(context, method=method, peft_name=target, task_name=task,
                                     budget=budget, seed=seed)
        out = context.results_path.with_name(context.results_path.stem + "_subsets.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        costs = source_cost_summary(metadata_rows)
        out.write_text(json.dumps({"source_peft": args.source_peft, "subsets": subsets,
                                  "source_cost_groups": costs,
                                  "source_gpu_hours": sum(row["gpu_hours"] for row in costs.values()),
                                  "source_wall_time_sec": sum(row["wall_time_sec"] for row in costs.values())}, indent=2) + "\n")
        print(context.results_path)


if __name__ == "__main__":
    main()
