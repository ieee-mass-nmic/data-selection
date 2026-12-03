"""E3 — ablations (design §4).

Two kinds of ablation:

  (1) Apply-time ablations — no retraining needed. Toggled here directly:
        - selection strategy: global_topk / uniform_cluster / adaptive   (axis G)
        - cluster α sweep                                                 (axis G)
        - uncertainty penalty λ_unc on/off                               (axis F)
  (2) Representation / condition ablations — need scorers trained offline with a
      component removed (−z_p, −z_t, lo-only, family-onehot, …). Pass them as
      `--scorer-variants tag=path tag=path`; each is scored as a `pcu` variant.
      (The offline pipeline must produce these; this script only consumes them.)

Run on the design's reduced grid (2 tasks, 2 representative PEFTs, budget=10%).

Example:
    python scripts/experiments/run_e3.py \
        --workdir runs/exp1 --pool data/pool_300k.jsonl --eval-dir data/eval \
        --tasks gsm8k humaneval --pefts L-r16-qkvo AD-b64 \
        --scorer-variants no_zp=runs/exp1/scorer/no_zp/ckpt_b.pt \
                          lo_only=runs/exp1/scorer/lo_only/ckpt_b.pt
"""

from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
from pathlib import Path

from _common import RunContext, add_common_args, evaluate_selection, pcu_variant_select

from pcu_select.experiments import resolve_peft
from pcu_select.scorer.inference import ScorerInference, InferenceConfig

from pcu_select.experiments.registry import (
    E3_ALPHAS as ALPHAS, E3_SCORER_VARIANTS as SCORER_VARIANTS, E3_STRATEGIES as STRATEGIES,
)


def parse_variants(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        tag, sep, path = it.partition("=")
        if not sep or not tag or not path or tag in out:
            raise ValueError(f"expected a unique tag=checkpoint entry, got {it!r}")
        if not Path(path).is_file():
            raise FileNotFoundError(f"scorer variant {tag!r}: missing checkpoint {path}")
        out[tag] = path
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="E3: ablations")
    add_common_args(p)
    p.add_argument("--pefts", type=str, nargs="+", default=["L-r16-qkvo", "AD-b64"])
    p.add_argument("--scorer-variants", type=str, nargs="*", default=None,
                   help="tag=ckpt_path entries; default loads all six paper ablations from <workdir>/scorer/<tag>/ckpt_b.pt. Pass the flag with no entries to run only application ablations.")
    p.set_defaults(tasks=["gsm8k", "humaneval"])  # design §4.3 reduced grid (2 tasks)
    args = p.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):
        entries = args.scorer_variants if args.scorer_variants is not None else [
            f"{tag}={args.workdir / 'scorer' / tag / 'ckpt_b.pt'}" for tag in SCORER_VARIANTS]
        variants = parse_variants(entries)
        scorers = {tag: ScorerInference(path, cfg=InferenceConfig(device=args.device))
                   for tag, path in variants.items()}

        ctx = RunContext(args, experiment="E3")
        for peft_name in args.pefts:
            peft = resolve_peft(peft_name, args.model)
            for task in args.tasks:
                tc = ctx.task(task)
                for budget in args.budgets:
                    for seed in args.seeds:
                        # (1a) selection-strategy ablation (axis G)
                        for strat in STRATEGIES:
                            ids, policy_rank = pcu_variant_select(ctx, peft, tc, budget, strategy=strat)
                            evaluate_selection(ctx, peft_name=peft_name, task_name=task,
                                               budget=budget, seed=seed, ids=ids,
                                               method_tag=f"pcu_strat={strat}", dense=policy_rank, select_gpu_h=ctx.last_selection_gpu_h,
                                               extra={"axis": "G_strategy"})
                        # (1b) cluster-α sweep (axis G)
                        for a in ALPHAS:
                            ids, policy_rank = pcu_variant_select(ctx, peft, tc, budget,
                                                         strategy="adaptive", alpha=a)
                            evaluate_selection(ctx, peft_name=peft_name, task_name=task,
                                               budget=budget, seed=seed, ids=ids,
                                               method_tag=f"pcu_alpha={a}", dense=policy_rank, select_gpu_h=ctx.last_selection_gpu_h,
                                               extra={"axis": "G_alpha"})
                        # (1c) uncertainty penalty on/off (axis F)
                        for lam in (0.0, 0.2):
                            ids, policy_rank = pcu_variant_select(ctx, peft, tc, budget, lambda_unc=lam)
                            evaluate_selection(ctx, peft_name=peft_name, task_name=task,
                                               budget=budget, seed=seed, ids=ids,
                                               method_tag=f"pcu_lambda={lam}", dense=policy_rank, select_gpu_h=ctx.last_selection_gpu_h,
                                               extra={"axis": "F_uncertainty"})
                        # (2) representation/condition ablations via alternate scorers
                        for tag, scorer in scorers.items():
                            ids, policy_rank = pcu_variant_select(ctx, peft, tc, budget, scorer=scorer,
                                                         scorer_checkpoint=variants[tag])
                            evaluate_selection(ctx, peft_name=peft_name, task_name=task,
                                               budget=budget, seed=seed, ids=ids,
                                               method_tag=f"pcu_{tag}", dense=policy_rank, select_gpu_h=ctx.last_selection_gpu_h,
                                               extra={"axis": "condition"})
        print(f"E3 done → {ctx.results_path}")


if __name__ == "__main__":
    main()
