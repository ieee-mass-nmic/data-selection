"""Build measured per-PEFT LESS or single-checkpoint parameter-gradient scores."""
from __future__ import annotations

from pcu_select.pipeline.provenance import launch_scope

import argparse
from pathlib import Path
import shlex
import sys

from pcu_select.baselines.influence import build_less_scores, build_peft_gradient_scores
from pcu_select.cost.accounting import CostAccountant
from pcu_select.data import JsonlPool, load_sketch
from pcu_select.eval.target_train import load_backbone
from pcu_select.experiments import PEFT_REGISTRY, peft_specs_by_group, resolve_model
from pcu_select.peft_space.schema import BackboneShape
from pcu_select.types import TaskConfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--model", default="llama2-7b", help="Registry tag, local model directory, or HF model ID.")
    p.add_argument("--method", choices=["less", "peft_grad"], default="less")
    p.add_argument("--pefts", nargs="+", default=[s.name for s in peft_specs_by_group("seen")])
    p.add_argument("--tasks", nargs="+", default=["gsm8k", "humaneval", "mmlu", "tydiqa"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--d-proj", type=int, default=256)
    p.add_argument("--warmup-steps", type=int, default=None,
                   help="Defaults to 200 for LESS, 20 for peft_grad.")
    p.add_argument("--checkpoint-steps", type=int, nargs="+", default=None,
                   help="LESS warmup checkpoints; default is four evenly spaced steps ending at warmup-steps.")
    p.add_argument("--checkpoint-weights", type=float, nargs="+", default=None,
                   help="LESS checkpoint weights, normalized to sum to one; default is equal weights.")
    p.add_argument("--batch-size", type=int, default=16, help="LESS warmup batch size.")
    p.add_argument("--query-gradient", choices=["sgd", "adam"], default="sgd")
    p.add_argument("--rebuild-datastore", action="store_true")
    p.add_argument("--sketch-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0, help="Adapter, projection, and warmup seed.")
    args = p.parse_args()
    with launch_scope(args.workdir, entrypoint=__file__, arguments=vars(args)):
        if args.method == "peft_grad" and (args.checkpoint_steps or args.checkpoint_weights):
            p.error("checkpoint options apply to --method less")
        pool = JsonlPool.from_jsonl(args.pool)
        tasks = []
        for name in args.tasks:
            sketch = load_sketch(args.workdir / "task/sketches" / f"{name}_{args.sketch_seed}.json")
            tasks.append(TaskConfig(name, sketch.task_id, sketch))
        with CostAccountant(args.workdir / "cost/accounting.jsonl", device=args.device).stage("baseline_load") as meta:
            meta["extra"] = {"method": args.method}
            model, tok = load_backbone(resolve_model(args.model).hf_id, device=args.device, dtype=args.dtype)
        n_layers = model.config.num_hidden_layers
        shape = BackboneShape.from_config(model.config)
        for name in args.pefts:
            kwargs = dict(model=model, tokenizer=tok, pool=pool,
                          peft=PEFT_REGISTRY[name].materialize(n_layers, shape=shape),
                          tasks=tasks, workdir=args.workdir,
                          device=args.device, max_len=args.max_len, d_proj=args.d_proj,
                          warmup_steps=(args.warmup_steps if args.warmup_steps is not None
                                        else 200 if args.method == "less" else 20),
                          seed=args.seed)
            if args.method == "less":
                build_less_scores(**kwargs, checkpoint_steps=args.checkpoint_steps,
                                  checkpoint_weights=args.checkpoint_weights, batch_size=args.batch_size,
                                  query_gradient=args.query_gradient,
                                  reuse_datastore=not args.rebuild_datastore,
                                  command=shlex.join([sys.executable, *sys.argv]))
            else:
                build_peft_gradient_scores(**kwargs)
        print(args.workdir / "baselines" / args.method)


if __name__ == "__main__":
    main()
