"""Evaluate an immutable, untuned backbone on the four downstream tasks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from pcu_select.data import JsonlPool
from pcu_select.data.provenance import sha256_file
from pcu_select.eval.target_train import load_backbone
from pcu_select.eval.task_metrics import BuiltinTaskMetric
from pcu_select.experiments.prediction_validation import METRIC_NAMES, verify_predictions
from pcu_select.experiments.results import ResultRow, write_result
from pcu_select.pipeline.provenance import launch_scope
from pcu_select.types import ValidationSketch
from pcu_select.utils import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--model-revision", required=True, help="Full immutable model commit SHA.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared snapshot containing eval/*.jsonl.")
    parser.add_argument("--tasks", nargs="+", choices=METRIC_NAMES, default=list(METRIC_NAMES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--code-image", default="python:3.11-slim")
    parser.add_argument("--code-timeout", type=float, default=10.)
    parser.add_argument("--code-samples", type=int, default=20)
    parser.add_argument("--code-temperature", type=float, default=.2)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.model_revision):
        parser.error("--model-revision must be a full 40-character commit SHA")
    if Path(args.model).exists():
        parser.error("--model must be a Hugging Face repository ID so --model-revision pins the loaded weights")
    with launch_scope(args.output_dir, entrypoint=__file__, arguments=vars(args), at_root=True):
        metrics = {}
        for task in args.tasks:
            path = args.data_dir / "eval" / f"{task}.jsonl"
            samples = list(JsonlPool.from_jsonl(path, identity="record"))
            metric = BuiltinTaskMetric(task, ValidationSketch(task, samples, args.seed),
                max_len=args.max_len, max_new_tokens=args.max_new_tokens,
                code_image=args.code_image, code_timeout=args.code_timeout,
                code_samples=args.code_samples, code_temperature=args.code_temperature)
            metric.validate()
            metrics[task] = metric
        seed_everything(args.seed)
        model, tokenizer = load_backbone(args.model, revision=args.model_revision,
            device=args.device, dtype=args.dtype, attn_implementation=args.attn_implementation)
        for task, metric in metrics.items():
            seed_everything(args.seed)
            directory = args.output_dir / task
            directory.mkdir()
            predictions = directory / "predictions.jsonl"
            try:
                name, value = metric(model, tokenizer)
            finally:
                metric.save_predictions(predictions)
            report = verify_predictions(task, metric.eval_set.samples, predictions)
            report.update(model=args.model, model_revision=args.model_revision,
                seed=args.seed, eval_sha256=sha256_file(args.data_dir / "eval" / f"{task}.jsonl"))
            (directory / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            write_result(args.output_dir / "results.jsonl", ResultRow(
                experiment="untuned", method="untuned", peft="none", task=task, budget=0.,
                seed=args.seed, model=args.model, metric_name=name, metric=value,
                extra={"model_revision": args.model_revision, "predictions": str(predictions),
                       "evaluation": report, "training_steps": 0}))
    print(args.output_dir / "results.jsonl")


if __name__ == "__main__":
    main()
