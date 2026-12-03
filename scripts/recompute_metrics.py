"""Recompute task metrics and available response losses from retained outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pcu_select.data import JsonlPool
from pcu_select.experiments.prediction_validation import METRIC_NAMES, verify_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=METRIC_NAMES, required=True)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    samples = list(JsonlPool.from_jsonl(args.eval_data, identity="record"))
    report = verify_predictions(args.task, samples, args.predictions)
    content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content)
    print(content, end="")


if __name__ == "__main__":
    main()
