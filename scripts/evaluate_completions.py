"""Execute saved HumanEval completions in disposable Docker containers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pcu_select.data import JsonlPool
from pcu_select.eval.completions import evaluate_completions
from pcu_select.pipeline.provenance import launch_scope


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True, help="Normalized HumanEval evaluation JSONL.")
    parser.add_argument("--predictions", type=Path, required=True, help="Saved completion JSONL.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image", default="python:3.11-slim")
    parser.add_argument("--timeout", type=float, default=10.)
    parser.add_argument("--completions-per-item", type=int, default=20)
    args = parser.parse_args()
    with launch_scope(args.output_dir, entrypoint=__file__, arguments=vars(args)):
        samples = list(JsonlPool.from_jsonl(args.eval, identity="record"))
        report = evaluate_completions(samples, args.predictions, args.output_dir,
                                     image=args.image, timeout=args.timeout,
                                     expected_completions=args.completions_per_item)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
