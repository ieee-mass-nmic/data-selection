"""Normalize raw JSONL exports; split train/eval at the data source, never in the evaluator."""
import argparse
from pathlib import Path
from pcu_select.data.prepare import prepare_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", choices=["pool", "gsm8k", "mmlu", "tydiqa", "humaneval"], required=True)
    p.add_argument("--identity", choices=["content", "record"], default="content",
                   help="Use record for evaluation releases that retain repeated question text.")
    args = p.parse_args()
    prepare_jsonl(args.input, args.output, args.task, identity=args.identity)


if __name__ == "__main__":
    main()
