"""Create the E4 report's three figures from experiment result artifacts.

    python scripts/plots/plot_e4_report.py --results runs/exp1/results/E4.jsonl \
        --overlap runs/exp1/results/E4_overlap.json --out-dir docs/figs
"""
from __future__ import annotations

import argparse
from pathlib import Path

from plot_e4 import create_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--expected-grid", type=Path, help="Declared cell JSON for external results.")
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figs"))
    parser.add_argument("--budget", type=float)
    parser.add_argument("--model")
    args = parser.parse_args()
    create_figures(args.results, args.overlap, args.out_dir, budget=args.budget,
                   model=args.model, report_names=True, expected_grid=args.expected_grid)


if __name__ == "__main__":
    main()
