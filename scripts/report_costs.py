"""Aggregate measured costs, retaining CPU wall time and failed work."""
import argparse
from pathlib import Path
from pcu_select.cost.accounting import write_cost_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workdir", type=Path, required=True)
    args = p.parse_args()
    print(write_cost_report(args.workdir))


if __name__ == "__main__":
    main()
