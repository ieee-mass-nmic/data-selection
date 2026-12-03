"""CPU/no-download full-chain smoke using tiny randomly initialized transformer checkpoints."""
import argparse
from pathlib import Path
import torch
from pcu_select.pipeline.full import run_full_pipeline
from pcu_select.pipeline.smoke import make_smoke_request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workdir", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    fixtures = args.workdir.parent / (args.workdir.name + "_fixtures")
    if fixtures.exists():
        raise ValueError("smoke fixtures already exist; use a fresh workdir name")
    config = make_smoke_request(fixtures)
    print(run_full_pipeline(config, args.workdir))


if __name__ == "__main__":
    main()
