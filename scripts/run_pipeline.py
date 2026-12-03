"""Run the complete PCU-Select pipeline from a JSON request in a fresh workdir."""
import argparse
import json
from pathlib import Path
from pcu_select.pipeline.data import prepare_pipeline_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Build/verify the configured seven-source data without loading models.")
    parser.add_argument("--resolved-config", type=Path,
                        help="With --prepare-only, save the resolved request to a new external file.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.prepare_only:
        if "data" not in config and "prepared_data" not in config:
            parser.error("--prepare-only requires data.manifest or prepared_data")
        resolved = prepare_pipeline_data(config, require_review=False)
        if args.resolved_config is not None:
            directory = Path(resolved["prepared_data"]["directory"]).resolve()
            destination = args.resolved_config.resolve()
            if destination == directory or directory in destination.parents:
                parser.error("--resolved-config must be outside the prepared data snapshot")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x") as stream:
                stream.write(json.dumps(resolved, indent=2) + "\n")
        print(json.dumps(resolved["prepared_data"], indent=2))
        return
    if args.resolved_config is not None:
        parser.error("--resolved-config is only supported with --prepare-only")
    if args.workdir is None:
        parser.error("--workdir is required for training")
    from pcu_select.pipeline.full import run_full_pipeline
    print(run_full_pipeline(config, args.workdir))


if __name__ == "__main__":
    main()
