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
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--pefts", nargs="+")
    parser.add_argument("--budgets", type=float, nargs="+")
    parser.add_argument("--device")
    parser.add_argument("--target-world-size", type=int)
    parser.add_argument("--target-batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--attn-implementation", choices=["eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--strict-paper", action=argparse.BooleanOptionalAction, default=None,
                        help="Require the exact paper data protocol; independent of GPU/seed count.")
    parser.add_argument("--require-semantic-review", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--semantic-review-policy", choices=["screened", "adjudicated"])
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for name in ("seeds", "pefts", "budgets"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    for arg, field in {"target_world_size": "world_size", "target_batch_size": "batch_size",
                       "gradient_accumulation_steps": "gradient_accumulation_steps",
                       "max_steps": "max_steps", "dtype": "dtype",
                       "attn_implementation": "attn_implementation"}.items():
        if getattr(args, arg) is not None:
            config.setdefault("target", {})[field] = getattr(args, arg)
    if args.device is not None:
        config.setdefault("offline", {})["device"] = args.device
    if args.dtype is not None:
        config.setdefault("offline", {})["model_dtype"] = args.dtype
    if args.max_len is not None:
        for section in ("offline", "target", "evaluation"):
            config.setdefault(section, {})["max_len"] = args.max_len
    for arg in ("data_dir", "strict_paper", "require_semantic_review", "semantic_review_policy"):
        value = getattr(args, arg)
        if value is None:
            continue
        section = "data" if "data" in config else "prepared_data"
        if section not in config:
            parser.error(f"--{arg.replace('_', '-')} requires data or prepared_data")
        if arg == "data_dir":
            if section != "data":
                parser.error("--data-dir requires an unresolved data configuration")
            config[section]["output_dir"] = str(value)
        else:
            config[section][arg] = value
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
