"""Read-only preflight of prepared snapshots and their semantic-review evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pcu_select.data.audit import validate_paper_data_artifacts
from pcu_select.data.provenance import sha256_file
from pcu_select.pipeline.data import data_path, validate_snapshot


ROOT = Path(__file__).resolve().parents[2]


def check_snapshot(directory: Path, manifest: Path, *, review_policy: str = "adjudicated",
                   strict_paper: bool = True, require_review: bool = True) -> dict:
    """Check content and review separately; neither check writes credentials."""
    if strict_paper and (not require_review or review_policy != "adjudicated"):
        raise ValueError("paper readiness requires adjudicated semantic review")
    directory, manifest = directory.resolve(), manifest.resolve()
    report = {
        "directory": str(directory), "manifest": str(manifest),
        "strict_paper": strict_paper, "semantic_review_required": require_review,
        "semantic_review_policy": review_policy,
        "paper_ready": False, "checks": {}, "artifacts_sha256": {},
    }
    checks = report["checks"]
    try:
        provenance = json.loads((directory / "provenance.json").read_text())
        report["declared_semantic_status"] = provenance.get("benchmark_neighbor_audit", {}).get(
            "status", "missing")
        report["declared_pool_rows"] = provenance.get("pool_rows")
        names = provenance.get("artifacts_sha256", {})
        for name in sorted(names):
            path = directory / name
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("snapshot artifact paths must stay within the data directory")
            report["artifacts_sha256"][name] = sha256_file(path)
        report["manifest_sha256"] = sha256_file(manifest)
        checks["input_inventory"] = {"status": "passed"}
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        checks["input_inventory"] = {"status": "failed", "error": str(exc)}

    try:
        validated = validate_snapshot(directory, manifest, strict_paper=strict_paper, require_review=False)
        if validated.get("benchmark_neighbor_audit", {}).get("overlap_candidate_ids"):
            raise ValueError("snapshot contains confirmed benchmark overlaps; remove them before training")
        checks["snapshot_content"] = {"status": "passed", "pool_rows": validated["pool_rows"]}
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        checks["snapshot_content"] = {"status": "failed", "error": str(exc)}

    try:
        # The strict content check above already checks the exact input protocol.
        # This call independently validates review coverage and its content hashes.
        if require_review:
            validate_paper_data_artifacts(directory / "pool.jsonl", directory / "eval",
                                          strict_paper=False, manifest_path=manifest,
                                          review_policy=review_policy)
            checks["semantic_review"] = {"status": "passed"}
        else:
            checks["semantic_review"] = {"status": "not_required",
                "note": "Exploratory run; semantic review has not been certified by this check."}
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        checks["semantic_review"] = {"status": "failed", "error": str(exc)}
    report["ready"] = all(check["status"] in {"passed", "not_required"} for check in checks.values())
    report["paper_ready"] = report["ready"] and strict_paper and require_review
    report["status"] = "ready" if report["ready"] else "blocked"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pipeline/first_work.json")
    parser.add_argument("--data-dir", type=Path, action="append",
                        help="Snapshot to check; repeatable. Defaults to the configured data directory.")
    parser.add_argument("--manifest", type=Path, help="Override the configuration's data manifest.")
    parser.add_argument("--semantic-review-policy", choices=("screened", "adjudicated"),
                        help="Override data.semantic_review_policy (default: adjudicated if unset).")
    parser.add_argument("--strict-paper", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--require-semantic-review", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--output", type=Path, help="Save the report outside the checked snapshots.")
    args = parser.parse_args()
    if args.output and args.output.resolve() in {
        args.config.resolve(), *([args.manifest.resolve()] if args.manifest else []),
    }:
        parser.error("--output must not overwrite the configuration or manifest")
    try:
        config = (json.loads(args.config.read_text())["data"]
                  if args.config.is_file() else {})
        review_policy = args.semantic_review_policy or config.get("semantic_review_policy", "adjudicated")
        strict = args.strict_paper if args.strict_paper is not None else config.get("strict_paper", False)
        review = (args.require_semantic_review if args.require_semantic_review is not None
                  else config.get("require_semantic_review", strict))
        if args.data_dir and args.manifest:
            directories, manifest = args.data_dir, data_path(args.manifest)
        else:
            manifest = data_path(args.manifest or config["manifest"])
            directories = args.data_dir or [data_path(config["output_dir"])]
        directories = list(dict.fromkeys(data_path(directory) for directory in directories))
        if args.output:
            output = args.output.resolve()
            if output == manifest or any(output == d or d in output.parents for d in directories):
                parser.error("--output must not overwrite the manifest or any checked snapshot")
        snapshots = [check_snapshot(directory, manifest, review_policy=review_policy,
                                    strict_paper=strict, require_review=review)
                     for directory in directories]
        report = {"schema_version": 2, "validation_scope": "data_readiness",
                  "semantic_review_policy": review_policy,
                  "strict_paper": strict, "semantic_review_required": review,
                  "validator_sha256": sha256_file(Path(__file__)),
                  "ready": all(snapshot["ready"] for snapshot in snapshots),
                  "paper_ready": all(snapshot["paper_ready"] for snapshot in snapshots),
                  "snapshots": snapshots}
        report["status"] = "ready" if report["ready"] else "blocked"
    except (OSError, KeyError, ValueError, TypeError) as exc:
        report = {"schema_version": 2, "status": "blocked", "paper_ready": False, "ready": False,
                  "validation_scope": "data_readiness", "error": str(exc)}
    encoded = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
