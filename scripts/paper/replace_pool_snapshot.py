"""Stage, inspect and activate new data snapshots without relabelling old runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from pcu_select.data.paper_pool import _read_file
from pcu_select.data.provenance import sha256_file
from pcu_select.data.refill import refill_snapshot, replacement_mapping
from pcu_select.pipeline.data import validate_snapshot


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def backup_snapshot(active, backup):
    active, backup = Path(active).resolve(), Path(backup).resolve()
    if backup == active or backup.is_relative_to(active) or active.is_relative_to(backup):
        raise ValueError("backup must be outside the active snapshot")
    for source in active.rglob("*"):
        if source.is_symlink():
            raise ValueError("snapshot backups require regular files, not symlinks")
        if source.is_file():
            target = backup / source.relative_to(active)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            elif source.name != "README.md" and sha256_file(source) != sha256_file(target):
                raise ValueError(f"backup already contains different data: {target}")
    return {"backup": str(backup)}


def stage_snapshot(source, destination, manifest, *, strict_paper=True):
    source, destination, manifest = map(Path, (source, destination, manifest))
    if destination.exists() or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("staging destination must be a new directory outside its source")
    report = validate_snapshot(source, manifest, strict_paper=strict_paper)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".snapshot-") as temp:
        staged = Path(temp) / "data"
        shutil.copytree(source, staged)
        # Keep the original manifest location: local input paths are relative to it.
        write_json(staged / "snapshot_binding.json", {"manifest": str(manifest.resolve()),
                   "manifest_sha256": sha256_file(manifest)})
        validate_snapshot(staged, manifest, strict_paper=strict_paper)
        staged.rename(destination)
    return {"active_changed": False, "snapshot": str(destination),
            "semantic_review": report["benchmark_neighbor_audit"]["status"]}


def selection_binding(snapshot, run_dir, output):
    snapshot, run_dir, output = map(Path, (snapshot, run_dir, output))
    if output.resolve().is_relative_to(run_dir.resolve()):
        raise ValueError("prospective binding must be outside the existing run directory")
    output.mkdir(parents=True, exist_ok=False)
    ids = [row["sample_id"] for row in _read_file(snapshot / "pool.jsonl")]
    if len(ids) != len(set(ids)):
        raise ValueError("pool contains duplicate sample IDs")
    path = output / "pool_ids.txt"
    path.write_text("".join(sid + "\n" for sid in ids))
    report = {"active_index_changed": False, "score_and_feature_rebuild_required": True,
              "pool_ids": str(path.resolve()), "pool_sha256": sha256_file(snapshot / "pool.jsonl"),
              "pool_ids_sha256": sha256_file(path), "count": len(ids)}
    write_json(output / "binding.json", report)
    return report


def map_replacements(source, destination, output):
    source, destination, output = Path(source), Path(destination), Path(output)
    if any(output.resolve().is_relative_to(snapshot.resolve()) for snapshot in (source, destination)):
        raise ValueError("mapping output must be outside both snapshots")
    before, after = source / "pool.jsonl", destination / "pool.jsonl"
    old = {row["sample_id"]: row for row in _read_file(before)}
    new = {row["sample_id"]: row for row in _read_file(after)}
    def records(pool, other):
        return [{"sample_id": sid, "source": row["source"],
                 "stratum": str(row.get("meta", {}).get("stratum", ""))}
                for sid, row in pool.items() if sid not in other]
    report = replacement_mapping(records(old, new), records(new, old),
                                 sha256_file(before), sha256_file(after))
    if output.exists():
        raise ValueError("mapping output must be a new file")
    write_json(output, report)
    return report


def activate_snapshot(source, active, backup, *, strict_paper=True):
    source, active = Path(source), Path(active)
    bound = source / "protocol_manifest.json"
    if not bound.exists():
        binding = json.loads((source / "snapshot_binding.json").read_text())
        bound = Path(binding["manifest"])
        if sha256_file(bound) != binding["manifest_sha256"]:
            raise ValueError("staged manifest changed")
    validate_snapshot(source, bound, strict_paper=strict_paper, require_review=True)
    if source.resolve() == active.resolve() or active.resolve().is_relative_to(source.resolve()):
        raise ValueError("active snapshot must be outside staged data")
    if active.exists():
        backup_snapshot(active, backup)
        raise ValueError("active destination exists; choose a new destination and update the run config")
    shutil.copytree(source, active)
    return {"active_changed": True, "active": str(active), "dependent_runs_require_rebuild": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    refill = sub.add_parser("refill")
    refill.add_argument("--source", type=Path, required=True)
    refill.add_argument("--destination", type=Path, required=True)
    refill.add_argument("--manifest", type=Path, required=True)
    refill.add_argument("--excluded-ids", type=Path, required=True)
    refill.add_argument("--cache-dir", type=Path)
    refill.add_argument("--allow-protocol-overrides", action="store_true")
    stage = sub.add_parser("stage")
    stage.add_argument("--source", type=Path, required=True)
    stage.add_argument("--destination", type=Path, required=True)
    stage.add_argument("--manifest", type=Path, required=True)
    stage.add_argument("--allow-protocol-overrides", action="store_true")
    mapping = sub.add_parser("map")
    mapping.add_argument("--source", type=Path, required=True)
    mapping.add_argument("--destination", type=Path, required=True)
    mapping.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "refill":
        ids = json.loads(args.excluded_ids.read_text())
        if not isinstance(ids, list) or not all(isinstance(sid, str) and sid for sid in ids):
            parser.error("--excluded-ids must contain a JSON list of nonempty sample IDs")
        result = refill_snapshot(args.source, args.destination, args.manifest, ids,
                                 cache_dir=args.cache_dir,
                                 strict_paper=not args.allow_protocol_overrides)
    elif args.command == "stage":
        result = stage_snapshot(args.source, args.destination, args.manifest,
                                strict_paper=not args.allow_protocol_overrides)
    else:
        result = map_replacements(args.source, args.destination, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
