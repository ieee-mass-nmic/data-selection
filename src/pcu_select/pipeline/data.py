"""Build or verify a seven-source snapshot before loading training models."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import re

from pcu_select.data.paper_pool import (
    PAPER_SOURCES, PromptOverlapIndex, _hf_files, _largest_remainder, _source_records, _task_records,
    paper_protocol_deviations, prepare_paper_data,
)
from pcu_select.data.provenance import input_fingerprints, sha256_file
from pcu_select.utils.seeding import sample_id_of, stable_hash


PROTOCOL_VALIDATION_VERSION = "snapshot-content-v4"


def _declared_origins(spec, base):
    if "partitions" in spec:
        return set().union(*(_declared_origins(part, base) for part in spec["partitions"]))
    if "hf" in spec:
        hf = spec["hf"]
        prefix = f"hf://datasets/{hf['path']}@{hf['revision']}/"
        return {prefix + name for name in (_hf_files(hf) or [
            f"{hf.get('config', 'default')}/{hf.get('split', 'train')}"
        ])}
    entries = spec.get("files") or [{"path": spec["path"]}]
    paths = []
    for entry in entries:
        path = Path(os.path.expandvars(entry if isinstance(entry, str) else entry["path"])).expanduser()
        paths.append(str(path if path.is_absolute() else base / path))
    return set(paths)


def _validate_sketches(directory, manifest, report, pool_ids):
    seed = int(manifest.get("seed", 0))
    for task, spec in manifest["tasks"].items():
        sketch = json.loads((directory / f"task/sketches/{task}_{seed}.json").read_text())
        samples = sketch["samples"]
        ids = [sample_id_of(row["instruction"], row["response"], row.get("source")) for row in samples]
        declared = report["sketches"][task]
        task_id = stable_hash({"name": task, "samples": samples})
        if (len(samples) != int(spec.get("sketch_size", 32)) or len(set(ids)) != len(ids)
                or ids != [row["sample_id"] for row in samples] or set(ids) & pool_ids
                or sketch["sketch_seed"] != seed or sketch["task_id"] != task_id
                or declared != {"task_id": task_id, "size": len(samples), "sample_ids": ids}):
            raise ValueError(f"{task}: actual sketch contents differ from protocol/provenance")
        with (directory / f"train/{task}.jsonl").open() as stream:
            train = [json.loads(line) for line in stream]
        if train != samples:
            raise ValueError(f"{task}: training sketch export differs from saved sketch")
        if task == "humaneval" and Counter(row.get("source") for row in samples) != {
            "mbpp": len(samples) // 2, "codealpaca": len(samples) // 2
        }:
            raise ValueError("HumanEval sketch requires equal MBPP and CodeAlpaca contributions")


def _validate_task_contents(directory, manifest, base, cache_dir):
    """Match normalized evaluation rows and sketches back to pinned raw inputs."""
    def identity(row):
        return stable_hash({key: row.get(key) for key in
                            ("instruction", "response", "source", "language", "meta")})

    seed = int(manifest.get("seed", 0))
    for task, spec in manifest["tasks"].items():
        expected = list(_task_records(task, spec["eval"], base, cache_dir))
        with (directory / "eval" / f"{task}.jsonl").open() as stream:
            actual = [json.loads(line) for line in stream]
        if actual != expected:
            raise ValueError(f"{task}: evaluation content or upstream row identity differs from pinned input")
        if task == "humaneval":
            sources = [("mbpp", manifest["humaneval_sketch"]["mbpp"]),
                       ("codealpaca", manifest["sources"]["codealpaca"])]
            candidates = {identity(row) for name, source in sources
                          for row in _source_records(name, source, base, cache_dir)}
        else:
            candidates = {identity(row) for row in _task_records(task, spec["train"], base, cache_dir)}
        sketch = json.loads((directory / f"task/sketches/{task}_{seed}.json").read_text())
        if any(identity(row) not in candidates for row in sketch["samples"]):
            raise ValueError(f"{task}: sketch content or upstream row identity differs from pinned input")


def data_path(value):
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("data paths must be nonempty strings")
    text = str(value)
    default_home = str(Path.home() / ".cache/pcu-select")
    text = text.replace("${PCU_HOME}", os.environ.get("PCU_HOME", default_home))
    text = text.replace("$PCU_HOME", os.environ.get("PCU_HOME", default_home))
    text = os.path.expandvars(text)
    if re.search(r"\$\{?[A-Za-z_]", text):
        raise ValueError(f"unset environment variable in data path: {text}")
    return Path(text).expanduser().resolve()


def validate_snapshot(directory, manifest_path, *, strict_paper=False, require_review=False,
                      review_policy="adjudicated", cache_dir=None):
    if strict_paper and require_review and review_policy != "adjudicated":
        raise ValueError("strict paper runs require adjudicated semantic review")
    directory, manifest_path = Path(directory), Path(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text())
        report = json.loads((directory / "provenance.json").read_text())
        if report["manifest_sha256"] != sha256_file(manifest_path):
            raise ValueError("data manifest changed; build into a new output_dir")
        if report.get("inputs_sha256") != input_fingerprints(manifest, manifest_path.parent):
            raise ValueError("raw input contents changed; build into a new output_dir")
        if strict_paper:
            deviations = paper_protocol_deviations(manifest)
            if deviations:
                raise ValueError("current paper data protocol mismatch: " + "; ".join(deviations))
            if report["seed"] != manifest.get("seed", 0):
                raise ValueError("snapshot seed differs from current manifest")
            if set(report["sources"]) != set(PAPER_SOURCES) or any(
                report["sources"][name]["input"] != spec for name, spec in manifest["sources"].items()
            ):
                raise ValueError("snapshot source declarations differ from current manifest")
        hashes = report.get("artifacts_sha256", {})
        seed = int(manifest.get("seed", 0))
        required = {"pool.jsonl"}
        for task in manifest["tasks"]:
            required.update({f"train/{task}.jsonl", f"eval/{task}.jsonl",
                             f"task/sketches/{task}_{seed}.json"})
        if not required <= hashes.keys():
            raise ValueError("prepared snapshot lacks complete artifact hashes")
        for name in hashes:
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("snapshot artifact paths must stay within the data directory")
            if sha256_file(directory / name) != hashes[name]:
                raise ValueError(f"prepared artifact changed: {name}")
        if hashes["pool.jsonl"] != report["pool_sha256"]:
            raise ValueError("pool hash differs from provenance")
        origins = {name: _declared_origins(spec, manifest_path.parent)
                   for name, spec in manifest["sources"].items()} if strict_paper else {}
        sketch_index = PromptOverlapIndex()
        eval_index = PromptOverlapIndex()
        for task in manifest["tasks"]:
            sketch = json.loads((directory / f"task/sketches/{task}_{seed}.json").read_text())
            for sample in sketch["samples"]:
                sketch_index.add(sample)
            with (directory / "eval" / f"{task}.jsonl").open() as stream:
                for line in stream:
                    eval_index.add(json.loads(line))
        counts, strata, seen = Counter(), Counter(), set()
        with (directory / "pool.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                source, meta = row.get("source"), row.get("meta", {})
                if source not in PAPER_SOURCES or not all(meta.get(k) is not None for k in
                                                         ("source_id", "stratum", "origin", "revision")):
                    raise ValueError("pool rows require top-level source and upstream provenance")
                expected_revision = manifest["sources"][source].get("revision",
                    manifest["sources"][source].get("hf", {}).get("revision"))
                if meta["revision"] != expected_revision:
                    raise ValueError(f"{source}: row revision differs from manifest")
                if strict_paper and meta["origin"] not in origins[source]:
                    raise ValueError(f"{source}: row origin differs from pinned manifest inputs")
                sid = sample_id_of(row["instruction"], row["response"], source)
                if row.get("sample_id") != sid or sid in seen:
                    raise ValueError("invalid or duplicate content-derived sample ID")
                if overlap := sketch_index.match(row):
                    raise ValueError(f"pool/sketch prompt overlap: candidate {sid}, "
                                     f"sketch {overlap['sketch_id']} ({overlap['reason']}); "
                                     "rebuild into a new output_dir")
                if overlap := eval_index.match(row):
                    raise ValueError(f"pool/evaluation prompt overlap: candidate {sid}, "
                                     f"benchmark {overlap['sketch_id']} ({overlap['reason']}); "
                                     "rebuild into a new output_dir")
                seen.add(sid)
                counts[source] += 1
                strata[source, str(meta["stratum"])] += 1
        expected = {name: int(spec.get("quota", PAPER_SOURCES[name][2]))
                    for name, spec in manifest["sources"].items()}
        if set(expected) != set(PAPER_SOURCES) or dict(counts) != expected or sum(counts.values()) != report["pool_rows"]:
            raise ValueError("actual seven-source counts differ from manifest/provenance")
        for source, count in counts.items():
            declared = report["sources"][source]
            actual_strata = {s: n for (name, s), n in strata.items() if name == source}
            if declared["quota"] != count or declared["stratum_retained"] != actual_strata:
                raise ValueError(f"{source}: retained counts differ from provenance")
            if strict_paper:
                eligible, targets = declared["stratum_eligible"], declared["stratum_targets"]
                if (sum(eligible.values()) != declared["eligible_rows"]
                        or targets != _largest_remainder(eligible, count)
                        or actual_strata != {s: n for s, n in targets.items() if n}
                        or any(n > eligible.get(s, 0) for s, n in actual_strata.items())
                        or declared["stratum_backfill"] or declared["stratum_shortfalls"]):
                    raise ValueError(f"{source}: stratum allocation/backfill accounting differs from protocol")
        if strict_paper:
            _validate_sketches(directory, manifest, report, seen)
            _validate_task_contents(directory, manifest, manifest_path.parent,
                Path(cache_dir) if cache_dir is not None else data_path("$PCU_HOME/datasets"))
        if require_review:
            from pcu_select.data.audit import validate_paper_data_artifacts
            validate_paper_data_artifacts(directory / "pool.jsonl", directory / "eval",
                                          strict_paper=strict_paper, manifest_path=manifest_path,
                                          review_policy=review_policy)
        return report
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"missing or invalid prepared seven-source data: {exc}") from exc


def revalidate_snapshot(directory, manifest_path):
    """Record a current content check without rewriting the preparation history.

    This record is an audit result, never a credential accepted by validators.
    The original manifest is copied byte-for-byte so standalone pool consumers
    can repeat the same checks without relying on a machine-specific path.
    """
    directory, manifest_path = Path(directory), Path(manifest_path)
    report = validate_snapshot(directory, manifest_path, strict_paper=True)
    manifest_bytes = manifest_path.read_bytes()
    # Relative local input paths must continue to resolve against their original
    # base. Such manifests can instead be passed explicitly to validation.
    manifest = json.loads(manifest_bytes)
    if input_fingerprints(manifest, directory) != report["inputs_sha256"]:
        raise ValueError("bound manifest local inputs do not resolve from snapshot directory")
    (directory / "protocol_manifest.json").write_bytes(manifest_bytes)
    result = {
        "schema_version": 1, "validator": PROTOCOL_VALIDATION_VERSION,
        "validator_sha256": sha256_file(Path(__file__)),
        "bound_manifest": "protocol_manifest.json",
        "manifest_sha256": report["manifest_sha256"],
        "original_preparation": report["paper_protocol"],
        "artifacts_sha256": report["artifacts_sha256"],
        "pool_rows": report["pool_rows"],
        "source_counts": {name: spec["quota"] for name, spec in report["sources"].items()},
        "checks": ["current_manifest_protocol", "all_artifact_hashes", "source_input_binding",
                   "pinned_row_origins", "unique_content_ids", "actual_source_and_stratum_counts",
                   "stratum_allocation_accounting", "actual_sketch_contents_and_exports",
                   "official_task_inputs_and_native_ids",
                   "full_sketch_prompt_exclusion", "full_evaluation_prompt_exclusion"],
        "semantic_review_status": report["benchmark_neighbor_audit"]["status"],
        "semantic_review_required_for_paper_runs": True,
    }
    (directory / "protocol_revalidation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def prepare_pipeline_data(config, *, require_review=None):
    """Resolve a data manifest into the exact pool, evaluation and sketch paths.

    Existing snapshots are verified, never silently overwritten. Legacy explicit
    pool/tasks requests remain supported for smoke tests and custom experiments.
    """
    resolved = deepcopy(config)
    spec = resolved.pop("data", None)
    prepared = resolved.get("prepared_data")
    if spec is None and prepared is None:
        return resolved
    if spec is not None:
        if "pool" in resolved or "tasks" in resolved or prepared:
            raise ValueError("use either data.manifest or explicit pool/tasks, not both")
        manifest_path = data_path(spec["manifest"])
        directory = data_path(spec["output_dir"])
        strict = spec.get("strict_paper", False)
        review = spec.get("require_semantic_review", strict)
        review_policy = spec.get("semantic_review_policy", "adjudicated")
        manifest = json.loads(manifest_path.read_text())
        if not (directory / "provenance.json").exists():
            if directory.exists() and any(directory.iterdir()):
                raise ValueError("data output_dir is nonempty without provenance; use a fresh directory")
            prepare_paper_data(manifest_path, directory,
                cache_dir=data_path(spec.get("cache_dir", "$PCU_HOME/datasets")), strict_paper=strict)
        prepared = {"manifest": str(manifest_path), "directory": str(directory),
                    "strict_paper": strict, "require_semantic_review": review,
                    "semantic_review_policy": review_policy}
    else:
        manifest_path, directory = data_path(prepared["manifest"]), data_path(prepared["directory"])
        strict, review = prepared["strict_paper"], prepared["require_semantic_review"]
        review_policy = prepared.get("semantic_review_policy", "adjudicated")
        manifest = json.loads(manifest_path.read_text())
    if review_policy not in {"screened", "adjudicated"}:
        raise ValueError("semantic review policy must be screened or adjudicated")
    if strict and (not review or review_policy != "adjudicated"):
        raise ValueError("strict paper runs require adjudicated semantic review")
    report = validate_snapshot(directory, manifest_path, strict_paper=strict,
                               require_review=review if require_review is None else require_review,
                               review_policy=review_policy,
                               cache_dir=data_path(spec.get("cache_dir", "$PCU_HOME/datasets"))
                                   if spec is not None else None)
    if report.get("benchmark_neighbor_audit", {}).get("overlap_candidate_ids"):
        raise ValueError("snapshot contains confirmed benchmark overlaps; remove them before training")
    seed = int(manifest.get("seed", 0))
    pool = {"path": str(directory / "pool.jsonl"), "format": "pool"}
    tasks = [{"name": name, "train": str(directory / "train" / f"{name}.jsonl"),
              "eval": str(directory / "eval" / f"{name}.jsonl"),
              "sketch": str(directory / "task/sketches" / f"{name}_{seed}.json"),
              "sketch_size": int(task.get("sketch_size", 32))}
             for name, task in manifest["tasks"].items()]
    if spec is None and (resolved.get("pool") != pool or resolved.get("tasks") != tasks):
        raise ValueError("resolved pool/tasks differ from the verified data snapshot")
    prepared.update(manifest_sha256=report["manifest_sha256"], pool_sha256=report["pool_sha256"],
                    pool_rows=report["pool_rows"], semantic_review=report["benchmark_neighbor_audit"]["status"])
    resolved.update(pool=pool, tasks=tasks, prepared_data=prepared)
    return resolved
