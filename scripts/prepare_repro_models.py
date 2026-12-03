"""Download immutable model snapshots and write a local-path experiment config."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


def _revision(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("model revision must be a full immutable 40-character commit SHA")
    return value


def _snapshot_files(repo_files: list[str]) -> list[str]:
    """Keep a PyTorch loadable snapshot, without duplicate export formats.

    Choose safetensors per module when available, falling back to PyTorch bin
    files. SentenceTransformer repositories may have several model modules.
    """
    excluded_dirs = {"onnx", "openvino", "original", "coreml", ".cache"}
    candidates = [name for name in repo_files
                  if not excluded_dirs.intersection(Path(name).parts[:-1])]
    safe_dirs = {str(Path(name).parent) for name in candidates if name.endswith(".safetensors")}
    selected = []
    for name in candidates:
        path = Path(name)
        is_safe = path.suffix == ".safetensors"
        is_bin = path.suffix == ".bin" and path.name.startswith("pytorch_model")
        if is_safe or (is_bin and str(path.parent) not in safe_dirs):
            selected.append(name)
        elif path.suffix in {".json", ".txt", ".model", ".vocab", ".tiktoken", ".merges", ".spm"}:
            if path.name == "pytorch_model.bin.index.json" and str(path.parent) in safe_dirs:
                continue
            selected.append(name)
    if "config.json" not in selected:
        raise ValueError("model repository must contain config.json")
    if not any(name.endswith((".safetensors", ".bin")) for name in selected):
        raise ValueError("model repository has no supported PyTorch weights")
    return sorted(selected)


def prepare_models(*, config_path: Path, output_config: Path, cache_dir: Path,
                   model_revision: str, semantic_revision: str) -> dict:
    model_revision, semantic_revision = _revision(model_revision), _revision(semantic_revision)
    if output_config.exists():
        raise FileExistsError(f"use a new output path: {output_config}")
    config = json.loads(config_path.read_text())
    model_id = config["model"]
    semantic_id = config.get("offline", {}).get(
        "semantic_model", "sentence-transformers/all-mpnet-base-v2")
    from huggingface_hub import list_repo_files, snapshot_download

    requests = [(role, repo_id, revision,
                 _snapshot_files(list_repo_files(repo_id, revision=revision)))
                for role, repo_id, revision in (("backbone", model_id, model_revision),
                                                ("semantic", semantic_id, semantic_revision))]
    versions, snapshots = {}, {}
    for role, repo_id, revision, files in requests:
        snapshot = Path(snapshot_download(repo_id=repo_id, revision=revision,
                                          cache_dir=str(cache_dir), allow_patterns=files)).resolve()
        snapshots[role] = str(snapshot)
        versions[role] = {"repo_id": repo_id, "revision": revision}
    config["model"] = snapshots["backbone"]
    config.setdefault("offline", {})["semantic_model"] = snapshots["semantic"]
    config["model_versions"] = versions
    output_config.parent.mkdir(parents=True, exist_ok=True)
    output_config.write_text(json.dumps(config, indent=2) + "\n")
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline/first_work.json"))
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model-revision", required=True,
                        help="Full commit SHA of the accessible backbone repository.")
    parser.add_argument("--semantic-revision", default="e8c3b32edf5434bc2275fc9bab85f82640a19130")
    args = parser.parse_args()
    versions = prepare_models(config_path=args.config, output_config=args.output_config,
                              cache_dir=args.cache_dir, model_revision=args.model_revision,
                              semantic_revision=args.semantic_revision)
    print(json.dumps({"config": str(args.output_config), "model_versions": versions}, indent=2))


if __name__ == "__main__":
    main()
