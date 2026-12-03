"""Capture source and invocation before a run, without collecting the environment."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import time
from typing import Iterator
from uuid import uuid4


SOURCE_SUFFIXES = {".py", ".sh", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
EXCLUDED_NAMES = {"__pycache__", "node_modules", "runs", "result", "output", "tmp", "launches",
                  "secrets", "secret", "credentials", "credential", "private_key"}
MAX_SOURCE_BYTES = 2 * 1024 * 1024
PACKAGES = ("torch", "transformers", "peft", "sentence-transformers", "numpy", "scikit-learn")
_ACTIVE_LAUNCH: ContextVar[dict | None] = ContextVar("pcu_active_launch", default=None)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _excluded(name: str) -> bool:
    return name.startswith(".") or name.lower().split(".", 1)[0] in EXCLUDED_NAMES


def _source_files(root: Path) -> dict[str, bytes]:
    """Read only small UTF-8 source/config files; never follow symlinks."""
    paths: list[Path] = []
    for name in ("src", "scripts", "configs"):
        directory = root / name
        if not directory.is_dir() or directory.is_symlink():
            continue
        for current, directories, filenames in os.walk(directory, followlinks=False):
            directories[:] = [d for d in directories if not _excluded(d)
                              and not (Path(current) / d).is_symlink()]
            paths.extend(Path(current) / name for name in filenames
                         if not _excluded(name) and Path(name).suffix in SOURCE_SUFFIXES)
    paths.extend(p for p in root.iterdir() if p.name == "pyproject.toml"
                 or (p.name.startswith("requirements") and p.suffix in {".txt", ".lock"}))
    files = {}
    for path in sorted(paths):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_SOURCE_BYTES:
            continue
        data = path.read_bytes()
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        files[path.relative_to(root).as_posix()] = data
    return files


def _inventory(files: dict[str, bytes]) -> dict[str, str]:
    return {name: _sha256(data) for name, data in files.items()}


def _legacy_source_sha256(files: dict[str, bytes]) -> str:
    # Retain the package-only digest format used by completed.json previously.
    prefix = "src/pcu_select/"
    digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        if name.startswith(prefix) and name.endswith(".py"):
            digest.update(name[len(prefix):].encode())
            digest.update(data)
    return digest.hexdigest()


def _git_state(root: Path) -> dict:
    state: dict = {"revision": None, "dirty": None}
    if not (root / ".git").exists():
        return state
    try:
        revision = subprocess.run(["git", "--no-optional-locks", "-C", str(root), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=True, timeout=5)
        status = subprocess.run(["git", "--no-optional-locks", "-C", str(root), "status", "--porcelain",
                                 "--untracked-files=normal"],
                                capture_output=True, text=True, check=True, timeout=5)
        state.update(revision=revision.stdout.strip(), dirty=bool(status.stdout.strip()))
    except (OSError, subprocess.SubprocessError) as exc:
        state["error"] = type(exc).__name__
    return state


def capture_launch(workdir: Path, *, source_root: Path | None = None,
                   command: dict | None = None) -> dict:
    """Persist the initial source bytes and invocation; return the immutable manifest."""
    root = (source_root or Path(__file__).resolve().parents[3]).resolve()
    files = _source_files(root)
    if not any(name.startswith("src/pcu_select/") for name in files):
        raise ValueError("launch provenance requires the PCU-Select source checkout")
    workdir.mkdir(parents=True, exist_ok=True)
    archive_path, manifest_path = workdir / "source_snapshot.tar.gz", workdir / "launch.json"
    if archive_path.exists() or manifest_path.exists():
        raise ValueError("launch provenance already exists; use a fresh workdir")
    with tarfile.open(archive_path, "w:gz") as archive:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(data), 0o644
            archive.addfile(entry, io.BytesIO(data))
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    inventory = _inventory(files)
    manifest = {
        "schema_version": 1,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "argv": list(sys.argv), "cwd": str(Path.cwd()),
        "python": {"executable": sys.executable, "version": platform.python_version(),
                   "implementation": platform.python_implementation()},
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine()},
        "versions": versions, "git": _git_state(root), "source_root": str(root),
        "source_scope": {"directories": ["src", "scripts", "configs"],
                         "root_files": ["pyproject.toml", "requirements*.txt", "requirements*.lock"],
                         "text_suffixes": sorted(SOURCE_SUFFIXES),
                         "excluded_names": sorted(EXCLUDED_NAMES),
                         "exclude_hidden_and_symlinks": True,
                         "encoding": "utf-8", "max_file_bytes": MAX_SOURCE_BYTES},
        "files_sha256": inventory,
        "source_sha256": _legacy_source_sha256(files),
        "source_inventory_sha256": _sha256(json.dumps(inventory, sort_keys=True).encode()),
        "source_archive": {"path": archive_path.name,
                           "sha256": _sha256(archive_path.read_bytes()),
                           "bytes": archive_path.stat().st_size},
    }
    if command is not None:
        manifest["command"] = command
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def current_launch_reference() -> dict | None:
    """Reference the active command's retained manifest from newly written results."""
    reference = _ACTIVE_LAUNCH.get()
    return dict(reference) if reference is not None else None


@contextmanager
def launch_scope(workdir: Path, *, entrypoint: str, arguments: dict,
                 source_root: Path | None = None, at_root: bool = False) -> Iterator[Path]:
    """Retain one command invocation, including failures, in a reusable workdir.

    Each call has its own directory; offline stages, repeated task encodings and
    experiments therefore cannot replace each other's initial source snapshots.
    A fresh complete pipeline can use ``at_root`` to retain its launch beside
    its request and completed record instead of creating a nested invocation.
    A successful command does not by itself certify its outputs or dependencies.
    """
    def serializable(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {key: serializable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [serializable(item) for item in value]
        return value

    started = time.perf_counter()
    invocation_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid4().hex
    directory = Path(workdir).resolve()
    if not at_root:
        directory = directory / "launches" / invocation_id
    launch = capture_launch(directory, source_root=source_root, command={
        "entrypoint": str(Path(entrypoint).resolve()),
        "arguments": serializable(arguments),
    })
    manifest_path = directory / "launch.json"
    token = _ACTIVE_LAUNCH.set({
        "invocation_id": invocation_id,
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path.read_bytes()),
        "source_inventory_sha256": launch["source_inventory_sha256"],
    })
    outcome: dict = {"schema_version": 1, "invocation_id": invocation_id, "status": "succeeded"}
    failure: BaseException | None = None
    try:
        yield directory
    except BaseException as exc:
        failure = exc
        successful_exit = isinstance(exc, SystemExit) and exc.code in (None, 0)
        outcome["status"] = "succeeded" if successful_exit else "failed"
        outcome["exception_type"] = type(exc).__name__
        if isinstance(exc, SystemExit):
            outcome["exit_code"] = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        raise
    finally:
        _ACTIVE_LAUNCH.reset(token)
        outcome.update(ended_at=datetime.now(timezone.utc).isoformat(),
                       elapsed_sec=time.perf_counter() - started)
        try:
            outcome["source_provenance"] = complete_source_provenance(directory, launch)
        except Exception as exc:
            outcome["status"] = "failed"
            outcome["provenance_error"] = type(exc).__name__
            (directory / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")
            if failure is None:
                raise
        else:
            (directory / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")


def complete_source_provenance(workdir: Path, launch: dict) -> dict:
    """Compare final source with the launch snapshot without replacing initial hashes."""
    manifest_path = workdir / "launch.json"
    if json.loads(manifest_path.read_text()) != launch:
        raise ValueError("launch manifest changed during execution")
    archive_path = workdir / launch["source_archive"]["path"]
    archive_hash = _sha256(archive_path.read_bytes())
    if archive_hash != launch["source_archive"]["sha256"]:
        raise ValueError("launch source archive changed during execution")
    initial = launch["files_sha256"]
    current = _inventory(_source_files(Path(launch["source_root"])))
    added, removed = sorted(current.keys() - initial.keys()), sorted(initial.keys() - current.keys())
    modified = sorted(name for name in initial.keys() & current.keys() if initial[name] != current[name])
    return {
        "source_sha256": launch["source_sha256"],
        "source_inventory_sha256": launch["source_inventory_sha256"],
        "launch_artifacts_sha256": {manifest_path.name: _sha256(manifest_path.read_bytes()),
                                    archive_path.name: archive_hash},
        "source_check": {"checked_at": datetime.now(timezone.utc).isoformat(),
                         "changed_since_launch": bool(added or removed or modified),
                         "added": added, "removed": removed, "modified": modified,
                         "final_files_sha256": current},
    }
