"""Content fingerprints for prepared data and local raw exports."""
import hashlib
import os
from pathlib import Path
import re


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_fingerprints(manifest, base):
    """HF inputs are immutable commits; local inputs are bound by content hash."""
    fingerprints = {}

    def visit(spec):
        if not isinstance(spec, dict):
            return
        if "hf" in spec:
            hf = spec["hf"]
            if not re.fullmatch(r"[0-9a-f]{8,40}", hf.get("revision", "")):
                raise ValueError("seven-source HF inputs require a pinned commit, not a branch")
            return
        if "path" in spec:
            path = Path(os.path.expandvars(spec["path"])).expanduser()
            path = path if path.is_absolute() else Path(base) / path
            fingerprints[str(path.resolve())] = sha256_file(path)
        for key, value in spec.items():
            if isinstance(value, dict):
                visit(value)
            elif isinstance(value, list) and key in {"files", "partitions"}:
                for entry in value:
                    visit({"path": entry} if isinstance(entry, str) else entry)

    visit(manifest)
    return fingerprints
