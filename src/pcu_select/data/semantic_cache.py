"""Durable semantic embeddings keyed by identity, content and encoder fingerprint."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np


def canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json_atomic(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class EmbeddingCache:
    """Each committed batch survives interruption; changed text cannot hit an old row."""

    def __init__(self, directory: Path, fingerprint: dict):
        self.fingerprint = fingerprint
        self.encoder_sha256 = canonical_sha256(fingerprint)
        self.directory = Path(directory) / self.encoder_sha256
        self.directory.mkdir(parents=True, exist_ok=True)
        manifest = self.directory / "encoder.json"
        if manifest.exists() and json.loads(manifest.read_text()) != fingerprint:
            raise ValueError("embedding cache encoder fingerprint differs")
        if not manifest.exists():
            write_json_atomic(manifest, fingerprint)
        self.connection = sqlite3.connect(self.directory / "embeddings.sqlite3", timeout=60)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute("CREATE TABLE IF NOT EXISTS embeddings ("
                                "cache_key TEXT PRIMARY KEY, identity TEXT NOT NULL, "
                                "content_sha256 TEXT NOT NULL, vector BLOB NOT NULL, "
                                "vector_sha256 TEXT NOT NULL)")
        self.connection.commit()

    def close(self):
        self.connection.close()

    def encode(self, identities: list[str], texts: list[str], encoder):
        if len(identities) != len(texts):
            raise ValueError("semantic cache identities and texts must align")
        contents = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
        keys = [canonical_sha256([identity, content]) for identity, content in zip(identities, contents)]
        stored = {}
        for start in range(0, len(keys), 500):
            group = keys[start:start + 500]
            placeholders = ",".join("?" for _ in group)
            query = f"SELECT cache_key,vector,vector_sha256 FROM embeddings WHERE cache_key IN ({placeholders})"
            for key, vector, digest in self.connection.execute(query, group):
                if hashlib.sha256(vector).hexdigest() != digest:
                    raise ValueError("semantic embedding cache vector checksum differs")
                stored[key] = np.frombuffer(vector, dtype=np.float32)
        missing = list(dict.fromkeys(i for i, key in enumerate(keys) if key not in stored))
        if missing:
            batch = np.asarray(encoder.encode_batch([texts[i] for i in missing]), dtype=np.float32)
            if batch.shape != (len(missing), self.fingerprint["dimension"]) or not np.isfinite(batch).all():
                raise ValueError("semantic encoder returned invalid dimensions or values")
            norms = np.linalg.norm(batch, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError("semantic encoder returned zero embeddings")
            batch = batch / norms
            with self.connection:
                for index, vector in zip(missing, batch):
                    blob = vector.tobytes()
                    self.connection.execute("INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?,?)",
                        (keys[index], identities[index], contents[index], blob, hashlib.sha256(blob).hexdigest()))
                    stored[keys[index]] = vector
        values = np.stack([stored[key] for key in keys])
        if values.shape != (len(keys), self.fingerprint["dimension"]) or not np.isfinite(values).all():
            raise ValueError("semantic embedding cache matrix is invalid")
        return values, len(missing)


def materialize_embeddings(rows, identities, content, encoder, cache, path, *, dataset_sha256,
                           chunk_size=1024):
    """Rebuild an ordered memmap from durable row cache, encoding only absent identities."""
    if chunk_size < 1 or not rows:
        raise ValueError("embedding materialization requires nonempty rows and positive chunk_size")
    path = Path(path)
    output = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
        shape=(len(rows), cache.fingerprint["dimension"]))
    state_path = path.with_suffix(".json")
    state = {"schema_version": 1, "encoder_sha256": cache.encoder_sha256,
             "data_sha256": dataset_sha256, "identity_sha256": canonical_sha256(identities),
             "rows": len(rows), "dimension": cache.fingerprint["dimension"],
             "cache_directory": str(cache.directory), "completed_rows": 0,
             "encoded_rows": 0, "cache_hits": 0, "status": "encoding"}
    started = time.perf_counter()
    for start in range(0, len(rows), chunk_size):
        batch = rows[start:start + chunk_size]
        values, encoded = cache.encode(identities[start:start + len(batch)], [content(row) for row in batch], encoder)
        output[start:start + len(batch)] = values
        output.flush()
        state.update(completed_rows=start + len(batch), encoded_rows=state["encoded_rows"] + encoded,
                     cache_hits=state["cache_hits"] + len(batch) - encoded,
                     wall_seconds=time.perf_counter() - started)
        write_json_atomic(state_path, state)
        print(json.dumps({"embedding": path.name, "completed": state["completed_rows"],
                          "rows": len(rows), "encoded": state["encoded_rows"],
                          "cache_hits": state["cache_hits"], "seconds": state["wall_seconds"]}), flush=True)
    state.update(status="complete", embeddings_sha256=sha256_file(path))
    write_json_atomic(state_path, state)
    return output, state
