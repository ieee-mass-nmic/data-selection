"""Disk-backed feature cache (parquet + numpy). See design doc §14."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pcu_select.types import ActivationSignature, DifficultyStats, SampleFeatures, SemanticEmbedding

# Changes the meaning of both sample and task gradients; old arrays must be rebuilt.
GRADIENT_POOLING = "response_prediction_mean_v1"


def pack_bfloat16(values: np.ndarray) -> np.ndarray:
    """Store IEEE bfloat16 bits with round-to-nearest-even in a portable NPY shard."""
    import torch

    return torch.from_numpy(np.asarray(values, dtype=np.float32).copy()).to(
        torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


class BFloat16Memmap:
    """Decode only requested rows; dot products never materialize the whole datastore."""

    def __init__(self, bits: np.ndarray):
        self.bits = bits
        self.shape = bits.shape
        self.ndim = bits.ndim
        self.dtype = np.dtype(np.float32)

    def __len__(self):
        return len(self.bits)

    def __getitem__(self, key):
        return (self.bits[key].astype(np.uint32) << 16).view(np.float32)

    def __array__(self, dtype=None, copy=None):
        values = self[:]
        return values.astype(dtype, copy=False) if dtype is not None else values

    def __matmul__(self, other):
        other = np.asarray(other, dtype=np.float32)
        result = np.empty((len(self), *other.shape[1:]), dtype=np.float32)
        for start in range(0, len(self), 4096):
            result[start:start + 4096] = self[start:start + 4096] @ other
        return result


@dataclass
class FeatureCachePaths:
    root: Path

    @property
    def parquet(self) -> Path:
        return self.root / "sample_features.parquet"

    @property
    def grad_dir(self) -> Path:
        return self.root / "sample_grad_signature"


class FeatureCache:
    """Append-only feature store.

    Reading is keyed by `sample_id`. Writing is intended to be done in
    full-pool batches; partial updates are supported by re-writing the parquet.
    """

    def __init__(self, root: Path | str):
        self.paths = FeatureCachePaths(Path(root))
        self.paths.root.mkdir(parents=True, exist_ok=True)
        self.paths.grad_dir.mkdir(parents=True, exist_ok=True)

    def validate_protocol(self, expected: dict) -> None:
        path = self.paths.root / "protocol.json"
        if not path.exists():
            return  # legacy/synthetic caches have no protocol; new builders always write one
        actual = json.loads(path.read_text())
        different = {k: (actual.get(k), value) for k, value in expected.items()
                     if actual.get(k) != value}
        if different:
            raise ValueError(f"feature protocol mismatch (stored, requested): {different}")

    def validate_gradient_protocol(self) -> None:
        """Reject pre-causal-shift model caches; allow unversioned synthetic fixtures."""
        try:
            self.validate_protocol({"gradient_pooling": GRADIENT_POOLING})
        except ValueError as exc:
            raise ValueError(
                "gradient_pooling protocol changed; rebuild sample features with "
                "build_features.py, task gradients with encode_task.py, and dependent "
                "low-fidelity labels/shared Influence scores"
            ) from exc

    def read_task_grad_signature(self, path: Path | str) -> np.ndarray:
        """Read a task gradient only if it uses the current pooling convention."""
        self.validate_gradient_protocol()
        path = Path(path)
        metadata_path = path.with_suffix(".json")
        # A model-built pool requires a versioned task too, even when its old
        # task NPY survived a rebuild of the sample features.
        if metadata_path.exists() or (self.paths.root / "protocol.json").exists():
            metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
            if metadata.get("gradient_pooling") != GRADIENT_POOLING:
                raise ValueError(
                    f"task gradient_pooling protocol mismatch for {path}; "
                    "rebuild task gradients with encode_task.py"
                )
        return np.load(path).astype(np.float32)

    # ---------- semantic / difficulty / activation -----------
    def write_features(self, features: list[SampleFeatures]) -> None:
        self.write_feature_batches([features])

    def write_feature_batches(self, batches: Iterable[list[SampleFeatures]]) -> None:
        """Stream bounded batches to parquet, publishing only after completion."""
        temp = self.paths.parquet.with_suffix(".parquet.tmp")
        writer = None
        try:
            for features in batches:
                if not features:
                    continue
                schema = pa.schema([("sample_id", pa.string()), *[
                    (name, pa.list_(pa.float32())) for name in
                    ("e_x_instr", "e_x_resp", "e_x_joint", "d_x", "a_x")]])
                table = pa.Table.from_pylist(self._rows(features), schema=schema)
                if writer is None:
                    writer = pq.ParquetWriter(temp, table.schema)
                writer.write_table(table)
            if writer is None:
                raise ValueError("cannot write an empty feature cache")
            writer.close()
            writer = None
            temp.replace(self.paths.parquet)
        finally:
            if writer is not None:
                writer.close()
            temp.unlink(missing_ok=True)

    @staticmethod
    def _rows(features: list[SampleFeatures]) -> list[dict]:
        rows = []
        for sf in features:
            rows.append({
                "sample_id": sf.sample_id,
                "e_x_instr": sf.e_x.instr.tolist(),
                "e_x_resp": sf.e_x.resp.tolist(),
                "e_x_joint": sf.e_x.joint.tolist(),
                "d_x": sf.d_x.vector.tolist(),
                "a_x": sf.a_x.vector.tolist(),
            })
        return rows

    def iter_features(self, batch_size: int = 1024) -> Iterator[SampleFeatures]:
        """Decode bounded batches, including caches written with float64 lists."""
        if batch_size < 1:
            raise ValueError("feature read batch size must be positive")
        for batch in pq.ParquetFile(self.paths.parquet).iter_batches(batch_size=batch_size):
            for row in batch.to_pandas().itertuples(index=False):
                yield SampleFeatures(
                    sample_id=row.sample_id,
                    e_x=SemanticEmbedding(
                        instr=np.asarray(row.e_x_instr, dtype=np.float32),
                        resp=np.asarray(row.e_x_resp, dtype=np.float32),
                        joint=np.asarray(row.e_x_joint, dtype=np.float32)),
                    d_x=DifficultyStats(vector=np.asarray(row.d_x, dtype=np.float32)),
                    a_x=ActivationSignature(vector=np.asarray(row.a_x, dtype=np.float32)))

    def read_features(self) -> dict[str, SampleFeatures]:
        return {feature.sample_id: feature for feature in self.iter_features()}

    def feature_dimensions(self) -> dict[str, int]:
        """Inspect one record without materializing the candidate pool."""
        feature = next(self.iter_features(batch_size=1), None)
        if feature is None:
            raise ValueError("feature cache is empty")
        return {"semantic": len(feature.e_x.joint), "difficulty": len(feature.d_x.vector),
                "activation": len(feature.a_x.vector)}

    # ---------- per-site gradient signature -----------
    def grad_path(self, site_id: tuple[int, str]) -> Path:
        layer, module = site_id
        return self.paths.grad_dir / f"site_l{layer:02d}_{module}.npy"

    def write_grad_signature(self, site_id: tuple[int, str], matrix: np.ndarray) -> None:
        """Matrix shape: (N, d_proj). Row order must match `sample_ids.txt`."""
        np.save(self.grad_path(site_id), pack_bfloat16(matrix))

    def read_grad_signature(self, site_id: tuple[int, str]) -> np.ndarray | BFloat16Memmap:
        self.validate_gradient_protocol()
        matrix = np.load(self.grad_path(site_id), mmap_mode="r")
        return BFloat16Memmap(matrix) if matrix.dtype == np.uint16 else matrix

    def write_sample_id_index(self, sample_ids: list[str]) -> None:
        (self.paths.grad_dir / "sample_ids.txt").write_text("\n".join(sample_ids))

    def read_sample_id_index(self) -> list[str]:
        return (self.paths.grad_dir / "sample_ids.txt").read_text().splitlines()
