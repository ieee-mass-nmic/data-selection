"""Semantic embedding extraction (e_x). See design doc §7.1."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np

from pcu_select.types import Sample, SemanticEmbedding


@dataclass
class SemanticEncoderConfig:
    model_name: str = "sentence-transformers/all-mpnet-base-v2"
    max_seq_length: int = 512
    device: str = "cuda"
    batch_size: int = 64
    revision: str | None = None
    dtype: str = "float32"


class SemanticEncoder:
    """Wraps a sentence-transformer-style encoder.

    Outputs three vectors per sample: instruction-only, response-only, joint.
    """

    def __init__(self, cfg: SemanticEncoderConfig | None = None):
        self.cfg = cfg or SemanticEncoderConfig()
        self._model: Any = None  # lazy SentenceTransformer

    def _ensure_model(self):
        if self._model is not None:
            return
        # Lazy import keeps this module importable without sentence-transformers.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.cfg.model_name, device=self.cfg.device,
                                          revision=self.cfg.revision)
        if self.cfg.dtype == "float16":
            self._model.half()
        elif self.cfg.dtype != "float32":
            raise ValueError("semantic encoder dtype must be float32 or float16")
        self._model.max_seq_length = self.cfg.max_seq_length

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        self._ensure_model()
        emb = self._model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return emb.astype(np.float32)

    def fingerprint(self) -> dict:
        """Bind audit embeddings to the loaded revision, model files and token limit."""
        self._ensure_model()
        from huggingface_hub import snapshot_download

        revision = getattr(self._model[0].auto_model.config, "_commit_hash", None) or self.cfg.revision
        if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("semantic audit requires a resolved immutable model revision")
        snapshot = Path(snapshot_download(self.cfg.model_name, revision=revision, local_files_only=True))
        hashes = {}
        for path in sorted(snapshot.rglob("*")):
            if not path.is_file() or path.suffix not in {".json", ".txt", ".model", ".safetensors", ".bin"}:
                continue
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    digest.update(block)
            hashes[path.relative_to(snapshot).as_posix()] = digest.hexdigest()
        if not any(name.endswith((".safetensors", ".bin")) for name in hashes):
            raise ValueError("semantic model fingerprint has no retained weight file")
        return {"model_name": self.cfg.model_name, "revision": revision,
                "max_seq_length": self.cfg.max_seq_length, "normalize_embeddings": True,
                "dimension": self._model.get_sentence_embedding_dimension(), "dtype": "float32",
                "compute_dtype": self.cfg.dtype,
                "device": self.cfg.device, "files_sha256": hashes,
                "versions": {name: importlib.metadata.version(name)
                             for name in ("torch", "transformers", "sentence-transformers")}}

    def encode_samples(self, samples: Iterable[Sample]) -> list[SemanticEmbedding]:
        samples = list(samples)
        instr_texts = [s.instruction for s in samples]
        resp_texts = [s.response for s in samples]
        joint_texts = [s.instruction + "\n" + s.response for s in samples]
        instr_emb = self.encode_batch(instr_texts)
        resp_emb = self.encode_batch(resp_texts)
        joint_emb = self.encode_batch(joint_texts)
        return [
            SemanticEmbedding(instr=instr_emb[i], resp=resp_emb[i], joint=joint_emb[i])
            for i in range(len(samples))
        ]

    def encode_joint_samples(self, samples: Iterable[Sample]) -> list[SemanticEmbedding]:
        """Encode the paper's joint e_x once; leave unused instr/resp fields empty."""
        samples = list(samples)
        if not samples:
            return []
        joint = self.encode_batch([s.instruction + "\n" + s.response for s in samples])
        return [SemanticEmbedding(instr=np.empty(0, dtype=np.float32),
                                  resp=np.empty(0, dtype=np.float32), joint=row) for row in joint]
