"""Site mask + α_p^ω computation. See design doc §2, §3."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pcu_select.peft_space.schema import (
    BackboneShape, backbone_shape, layer_indices, per_layer_site_capacity,
)
from pcu_select.types import ModuleName, OperatorType, PEFTConfig, SiteID


ETA: float = 1.0


@dataclass(frozen=True)
class SiteSpace:
    """The default site set Ω."""

    layer_indices: tuple[int, ...]  # e.g. (3,7,11,15,19,23,27,31) for 32 layers
    modules: tuple[ModuleName, ...] = ("attn_out", "mlp_out", "block_residual")

    @classmethod
    def uniform(cls, n_layers_total: int, k: int = 8) -> "SiteSpace":
        if n_layers_total <= k:
            idx = tuple(range(n_layers_total))
        else:
            step = n_layers_total / k
            idx = tuple(int(round((i + 1) * step) - 1) for i in range(k))
        return cls(layer_indices=idx)

    @property
    def all_sites(self) -> list[SiteID]:
        return [(l, m) for l in self.layer_indices for m in self.modules]

    def __len__(self) -> int:
        return len(self.layer_indices) * len(self.modules)


def operator_of(family: str, module: str) -> OperatorType:
    if family == "lora":
        return "additive_low_rank"
    if family in ("ia3", "ln"):
        return "multiplicative"
    if family == "adapter":
        return "additive_bottleneck"
    if family == "prefix":
        return "prefix"
    if family == "bitfit":
        return "bias_shift"
    if family == "ptuning":
        return "prefix"
    return "additive_low_rank"


def site_mask_of(cfg: PEFTConfig, sites: SiteSpace, *, shape: BackboneShape | None = None
                 ) -> dict[SiteID, float]:
    """Return a dense mask α_p^ω (un-normalized) for every site in `sites`."""
    out: dict[SiteID, float] = {}
    resolved = backbone_shape(cfg, shape=shape)
    capacities = per_layer_site_capacity(cfg, shape=resolved)
    active_layers = set(layer_indices(cfg, resolved))

    for l in sites.layer_indices:
        for m in sites.modules:
            capacity = capacities[m] if l in active_layers else 0.0
            if capacity == 0.0:
                out[(l, m)] = 0.0
                continue
            cap_norm = math.log1p(capacity / resolved.hidden_size)
            # Operator type is encoded explicitly in z_p. A family-wide scalar
            # would cancel during normalization and is therefore omitted here.
            out[(l, m)] = math.tanh(ETA * cap_norm)
    return out


def normalize_alpha(alpha_raw: dict[SiteID, float], *, eps: float = 1e-6) -> dict[SiteID, float]:
    total = sum(alpha_raw.values())
    if total <= eps:
        return {k: 0.0 for k in alpha_raw}
    return {k: v / total for k, v in alpha_raw.items()}


def alpha_vector(cfg: PEFTConfig, sites: SiteSpace, *, normalize: bool = True,
                 shape: BackboneShape | None = None) -> np.ndarray:
    """Return α as a 1-D ndarray aligned with `sites.all_sites` order."""
    raw = site_mask_of(cfg, sites, shape=shape)
    if normalize:
        raw = normalize_alpha(raw)
    return np.asarray([raw[s] for s in sites.all_sites], dtype=np.float32)
