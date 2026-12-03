"""Native PEFT attachment for frozen-anchor updates and target training.

LoRA and IA3 wrap linear projections; adapters add one residual bottleneck after
each decoder block; LN tuning copies the two per-block RMSNorm scale vectors.
Handles save only trainable parameters and restore original modules on removal.
Prefix and P-Tuning use the separate peft-library prompt/KV backend.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from pcu_select.types import PEFTConfig

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")

# Prompt families use the separate peft-library backend.
SUPPORTED_FAMILIES = ("lora", "ia3", "adapter", "bitfit", "ln")


# ---------------------------------------------------------------------------
# Wrapper modules. Each holds a frozen `base` module plus a small trainable
# adapter whose parameters are registered under predictable names so that
# `PeftHandle.state_dict()` round-trips.
# ---------------------------------------------------------------------------


def _module_dims_device_dtype(base: nn.Module) -> tuple[int, int, torch.device, torch.dtype]:
    """Return linear-like input/output dims and parameter placement.

    Fresh short-update adapters may be stacked on top of an already-attached warm
    adapter. Those warm wrappers are not `nn.Linear`, but they expose the same
    in/out feature dimensions and can be treated as the frozen base transform.
    """
    in_features = getattr(base, "in_features", None)
    out_features = getattr(base, "out_features", None)
    if in_features is None or out_features is None:
        raise TypeError(f"module {type(base).__name__} is not linear-like")
    first = next(base.parameters(), None)
    if first is None:
        return int(in_features), int(out_features), torch.device("cpu"), torch.float32
    return int(in_features), int(out_features), first.device, _adapter_dtype(first.dtype)


def _adapter_dtype(dtype: torch.dtype) -> torch.dtype:
    """Keep optimizer updates in FP32 even with a BF16/FP16 frozen backbone."""
    return torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype


class LoRALinear(nn.Module):
    """y = base(x) + scaling · (dropout(x) Aᵀ) Bᵀ.   B is zero-init → Δ₀ = 0."""

    def __init__(self, base: nn.Module, *, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        in_features, out_features, dev, dt = _module_dims_device_dtype(base)
        self.in_features = in_features
        self.out_features = out_features
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        delta = (self.dropout(x.to(self.lora_A.dtype)) @ self.lora_A.t()) @ self.lora_B.t()
        return (y.to(delta.dtype) + delta * self.scaling).to(y.dtype)


class IA3Linear(nn.Module):
    """y = base(x) ⊙ s.   s is ones-init → Δ₀ = 0 (multiplicative, design §3)."""

    def __init__(self, base: nn.Module, *, scale_input: bool = False):
        super().__init__()
        self.base = base
        in_features, out_features, dev, dt = _module_dims_device_dtype(base)
        self.in_features = in_features
        self.out_features = out_features
        self.scale_input = scale_input
        self.ia3 = nn.Parameter(torch.ones(in_features if scale_input else out_features,
                                         device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale_input:
            return self.base((x.to(self.ia3.dtype) * self.ia3).to(x.dtype))
        y = self.base(x)
        return (y.to(self.ia3.dtype) * self.ia3).to(y.dtype)


class BitFitLinear(nn.Module):
    """y = base(x) + b.   b is zero-init → Δ₀ = 0 (bias shift, design §3)."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        in_features, out_features, dev, dt = _module_dims_device_dtype(base)
        self.in_features = in_features
        self.out_features = out_features
        self.delta_bias = nn.Parameter(torch.zeros(out_features, device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        return (y.to(self.delta_bias.dtype) + self.delta_bias).to(y.dtype)


class AdapterLinear(nn.Module):
    """y = base(x) + up(relu(down(base(x)))).   up is zero-init → Δ₀ = 0."""

    def __init__(self, base: nn.Module, *, bottleneck: int):
        super().__init__()
        self.base = base
        in_features, out, dev, dt = _module_dims_device_dtype(base)
        self.in_features = in_features
        self.out_features = out
        self.down = nn.Linear(out, bottleneck, device=dev, dtype=dt)
        self.up = nn.Linear(bottleneck, out, device=dev, dtype=dt)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        hidden = y.to(self.down.weight.dtype)
        return (hidden + self.up(torch.relu(self.down(hidden)))).to(y.dtype)


class NormScale(nn.Module):
    """Train a copied RMSNorm scale while retaining the frozen anchor module."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        weight = base.get_parameter("weight")
        self.weight = nn.Parameter(weight.detach().to(_adapter_dtype(weight.dtype)).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(self.base, {"weight": self.weight}, (x,)).to(x.dtype)


class BlockAdapter(nn.Module):
    """One residual bottleneck after a complete decoder block."""

    def __init__(self, base: nn.Module, bottleneck: int):
        super().__init__()
        self.base = base
        weight = base.get_parameter("input_layernorm.weight")
        dim = weight.numel()
        self.down = nn.Linear(dim, bottleneck, device=weight.device, dtype=_adapter_dtype(weight.dtype))
        self.up = nn.Linear(bottleneck, dim, device=weight.device, dtype=_adapter_dtype(weight.dtype))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, *args, **kwargs):
        output = self.base(*args, **kwargs)
        hidden = output[0] if isinstance(output, tuple) else output
        dtype = hidden.dtype
        hidden = hidden.to(self.down.weight.dtype)
        hidden = (hidden + self.up(torch.relu(self.down(hidden)))).to(dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


_WRAPPER_TYPES = (LoRALinear, IA3Linear, BitFitLinear, AdapterLinear)


# ---------------------------------------------------------------------------
# Handle
# ---------------------------------------------------------------------------


@dataclass
class PeftHandle:
    """Bookkeeping for an attached PEFT, supporting clean removal + I/O."""

    model: nn.Module
    # (parent_path, leaf_name, original_module, wrapper)
    _sites: list[tuple[str, str, nn.Module, nn.Module]] = field(default_factory=list)
    _removed: bool = False

    def parameters(self) -> list[nn.Parameter]:
        """All trainable adapter parameters (excludes the frozen base)."""
        params: list[nn.Parameter] = []
        for _, _, base, wrapper in self._sites:
            base_ids = {id(p) for p in base.parameters()}
            params.extend(p for p in wrapper.parameters() if id(p) not in base_ids)
        return params

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Adapter-only state, keyed by `<parent>.<leaf>.<param>`."""
        sd: dict[str, torch.Tensor] = {}
        for parent, leaf, base, wrapper in self._sites:
            base_ids = {id(p) for p in base.parameters()}
            prefix = f"{parent}.{leaf}" if parent else leaf
            for name, p in wrapper.named_parameters():
                if id(p) not in base_ids:
                    sd[f"{prefix}.{name}"] = p.detach().cpu().clone()
        return sd

    def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        # A missing warm-anchor tensor must not silently leave a fresh adapter
        # behind. Validate the complete checkpoint before changing any weights.
        expected: dict[str, nn.Parameter] = {}
        for parent, leaf, base, wrapper in self._sites:
            base_ids = {id(p) for p in base.parameters()}
            prefix = f"{parent}.{leaf}" if parent else leaf
            for name, p in wrapper.named_parameters():
                key = f"{prefix}.{name}"
                if id(p) not in base_ids:
                    expected[key] = p
        missing, unexpected = expected.keys() - sd.keys(), sd.keys() - expected.keys()
        if missing or unexpected:
            raise ValueError(
                f"PEFT checkpoint keys differ: missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
        for key, param in expected.items():
            value = sd[key]
            if not isinstance(value, torch.Tensor) or value.shape != param.shape:
                raise ValueError(f"PEFT checkpoint shape mismatch for {key}: expected {tuple(param.shape)}")
            if not torch.isfinite(value).all():
                raise ValueError(f"PEFT checkpoint contains non-finite weights for {key}")
        with torch.no_grad():
            for key, param in expected.items():
                param.copy_(sd[key].to(param.device, param.dtype))

    def remove(self) -> None:
        """Restore the original modules in place. Idempotent."""
        if self._removed:
            return
        for parent, leaf, base, _ in self._sites:
            parent_mod = self.model.get_submodule(parent) if parent else self.model
            setattr(parent_mod, leaf, base)
        self._removed = True


# ---------------------------------------------------------------------------
# Attachment
# ---------------------------------------------------------------------------


def _layer_of(name: str) -> int | None:
    m = _LAYER_RE.search("." + name + ".")
    return int(m.group(1)) if m else None


def _is_attachable_module(mod: nn.Module) -> bool:
    return isinstance(mod, (nn.Linear, *_WRAPPER_TYPES))


def _find_target_linears(model: nn.Module, peft: PEFTConfig) -> list[tuple[str, str, nn.Module]]:
    """Locate linear-like modules whose leaf name and layer index match `peft`.

    An empty `target_layers` means "all layers". Returns (parent_path, leaf,
    module) triples in stable named-module order.
    """
    wanted_mods = set(peft.target_modules)
    wanted_layers = set(peft.target_layers)
    out: list[tuple[str, str, nn.Module]] = []
    for name, mod in model.named_modules():
        if peft.family == "adapter" and "block_residual" in wanted_mods:
            if re.search(r"(?:^|\.)layers\.\d+$", name):
                layer = _layer_of(name)
                if not wanted_layers or layer in wanted_layers:
                    parent, leaf = name.rsplit(".", 1)
                    out.append((parent, leaf, mod))
            continue
        is_norm = peft.family == "ln" and hasattr(mod, "weight") and mod.weight.ndim == 1
        if not is_norm and not _is_attachable_module(mod):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in wanted_mods:
            continue
        layer = _layer_of(name)
        if wanted_layers and (layer is None or layer not in wanted_layers):
            continue
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        out.append((parent, leaf, mod))
    return out


def _make_wrapper(family: str, base: nn.Module, peft: PEFTConfig, leaf: str = "") -> nn.Module:
    if family == "ln":
        return NormScale(base)
    if family == "lora":
        rank = peft.rank or 8
        alpha = float(peft.alpha if peft.alpha is not None else rank)
        return LoRALinear(base, rank=rank, alpha=alpha, dropout=peft.recipe.dropout)
    if family == "ia3":
        return IA3Linear(base, scale_input=leaf in {"down_proj", "fc2"})
    if family == "bitfit":
        return BitFitLinear(base)
    if family == "adapter":
        if "block_residual" in peft.target_modules:
            return BlockAdapter(base, peft.adapter_bottleneck or 64)
        return AdapterLinear(base, bottleneck=peft.adapter_bottleneck or 64)
    raise ValueError(f"unhandled family {family!r}")


def attach_peft(model: nn.Module, peft: PEFTConfig, *, seed: int = 0) -> PeftHandle:
    """Wrap matching target Linears with `peft`'s adapter; return a handle.

    The adapters are zero/identity-initialized so the model output is unchanged
    at attach time (Δ measured against the anchor is exactly 0 before any step).
    """
    if peft.family not in SUPPORTED_FAMILIES:
        raise NotImplementedError(
            f"native PEFT backend supports {SUPPORTED_FAMILIES}; family "
            f"{peft.family!r} needs the peft-library prompt backend."
        )
    torch.manual_seed(seed)
    targets = _find_target_linears(model, peft)
    if not targets:
        raise ValueError(
            f"PEFT {peft.peft_id!r} matched no target modules "
            f"(target_modules={peft.target_modules}, target_layers={peft.target_layers})."
        )
    handle = PeftHandle(model=model)
    for parent, leaf, base in targets:
        wrapper = _make_wrapper(peft.family, base, peft, leaf)
        parent_mod = model.get_submodule(parent) if parent else model
        setattr(parent_mod, leaf, wrapper)
        handle._sites.append((parent, leaf, base, wrapper))
    return handle
