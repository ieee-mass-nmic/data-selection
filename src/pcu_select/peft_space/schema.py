"""PEFTConfig (de)serialization and resolution helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from pcu_select.types import PEFTConfig, PEFTRecipe
from pcu_select.utils import peft_id_of


def load_peft_config(path: Path | str) -> PEFTConfig:
    raw = yaml.safe_load(Path(path).read_text())
    cfg = PEFTConfig(
        peft_id="",  # filled below from content hash
        family=raw["family"],
        target_modules=list(raw["target_modules"]),
        target_layers=list(raw["target_layers"]),
        rank=raw.get("rank"),
        alpha=raw.get("alpha"),
        adapter_bottleneck=raw.get("adapter_bottleneck"),
        prefix_len=raw.get("prefix_len"),
        recipe=PEFTRecipe(**raw.get("recipe", {})),
        use_fingerprint=raw.get("use_fingerprint", False),
        extra=raw.get("extra", {}),
    )
    payload = asdict(cfg)
    payload.pop("peft_id")
    cfg.peft_id = peft_id_of(payload)
    return cfg


def dump_peft_config(cfg: PEFTConfig, path: Path | str) -> None:
    data = asdict(cfg)
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


@dataclass(frozen=True)
class BackboneShape:
    """Dimensions used by the Llama/Qwen attachment backends; defaults are Llama-2-7B.

    Store ``asdict(shape)`` in ``PEFTConfig.extra['backbone_shape']`` to keep the
    condition encoding independent of model loading and bound to its config hash.
    """

    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int = 128

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in asdict(self).values()):
            raise ValueError("backbone dimensions must be positive integers")

    @classmethod
    def from_config(cls, config: Any) -> "BackboneShape":
        raw = config if isinstance(config, Mapping) else config.to_dict()
        if raw.get("per_layer_config") or raw.get("global_head_dim"):
            raise ValueError("heterogeneous attention needs explicit per-layer capacity accounting")
        hidden = int(raw["hidden_size"])
        heads = int(raw["num_attention_heads"])
        if raw.get("head_dim") is None and hidden % heads:
            raise ValueError("hidden_size must divide num_attention_heads unless head_dim is given")
        return cls(hidden_size=hidden, intermediate_size=int(raw["intermediate_size"]),
                   num_hidden_layers=int(raw["num_hidden_layers"]), num_attention_heads=heads,
                   num_key_value_heads=int(raw.get("num_key_value_heads") or heads),
                   head_dim=int(raw.get("head_dim") or hidden // heads))

    @property
    def attention_width(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim


def backbone_shape(cfg: PEFTConfig, *, shape: BackboneShape | None = None,
                   d_model: int | None = None) -> BackboneShape:
    resolved = shape or BackboneShape(**cfg.extra.get("backbone_shape", {}))
    if d_model is not None and d_model != resolved.hidden_size:
        raise ValueError("d_model differs from backbone shape; supply all dimensions via shape")
    return resolved


def layer_indices(cfg: PEFTConfig, shape: BackboneShape) -> list[int]:
    # The prompt backend acts on the whole backbone and does not filter layers.
    if cfg.family in {"prefix", "ptuning"} or not cfg.target_layers:
        return list(range(shape.num_hidden_layers))
    layers = sorted(set(cfg.target_layers))
    if any(layer < 0 or layer >= shape.num_hidden_layers for layer in layers):
        raise ValueError("target layer lies outside the configured backbone")
    return layers


def per_layer_site_capacity(cfg: PEFTConfig, *, shape: BackboneShape | None = None
                            ) -> dict[str, float]:
    """Trainable parameter counts assigned to each intervention within one block.

    Native parameters belong to the output of their projection group. Prefix KV
    parameters belong to each attention site. P-Tuning's shared embedding/MLP is
    allocated equally over attention sites because the backend has no per-layer
    prompt parameters. Counts include all adapter and prompt-encoder biases.
    """
    s = backbone_shape(cfg, shape=shape)
    h, f, a, kv = s.hidden_size, s.intermediate_size, s.attention_width, s.kv_width
    out = {"attn_out": 0.0, "mlp_out": 0.0, "block_residual": 0.0}
    if cfg.family == "prefix":
        out["attn_out"] = 2 * (cfg.prefix_len or 16) * kv
        return out
    if cfg.family == "ptuning":
        # PromptEncoderConfig defaults to three h-by-h Linear layers plus embeddings.
        total = (cfg.prefix_len or 32) * h + 3 * (h * h + h)
        out["attn_out"] = total / s.num_hidden_layers
        return out
    if cfg.family == "adapter" and "block_residual" in cfg.target_modules:
        b = cfg.adapter_bottleneck or 64
        out["block_residual"] = 2 * h * b + b + h
        return out
    dims = {
        "q_proj": (h, a, "attn_out"), "k_proj": (h, kv, "attn_out"),
        "v_proj": (h, kv, "attn_out"), "o_proj": (a, h, "attn_out"),
        "qkv_proj": (h, a + 2 * kv, "attn_out"),
        "up_proj": (h, f, "mlp_out"), "gate_proj": (h, f, "mlp_out"),
        "down_proj": (f, h, "mlp_out"), "fc1": (h, f, "mlp_out"),
        "fc2": (f, h, "mlp_out"),
        "input_layernorm": (h, h, "attn_out"),
        "post_attention_layernorm": (h, h, "mlp_out"),
    }
    # Retain the abstract module aliases used by exported condition configs.
    aliases = {"attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
               "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
               "mlp": ["up_proj", "down_proj"]}
    modules = {leaf for name in cfg.target_modules for leaf in aliases.get(name, [name])}
    for module in modules:
        if module not in dims:
            raise ValueError(f"no capacity dimensions for target module {module!r}")
        inp, width, site = dims[module]
        if cfg.family == "lora":
            count = (cfg.rank or 8) * (inp + width)
        elif cfg.family == "ia3":
            count = inp if module in {"down_proj", "fc2"} else width
        elif cfg.family == "adapter":
            b = cfg.adapter_bottleneck or 64
            count = 2 * width * b + b + width
        elif cfg.family in {"ln", "bitfit"}:
            count = width
        else:
            raise ValueError(f"unsupported PEFT family {cfg.family!r}")
        out[site] += count
    return out


def trainable_params_estimate(cfg: PEFTConfig, *, d_model: int | None = None,
                              shape: BackboneShape | None = None) -> int:
    """Parameter count for the configured native and default prompt backends.

    The historical API name is retained. Non-default models must supply their
    complete shape (directly or in ``cfg.extra``), not only their hidden width.
    """
    s = backbone_shape(cfg, shape=shape, d_model=d_model)
    count = sum(per_layer_site_capacity(cfg, shape=s).values()) * len(layer_indices(cfg, s))
    return round(count)
