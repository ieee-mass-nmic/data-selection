"""Native PEFT backend: attach/remove, zero-init identity, state-dict I/O.

Uses a tiny in-memory Llama (no download); skipped without transformers.
"""

from __future__ import annotations

import pytest
import torch

from pcu_select.hi_fidelity.native_peft import attach_peft
from pcu_select.types import PEFTConfig, PEFTRecipe


def _tiny_model(n_layers: int = 2, hidden: int = 32):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=64, hidden_size=hidden, intermediate_size=hidden * 2,
        num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=128,
    )
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(cfg).eval()


def _peft(family: str, **kw) -> PEFTConfig:
    return PEFTConfig(
        peft_id=f"{family}_x", family=family,
        target_modules=kw.pop("target_modules", ["q_proj", "v_proj"]),
        target_layers=kw.pop("target_layers", []),
        recipe=PEFTRecipe(), **kw,
    )


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits.clone()


@pytest.mark.parametrize("family,kw", [
    ("lora", {"rank": 4, "alpha": 4}),
    ("ia3", {}),
    ("bitfit", {}),
    ("adapter", {"adapter_bottleneck": 8}),
])
def test_attach_is_identity_then_remove_restores(family, kw):
    model = _tiny_model()
    ids = torch.tensor([[2, 5, 9, 13, 4]])
    before = _logits(model, ids)

    handle = attach_peft(model, _peft(family, **kw), seed=0)
    # All four families are zero/identity-initialized → Δ₀ = 0.
    after_attach = _logits(model, ids)
    assert torch.allclose(before, after_attach, atol=1e-5)
    assert handle.num_trainable() > 0

    handle.remove()
    after_remove = _logits(model, ids)
    assert torch.allclose(before, after_remove, atol=1e-6)
    # remove() is idempotent
    handle.remove()


def test_target_layer_filtering():
    model = _tiny_model(n_layers=2)
    h_all = attach_peft(model, _peft("lora", rank=2, target_layers=[]), seed=0)
    assert len(h_all._sites) == 4  # 2 layers × {q_proj, v_proj}
    h_all.remove()

    h_one = attach_peft(model, _peft("lora", rank=2, target_layers=[0]), seed=0)
    assert len(h_one._sites) == 2
    h_one.remove()


def test_state_dict_round_trip():
    model = _tiny_model()
    ids = torch.tensor([[2, 7, 3, 11]])
    handle = attach_peft(model, _peft("lora", rank=4, alpha=4), seed=0)
    # Perturb the adapter so it is no longer identity.
    for p in handle.parameters():
        with torch.no_grad():
            p.add_(0.3)
    trained = _logits(model, ids)
    sd = handle.state_dict()
    handle.remove()

    # Fresh attach + load → reproduces the perturbed forward.
    handle2 = attach_peft(model, _peft("lora", rank=4, alpha=4), seed=123)
    handle2.load_state_dict(sd)
    assert torch.allclose(_logits(model, ids), trained, atol=1e-5)
    handle2.remove()


@pytest.mark.parametrize("corruption", ["missing", "unexpected", "shape", "nonfinite"])
def test_invalid_checkpoint_is_rejected_before_mutating_adapter(corruption):
    model = _tiny_model()
    handle = attach_peft(model, _peft("lora", rank=4, alpha=4), seed=0)
    try:
        before = handle.state_dict()
        checkpoint = {key: value + 0.3 for key, value in before.items()}
        last_key = list(checkpoint)[-1]
        if corruption == "missing":
            checkpoint.pop(last_key)
        elif corruption == "unexpected":
            checkpoint["wrong_layer.lora_B"] = torch.ones(1)
        elif corruption == "shape":
            checkpoint[last_key] = torch.zeros(1)
        else:
            checkpoint[last_key].fill_(float("nan"))
        with pytest.raises(ValueError, match="PEFT checkpoint"):
            handle.load_state_dict(checkpoint)
        assert all(torch.equal(value, before[key]) for key, value in handle.state_dict().items())
    finally:
        handle.remove()


def test_fresh_peft_can_stack_on_warm_adapter():
    model = _tiny_model(n_layers=2)
    warm = attach_peft(model, _peft("lora", rank=2, target_layers=[]), seed=0)
    fresh = attach_peft(model, _peft("lora", rank=2, target_layers=[]), seed=1)
    try:
        assert len(fresh._sites) == 4
        warm_param_ids = {id(p) for p in warm.parameters()}
        fresh_param_ids = {id(p) for p in fresh.parameters()}
        assert fresh_param_ids
        assert fresh_param_ids.isdisjoint(warm_param_ids)
    finally:
        fresh.remove()
        warm.remove()


def test_unsupported_family_raises():
    model = _tiny_model()
    with pytest.raises(NotImplementedError):
        attach_peft(model, _peft("prefix", prefix_len=4), seed=0)


def test_no_match_raises():
    model = _tiny_model()
    with pytest.raises(ValueError):
        attach_peft(model, _peft("lora", rank=2, target_modules=["nonexistent_proj"]), seed=0)


@pytest.mark.parametrize("family,kw", [
    ("lora", {"rank": 4}),
    ("ia3", {"target_modules": ["k_proj", "v_proj", "down_proj"]}),
    ("bitfit", {}),
    ("adapter", {"adapter_bottleneck": 8}),
    ("adapter", {"adapter_bottleneck": 8, "target_modules": ["block_residual"]}),
    ("ln", {"target_modules": ["input_layernorm", "post_attention_layernorm"]}),
])
def test_bf16_backbone_keeps_fp32_updates_and_restores_weights(family, kw):
    model = _tiny_model().to(torch.bfloat16)
    for param in model.parameters():
        param.requires_grad_(False)
    frozen = {name: param.detach().clone() for name, param in model.named_parameters()}
    ids = torch.tensor([[2, 5, 9, 13, 4]])
    initial_logits = _logits(model, ids)
    handle = attach_peft(model, _peft(family, **kw))
    assert torch.equal(initial_logits, _logits(model, ids))
    params = handle.parameters()
    assert all(param.dtype == torch.float32 for param in params)
    before = [param.detach().clone() for param in params]
    optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=0)
    for _ in range(4):
        optimizer.zero_grad()
        model(input_ids=ids, labels=ids).loss.backward()
        assert all(param.grad is None or torch.isfinite(param.grad).all() for param in params)
        optimizer.step()
    assert any(not torch.equal(param, old) for param, old in zip(params, before))
    saved = handle.state_dict()
    trained_logits = _logits(model, ids)
    handle.remove()
    assert all(torch.equal(param, frozen[name]) for name, param in model.named_parameters())
    assert torch.equal(initial_logits, _logits(model, ids))
    restored = attach_peft(model, _peft(family, **kw), seed=123)
    restored.load_state_dict(saved)
    assert torch.equal(trained_logits, _logits(model, ids))
    restored.remove()


def test_bf16_ia3_accumulates_sub_ulp_optimizer_steps():
    from pcu_select.hi_fidelity.native_peft import IA3Linear
    layer = IA3Linear(torch.nn.Linear(4, 4, dtype=torch.bfloat16))
    optimizer = torch.optim.AdamW([layer.ia3], lr=5e-4, weight_decay=0)
    for _ in range(10):
        layer.ia3.grad = torch.ones_like(layer.ia3)
        optimizer.step()
    assert torch.allclose(layer.ia3, torch.full((4,), .995), atol=1e-6)
