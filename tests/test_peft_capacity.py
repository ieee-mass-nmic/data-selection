"""Check capacity encodings against actual attachment shapes without allocating weights."""

from dataclasses import asdict

import numpy as np
import pytest
import torch

from pcu_select.eval.target_train import prompt_config
from pcu_select.experiments.registry import PEFT_REGISTRY, resolve_peft
from pcu_select.hi_fidelity.native_peft import attach_peft
from pcu_select.peft_space.encoder import encode_capacity
from pcu_select.peft_space.schema import (
    BackboneShape, dump_peft_config, load_peft_config, trainable_params_estimate,
)
from pcu_select.peft_space.site_mask import SiteSpace, alpha_vector, site_mask_of


def _actual_count(peft, shape):
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(vocab_size=32, **asdict(shape))
    with torch.device("meta"):
        model = transformers.LlamaForCausalLM(config)
        if peft.family in {"prefix", "ptuning"}:
            lib = pytest.importorskip("peft")
            wrapped = lib.get_peft_model(model, prompt_config(peft))
            return sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
        return attach_peft(model, peft).num_trainable()


@pytest.mark.parametrize("name,expected", [
    ("L-r8-qv", 4194304), ("L-r8-mlp", 7733248), ("IA3-attnmlp", 614400),
    ("AD-b64", 16910336), ("PRE-l16", 4194304), ("PT-l32", 50475008),
    ("LN", 262144),
])
def test_paper_capacities_match_attached_modules(name, expected):
    peft = resolve_peft(name)
    actual = _actual_count(peft, BackboneShape())
    assert actual == expected
    assert trainable_params_estimate(peft) == actual
    assert encode_capacity(peft)[1] == pytest.approx(actual / 1e6)


@pytest.mark.parametrize("name", [
    "L-r8-qv", "L-r8-mlp", "L-r64-all", "IA3-attnmlp", "AD-b64", "PRE-l16", "PT-l32", "LN",
])
def test_nondefault_gqa_shapes_match_attachment(name):
    shape = BackboneShape(32, 80, 3, 4, 2, 8)
    peft = PEFT_REGISTRY[name].materialize(3, shape=shape)
    assert trainable_params_estimate(peft) == _actual_count(peft, shape)


def test_ia3_attention_and_mlp_sites_use_different_capacities():
    peft = resolve_peft("IA3-attnmlp")
    weights = alpha_vector(peft, SiteSpace.uniform(32)).reshape(8, 3)
    assert np.allclose(weights[:, 0], 0.0601326014)
    assert np.allclose(weights[:, 1], 0.0648673986)
    assert np.all(weights[:, 2] == 0)


def test_site_capacity_does_not_depend_on_number_of_sampled_sites():
    peft = resolve_peft("IA3-attnmlp")
    full = site_mask_of(peft, SiteSpace.uniform(32, 32))
    sparse = site_mask_of(peft, SiteSpace.uniform(32, 8))
    assert all(full[site] == weight for site, weight in sparse.items())


def test_empty_target_layers_follow_native_all_layers_semantics():
    shape = BackboneShape(32, 80, 3, 4, 2, 8)
    peft = PEFT_REGISTRY["IA3-attnmlp"].materialize(3, shape=shape)
    expected = trainable_params_estimate(peft)
    peft.target_layers = []
    assert trainable_params_estimate(peft) == expected == _actual_count(peft, shape)
    assert alpha_vector(peft, SiteSpace.uniform(3)).sum() == pytest.approx(1.0)


def test_prompt_backend_is_not_restricted_by_target_layers():
    shape = BackboneShape(32, 80, 3, 4, 2, 8)
    peft = PEFT_REGISTRY["PRE-l16"].materialize(3, shape=shape)
    peft.target_layers = [1]
    assert trainable_params_estimate(peft) == _actual_count(peft, shape)
    weights = alpha_vector(peft, SiteSpace.uniform(3)).reshape(3, 3)
    assert np.all(weights[:, 0] > 0)


def test_shape_is_saved_hashed_and_resolved_from_local_checkpoint(tmp_path):
    transformers = pytest.importorskip("transformers")
    shape = BackboneShape(32, 80, 3, 4, 2, 8)
    transformers.LlamaConfig(**asdict(shape)).save_pretrained(tmp_path)
    peft = resolve_peft("L-r8-mlp", str(tmp_path))
    assert peft.extra["backbone_shape"] == asdict(shape)
    assert peft.peft_id != PEFT_REGISTRY["L-r8-mlp"].materialize(3).peft_id
    path = tmp_path / "peft.yaml"
    dump_peft_config(peft, path)
    assert load_peft_config(path) == peft
    assert trainable_params_estimate(peft) == _actual_count(peft, shape)


def test_custom_registry_alias_loads_actual_shape(tmp_path, monkeypatch):
    from pcu_select.experiments.registry import MODELS, ModelSpec

    transformers = pytest.importorskip("transformers")
    shape = BackboneShape(32, 80, 3, 4, 2, 8)
    transformers.LlamaConfig(**asdict(shape)).save_pretrained(tmp_path)
    monkeypatch.setitem(MODELS, "custom", ModelSpec("custom", str(tmp_path), 3,
                                                  "test", str(tmp_path)))
    assert resolve_peft("L-r8-qv", "custom") == resolve_peft("L-r8-qv", str(tmp_path))
