"""Integration test for SelectorRunner against a tiny in-memory Llama.

No network / no checkpoint download: we build a small LlamaForCausalLM from a
config and inject it (plus a trivial char tokenizer) into the runner. Skipped
when transformers is not installed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pcu_select.features.selector_runner import SelectorRunner, SelectorRunnerConfig
from pcu_select.features.tokenization import encode_response_lm
from pcu_select.peft_space.site_mask import SiteSpace
from pcu_select.types import Sample


class _CharTokenizer:
    """Minimal stand-in for an HF tokenizer (char → id)."""

    eos_token_id = 1
    pad_token_id = 0
    vocab_size = 64

    def __call__(self, text: str, add_special_tokens: bool = True):
        ids = [(ord(c) % 60) + 2 for c in text][:24]
        if add_special_tokens:
            ids = [2] + ids  # BOS
        if not ids:
            ids = [2]
        return {"input_ids": ids}


def _tiny_runner(n_layers: int = 4, hidden: int = 32):
    transformers = pytest.importorskip("transformers")
    LlamaConfig = transformers.LlamaConfig
    LlamaForCausalLM = transformers.LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=_CharTokenizer.vocab_size,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(config).eval()
    sites = SiteSpace.uniform(n_layers_total=n_layers, k=n_layers)
    runner = SelectorRunner(sites, SelectorRunnerConfig(device="cpu", dtype="float32"))
    # Inject without going through from_pretrained (no download).
    runner._model = model
    runner._tok = _CharTokenizer()
    runner._hidden_size = hidden
    runner._num_layers = n_layers
    return runner, sites, hidden


def test_encode_response_lm_masks_instruction():
    tok = _CharTokenizer()
    enc = encode_response_lm(tok, "abc", "de")
    n = len(enc["input_ids"])
    assert len(enc["response_mask"]) == n
    assert len(enc["attention_mask"]) == n
    # instruction (BOS + 3 chars) masked 0; response (2 chars) + EOS masked 1.
    assert enc["response_mask"][0] == 0
    assert enc["response_mask"][-1] == 1
    assert sum(enc["response_mask"]) == 3  # "d", "e", EOS


def test_encode_response_lm_truncates_instruction_before_response():
    tok = _CharTokenizer()
    enc = encode_response_lm(tok, "abcdefghijklmnopqrstuvwxyz", "xy", max_len=6)
    assert len(enc["input_ids"]) == 6
    # The response chars plus EOS must remain supervised after truncation.
    assert enc["response_mask"][-3:] == [1, 1, 1]
    assert sum(enc["response_mask"]) == 3


def test_runner_process_full_pass():
    runner, sites, hidden = _tiny_runner()
    sample = Sample(sample_id="x", instruction="what is two plus two", response="four")
    res = runner.process(sample, want_grads=True, want_activations=True)

    assert res.model_stats.shape == (7,)
    assert np.isfinite(res.model_stats).all()

    assert res.activation is not None
    assert res.activation.shape == (len(sites.layer_indices) * 8,)
    assert np.isfinite(res.activation).all()

    assert res.site_grads is not None
    assert set(res.site_grads.keys()) == set(sites.all_sites)
    for g in res.site_grads.values():
        assert g.shape == (hidden,)
        assert np.isfinite(g).all()


def test_runner_stats_only_skips_hooks():
    runner, _, _ = _tiny_runner()
    sample = Sample(sample_id="y", instruction="hello", response="world")
    res = runner.process(sample, want_grads=False, want_activations=False)
    assert res.model_stats.shape == (7,)
    assert res.activation is None
    assert res.site_grads is None


def test_runner_activation_only_skips_grad_hooks():
    runner, sites, _ = _tiny_runner()
    sample = Sample(sample_id="z", instruction="hello", response="world")
    res = runner.process(sample, want_grads=False, want_activations=True)
    assert res.activation is not None
    assert res.activation.shape == (len(sites.layer_indices) * 8,)
    assert res.site_grads is None


def test_runner_grads_differ_across_distinct_samples():
    runner, sites, _ = _tiny_runner()
    a = runner.process(Sample(sample_id="a", instruction="solve the equation", response="x=4"),
                       want_grads=True, want_activations=False)
    b = runner.process(Sample(sample_id="b", instruction="translate to french", response="bonjour"),
                       want_grads=True, want_activations=False)
    site = sites.all_sites[0]
    # Different inputs should yield different gradient signatures.
    assert not np.allclose(a.site_grads[site], b.site_grads[site])


@pytest.mark.parametrize("response", ["A", "ABC"])
@pytest.mark.parametrize("eos_token_id", [1, None])
def test_runner_retains_first_answer_token_gradient(monkeypatch, response, eos_token_id):
    """An isolated first-answer loss must survive pooling at every hooked site."""
    import pcu_select.features.selector_runner as module

    runner, sites, _ = _tiny_runner()
    runner._tok.eos_token_id = eos_token_id
    runner._model.requires_grad_(False)
    runner._model.enable_input_require_grads()

    def first_answer_loss(logits, input_ids, response_mask):
        target = int(torch.where(response_mask.bool())[0][0])
        return torch.nn.functional.cross_entropy(
            logits[target - 1:target], input_ids[target:target + 1])

    monkeypatch.setattr(module, "response_lm_loss", first_answer_loss)
    result = runner.process(Sample("first", "Choose A or B:", response), want_activations=False)
    for site in sites.all_sites:
        assert np.linalg.norm(result.site_grads[site]) > 1e-6, site


@pytest.mark.parametrize("response,eos_token_id,max_len", [
    ("A", 1, 64), ("A", None, 64), ("ABC", 1, 64),
    ("ABC", None, 64), ("ABC", 1, 5), ("ABC", 1, 3),
])
def test_runner_pools_prediction_positions_and_preserves_activations(
    response, eos_token_id, max_len,
):
    from pcu_select.features.stats import per_layer_activation_stats, response_lm_loss
    from pcu_select.proxy.hooks import SiteHookManager

    runner, sites, _ = _tiny_runner()
    runner._tok.eos_token_id = eos_token_id
    runner.cfg.max_len = max_len
    runner._model.requires_grad_(False)
    runner._model.enable_input_require_grads()
    sample = Sample("aligned", "Choose A or B:", response)
    enc = encode_response_lm(runner._tok, sample.instruction, response, max_len=max_len)
    ids = torch.tensor([enc["input_ids"]])
    rmask = torch.tensor(enc["response_mask"])
    # Target i is supervised by the hidden state/logits at i - 1.
    prediction_positions = torch.where(rmask[1:].bool())[0]
    with SiteHookManager(runner._model, sites).capture() as buffers:
        logits = runner._model(input_ids=ids).logits[0]
        response_lm_loss(logits, ids[0], rmask).backward()

    expected_activation = np.concatenate([
        per_layer_activation_stats(
            buffers[(layer, "attn_out")].activation[0],
            buffers[(layer, "mlp_out")].activation[0],
            buffers[(layer, "block_residual")].activation[0], rmask,
        ) for layer in sites.layer_indices
    ])
    result = runner.process(sample)
    np.testing.assert_allclose(result.activation, expected_activation, atol=1e-6)
    for site in sites.all_sites:
        expected = buffers[site].grad[0, prediction_positions].mean(0).numpy()
        np.testing.assert_allclose(result.site_grads[site], expected, atol=1e-6, rtol=1e-5)


def test_single_token_answer_reaches_low_fidelity_and_shared_influence(tmp_path):
    from pcu_select.baselines.selectors import BaselineInputs, score_baseline
    from pcu_select.features.cache import FeatureCache
    from pcu_select.proxy.lo_fidelity import LoFidelityScorer
    from pcu_select.proxy.projection import ProjectionConfig, ProjectionStore, project
    from pcu_select.types import PEFTConfig

    runner, sites, hidden = _tiny_runner()
    runner._tok.eos_token_id = None  # the answer is the only supervised target
    result = runner.process(Sample("a", "Choose A or B:", "A"), want_activations=False)
    cache = FeatureCache(tmp_path / "features")
    projection = ProjectionStore(ProjectionConfig(d_model=hidden, d_proj=8), tmp_path / "proj")
    query = []
    for site in sites.all_sites:
        projected = project(result.site_grads[site][None], projection.get(site))
        cache.write_grad_signature(site, projected)
        query.append(projected[0])
    cache.write_sample_id_index(["a"])
    query = np.stack(query)
    peft = PEFTConfig(peft_id="lora", family="lora", rank=8,
                      target_modules=["q_proj", "v_proj"], target_layers=sites.layer_indices)
    lo = LoFidelityScorer(sites, cache).score(peft=peft, g_t_per_site=query).u_lo
    inp = BaselineInputs(cache=cache, sites=sites, sample_ids=["a"],
                         d_x=np.zeros((1, 16)), joint=np.zeros((1, 8)), task_grad=query)
    # Self-similarity must be one, even without an EOS loss to supply gradients.
    # bfloat16 cache quantization allows a small numerical error.
    np.testing.assert_allclose(lo, [1.0], atol=0.005)
    np.testing.assert_allclose(score_baseline("grad_sim", inp), [1.0], atol=0.005)
