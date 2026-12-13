from types import SimpleNamespace

import pytest
import torch

from conftest import legacy, tokenizer
from decide_anything.backbones.attention import (full_attention_layers, get_attention, hidden_states, noncausal_masks,
                                                 set_attention)
from decide_anything.backbones.loading import decoder_layers, load_backbone, text_model
from decide_anything.config import ModelConfig

FULL_LAYERS = {"qwen3": [0, 1, 2, 3, 4, 5], "qwen35": [3], "lfm3": [2], "lfm2": [2, 5], "smollm2": [0, 1, 2, 3, 4, 5],
               "gemma4": [4, 5], "ministral3": [0, 1, 2, 3, 4, 5]}
TEXTS = ["The parcel arrived damaged and nobody answered my emails. Answer:", "Thanks, all good! Answer:"]


def setup(tiny_backbone, key, attention="causal", implementation=None):
    config = ModelConfig(name=str(tiny_backbone(key)), device="cpu")
    backbone, tok = load_backbone(config), tokenizer(key)
    if implementation:  # on the decoder only: Gemma 4's audio tower has no SDPA attention
        text_model(backbone).set_attn_implementation(implementation)
    set_attention(backbone, attention)
    return backbone, tok


def encode(tok, texts):
    batch = tok(texts, padding=True, padding_side="right", return_tensors="pt")
    return batch.input_ids, batch.attention_mask


@torch.no_grad()
def run(backbone, input_ids, attention_mask=None):
    return hidden_states(backbone, input_ids, torch.ones_like(input_ids) if attention_mask is None else attention_mask)


@pytest.mark.parametrize("key", FULL_LAYERS)
def test_set_attention(tiny_backbone, key):
    backbone, _ = setup(tiny_backbone, key)
    assert full_attention_layers(backbone) == FULL_LAYERS[key] and get_attention(backbone) == "causal"
    assert set_attention(backbone, "noncausal") == FULL_LAYERS[key] and get_attention(backbone) == "noncausal"
    layers = decoder_layers(text_model(backbone))
    others = [layer.self_attn for i, layer in enumerate(layers) if hasattr(layer, "self_attn") and i not in FULL_LAYERS[key]]
    assert all(attn.is_causal for attn in others)
    set_attention(backbone, "causal")
    assert get_attention(backbone) == "causal"


def test_set_attention_errors(tiny_backbone):
    backbone, _ = setup(tiny_backbone, "qwen35")
    with pytest.raises(ValueError, match="'causal' or 'noncausal'"):
        set_attention(backbone, "bidirectional")
    linear_only = load_backbone(ModelConfig(name=str(tiny_backbone("qwen35", layers=3)), device="cpu"))
    assert full_attention_layers(linear_only) == [] and set_attention(linear_only, "causal") == []
    with pytest.raises(ValueError, match="no full-attention layer"):
        set_attention(linear_only, "noncausal")


def test_get_attention_mixed(tiny_backbone):
    backbone, _ = setup(tiny_backbone, "qwen3")
    decoder_layers(text_model(backbone))[0].self_attn.is_causal = False
    with pytest.raises(ValueError, match="disagree"):
        get_attention(backbone)


@pytest.mark.parametrize("key", FULL_LAYERS)
def test_causal_is_the_plain_forward(tiny_backbone, key):
    backbone, tok = setup(tiny_backbone, key)
    input_ids, attention_mask = encode(tok, TEXTS)
    with torch.no_grad():
        plain = text_model(backbone)(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    assert torch.equal(run(backbone, input_ids, attention_mask), plain)


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
@pytest.mark.parametrize("key", FULL_LAYERS)
def test_noncausal_reads_ahead(tiny_backbone, key, implementation):
    input_ids = encode(setup(tiny_backbone, key)[1], TEXTS[:1])[0]
    changed = input_ids.clone()
    changed[0, -1] = changed[0, 1]
    for attention in ("causal", "noncausal"):
        backbone, _ = setup(tiny_backbone, key, attention, implementation)
        before, after = run(backbone, input_ids), run(backbone, changed)
        assert torch.equal(before[0, :-1], after[0, :-1]) == (attention == "causal")


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
@pytest.mark.parametrize("attention", ["causal", "noncausal"])
@pytest.mark.parametrize("key", FULL_LAYERS)
def test_padding_is_invisible(tiny_backbone, key, attention, implementation):
    backbone, tok = setup(tiny_backbone, key, attention, implementation)
    input_ids, attention_mask = encode(tok, TEXTS)
    batched = run(backbone, input_ids, attention_mask)
    for i, text in enumerate(TEXTS):
        alone = run(backbone, encode(tok, [text])[0])[0]
        torch.testing.assert_close(batched[i, :len(alone)], alone)


def test_recurrent_layers_stay_left_to_right(tiny_backbone):
    backbone, tok = setup(tiny_backbone, "qwen35", "noncausal")
    input_ids = encode(tok, TEXTS[:1])[0]
    changed = input_ids.clone()
    changed[0, -1] = changed[0, 1]
    outputs = []
    hook = decoder_layers(text_model(backbone))[2].register_forward_hook(
        lambda module, args, output: outputs.append(output[0] if isinstance(output, tuple) else output))
    run(backbone, input_ids), run(backbone, changed)
    hook.remove()
    assert torch.equal(outputs[0][0, :-1], outputs[1][0, :-1])


def test_decoder_embeds_the_ids(tiny_backbone, monkeypatch):
    # Gemma 4 adds per-layer embeddings of the token ids; from embeddings alone it would have to search the vocabulary.
    backbone, tok = setup(tiny_backbone, "gemma4", "noncausal")
    model = text_model(backbone)
    assert model.config.num_kv_shared_layers == 1 and model.config.hidden_size_per_layer_input == 8
    seen = []
    lookup = model.get_per_layer_inputs
    monkeypatch.setattr(model, "get_per_layer_inputs", lambda ids, embeds=None: seen.append(ids) or lookup(ids, embeds))
    input_ids, attention_mask = encode(tok, TEXTS)
    run(backbone, input_ids, attention_mask)
    assert len(seen) == 1 and torch.equal(seen[0], input_ids)


def test_unsupported_layer_type():
    model = SimpleNamespace(config=SimpleNamespace(layer_types=["chunked_attention"]))
    with pytest.raises(ValueError, match="chunked_attention"):
        noncausal_masks(model, torch.zeros(1, 3, 8), torch.ones(1, 3, dtype=torch.long))


@pytest.mark.parametrize("key", ["qwen3", "qwen35", "lfm3", "lfm2"])
def test_matches_legacy(tiny_backbone, key):
    model = legacy("model")
    backbone, tok = setup(tiny_backbone, key, "noncausal")
    input_ids, attention_mask = encode(tok, TEXTS)
    old_backbone, _ = setup(tiny_backbone, key)
    assert model.set_attention(old_backbone, "noncausal") == len(FULL_LAYERS[key])
    tm = model.text_model_of(old_backbone)
    with torch.no_grad():
        embeds = tm.embed_tokens(input_ids)
        old = tm(inputs_embeds=embeds, attention_mask=model.noncausal_masks(tm, embeds, attention_mask),
                 use_cache=False).last_hidden_state
    assert torch.equal(run(backbone, input_ids, attention_mask), old)
