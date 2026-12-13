from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from conftest import legacy, tokenizer
from decide_anything.backbones.attention import get_attention, hidden_states, set_attention
from decide_anything.backbones.loading import decoder_layers, load_backbone, text_model
from decide_anything.backbones.lora import add_lora, default_targets, is_lora, lora_modules, merge_lora
from decide_anything.config import LoraConfig, ModelConfig

QWEN = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
ADAPTED = {
    "qwen3": QWEN,
    "qwen35": QWEN | {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"},
    "lfm3": {"q_proj", "k_proj", "v_proj", "o_proj", "g_proj", "in_proj", "out_proj", "w1", "w2", "w3"},
    "lfm2": {"q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"},
    "smollm2": QWEN,
    "gemma4": QWEN | {"per_layer_input_gate", "per_layer_projection"},
    "ministral3": QWEN,
}


def load(tiny_backbone, key="qwen3", **settings):
    config = ModelConfig(name=str(tiny_backbone(key)), device="cpu", **settings)
    return load_backbone(config), tokenizer(key)


def batch(tok):
    encoded = tok(["The parcel arrived damaged. Answer:", "All good! Answer:"], padding=True, padding_side="right",
                  return_tensors="pt")
    return encoded.input_ids, encoded.attention_mask


@torch.no_grad()
def run(backbone, tok):
    return hidden_states(backbone, *batch(tok))


def pairs(backbone):
    return {name: p for name, p in backbone.named_parameters() if "lora_" in name}


@pytest.mark.parametrize("key", ADAPTED)
def test_default_targets(tiny_backbone, key):
    backbone, _ = load(tiny_backbone, key)
    linear = [name for name, m in decoder_layers(text_model(backbone)).named_modules() if isinstance(m, nn.Linear)]
    adapted = add_lora(backbone, LoraConfig(), seed=0)
    names = lora_modules(adapted)
    assert {name.rsplit(".", 1)[-1] for name in names} == ADAPTED[key]
    assert len(names) == len(linear) and all(".layers." in name for name in names)
    assert not any("tower" in name for name in names)
    assert "lm_head" not in default_targets(adapted.get_base_model())


@pytest.mark.parametrize(("key", "path"), [("qwen3", r"model\.layers"), ("gemma4", r"model\.language_model\.layers"),
                                           ("ministral3", r"model\.language_model\.layers")])
def test_default_targets_are_anchored_at_the_decoder(tiny_backbone, key, path):
    backbone, _ = load(tiny_backbone, key)
    assert default_targets(backbone).startswith(path + r"\.\d+\.")


@pytest.mark.parametrize("attention", ["causal", "noncausal"])
@pytest.mark.parametrize("key", ADAPTED)
def test_starts_as_the_base(tiny_backbone, key, attention):
    backbone, tok = load(tiny_backbone, key)
    set_attention(backbone, attention)
    base = run(backbone, tok)
    adapted = add_lora(backbone, LoraConfig(r=4, alpha=8), seed=0)
    assert get_attention(adapted) == attention
    assert all((p == 0).all() for name, p in pairs(adapted).items() if "lora_B" in name)
    assert all(p.abs().sum() > 0 for name, p in pairs(adapted).items() if "lora_A" in name)
    assert torch.equal(run(adapted, tok), base)


def test_only_pairs_train_in_float32(tiny_backbone):
    backbone, _ = load(tiny_backbone, "qwen35", dtype="bf16")
    adapted = add_lora(backbone, LoraConfig(r=4), seed=0)
    trainable = {name: p for name, p in adapted.named_parameters() if p.requires_grad}
    assert trainable.keys() == pairs(adapted).keys()
    assert {p.dtype for p in trainable.values()} == {torch.float32}
    assert {p.dtype for name, p in adapted.named_parameters() if "lora_" not in name} == {torch.bfloat16}
    shapes = {name.split(".")[-3]: p.shape for name, p in trainable.items() if ".layers.3.self_attn.q_proj." in name}
    q_proj = text_model(adapted).layers[3].self_attn.q_proj.base_layer
    assert shapes == {"lora_A": (4, q_proj.in_features), "lora_B": (q_proj.out_features, 4)}


def test_seeded(tiny_backbone):
    def init(seed):
        return {name: p.detach().clone() for name, p in pairs(add_lora(load(tiny_backbone)[0], LoraConfig(), seed)).items()}

    first = init(1)
    assert all(torch.equal(first[name], p) for name, p in init(1).items())
    assert not torch.equal(first["base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"],
                           init(2)["base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"])
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    init(1)
    assert torch.equal(torch.rand(3), expected)


def test_custom_targets(tiny_backbone):
    adapted = add_lora(load(tiny_backbone)[0], LoraConfig(targets=r".*\.self_attn\.(q_proj|v_proj)"), seed=0)
    assert {name.rsplit(".", 1)[-1] for name in lora_modules(adapted)} == {"q_proj", "v_proj"}
    with pytest.raises(ValueError):
        add_lora(load(tiny_backbone)[0], LoraConfig(targets=r".*\.no_such_proj"), seed=0)


def test_errors(tiny_backbone):
    backbone, _ = load(tiny_backbone)
    assert not is_lora(backbone) and lora_modules(backbone) == []
    with pytest.raises(ValueError, match="no LoRA adapters"):
        merge_lora(backbone)
    adapted = add_lora(backbone, LoraConfig(), seed=0)
    assert is_lora(adapted)
    with pytest.raises(ValueError, match="already has LoRA"):
        add_lora(adapted, LoraConfig(), seed=0)
    decoder = nn.Module()
    decoder.layers = nn.ModuleList([nn.LayerNorm(4)])
    without_linear = nn.ModuleDict({"model": decoder})
    without_linear.get_decoder = lambda: decoder
    with pytest.raises(ValueError, match="no linear layers"):
        default_targets(without_linear)


@pytest.mark.parametrize("key", ["qwen3", "qwen35", "lfm3"])
def test_merge(tiny_backbone, key):
    backbone, tok = load(tiny_backbone, key)
    set_attention(backbone, "noncausal")
    adapted = add_lora(backbone, LoraConfig(r=4, alpha=8), seed=0)
    with torch.no_grad():
        for name, p in pairs(adapted).items():
            if "lora_B" in name:
                p.normal_(std=0.05)
    trained, base = run(adapted, tok), run(load(tiny_backbone, key)[0], tok)
    assert not torch.allclose(trained, base)
    merged = merge_lora(adapted)
    assert not is_lora(merged) and type(merged).__name__ == type(backbone).__name__
    assert not any("lora_" in name for name in merged.state_dict()) and get_attention(merged) == "noncausal"
    torch.testing.assert_close(run(merged, tok), trained, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("key", ["qwen3", "qwen35", "smollm2"])
def test_matches_legacy(tiny_backbone, key):
    model = legacy("model")
    ours = add_lora(load(tiny_backbone, key)[0], LoraConfig(r=8, alpha=16), seed=3)
    old = model.add_lora(load(tiny_backbone, key)[0], SimpleNamespace(r=8, alpha=16, targets=None), 3)
    assert lora_modules(ours) == lora_modules(old)
    old_pairs = pairs(old)
    assert old_pairs.keys() == pairs(ours).keys()
    assert all(torch.equal(p, old_pairs[name]) for name, p in pairs(ours).items())
