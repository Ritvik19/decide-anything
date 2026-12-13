import pytest
import torch
import torch.nn as nn

from conftest import TOKENIZERS
from decide_anything.backbones.loading import (backbone_class, decoder_layers, final_norm, hidden_size, hub_kwargs,
                                               load_backbone, load_tokenizer, text_model)
from decide_anything.config import ModelConfig

FAMILIES = {
    # key: (model class, decoder class, final norm attribute)
    "qwen3": ("Qwen3ForCausalLM", "Qwen3Model", "norm"),
    "qwen35": ("Qwen3_5ForCausalLM", "Qwen3_5TextModel", "norm"),
    "lfm3": ("Lfm3ForCausalLM", "Lfm3Model", "embedding_norm"),
    "lfm2": ("Lfm2ForCausalLM", "Lfm2Model", "embedding_norm"),
    "smollm2": ("LlamaForCausalLM", "LlamaModel", "norm"),
    "gemma4": ("Gemma4ForConditionalGeneration", "Gemma4TextModel", "norm"),
    "ministral3": ("Mistral3ForConditionalGeneration", "Ministral3Model", "norm"),
}
MULTIMODAL = {"gemma4": ("vision_tower", "audio_tower"), "ministral3": ("vision_tower",)}


def load(folder, **settings):
    return load_backbone(ModelConfig(name=str(folder), device=settings.pop("device", "cpu"), **settings))


def padded_batch(tok):
    texts = ["Is the invoice overdue? Answer:", "Which team handles a refund for a damaged parcel? Answer:"]
    encoded = tok(texts, padding=True, padding_side="right", return_tensors="pt")
    return encoded.input_ids, encoded.attention_mask


def test_hub_kwargs():
    config = ModelConfig(name="org/model", revision="abc123", trust_remote_code=True)
    assert hub_kwargs(config) == {"revision": "abc123", "trust_remote_code": True}
    assert hub_kwargs(ModelConfig(name="org/model")) == {"revision": None, "trust_remote_code": False}


def test_load_tokenizer(tiny_backbone):
    tok = load_tokenizer(ModelConfig(name=str(tiny_backbone("qwen3"))))
    assert tok("Answer:").input_ids == load_tokenizer(ModelConfig(name=TOKENIZERS["qwen3"][0]))("Answer:").input_ids


@pytest.mark.parametrize("key", FAMILIES)
def test_load_backbone(tiny_backbone, key):
    causal_lm, decoder, norm = FAMILIES[key]
    backbone = load(tiny_backbone(key))
    assert type(backbone).__name__ == causal_lm and type(text_model(backbone)).__name__ == decoder
    assert not backbone.training and backbone.config.use_cache is False
    assert {p.device.type for p in backbone.parameters()} == {"cpu"}
    assert {p.dtype for p in backbone.parameters()} == {torch.float32}
    assert hidden_size(backbone) == 64 and len(decoder_layers(text_model(backbone))) == 6
    assert final_norm(text_model(backbone)) is getattr(text_model(backbone), norm)
    towers = {name.split(".")[1] for name in backbone.state_dict() if name.split(".")[1].endswith("_tower")}
    assert towers == set(MULTIMODAL.get(key, ()))
    assert not any("visual" in name for name in backbone.state_dict())


@pytest.mark.parametrize(("key", "auto"), [("qwen3", "AutoModelForCausalLM"), ("qwen35", "AutoModelForCausalLM"),
                                           ("gemma4", "AutoModelForCausalLM"),
                                           ("ministral3", "AutoModelForImageTextToText")])
def test_backbone_class(tiny_backbone, key, auto):
    assert backbone_class(ModelConfig(name=str(tiny_backbone(key)))).__name__ == auto


@pytest.mark.parametrize("key", FAMILIES)
def test_text_model_is_what_the_lm_head_reads(tiny_backbone, key):
    backbone = load(tiny_backbone(key))
    input_ids, attention_mask = padded_batch(load_tokenizer(ModelConfig(name=str(tiny_backbone(key)))))
    with torch.no_grad():
        hidden = text_model(backbone)(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        logits = backbone(input_ids=input_ids, attention_mask=attention_mask).logits
        expected = backbone.lm_head(hidden)
    assert hidden.shape == (*input_ids.shape, 64)
    cap = getattr(text_model(backbone).config, "final_logit_softcapping", None)
    if cap is not None:
        expected = cap * torch.tanh(expected / cap)
    real = attention_mask.bool()
    torch.testing.assert_close(expected[real], logits[real])


def test_dtype(tiny_backbone):
    backbone = load(tiny_backbone("qwen3"), dtype="bf16")
    assert {p.dtype for p in backbone.parameters()} == {torch.bfloat16}


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_device(tiny_backbone):
    backbone = load(tiny_backbone("qwen3"), device="mps")
    assert {p.device.type for p in backbone.parameters()} == {"mps"}


def test_text_model_through_peft(tiny_backbone):
    from peft import LoraConfig, get_peft_model

    backbone = load(tiny_backbone("qwen3"))
    decoder = text_model(backbone)
    wrapped = get_peft_model(backbone, LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))
    assert text_model(wrapped) is decoder and hidden_size(wrapped) == 64


def test_final_norm_missing():
    with pytest.raises(ValueError, match="no final norm"):
        final_norm(nn.Module())
    with pytest.raises(ValueError, match="no `layers` list"):
        decoder_layers(nn.Module())
