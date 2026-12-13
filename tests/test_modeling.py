import pytest
import torch

from conftest import legacy, tokenizer
from decide_anything.backbones.attention import hidden_states, set_attention
from decide_anything.backbones.loading import load_backbone
from decide_anything.backbones.lora import add_lora
from decide_anything.config import DecisionConfig, HeadConfig, LoraConfig, ModelConfig
from decide_anything.data.batching import collate, pad_token_id
from decide_anything.data.encoding import PromptEncoder
from decide_anything.data.items import build_items
from decide_anything.heads import PAD_LOGIT, CosineHead, HeadInputs, build_head
from decide_anything.modeling import DecisionModel
from test_items import row


def make(folder, key="qwen3", attention="noncausal", lora=False, head=HeadConfig(), dtype="auto"):
    backbone = load_backbone(ModelConfig(name=str(folder), device="cpu", dtype=dtype))
    set_attention(backbone, attention)
    tok = tokenizer(key)
    built = build_head(head, backbone, tok, seed=1)
    if lora:
        backbone = add_lora(backbone, LoraConfig(r=4), seed=1)
    return DecisionModel(backbone, built, tok)


def batch_for(tok):
    items, _ = build_items([row(), row("r2")], PromptEncoder.from_tokenizer(tok), 4096, joint=True)
    return collate(items, pad_token_id(tok))


def loss(logits, batch):
    return -(batch.target * torch.log_softmax(logits, -1)).sum(-1).mean()


def test_from_config(tiny_backbone):
    folder = tiny_backbone("qwen3")
    config = DecisionConfig.from_dict({"model": {"name": str(folder), "device": "cpu", "attention": "noncausal",
                                                 "lora": {"r": 4}},
                                       "head": {"kind": "cosine", "args": {"width": 32}}, "train": {"seed": 1}})
    model = DecisionModel.from_config(config)
    assert not model.training and model.attention == "noncausal" and model.device.type == "cpu"
    assert isinstance(model.head, CosineHead) and model.head.config == build_head(config.head, model.backbone).config
    assert model.tokenizer.name_or_path == str(folder)
    reference = make(folder, lora=True, head=config.head)
    assert all(torch.equal(p, reference.state_dict()[name]) for name, p in model.state_dict().items())
    batch = batch_for(model.tokenizer)
    with torch.no_grad():
        torch.testing.assert_close(model(batch), reference(batch))


@pytest.mark.parametrize("attention", ["causal", "noncausal"])
def test_forward(tiny_backbone, attention):
    model = make(tiny_backbone("qwen35"), "qwen35", attention)
    batch = batch_for(model.tokenizer)
    with torch.no_grad():
        logits = model(batch)
        expected = model.head(HeadInputs.from_batch(hidden_states(model.backbone, batch.input_ids,
                                                                  batch.attention_mask), batch))
    assert model.attention == attention and logits.dtype == torch.float32
    torch.testing.assert_close(logits, expected)
    assert logits.shape == batch.option_mask.shape and (logits[~batch.option_mask] == PAD_LOGIT).all()


@pytest.mark.parametrize("mode", ["full", "lora", "frozen"])
def test_what_trains(tiny_backbone, mode):
    model = make(tiny_backbone("lfm3"), "lfm3", lora=mode == "lora")
    model.prepare_training(freeze_backbone=mode == "frozen")
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    head = {f"head.{name}" for name, _ in model.head.named_parameters()}
    backbone = trainable - head
    assert head <= trainable
    if mode == "full":
        assert backbone and all(".layers." in n or n.endswith(("embedding_norm.weight", ".norm.weight")) for n in backbone)
        assert not any("embed_tokens" in n or "lm_head" in n for n in backbone)
    elif mode == "lora":
        assert backbone and all("lora_A" in n or "lora_B" in n for n in backbone)
    else:
        assert backbone == set()
    assert model.num_parameters(only_trainable=True) == sum(p.numel() for n, p in model.named_parameters()
                                                            if n in trainable)
    assert model.backbone.is_activation_checkpointing == (mode != "frozen")


@pytest.mark.parametrize("mode", ["full", "lora", "frozen"])
def test_gradients_reach_what_trains(tiny_backbone, mode):
    model = make(tiny_backbone("qwen3"), lora=mode == "lora")
    model.prepare_training(freeze_backbone=mode == "frozen")
    model.train()
    batch = batch_for(model.tokenizer)
    loss(model(batch), batch).backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name
        else:
            assert p.grad is None, name
    assert sum(p.grad.abs().sum() for p in model.head.parameters()) > 0


def test_gradient_checkpointing_gives_the_same_gradients(tiny_backbone):
    grads = []
    for checkpointing in (False, True):
        model = make(tiny_backbone("qwen35"), "qwen35")
        model.prepare_training(gradient_checkpointing=checkpointing)
        model.train()
        batch = batch_for(model.tokenizer)
        loss(model(batch), batch).backward()
        grads.append({n: p.grad for n, p in model.named_parameters() if p.requires_grad})
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        torch.testing.assert_close(grads[0][name], grads[1][name], rtol=1e-4, atol=1e-6)


def test_bf16_backbone_with_lora(tiny_backbone):
    model = make(tiny_backbone("qwen3"), lora=True, dtype="bf16")
    model.prepare_training()
    model.train()
    assert model.dtype == torch.bfloat16
    lora_weights = [p for n, p in model.named_parameters() if "lora_" in n]
    assert all(p.dtype == torch.float32 for p in lora_weights + list(model.head.parameters()))
    batch = batch_for(model.tokenizer)
    logits = model(batch)
    assert logits.dtype == torch.float32 and torch.isfinite(logits[batch.option_mask]).all()
    loss(logits, batch).backward()
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in lora_weights)


def test_nothing_to_train(tiny_backbone):
    model = make(tiny_backbone("qwen3"), head=HeadConfig("code_readout"))
    with pytest.raises(ValueError, match="nothing to train: the code_readout head has no parameters"):
        model.prepare_training(freeze_backbone=True)
    model = make(tiny_backbone("qwen3"), lora=True)
    with pytest.raises(ValueError, match="freeze_backbone with LoRA adapters"):
        model.prepare_training(freeze_backbone=True)
    with pytest.raises(ValueError, match="train.freeze_backbone and model.lora exclude each other"):
        DecisionConfig.from_dict({"model": {"name": "x", "lora": {}}, "train": {"freeze_backbone": True}})


def test_head_must_be_a_decision_head(tiny_backbone):
    backbone = load_backbone(ModelConfig(name=str(tiny_backbone("qwen3")), device="cpu"))
    with pytest.raises(ValueError, match="head must be a DecisionHead, got Linear"):
        DecisionModel(backbone, torch.nn.Linear(2, 2), tokenizer("qwen3"))


@pytest.mark.parametrize("attention", ["causal", "noncausal"])
def test_matches_legacy(tiny_backbone, attention):
    old = legacy("model")
    folder = tiny_backbone("qwen3")
    model = make(folder, attention=attention)
    head = old.CosineHead(64, 256)
    head.load_state_dict(model.head.state_dict())
    decision = old.DecisionModel(load_backbone(ModelConfig(name=str(folder), device="cpu")), head, attention)
    batch = batch_for(model.tokenizer)
    with torch.no_grad():
        expected = decision({"input_ids": batch.input_ids, "attention_mask": batch.attention_mask, "seqs": batch.seqs,
                             "reads": batch.reads, "spans": batch.spans, "qspans": batch.qspans})
        torch.testing.assert_close(model(batch), expected)
    model.prepare_training()
    old.prepare_training(decision)
    assert ({n for n, p in model.named_parameters() if p.requires_grad}
            == {n for n, p in decision.named_parameters() if p.requires_grad})
