import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from conftest import legacy, tokenizer
from decide_anything.backbones.attention import hidden_states, set_attention
from decide_anything.backbones.loading import load_backbone
from decide_anything.config import HeadConfig, ModelConfig
from decide_anything.data.batching import collate, pad_token_id
from decide_anything.data.encoding import PromptEncoder
from decide_anything.data.items import build_items
from decide_anything.heads import PAD_LOGIT, CosineHead, HeadInputs, build_head
from decide_anything.heads.base import head_settings
from test_items import row

BACKBONE = SimpleNamespace(get_decoder=lambda: SimpleNamespace(config=SimpleNamespace(hidden_size=32)))


def inputs(seed=0):
    """Random hidden states for 3 questions over 2 sequences, with 2, 4 and 3 options."""
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(2, 30, 32, generator=generator)
    spans = [[(5, 8), (8, 10)], [(12, 14), (14, 17), (17, 19), (19, 22)], [(4, 6), (6, 9), (9, 12)]]
    return HeadInputs(hidden, seqs=[0, 0, 1], reads=[28, 29, 25], spans=spans, qspans=[(0, 4), (10, 12), (0, 3)])


def test_settings():
    assert head_settings(CosineHead) == {"width": 256, "pool": "last", "init_scale": 10.0, "max_scale": 100.0,
                                         "eps": 1e-6}
    head = build_head(HeadConfig(), BACKBONE)
    assert isinstance(head, CosineHead) and head.config == HeadConfig("cosine", head_settings(CosineHead))
    assert sum(p.numel() for p in head.parameters()) == 2 * 32 * 256 + 32 + 2 * 256 + 1
    for args, message in (({"pool": "max"}, "pool must be one of"), ({"width": 0}, "width must be positive"),
                          ({"init_scale": 200.0}, "init_scale <= max_scale")):
        with pytest.raises(ValueError, match=message):
            build_head(HeadConfig("cosine", args), BACKBONE)


@pytest.mark.parametrize("pool", ["last", "mean"])
def test_logits(pool):
    head = build_head(HeadConfig("cosine", {"width": 16, "pool": pool}), BACKBONE)
    logits = head(inputs())
    assert logits.shape == (3, 4)
    real = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    assert (logits[~real] == PAD_LOGIT).all() and (logits[real].abs() <= head.scale + 1e-4).all()
    torch.testing.assert_close(torch.softmax(logits, -1).sum(-1), torch.ones(3))


def test_logits_are_scaled_cosines():
    head = build_head(HeadConfig("cosine", {"width": 16}), BACKBONE)
    data = inputs()
    logits = head(data)
    hidden = head.hidden_norm(data.hidden)
    for k, (seq, read, spans) in enumerate(zip(data.seqs, data.reads, data.spans)):
        question = head.question_projection(hidden[seq, read])
        for j, (_, end) in enumerate(spans):
            option = head.option_projection(hidden[seq, end - 1])
            cosine = F.cosine_similarity(question, option, dim=0, eps=0)
            torch.testing.assert_close(logits[k, j], 10 * cosine, rtol=1e-4, atol=1e-4)


def test_scale_is_capped():
    head = build_head(HeadConfig("cosine", {"width": 16, "max_scale": 50.0}), BACKBONE)
    assert head.scale.item() == pytest.approx(10.0)
    with torch.no_grad():
        head.logit_scale.fill_(math.log(1000.0))
    assert head.scale.item() == pytest.approx(50.0)
    logits = head(inputs())
    assert logits[logits > PAD_LOGIT].abs().max() <= 50.0 + 1e-3
    logits[logits > PAD_LOGIT].sum().backward()
    assert head.logit_scale.grad.item() == 0.0


def test_option_order_is_irrelevant():
    head = build_head(HeadConfig("cosine", {"width": 16}), BACKBONE)
    data = inputs()
    order = [2, 0, 3, 1]
    shuffled = HeadInputs(data.hidden, data.seqs, data.reads, [data.spans[0], [data.spans[1][i] for i in order],
                                                                data.spans[2]], data.qspans)
    torch.testing.assert_close(head(shuffled)[1], head(data)[1][order])


def test_gradients_reach_every_parameter():
    head = build_head(HeadConfig("cosine", {"width": 16}), BACKBONE)
    data = inputs()
    data.hidden.requires_grad_(True)
    logits = head(data)
    target = torch.tensor([[0, 1, 0, 0], [0.25, 0.25, 0.25, 0.25], [1, 0, 0, 0]])
    loss = -(target * torch.log_softmax(logits, -1)).sum(-1).mean()
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())
    assert data.hidden.grad.abs().sum() > 0


def test_on_a_batch(tiny_backbone):
    backbone = load_backbone(ModelConfig(name=str(tiny_backbone("lfm3")), device="cpu"))
    set_attention(backbone, "noncausal")
    tok = tokenizer("lfm3")
    items, _ = build_items([row(), row("r2")], PromptEncoder.from_tokenizer(tok), 4096, joint=True)
    batch = collate(items, pad_token_id(tok))
    head = build_head(HeadConfig("cosine", {"width": 32}), backbone, tok, seed=1)
    logits = head(HeadInputs.from_batch(hidden_states(backbone, batch.input_ids, batch.attention_mask), batch))
    assert logits.shape == batch.option_mask.shape == (6, 4)
    assert (logits[~batch.option_mask] == PAD_LOGIT).all()


@pytest.mark.parametrize("pool", ["last", "mean"])
def test_matches_legacy(pool):
    model = legacy("model")
    torch.manual_seed(7)
    old = model.CosineHead(32, width=16, pool=pool)
    head = build_head(HeadConfig("cosine", {"width": 16, "pool": pool}), BACKBONE, seed=7)
    assert all(torch.equal(p, old.state_dict()[name]) for name, p in head.state_dict().items())
    assert head.state_dict().keys() == old.state_dict().keys()
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.1 * torch.randn_like(p))
    old.load_state_dict(head.state_dict())
    data = inputs()
    torch.testing.assert_close(head(data), old(data.hidden, data.seqs, data.reads, data.spans, data.qspans))
