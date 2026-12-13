import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from conftest import legacy_file, tokenizer
from decide_anything.backbones.attention import hidden_states, set_attention
from decide_anything.backbones.loading import load_backbone
from decide_anything.config import HeadConfig, ModelConfig
from decide_anything.data.batching import collate, pad_token_id
from decide_anything.data.encoding import PromptEncoder
from decide_anything.data.items import build_items
from decide_anything.heads import PAD_LOGIT, CandidateHead, HeadInputs, build_head
from decide_anything.heads.base import head_settings
from test_cosine import BACKBONE, inputs
from test_items import row


def test_settings():
    assert head_settings(CandidateHead) == {"width": 256, "pool": "last", "scalar_init_std": 0.01, "eps": 1e-5}
    head = build_head(HeadConfig("candidate"), BACKBONE)
    assert isinstance(head, CandidateHead) and head.config == HeadConfig("candidate", head_settings(CandidateHead))
    assert sum(p.numel() for p in head.parameters()) == 4 * 32 * 256 + 4 * 32 + 2 * 256
    for args, message in (({"pool": "max"}, "pool must be one of"), ({"width": 0}, "width must be positive")):
        with pytest.raises(ValueError, match=message):
            build_head(HeadConfig("candidate", args), BACKBONE)


@pytest.mark.parametrize("pool", ["last", "mean"])
def test_logits(pool):
    head = build_head(HeadConfig("candidate", {"width": 16, "pool": pool}), BACKBONE)
    logits = head(inputs())
    assert logits.shape == (3, 4)
    real = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    assert (logits[~real] == PAD_LOGIT).all() and logits[real].abs().max() < 100
    torch.testing.assert_close(torch.softmax(logits, -1).sum(-1), torch.ones(3))


def test_logits_follow_the_formula():
    head = build_head(HeadConfig("candidate", {"width": 16}), BACKBONE)
    data = inputs()
    logits = head(data)
    for k, (seq, read, spans) in enumerate(zip(data.seqs, data.reads, data.spans)):
        q = head.query_norm(data.hidden[seq, read])
        for j, (_, end) in enumerate(spans):
            c = head.candidate_norm(data.hidden[seq, end - 1])
            bilinear = head.key(c) @ head.query(q) / math.sqrt(16)
            mlp = head.scalar.weight[0] @ F.gelu(head.candidate_mlp(c) + head.query_mlp(q))
            torch.testing.assert_close(logits[k, j], bilinear + mlp, rtol=1e-5, atol=1e-5)


def test_mlp_starts_small():
    data = inputs()
    head = build_head(HeadConfig("candidate", {"width": 16}), BACKBONE)
    zero = build_head(HeadConfig("candidate", {"width": 16, "scalar_init_std": 0.0}), BACKBONE)
    assert (zero.scalar.weight == 0).all()
    gap = (head(data) - zero(data))[head(data) > PAD_LOGIT]
    assert 0 < gap.abs().max() < 0.1
    zero(data)[zero(data) > PAD_LOGIT].sum().backward()
    assert zero.scalar.weight.grad.abs().sum() > 0
    assert (zero.candidate_mlp.weight.grad == 0).all() and (zero.query_mlp.weight.grad == 0).all()


def test_option_order_is_irrelevant():
    head = build_head(HeadConfig("candidate", {"width": 16}), BACKBONE)
    data = inputs()
    order = [2, 0, 3, 1]
    shuffled = HeadInputs(data.hidden, data.seqs, data.reads, [data.spans[0], [data.spans[1][i] for i in order],
                                                                data.spans[2]], data.qspans)
    torch.testing.assert_close(head(shuffled)[1], head(data)[1][order])


def test_gradients_reach_every_parameter():
    head = build_head(HeadConfig("candidate", {"width": 16}), BACKBONE)
    data = inputs()
    data.hidden.requires_grad_(True)
    target = torch.tensor([[0, 1, 0, 0], [0.25, 0.25, 0.25, 0.25], [1, 0, 0, 0]])
    (-(target * torch.log_softmax(head(data), -1)).sum(-1).mean()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())
    assert data.hidden.grad.abs().sum() > 0


def test_on_a_batch(tiny_backbone):
    backbone = load_backbone(ModelConfig(name=str(tiny_backbone("qwen35")), device="cpu"))
    set_attention(backbone, "noncausal")
    tok = tokenizer("qwen35")
    items, _ = build_items([row(), row("r2")], PromptEncoder.from_tokenizer(tok), 4096, joint=True)
    batch = collate(items, pad_token_id(tok))
    head = build_head(HeadConfig("candidate", {"width": 32, "pool": "mean"}), backbone, tok, seed=1)
    logits = head(HeadInputs.from_batch(hidden_states(backbone, batch.input_ids, batch.attention_mask), batch))
    assert logits.shape == batch.option_mask.shape == (6, 4)
    assert (logits[~batch.option_mask] == PAD_LOGIT).all()


def test_matches_paper_code():
    original = legacy_file("paper/code/decision_model/candidate_head.py")
    torch.manual_seed(7)
    old = original.CandidateHead(32, head_dim=16)
    head = build_head(HeadConfig("candidate", {"width": 16}), BACKBONE, seed=7)
    assert head.state_dict().keys() == old.state_dict().keys()
    assert all(torch.equal(p, old.state_dict()[name]) for name, p in head.state_dict().items())
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.1 * torch.randn_like(p))
    old.load_state_dict(head.state_dict())
    data = inputs()
    records = [SimpleNamespace(questions=[SimpleNamespace(read_position=read, option_spans=spans)
                                          for seq_, read, spans in zip(data.seqs, data.reads, data.spans) if seq_ == seq])
               for seq in range(len(data.hidden))]
    torch.testing.assert_close(head(data), old(data.hidden, None, None, records))
