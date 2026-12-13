from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from conftest import tokenizer
from decide_anything.backbones.attention import hidden_states
from decide_anything.backbones.loading import load_backbone
from decide_anything.config import HeadConfig, ModelConfig
from decide_anything.data.batching import collate, pad_token_id
from decide_anything.data.encoding import PromptEncoder
from decide_anything.data.items import build_items
from decide_anything.heads import PAD_LOGIT, DecisionHead, HeadInputs, build_head, head_class, pad_scores, register_head
from decide_anything.heads.base import HEADS, head_settings
from decide_anything.heads.pooling import pool
from test_items import row

BACKBONE = SimpleNamespace(get_decoder=lambda: SimpleNamespace(config=SimpleNamespace(hidden_size=16)))


class DotHead(DecisionHead):
    """Projects questions and options, and scores each option by its dot product with its question."""

    def __init__(self, hidden_size, *, width=8, scale=1.0, pool="last"):
        super().__init__()
        self.projection = nn.Linear(hidden_size, width, bias=False)
        self.scale, self.pool = scale, pool

    def forward(self, inputs):
        pooled = pool(inputs.hidden, inputs.seqs, inputs.reads, inputs.spans, inputs.qspans, self.pool,
                      self.projection)
        questions = pooled.questions.repeat_interleave(torch.tensor(pooled.counts), dim=0)
        return pad_scores(self.scale * (questions * pooled.options).sum(-1), pooled.counts)


@pytest.fixture
def dot():
    register_head("dot")(DotHead)
    yield DotHead
    HEADS.pop("dot")


def test_registry(dot):
    assert head_class("dot") is dot and dot.kind == "dot"
    assert head_settings(dot) == {"width": 8, "scale": 1.0, "pool": "last"}
    with pytest.raises(ValueError, match="already registered"):
        register_head("dot")(DotHead)
    with pytest.raises(ValueError, match="must subclass DecisionHead"):
        register_head("plain")(nn.Linear)
    with pytest.raises(ValueError, match="unknown head 'nope'; registered: .*dot"):
        head_class("nope")


def test_build_head(dot):
    head = build_head(HeadConfig("dot", {"scale": 2.0}), BACKBONE, seed=1)
    assert isinstance(head, DotHead) and head.scale == 2.0 and head.projection.in_features == 16
    assert head.config == HeadConfig("dot", {"width": 8, "scale": 2.0, "pool": "last"})
    assert {p.dtype for p in head.parameters()} == {torch.float32}
    with pytest.raises(ValueError, match="no setting depth; its settings: width, scale, pool"):
        build_head(HeadConfig("dot", {"depth": 2}), BACKBONE)


def test_required_settings():
    @register_head("needs")
    class Needs(DecisionHead):
        def __init__(self, hidden_size, *, temperature):
            super().__init__()
            self.temperature = temperature

    try:
        with pytest.raises(ValueError, match="needs the setting temperature"):
            build_head(HeadConfig("needs", {}), BACKBONE)
        assert build_head(HeadConfig("needs", {"temperature": 2}), BACKBONE).config.args == {"temperature": 2}
    finally:
        HEADS.pop("needs")


def test_seeded_init(dot):
    first = build_head(HeadConfig("dot"), BACKBONE, seed=1).projection.weight
    assert torch.equal(first, build_head(HeadConfig("dot"), BACKBONE, seed=1).projection.weight)
    assert not torch.equal(first, build_head(HeadConfig("dot"), BACKBONE, seed=2).projection.weight)
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    build_head(HeadConfig("dot"), BACKBONE, seed=1)
    assert torch.equal(torch.rand(3), expected)


def test_pad_scores():
    scores = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], requires_grad=True)
    padded = pad_scores(scores, [2, 3, 1])
    assert padded.tolist() == [[1, 2, PAD_LOGIT], [3, 4, 5], [6, PAD_LOGIT, PAD_LOGIT]]
    padded.sum().backward()
    assert scores.grad.tolist() == [1.0] * 6
    with pytest.raises(ValueError, match="5 scores for 6 options"):
        pad_scores(scores[:5], [2, 3, 1])


def test_base_forward_is_abstract():
    with pytest.raises(NotImplementedError):
        DecisionHead()(None)


@pytest.mark.parametrize("mode", ["last", "mean"])
def test_head_on_a_batch(tiny_backbone, dot, mode):
    backbone = load_backbone(ModelConfig(name=str(tiny_backbone("qwen3")), device="cpu"))
    tok = tokenizer("qwen3")
    items, _ = build_items([row(), {**row("r2"), "questions": {"team": row()["questions"]["team"]},
                                    "gold": {"team": "sales"}}], PromptEncoder.from_tokenizer(tok), 4096)
    batch = collate(items, pad_token_id(tok))
    head = build_head(HeadConfig("dot", {"pool": mode}), backbone, tok)
    logits = head(HeadInputs.from_batch(hidden_states(backbone, batch.input_ids, batch.attention_mask), batch))
    assert logits.shape == batch.option_mask.shape == (4, 4)
    assert (logits[~batch.option_mask] == PAD_LOGIT).all()
    probabilities = torch.softmax(logits, -1)
    torch.testing.assert_close(probabilities.sum(-1), torch.ones(4))
    assert (probabilities[~batch.option_mask] == 0).all()
    logits.sum().backward()
    assert head.projection.weight.grad is not None
