import pytest
import torch

from conftest import tokenizer
from decide_anything.backbones.attention import hidden_states
from decide_anything.backbones.loading import load_backbone
from decide_anything.config import ModelConfig
from decide_anything.data.batching import collate, pad_token_id
from decide_anything.data.encoding import PromptEncoder
from decide_anything.data.items import build_items
from decide_anything.heads.base import HeadInputs
from decide_anything.heads.pooling import last_token, pool, span_mean
from test_items import row


def hand_made():
    """hidden[b, t, h] = 100 b + t + h / 10: every vector says where it came from."""
    b, t, h = torch.meshgrid(torch.arange(2.0), torch.arange(6.0), torch.arange(3.0), indexing="ij")
    return 100 * b + t + h / 10


def test_last_token():
    vectors = last_token(hand_made(), seqs=[1, 0], positions=[3, 0])
    torch.testing.assert_close(vectors, torch.tensor([[103.0, 103.1, 103.2], [0.0, 0.1, 0.2]]))


def test_span_mean():
    vectors = span_mean(hand_made(), seqs=[0, 1, 1], spans=[(2, 5), (0, 1), (4, 6)])
    assert vectors[:, 0].tolist() == pytest.approx([3.0, 100.0, 104.5])
    squared = span_mean(hand_made(), seqs=[0], spans=[(2, 5)], transform=torch.square)
    assert squared[0, 0].item() == pytest.approx((4 + 9 + 16) / 3)
    with pytest.raises(ValueError, match="at least one token"):
        span_mean(hand_made(), seqs=[0], spans=[(3, 3)])
    with pytest.raises(ValueError, match="same length"):
        span_mean(hand_made(), seqs=[0, 1], spans=[(0, 2)])


def test_pool_hand_made():
    hidden = hand_made()
    spans = [[(1, 2), (2, 4)], [(0, 1), (1, 3), (3, 5)]]
    last = pool(hidden, seqs=[0, 1], reads=[5, 5], spans=spans, qspans=[(0, 1), (0, 5)])
    assert last.counts == [2, 3]
    assert last.questions[:, 0].tolist() == [5.0, 105.0]
    assert last.options[:, 0].tolist() == [1.0, 3.0, 100.0, 102.0, 104.0]
    mean = pool(hidden, seqs=[0, 1], reads=[5, 5], spans=spans, qspans=[(0, 1), (0, 5)], mode="mean")
    assert mean.questions[:, 0].tolist() == [0.0, 102.0]
    assert mean.options[:, 0].tolist() == [1.0, 2.5, 100.0, 101.5, 103.5]
    with pytest.raises(ValueError, match="pool must be one of"):
        pool(hidden, [0], [5], [[(1, 2)]], [(0, 1)], mode="max")


@pytest.mark.parametrize("mode", ["last", "mean"])
def test_pool_matches_a_loop(mode):
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(3, 20, 8, generator=generator, dtype=torch.bfloat16)
    seqs, reads = [0, 2, 2, 1], [19, 9, 18, 12]
    spans = [[(2, 5), (5, 9)], [(1, 3), (3, 4), (4, 8)], [(11, 14), (14, 17)], [(6, 7), (7, 11)]]
    qspans = [(0, 2), (0, 1), (10, 11), (2, 6)]
    norm = torch.nn.RMSNorm(8)
    pooled = pool(hidden, seqs, reads, spans, qspans, mode, transform=norm)

    def read(seq, start, end):
        return norm(hidden[seq, start:end].float()).mean(0)

    if mode == "last":
        questions = [read(s, r, r + 1) for s, r in zip(seqs, reads)]
        options = [read(s, end - 1, end) for s, question in zip(seqs, spans) for _, end in question]
    else:
        questions = [read(s, *q) for s, q in zip(seqs, qspans)]
        options = [read(s, *span) for s, question in zip(seqs, spans) for span in question]
    assert pooled.questions.dtype == pooled.options.dtype == torch.float32
    torch.testing.assert_close(pooled.questions, torch.stack(questions))
    torch.testing.assert_close(pooled.options, torch.stack(options))


@pytest.mark.parametrize("mode", ["last", "mean"])
def test_pool_gradients(mode):
    hidden = torch.randn(2, 6, 4, requires_grad=True)
    pooled = pool(hidden, [0, 1], [5, 4], [[(0, 2), (2, 4)], [(1, 3)]], [(0, 1), (0, 4)], mode)
    (pooled.questions.sum() + pooled.options.sum()).backward()
    read = hidden.grad.abs().sum(-1) > 0
    expected = {"last": [[1, 3, 5], [2, 4]], "mean": [[0, 1, 2, 3], [0, 1, 2, 3]]}[mode]
    assert [torch.nonzero(read[b]).flatten().tolist() for b in range(2)] == expected


def test_pool_on_a_batch(tiny_backbone):
    backbone = load_backbone(ModelConfig(name=str(tiny_backbone("qwen3")), device="cpu"))
    tok = tokenizer("qwen3")
    items, _ = build_items([row()], PromptEncoder.from_tokenizer(tok), 4096, joint=True)
    batch = collate(items, pad_token_id(tok))
    with torch.no_grad():
        inputs = HeadInputs.from_batch(hidden_states(backbone, batch.input_ids, batch.attention_mask), batch)
    pooled = pool(inputs.hidden, inputs.seqs, inputs.reads, inputs.spans, inputs.qspans)
    assert inputs.counts == pooled.counts == [2, 4, 3]
    assert pooled.questions.shape == (3, 64) and pooled.options.shape == (9, 64)
    assert all(tok.decode(batch.input_ids[0, r]) == ":" for r in inputs.reads)
    torch.testing.assert_close(pooled.questions[1], inputs.hidden[0, inputs.reads[1]])
