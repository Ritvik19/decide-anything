import pytest
import torch

from conftest import tokenizer
from decide_anything.backbones.attention import hidden_states
from decide_anything.backbones.loading import load_backbone
from decide_anything.config import HeadConfig, ModelConfig
from decide_anything.data.batching import collate, pad_token_id
from decide_anything.data.encoding import MAX_OPTIONS, PromptEncoder
from decide_anything.data.items import build_items
from decide_anything.heads import PAD_LOGIT, CodeReadoutHead, HeadInputs, build_head
from decide_anything.heads.base import head_settings
from decide_anything.heads.code_readout import code_token_ids
from test_items import row


def setup(tiny_backbone, key="qwen3", **settings):
    backbone = load_backbone(ModelConfig(name=str(tiny_backbone(key)), device="cpu", **settings))
    tok = tokenizer(key)
    items, _ = build_items([row(), row("r2")], PromptEncoder.from_tokenizer(tok), 4096, joint=True)
    return backbone, tok, collate(items, pad_token_id(tok))


def run(head, backbone, batch):
    return head(HeadInputs.from_batch(hidden_states(backbone, batch.input_ids, batch.attention_mask), batch))


def test_code_token_ids():
    tok = tokenizer("qwen3")
    ids, codes = code_token_ids(tok), PromptEncoder.from_tokenizer(tok).codes
    assert len(ids) == len(set(ids)) == MAX_OPTIONS
    assert [tok.decode([i]) for i in ids] == [" " + code for code in codes]


@pytest.mark.parametrize("key", ["qwen3", "lfm3", "smollm2", "gemma4", "ministral3"])
def test_zero_shot_readout_is_the_lms_own_logits(tiny_backbone, key):
    backbone, tok, batch = setup(tiny_backbone, key)
    head = build_head(HeadConfig("code_readout"), backbone, tok)
    with torch.no_grad():
        logits = run(head, backbone, batch)
        lm_logits = backbone(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
    ids = code_token_ids(tok)
    for k, (seq, read, spans) in enumerate(zip(batch.seqs, batch.reads, batch.spans)):
        torch.testing.assert_close(logits[k, :len(spans)], lm_logits[seq, read, ids[:len(spans)]])
    assert (logits[~batch.option_mask] == PAD_LOGIT).all()
    torch.testing.assert_close(torch.softmax(logits, -1).sum(-1), torch.ones(len(logits)))


def test_frozen_table_is_a_float32_copy(tiny_backbone):
    backbone, tok, _ = setup(tiny_backbone, dtype="bf16")
    head = build_head(HeadConfig("code_readout"), backbone, tok)
    assert list(head.parameters()) == [] and set(head.state_dict()) == {"code_weights", "code_bias"}
    rows = backbone.get_output_embeddings().weight[code_token_ids(tok)]
    assert head.code_weights.dtype == torch.float32 and torch.equal(head.code_weights, rows.float())
    assert head.code_weights.data_ptr() != rows.data_ptr() and (head.code_bias == 0).all()


def test_learned_table(tiny_backbone):
    backbone, tok, batch = setup(tiny_backbone)
    frozen = build_head(HeadConfig("code_readout"), backbone, tok)
    learned = build_head(HeadConfig("code_readout", {"learned": True}), backbone, tok)
    assert {name for name, _ in learned.named_parameters()} == {"code_weights", "code_bias"}
    with torch.no_grad():
        hidden = hidden_states(backbone, batch.input_ids, batch.attention_mask)
    inputs = HeadInputs.from_batch(hidden, batch)
    torch.testing.assert_close(learned(inputs), frozen(inputs))
    logits = learned(inputs)
    (-(batch.target * torch.log_softmax(logits, -1)).sum(-1).mean()).backward()
    assert learned.code_weights.grad[:4].abs().sum() > 0 and (learned.code_weights.grad[4:] == 0).all()
    assert learned.state_dict().keys() == frozen.state_dict().keys()


def test_softcap(tiny_backbone):
    backbone, tok, _ = setup(tiny_backbone, "gemma4")
    assert build_head(HeadConfig("code_readout"), backbone, tok).softcap == 30.0
    assert build_head(HeadConfig("code_readout"), *setup(tiny_backbone)[:2]).softcap is None
    head = CodeReadoutHead(2, torch.eye(2), softcap=1.0)
    logits = head(HeadInputs(torch.tensor([[[3.0, -0.5]]]), [0], [0], [[(0, 1)] * 2], [(0, 1)]))
    torch.testing.assert_close(logits, torch.tanh(torch.tensor([[3.0, -0.5]])))
    with pytest.raises(ValueError, match="softcap must be positive"):
        CodeReadoutHead(2, torch.eye(2), softcap=0.0)


def test_bias_and_shapes():
    weights, bias = torch.eye(3, 2), torch.tensor([0.5, -1.0, 2.0])
    head = CodeReadoutHead(2, weights, bias)
    hidden = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    logits = head(HeadInputs(hidden, seqs=[0, 0], reads=[0, 1], spans=[[(0, 1)] * 3, [(0, 1)] * 2], qspans=[(0, 1)] * 2))
    assert logits.tolist() == [[1.5, -1.0, 2.0], [0.5, 0.0, PAD_LOGIT]]
    with pytest.raises(ValueError, match="4 options; the head has 3 codes"):
        head(HeadInputs(hidden, [0], [0], [[(0, 1)] * 4], [(0, 1)]))
    with pytest.raises(ValueError, match=r"code_weights must be \[codes, 5\]"):
        CodeReadoutHead(5, weights)


def test_settings(tiny_backbone):
    assert head_settings(CodeReadoutHead) == {"learned": False}
    backbone, _, _ = setup(tiny_backbone)
    with pytest.raises(ValueError, match="needs the backbone's tokenizer"):
        build_head(HeadConfig("code_readout"), backbone)
