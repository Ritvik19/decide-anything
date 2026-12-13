import random
from types import SimpleNamespace

import pytest
import torch

from conftest import legacy, tokenizer
from decide_anything.data.batching import collate, length_grouped_batches, pad_token_id, token_chunks
from decide_anything.data.encoding import PromptEncoder
from decide_anything.data.items import build_items
from test_items import row, synthetic_rows


@pytest.fixture(scope="module")
def encoder():
    return PromptEncoder.from_tokenizer(tokenizer("qwen3"))


def random_lengths(n=1000, seed=0):
    rng = random.Random(seed)
    return [rng.randint(20, 2000) for _ in range(n)]


def padded(lengths, batches):
    return sum(len(batch) * max(lengths[j] for j in batch) for batch in batches)


def test_length_grouped_batches():
    lengths = random_lengths()
    batches = length_grouped_batches(lengths, 16, seed=0)
    assert sorted(j for batch in batches for j in batch) == list(range(len(lengths)))
    assert sorted(map(len, batches)) == [8] + [16] * 62
    assert max(lengths[j] for j in batches[0]) == max(lengths)
    assert batches == length_grouped_batches(lengths, 16, seed=0)
    assert batches != length_grouped_batches(lengths, 16, seed=1)
    shuffled = list(range(len(lengths)))
    random.Random(0).shuffle(shuffled)
    unsorted = [shuffled[i:i + 16] for i in range(0, len(shuffled), 16)]
    assert padded(lengths, batches) < 0.6 * padded(lengths, unsorted)
    assert length_grouped_batches([], 16, seed=0) == []
    with pytest.raises(ValueError, match="batch_size"):
        length_grouped_batches(lengths, 0, seed=0)


def test_token_chunks():
    lengths = random_lengths(64)
    chunks = token_chunks(lengths, range(64), max_tokens=8000)
    assert sorted(j for chunk in chunks for j in chunk) == list(range(64))
    assert all(len(chunk) * lengths[chunk[0]] <= 8000 for chunk in chunks)
    flat = [j for chunk in chunks for j in chunk]
    assert [lengths[j] for j in flat] == sorted(lengths, reverse=True)
    assert all(len(chunk) <= 3 for chunk in token_chunks(lengths, range(64), 10**9, max_sequences=3))
    assert token_chunks([5000, 10, 10], [0, 1, 2], max_tokens=100) == [[0], [1, 2]]
    assert token_chunks(lengths, [], max_tokens=100) == []


def test_collate(encoder):
    unlabeled = {"id": "u", "state": "short", "questions": {"overdue": row()["questions"]["overdue"]}, "gold": {}}
    items = build_items([row(), unlabeled], encoder, 4096, joint=True, require_gold=False)[0]
    batch = collate(items, pad_id=-1)
    lengths = [len(item.ids) for item in items]
    assert batch.input_ids.shape == batch.attention_mask.shape == (2, max(lengths))
    assert batch.input_ids.dtype == torch.long and batch.option_mask.dtype == torch.bool
    assert batch.attention_mask.sum(1).tolist() == lengths and batch.num_tokens == sum(lengths)
    short = lengths.index(min(lengths))
    assert (batch.input_ids[short, min(lengths):] == -1).all()
    assert batch.num_questions == 4 and batch.seqs == [0, 0, 0, 1]
    assert batch.target.shape == batch.option_mask.shape == (4, 4)
    assert batch.option_mask.sum(1).tolist() == [2, 4, 3, 2]
    assert batch.target.sum(1).tolist() == pytest.approx([1, 1, 1, 0])
    assert batch.qtypes.tolist() == [0, 1, 2, 0]
    for seq, read, spans in zip(batch.seqs, batch.reads, batch.spans):
        assert encoder.tokenizer.decode(batch.input_ids[seq, read]) == ":"
        assert all(batch.input_ids[seq, end - 1] == encoder.tokenizer.convert_tokens_to_ids("<|box_end|>")
                   for _, end in spans)
    with pytest.raises(ValueError, match="at least one"):
        collate([], 0)


@pytest.mark.parametrize("device", ["meta", pytest.param("mps", marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="no MPS"))])
def test_batch_to(encoder, device):
    batch = collate(build_items([row()], encoder, 4096)[0], 0)
    moved = batch.to(device)
    for name in ("input_ids", "attention_mask", "target", "option_mask", "qtypes"):
        assert getattr(moved, name).device.type == device and getattr(batch, name).device.type == "cpu"
    assert moved.reads is batch.reads and moved.spans is batch.spans


def test_pad_token_id():
    assert pad_token_id(SimpleNamespace(pad_token_id=3, eos_token_id=7)) == 3
    assert pad_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=7)) == 7
    assert pad_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=None)) == 0
    assert pad_token_id(tokenizer("qwen3")) == tokenizer("qwen3").pad_token_id


def test_matches_legacy(encoder):
    dataloader, prompts = legacy("dataloader"), legacy("prompts")
    lengths = random_lengths(777, seed=3)
    old_items = [{"ids": [0] * n} for n in lengths]
    for seed in range(3):
        batches = length_grouped_batches(lengths, 16, seed)
        assert batches == dataloader.length_grouped_batches(old_items, 16, seed)
        for batch in batches[:5]:
            assert token_chunks(lengths, batch, 6000, 16) == dataloader.token_chunks(old_items, batch, 16, 6000)

    rows = synthetic_rows()
    old = prompts.Prompt(encoder.tokenizer)
    for joint in (False, True):
        new_items = build_items(rows, encoder, 300, seed=1, json_aug=0.5, joint=joint)[0]
        legacy_items = dataloader.build_items(rows, old, 300, 1, 0.5, joint=joint)[0]
        for start in range(0, len(new_items), 7):
            new, old_batch = collate(new_items[start:start + 7], 5), dataloader.collate(legacy_items[start:start + 7], 5)
            for name in ("input_ids", "attention_mask", "target", "option_mask"):
                assert torch.equal(getattr(new, name), old_batch[name])
            assert (new.seqs, new.reads, new.spans, new.qspans) == tuple(
                old_batch[k] for k in ("seqs", "reads", "spans", "qspans"))
