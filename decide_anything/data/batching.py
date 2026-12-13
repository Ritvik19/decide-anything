"""Batching items: which items go together, how a batch is cut into forward passes, and padding into tensors.

Items are tokenized ahead of time, so a batch is a list of item indices until `collate` pads it.

- `length_grouped_batches`: the training order. Items of similar length share a batch, which keeps padding low, and
  the order is random otherwise. The batch with the longest item comes first, so running out of memory shows up on
  the first step.
- `token_chunks`: one batch split into forward passes of at most `max_tokens` padded tokens. Gradients accumulated
  over the passes equal those of the whole batch; only the memory peak changes.
- `collate`: items padded on the right into a `Batch`, with each question's read positions and target.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from transformers import PreTrainedTokenizerBase

from ..utils import require
from .items import Item


@dataclass
class Batch:
    """Padded sequences and, per question in item order, where to read it and its target.

    Attributes:
        input_ids: Token ids, `[sequences, length]`, padded on the right.
        attention_mask: 1 on tokens, 0 on padding, `[sequences, length]`.
        target: Probability of each option, `[questions, max options]`. 0 in unused slots and for questions without a
            gold answer.
        option_mask: True on each question's real options, `[questions, max options]`.
        qtypes: Question type indices, `[questions]`.
        seqs: Per question, the index of its sequence in the batch.
        reads: Per question, the position of its answer ":".
        spans: Per question, the token span `[start, end)` of each option.
        qspans: Per question, the token span of its instructions.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    target: torch.Tensor
    option_mask: torch.Tensor
    qtypes: torch.Tensor
    seqs: list[int]
    reads: list[int]
    spans: list[list[tuple[int, int]]]
    qspans: list[tuple[int, int]]

    @property
    def num_questions(self) -> int:
        """The number of questions."""
        return len(self.reads)

    @property
    def num_tokens(self) -> int:
        """The number of real (unpadded) tokens."""
        return int(self.attention_mask.sum())

    def to(self, device: torch.device | str, non_blocking: bool = False) -> Batch:
        """A copy with every tensor moved to `device`. Positions stay Python lists."""
        moved = {name: getattr(self, name).to(device, non_blocking=non_blocking)
                 for name in ("input_ids", "attention_mask", "target", "option_mask", "qtypes")}
        return Batch(**moved, seqs=self.seqs, reads=self.reads, spans=self.spans, qspans=self.qspans)


def pad_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    """The id used for padding: the tokenizer's pad token, else its end-of-sequence token, else 0.

    Padding is masked out of attention and never read, so any id works.
    """
    for token_id in (tokenizer.pad_token_id, tokenizer.eos_token_id):
        if token_id is not None:
            return token_id
    return 0


def length_grouped_batches(
    lengths: Sequence[int], batch_size: int, seed: int, group_batches: int = 50
) -> list[list[int]]:
    """Batches of indices with similar lengths, in random order, the longest batch first.

    The indices are shuffled, sorted by length (longest first) inside groups of `group_batches * batch_size`, cut
    into batches, and the batches shuffled.

    Args:
        lengths: Length of each item.
        batch_size: Items per batch. The last batch may be smaller.
        seed: Seed for the order. Pass a different seed per epoch.
        group_batches: Batches per sorted group. Larger groups give less padding and a less random mix.

    Returns:
        Batches of indices into `lengths`, together covering every index once.
    """
    require(batch_size > 0, f"batch_size must be positive, got {batch_size}")
    if not lengths:
        return []
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    group = group_batches * batch_size
    order = [j for start in range(0, len(order), group)
             for j in sorted(order[start:start + group], key=lambda j: -lengths[j])]
    batches = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    longest = max(range(len(batches)), key=lambda b: max(lengths[j] for j in batches[b]))
    batches.insert(0, batches.pop(longest))
    return batches


def token_chunks(
    lengths: Sequence[int], indices: Sequence[int], max_tokens: int, max_sequences: int | None = None
) -> list[list[int]]:
    """Split indices into forward passes, longest first, by padded size.

    A pass holds as many items as fit `count * longest length <= max_tokens`, and at most `max_sequences`. An item
    longer than `max_tokens` runs alone.

    Args:
        lengths: Length of each item.
        indices: The indices to split, such as one batch.
        max_tokens: Most padded tokens per pass.
        max_sequences: Most items per pass. None sets no limit.

    Returns:
        Lists of indices, longest items first.
    """
    require(max_tokens > 0, f"max_tokens must be positive, got {max_tokens}")
    chunks: list[list[int]] = []
    current: list[int] = []
    for j in sorted(indices, key=lambda j: -lengths[j]):
        longest = lengths[current[0]] if current else lengths[j]
        full = max_sequences is not None and len(current) >= max_sequences
        if current and ((len(current) + 1) * longest > max_tokens or full):
            chunks.append(current)
            current = []
        current.append(j)
    return chunks + [current] if current else chunks


def collate(items: Sequence[Item], pad_id: int) -> Batch:
    """Pad items into a batch.

    Args:
        items: The items, in batch order.
        pad_id: Token id for padding (`pad_token_id`).

    Returns:
        The batch. Its questions are listed item by item, in each item's order.
    """
    require(len(items) > 0, "collate needs at least one item")
    length = max(len(item.ids) for item in items)
    input_ids = torch.full((len(items), length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(items), length), dtype=torch.long)
    for i, item in enumerate(items):
        n = len(item.ids)
        input_ids[i, :n] = torch.frombuffer(item.ids, dtype=torch.int32)
        attention_mask[i, :n] = 1
    questions = [(i, q) for i, item in enumerate(items) for q in item.questions]
    width = max(len(q.option_ids) for _, q in questions)
    target = torch.zeros(len(questions), width)
    option_mask = torch.zeros(len(questions), width, dtype=torch.bool)
    for k, (_, q) in enumerate(questions):
        n = len(q.option_ids)
        option_mask[k, :n] = True
        if q.target is not None:
            target[k, :n] = torch.tensor(q.target)
    return Batch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        target=target,
        option_mask=option_mask,
        qtypes=torch.tensor([q.qtype for _, q in questions], dtype=torch.long),
        seqs=[i for i, _ in questions],
        reads=[q.read for _, q in questions],
        spans=[q.spans for _, q in questions],
        qspans=[q.qspan for _, q in questions],
    )
