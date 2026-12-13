"""Reading vectors out of hidden states: one per question and one per option.

Two ways to read a span of tokens:

- "last": the hidden state at its last token. For a question this is the ":" of its answer line, for an option its
  closing marker. Under causal reading these are the only positions that have seen the whole span.
- "mean": the mean of the hidden states over its tokens: the instructions for a question, the option's line for an
  option.

Each reader gathers every vector of a batch in one indexing operation, whatever the number of questions and options.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import torch

from ..utils import require

Pool = Literal["last", "mean"]
POOLS: tuple[Pool, ...] = ("last", "mean")

Transform = Callable[[torch.Tensor], torch.Tensor]


class Pooled(NamedTuple):
    """Vectors read from a batch.

    Attributes:
        questions: One vector per question, `[questions, hidden]`.
        options: One vector per option, question after question, `[options, hidden]`.
        counts: Number of options of each question.
    """

    questions: torch.Tensor
    options: torch.Tensor
    counts: list[int]


def last_token(
    hidden: torch.Tensor, seqs: Sequence[int], positions: Sequence[int], transform: Transform | None = None
) -> torch.Tensor:
    """Hidden states at given positions.

    Args:
        hidden: Hidden states, `[sequences, length, hidden]`.
        seqs: The sequence of each vector to read.
        positions: The position of each vector to read.
        transform: Applied to the gathered vectors.

    Returns:
        `[len(positions), hidden]`, float32.
    """
    require(len(seqs) == len(positions), "seqs and positions must have the same length")
    device = hidden.device
    vectors = hidden[torch.tensor(seqs, device=device), torch.tensor(positions, device=device)].float()
    return transform(vectors) if transform is not None else vectors


def span_mean(
    hidden: torch.Tensor, seqs: Sequence[int], spans: Sequence[tuple[int, int]], transform: Transform | None = None
) -> torch.Tensor:
    """Mean hidden state over each span's tokens.

    Args:
        hidden: Hidden states, `[sequences, length, hidden]`.
        seqs: The sequence of each span.
        spans: Token spans `[start, end)`, each non-empty.
        transform: Applied to every token's vector before averaging.

    Returns:
        `[len(spans), hidden]`, float32.

    Raises:
        ValueError: If a span is empty.
    """
    require(len(seqs) == len(spans), "seqs and spans must have the same length")
    require(all(end > start for start, end in spans), "every span must hold at least one token")
    device = hidden.device
    starts = torch.tensor([start for start, _ in spans], device=device)
    lengths = torch.tensor([end - start for start, end in spans], device=device)
    total = int(lengths.sum())
    # Every token of every span in one gather: `owner` is the span a token belongs to, `positions` where it is.
    owner = torch.repeat_interleave(torch.arange(len(spans), device=device), lengths, output_size=total)
    first = lengths.cumsum(0) - lengths
    positions = torch.arange(total, device=device) - first[owner] + starts[owner]
    tokens = hidden[torch.tensor(seqs, device=device)[owner], positions].float()
    if transform is not None:
        tokens = transform(tokens)
    sums = tokens.new_zeros(len(spans), tokens.shape[-1]).index_add_(0, owner, tokens)
    return sums / lengths[:, None]


def pool(
    hidden: torch.Tensor,
    seqs: Sequence[int],
    reads: Sequence[int],
    spans: Sequence[Sequence[tuple[int, int]]],
    qspans: Sequence[tuple[int, int]],
    mode: Pool = "last",
    transform: Transform | None = None,
) -> Pooled:
    """Read one vector per question and one per option.

    Args:
        hidden: Hidden states, `[sequences, length, hidden]`.
        seqs: Per question, its sequence.
        reads: Per question, the position of its answer ":".
        spans: Per question, the token span of each option.
        qspans: Per question, the token span of its instructions.
        mode: "last" reads questions at `reads` and options at their last token; "mean" averages over `qspans` and
            option spans.
        transform: Applied to each token's vector, before averaging for "mean".

    Returns:
        The vectors, float32.

    Raises:
        ValueError: If `mode` is unknown.
    """
    require(mode in POOLS, f"pool must be one of {POOLS}, got {mode!r}")
    counts = [len(question_spans) for question_spans in spans]
    option_seqs = [seq for seq, count in zip(seqs, counts) for _ in range(count)]
    option_spans = [span for question_spans in spans for span in question_spans]
    if mode == "last":
        questions = last_token(hidden, seqs, reads, transform)
        options = last_token(hidden, option_seqs, [end - 1 for _, end in option_spans], transform)
    else:
        questions = span_mean(hidden, seqs, qspans, transform)
        options = span_mean(hidden, option_seqs, option_spans, transform)
    return Pooled(questions, options, counts)
