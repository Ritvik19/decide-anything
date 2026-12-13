"""The head interface and the registry that builds heads by name.

A head turns the backbone's hidden states into one logit per option of every question in a batch. Heads differ in
what they read and how they score, but share one interface:

- `forward(inputs: HeadInputs) -> logits [questions, max options]`, with `PAD_LOGIT` in the slots past a question's
  own options.
- Keyword-only arguments of `__init__` are the head's settings, given as `head.args` in a config. Positional
  arguments come from the backbone, through `from_backbone`.

A head registers under a name with `@register_head(name)`, and `build_head` builds it from a `HeadConfig`.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, TypeVar

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from ..backbones.loading import hidden_size
from ..config import HeadConfig
from ..data.batching import Batch
from ..utils import require, seeded

PAD_LOGIT = -1e4
"""The logit of a slot past a question's own options. Its probability is 0 after a softmax, and unlike -inf it
gives 0, not nan, when multiplied by a zero target."""

HEADS: dict[str, type[DecisionHead]] = {}

H = TypeVar("H", bound="type[DecisionHead]")


@dataclass
class HeadInputs:
    """What a head reads: the backbone's hidden states and, per question, where its parts are.

    Attributes:
        hidden: Hidden states, `[sequences, length, hidden]`.
        seqs: Per question, the index of its sequence.
        reads: Per question, the position of its answer ":".
        spans: Per question, the token span `[start, end)` of each option.
        qspans: Per question, the token span of its instructions.
    """

    hidden: torch.Tensor
    seqs: list[int]
    reads: list[int]
    spans: list[list[tuple[int, int]]]
    qspans: list[tuple[int, int]]

    @classmethod
    def from_batch(cls, hidden: torch.Tensor, batch: Batch) -> HeadInputs:
        """The inputs for a batch (`data.batching.Batch`) and the hidden states the backbone produced for it."""
        return cls(hidden, batch.seqs, batch.reads, batch.spans, batch.qspans)

    @property
    def counts(self) -> list[int]:
        """Number of options of each question."""
        return [len(spans) for spans in self.spans]


class DecisionHead(nn.Module):
    """Base class of heads. Subclasses implement `forward` and register with `register_head`.

    Attributes:
        kind: The name the class is registered under.
        config: The kind and the full settings (defaults filled in) it was built with, set by `build_head`.
    """

    kind: ClassVar[str] = ""
    config: HeadConfig

    @classmethod
    def from_backbone(
        cls, backbone: nn.Module, tokenizer: PreTrainedTokenizerBase | None = None, **args: Any
    ) -> DecisionHead:
        """Build the head for a backbone. The default passes the backbone's hidden size as the first argument.

        Args:
            backbone: The backbone the head reads from.
            tokenizer: Its tokenizer, for heads that need token ids.
            **args: The head's settings.
        """
        return cls(hidden_size(backbone), **args)

    def forward(self, inputs: HeadInputs) -> torch.Tensor:
        """Score every question's options.

        Args:
            inputs: Hidden states and positions.

        Returns:
            Logits, `[questions, max options]`, `PAD_LOGIT` past each question's own options.
        """
        raise NotImplementedError


def register_head(kind: str) -> Callable[[H], H]:
    """Class decorator registering a head under `kind`.

    Example:
        >>> @register_head("dot")
        ... class DotHead(DecisionHead):
        ...     def __init__(self, hidden_size, *, scale=1.0): ...

    Raises:
        ValueError: If `kind` is already registered, or the class is not a `DecisionHead`.
    """

    def decorate(cls: H) -> H:
        require(issubclass(cls, DecisionHead), f"{cls.__name__} must subclass DecisionHead")
        require(kind not in HEADS, f"a head is already registered as {kind!r}: {HEADS.get(kind)}")
        cls.kind = kind
        HEADS[kind] = cls
        return cls

    return decorate


def head_class(kind: str) -> type[DecisionHead]:
    """The head class registered as `kind`.

    Raises:
        ValueError: If no head is registered under `kind`.
    """
    require(kind in HEADS, f"unknown head {kind!r}; registered: {', '.join(sorted(HEADS)) or 'none'}")
    return HEADS[kind]


def head_settings(cls: type[DecisionHead]) -> dict[str, Any]:
    """A head's settings, the keyword-only arguments of its `__init__`, with their defaults (`inspect.Parameter.empty`
    for a required one)."""
    parameters = inspect.signature(cls.__init__).parameters.values()
    return {p.name: p.default for p in parameters if p.kind is inspect.Parameter.KEYWORD_ONLY}


def build_head(
    config: HeadConfig,
    backbone: nn.Module,
    tokenizer: PreTrainedTokenizerBase | None = None,
    seed: int = 0,
) -> DecisionHead:
    """Build the head a config names, with its parameters initialized from `seed`.

    Args:
        config: The head's kind and settings.
        backbone: The backbone it reads from.
        tokenizer: The backbone's tokenizer.
        seed: Seed for the initial parameters. The global random state is left as it was.

    Returns:
        The head, on the CPU in float32, with `config` set to its kind and full settings.

    Raises:
        ValueError: If the kind is unknown, or a setting is unknown or missing.
    """
    cls = head_class(config.kind)
    settings = head_settings(cls)
    unknown = sorted(set(config.args) - set(settings))
    require(not unknown, f"head {config.kind!r} has no setting {', '.join(unknown)}; "
                         f"its settings: {', '.join(settings) or 'none'}")
    missing = [name for name, default in settings.items()
               if default is inspect.Parameter.empty and name not in config.args]
    require(not missing, f"head {config.kind!r} needs the setting {', '.join(missing)}")
    with seeded(seed):
        head = cls.from_backbone(backbone, tokenizer, **config.args)
    head.config = HeadConfig(config.kind, {**settings, **config.args})
    return head.float()


def pad_scores(scores: torch.Tensor, counts: Sequence[int]) -> torch.Tensor:
    """Arrange one score per option, question after question, into `[questions, max options]`.

    Args:
        scores: `[options]`, in the order of `counts`.
        counts: Number of options of each question.

    Returns:
        The scores, `PAD_LOGIT` past each question's own options.
    """
    require(len(scores) == sum(counts), f"{len(scores)} scores for {sum(counts)} options")
    counts_tensor = torch.tensor(counts, device=scores.device)
    width = max(counts, default=0)
    filled = torch.arange(width, device=scores.device) < counts_tensor[:, None]
    out = scores.new_full((len(counts), width), PAD_LOGIT)
    out[filled] = scores
    return out
