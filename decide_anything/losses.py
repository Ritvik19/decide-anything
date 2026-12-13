"""Losses over each question's own options.

Logits, targets and option masks are `[questions, max options]`: a question's options fill its first slots, and the
rest of its row is padding.

    logits       [[2.0, 1.0, 0.0], [0.0, 0.0, pad]]
    option_mask  [[T,   T,   T  ], [T,   T,   F  ]]
    target       [[1.0, 0.0, 0.0], [0.7, 0.3, 0.0]]

`soft_cross_entropy` is `-sum(target * log p)`. With a one-hot target it is the usual cross-entropy. With a soft target
it equals `entropy(target) + KL(target || p)`, so it never falls below the target's entropy. Its gradient with
respect to a question's logits is `p - target`.
"""

from __future__ import annotations

from typing import Literal

import torch

from .heads.base import PAD_LOGIT
from .utils import require

Reduction = Literal["mean", "sum", "none"]


def log_probs(logits: torch.Tensor, option_mask: torch.Tensor, temperature: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Log-softmax over each question's own options.

    Args:
        logits: `[questions, max options]`. Values in padding slots are ignored.
        option_mask: True on each question's options.
        temperature: One temperature for all questions, or a `[questions]` tensor with one each.

    Returns:
        Float32 log-probabilities, `[questions, max options]`. Padding slots get `PAD_LOGIT`-level values: their
        probability is 0, and `0 * log p` there stays 0.
    """
    temperature = torch.as_tensor(temperature, dtype=torch.float32, device=logits.device)
    scaled = logits.float() / (temperature[:, None] if temperature.dim() else temperature)
    return scaled.masked_fill(~option_mask, PAD_LOGIT).log_softmax(-1)


def soft_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    option_mask: torch.Tensor,
    reduction: Reduction = "mean",
    temperature: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    """Cross-entropy between each question's target distribution and its predicted one.

    Args:
        logits: `[questions, max options]`.
        target: Probability of each option, `[questions, max options]`; all zeros for a question without a gold answer.
        option_mask: True on each question's options.
        reduction: "none" gives one loss per question, "sum" their sum, "mean" their mean over the questions that
            have a target (0 if none has).
        temperature: As in `log_probs`.

    Returns:
        A scalar, or `[questions]` for "none". Questions without a target contribute 0.

    Raises:
        ValueError: If the shapes differ or `reduction` is unknown.
    """
    require(logits.shape == target.shape == option_mask.shape,
            f"logits, target and option_mask must have one shape, got {list(logits.shape)}, {list(target.shape)} and "
            f"{list(option_mask.shape)}")
    require(reduction in ("mean", "sum", "none"), f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")
    losses = -(target.float() * log_probs(logits, option_mask, temperature)).sum(-1)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return losses.sum() / (target.sum(-1) > 0).sum().clamp(min=1)


def entropy(target: torch.Tensor) -> torch.Tensor:
    """Entropy of each question's target, `[questions]`: the lowest `soft_cross_entropy` it can reach.

    0 for a one-hot target and for a question without a target.
    """
    target = target.float()
    return -(target * target.clamp(min=1e-30).log()).sum(-1)
