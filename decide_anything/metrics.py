"""Metrics of scored questions at given temperatures.

    accuracy       share of questions whose most likely option is the label (for soft gold, its first most likely
                   option)
    cc_accuracy    chance-corrected accuracy in %: (right - right by chance) / (questions - right by chance), a
                   question's chance being 1 / its number of options. 0 is guessing and 100 is perfect, so sets with
                   different numbers of options compare.
    ece            expected calibration error: questions binned by confidence (their top probability) into equal-width
                   bins; |mean confidence - accuracy| per bin, averaged with the bins' sizes as weights. 0 means "70%
                   sure" is right 70% of the time.
    nll            soft cross-entropy against the gold target: the training loss, at the temperatures
    row_accuracy   share of rows with every question right

Temperatures change confidence, ece and nll, never which option is most likely: accuracy, cc_accuracy and
row_accuracy don't depend on them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .data.schema import QUESTION_TYPES
from .heads.base import PAD_LOGIT
from .inference import ScoredQuestion
from .losses import log_probs
from .utils import require

METRICS = ("questions", "accuracy", "cc_accuracy", "ece", "nll", "row_accuracy")
ECE_BINS = 15

Metrics = dict[str, Any]
"""`METRICS` for all questions, and "by_type": the same per question type name that occurs."""


def expected_calibration_error(confidence: torch.Tensor, correct: torch.Tensor, bins: int = ECE_BINS) -> float:
    """Expected calibration error over `bins` equal-width bins `(k / bins, (k + 1) / bins]`.

    Args:
        confidence: Each question's top probability, `[questions]`.
        correct: Whether each question's top option is its label, `[questions]`.
        bins: Number of bins.

    Returns:
        The size-weighted mean of |mean confidence - accuracy| over the non-empty bins; 0 without questions.
    """
    confidence, correct = confidence.double(), correct.double()
    error = 0.0
    for k in range(bins):
        selected = (confidence > k / bins) & (confidence <= (k + 1) / bins)
        n = int(selected.sum())
        if n:
            error += n / len(confidence) * abs(float(confidence[selected].mean() - correct[selected].mean()))
    return error


def compute_metrics(
    scored: Sequence[ScoredQuestion],
    temperatures: Mapping[int, float] | None = None,
    bins: int = ECE_BINS,
) -> Metrics:
    """`METRICS` for scored questions, overall and by question type.

    Args:
        scored: Scored questions with gold answers (`inference.score_items`).
        temperatures: Softmax temperature per question type index. None, or a missing type, uses 1.
        bins: Number of confidence bins for the ECE.

    Returns:
        The metrics, with "by_type" for the types present; `{"questions": 0}` without questions.

    Raises:
        ValueError: If a question has no gold answer.
    """
    if not scored:
        return {"questions": 0}
    require(all(q.label is not None and q.target is not None for q in scored),
            "metrics need gold answers: score the rows with require_gold=True")
    temperatures = temperatures or {}
    logits, target, option_mask = stack_questions(scored)
    temperature = torch.tensor([float(temperatures.get(q.qtype, 1.0)) for q in scored])
    lp = log_probs(logits, option_mask, temperature)
    per_question = {
        "confidence": lp.max(-1).values.exp(),
        "correct": lp.argmax(-1) == torch.tensor([q.label for q in scored]),
        "nll": -(target * lp).sum(-1),
        "chance": 1.0 / option_mask.sum(-1).double(),
        "rows": [q.row for q in scored],
    }
    qtypes = torch.tensor([q.qtype for q in scored])
    out = _summary(per_question, torch.ones(len(scored), dtype=torch.bool), bins)
    out["by_type"] = {QUESTION_TYPES[t]: _summary(per_question, qtypes == t, bins) for t in sorted(set(qtypes.tolist()))}
    return out


def stack_questions(scored: Sequence[ScoredQuestion]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scored questions as padded tensors, the layout of `losses`.

    Returns:
        Logits, targets and option masks, each `[questions, max options]`: `PAD_LOGIT`, 0 and False past each
        question's options, and an all-zero target for a question without a gold answer.
    """
    width = max((len(q.option_ids) for q in scored), default=0)
    logits = torch.full((len(scored), width), PAD_LOGIT)
    target = torch.zeros(len(scored), width)
    option_mask = torch.zeros(len(scored), width, dtype=torch.bool)
    for i, q in enumerate(scored):
        n = len(q.option_ids)
        logits[i, :n], option_mask[i, :n] = q.logits, True
        if q.target is not None:
            target[i, :n] = torch.tensor(q.target)
    return logits, target, option_mask


def _summary(per_question: dict[str, Any], selected: torch.Tensor, bins: int) -> dict[str, float | int]:
    correct = per_question["correct"][selected]
    n, right = len(correct), float(correct.sum())
    chance = float(per_question["chance"][selected].sum())
    rows: dict[int, bool] = {}
    for row, ok in zip((r for r, s in zip(per_question["rows"], selected.tolist()) if s), correct.tolist()):
        rows[row] = rows.get(row, True) and ok
    return {
        "questions": n,
        "accuracy": right / n,
        "cc_accuracy": 100 * (right - chance) / max(1e-9, n - chance),
        "ece": expected_calibration_error(per_question["confidence"][selected], correct, bins),
        "nll": float(per_question["nll"][selected].double().mean()),
        "row_accuracy": sum(rows.values()) / len(rows),
    }
