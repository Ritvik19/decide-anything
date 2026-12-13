"""Temperature scaling: one softmax temperature per question type, fitted on held-out questions so that a probability
means what it says.

A question's logits are divided by its type's temperature T before the softmax. T > 1 flattens the probabilities, T < 1
sharpens them. The most likely option never changes, so accuracy doesn't either; only ece and nll move.

- `fit_temperature`: the T minimizing the mean soft cross-entropy of some questions, by LBFGS on log T so that T stays
  positive.
- `fit_temperatures`: one T per question type (noul, choice, score), clamped to [1, 20] by default. A type with fewer
  than 10 questions keeps its current T (1 after training). The floor of 1 lets calibration soften an over-confident
  model but never make it surer than training left it.
- `calibrate`: score held-out labelled rows, fit, and set the model's temperatures.

Fit on held-out rows with the labels' natural frequencies, never on training rows: a model is surer on what it was
trained on, and a training mix that rebalances labels would bias the fit.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import DecisionConfig
from .data.io import load_rows
from .data.schema import QUESTION_TYPES, Row
from .evaluation import PREDICTIONS_DIR, flatten_metrics, save_predictions
from .inference import Predictor, ScoredQuestion
from .losses import soft_cross_entropy
from .metrics import Metrics, compute_metrics, stack_questions
from .modeling import DecisionModel
from .utils import require

MIN_TEMPERATURE = 1.0
MAX_TEMPERATURE = 20.0
MIN_QUESTIONS = 10
CALIB_SET = "calib"


@dataclass
class CalibrationResult:
    """What `calibrate` fitted and how the held-out questions score before and after.

    Attributes:
        temperatures: The temperature set per question type index: clamped where fitted, kept from the model
            otherwise.
        fitted: The fitted value per question type index, before the clamp; only types with enough questions.
        before: Metrics of the held-out questions at the model's temperatures before calibrating.
        after: Their metrics at `temperatures`.
        missing_above_max_length: Held-out questions too long to score.
    """

    temperatures: dict[int, float]
    fitted: dict[int, float]
    before: Metrics
    after: Metrics
    missing_above_max_length: int = 0

    def describe(self) -> str:
        """One phrase per type, such as "choice 1.000 (fitted 0.912)" or "noul 1.052 (kept: too few to fit)"."""
        parts = []
        for qtype, value in sorted(self.temperatures.items()):
            note = ""
            if qtype not in self.fitted:
                note = " (kept: too few to fit)"
            elif self.fitted[qtype] != value:
                note = f" (fitted {self.fitted[qtype]:.3f})"
            parts.append(f"{QUESTION_TYPES[qtype]} {value:.3f}{note}")
        return ", ".join(parts)

    def to_metrics(self) -> dict[str, float]:
        """Flat metrics for logging: "temperature/<type>", then the held-out questions' metrics before
        ("calib_before/...") and after ("calib/...", with "calib/missing_above_max_length")."""
        metrics = {f"temperature/{QUESTION_TYPES[t]}": value for t, value in sorted(self.temperatures.items())}
        metrics.update(flatten_metrics({f"{CALIB_SET}_before": self.before,
                                        CALIB_SET: {**self.after,
                                                    "missing_above_max_length": self.missing_above_max_length}}))
        return metrics


def fit_temperature(scored: Sequence[ScoredQuestion]) -> float:
    """The temperature minimizing the mean soft cross-entropy of labelled questions.

    LBFGS on log T from T = 1, with a strong Wolfe line search.

    Raises:
        ValueError: Without questions.
    """
    require(len(scored) > 0, "fitting a temperature needs at least one question")
    logits, target, option_mask = stack_questions(scored)
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = soft_cross_entropy(logits, target, option_mask, temperature=log_t.exp())
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.detach().exp())


def fit_temperatures(
    scored: Sequence[ScoredQuestion],
    *,
    min_temperature: float = MIN_TEMPERATURE,
    max_temperature: float = MAX_TEMPERATURE,
    min_questions: int = MIN_QUESTIONS,
    current: Mapping[int, float] | None = None,
) -> tuple[dict[int, float], dict[int, float]]:
    """One temperature per question type.

    Args:
        scored: Labelled scored questions.
        min_temperature: Lowest temperature set.
        max_temperature: Highest temperature set.
        min_questions: A type with fewer questions keeps its current temperature.
        current: The temperatures kept for types not fitted. None keeps 1.

    Returns:
        The temperatures for every type, clamped where fitted, current for a type with too few questions or whose
        fit is not finite; and the fitted values before the clamp.
    """
    current = current or {}
    temperatures: dict[int, float] = {}
    fitted: dict[int, float] = {}
    for qtype in range(len(QUESTION_TYPES)):
        kept = float(current.get(qtype, 1.0))
        selected = [q for q in scored if q.qtype == qtype]
        if len(selected) < min_questions:
            temperatures[qtype] = kept
            continue
        fitted[qtype] = fit_temperature(selected)
        value = min(max_temperature, max(min_temperature, fitted[qtype]))
        temperatures[qtype] = value if math.isfinite(fitted[qtype]) else kept
    return temperatures, fitted


def calibrate(model: DecisionModel, config: DecisionConfig, rows: Iterable[Row] | None = None) -> CalibrationResult:
    """Fit the model's temperatures on held-out labelled rows and set them on the model.

    A question type with too few held-out questions keeps the model's temperature for it.

    Args:
        model: The model; `model.config.temperatures` is replaced.
        config: The run's settings: `eval` for scoring, `data.questions` for packing (None reads as the model was
            trained), `data.calib` for the rows when `rows` is None, and `output_dir` for
            `predictions/calib.jsonl` (not written when it is empty).
        rows: Held-out labelled rows. None reads `config.data.calib`, keeping the first `config.eval.limit` rows.

    Returns:
        The temperatures, the fitted values and the held-out metrics before and after.

    Raises:
        ValueError: If there are no rows, no question fits in `eval.max_length`, or a question has no gold answer.
    """
    e = config.eval
    if rows is None:
        require(bool(config.data.calib), "set data.calib, or pass rows")
        rows = load_rows(config.data.calib, e.limit or 0)
    predictor = Predictor(model, questions=config.data.questions, max_length=e.max_length, max_tokens=e.chunk_tokens)
    scored, dropped = predictor.score(rows, require_gold=True)
    require(bool(scored), f"no calibration question fits in eval.max_length ({e.max_length} tokens)")
    if config.output_dir:
        save_predictions(Path(config.output_dir) / PREDICTIONS_DIR / f"{CALIB_SET}.jsonl", scored)
    before = compute_metrics(scored, model.config.temperatures)
    temperatures, fitted = fit_temperatures(scored, current=model.config.temperatures)
    model.config.temperatures = temperatures
    return CalibrationResult(temperatures, fitted, before, compute_metrics(scored, temperatures), len(dropped))
