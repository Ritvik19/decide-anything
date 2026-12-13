"""Scoring questions with a trained model.

- `score_items`: the scoring loop that prediction, evaluation and calibration share. Items run longest first, in
  forward passes of at most a budget of padded tokens, and each question's raw logits come back in item order.
- `Predictor`: rows in, probabilities over each question's own options out. Rows are read as the model was trained
  to read them, options in canonical order and states as stored, and logits become probabilities at the model's
  temperature for the question's type.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import torch

from .config import Dtype, Questions
from .data.batching import collate, pad_token_id, token_chunks
from .data.encoding import PromptEncoder
from .data.items import Dropped, Item, build_items
from .data.schema import Row
from .modeling import DecisionModel
from .utils import require

Prediction = dict[str, Any]
"""One question's prediction: `{"answer": option id, "probabilities": {option id: probability}}`."""


@dataclass(slots=True)
class ScoredQuestion:
    """One question's raw logits and what metrics and calibration need about it.

    Attributes:
        row: The row's index in the scored rows.
        id: The row's id.
        qid: The question id.
        qtype: The question type's index in `schema.QUESTION_TYPES`.
        option_ids: Option ids, in the order shown.
        logits: One float32 logit per option, on the CPU, before any temperature.
        target: Gold probability of each option, in the order shown. None without a gold answer.
        label: Index of the gold option. None without a gold answer.
    """

    row: int
    id: str
    qid: str
    qtype: int
    option_ids: list[str]
    logits: torch.Tensor
    target: list[float] | None
    label: int | None

    def probabilities(self, temperature: float = 1.0) -> torch.Tensor:
        """Softmax of `logits / temperature`."""
        return (self.logits / temperature).softmax(-1)

    def prediction(self, temperature: float = 1.0) -> Prediction:
        """The most likely option and every option's probability, at `temperature`."""
        probabilities = self.probabilities(temperature).tolist()
        best = max(range(len(probabilities)), key=probabilities.__getitem__)
        return {"answer": self.option_ids[best], "probabilities": dict(zip(self.option_ids, probabilities))}


@torch.no_grad()
def score_items(
    model: DecisionModel,
    items: Sequence[Item],
    max_tokens: int = 65_536,
    max_sequences: int = 256,
) -> list[ScoredQuestion]:
    """Every question's logits over its own options.

    The model runs in eval mode, without gradients; its training mode is restored afterwards.

    Args:
        model: The model.
        items: Encoded sequences (`data.items.build_items`).
        max_tokens: Most padded tokens per forward pass (`data.batching.token_chunks`).
        max_sequences: Most sequences per forward pass.

    Returns:
        The scored questions in item order, and within an item in its order.
    """
    lengths = [len(item.ids) for item in items]
    pad_id = pad_token_id(model.tokenizer)
    scored: list[list[ScoredQuestion]] = [[] for _ in items]
    training = model.training
    model.eval()
    try:
        for chunk in token_chunks(lengths, range(len(items)), max_tokens, max_sequences):
            logits = model(collate([items[j] for j in chunk], pad_id)).float().cpu()
            k = 0  # collate lists the questions item by item
            for j in chunk:
                item = items[j]
                for q in item.questions:
                    scored[j].append(ScoredQuestion(item.row, item.id, q.qid, q.qtype, q.option_ids,
                                                    logits[k, :len(q.option_ids)].clone(), q.target, q.label))
                    k += 1
    finally:
        model.train(training)
    return [question for questions in scored for question in questions]


class Predictor:
    """Answers decision questions with a trained model.

    Args:
        model: A `DecisionModel`, or a folder saved by `DecisionModel.save_pretrained`.
        questions: "separate" or "joint". None reads as the model was trained.
        max_length: Questions longer than this many tokens are not scored; their prediction is None.
        max_tokens: Most padded tokens per forward pass.
        device: Device to load a folder on; "auto" is CUDA, then MPS, then CPU.
        dtype: Weight dtype to load a folder in, as `config.ModelConfig.dtype`.

    Raises:
        ValueError: If `questions` is not "separate", "joint" or None.

    Example:
        >>> predictor = Predictor("runs/tiny/model")
        >>> predictor.predict({"state": "Invoice 114, due 2026-10-01, unpaid on 2026-11-08.",
        ...                    "questions": {"overdue": {"type": "noul", "instructions": "Is it overdue?"}}})
        {'overdue': {'answer': 'true', 'probabilities': {'true': 0.93, 'false': 0.07}}}
    """

    def __init__(
        self,
        model: DecisionModel | str | Path,
        *,
        questions: Questions | None = None,
        max_length: int = 32_768,
        max_tokens: int = 65_536,
        device: str = "auto",
        dtype: Dtype = "auto",
    ):
        if not isinstance(model, DecisionModel):
            model = DecisionModel.from_pretrained(model, device=device, dtype=dtype)
        self.model = model.eval()
        self.questions = questions or model.config.questions
        require(self.questions in ("separate", "joint"),
                f"questions must be 'separate' or 'joint', got {self.questions!r}")
        self.max_length = max_length
        self.max_tokens = max_tokens
        self.encoder = PromptEncoder(model.tokenizer, model.config.template)

    @property
    def temperatures(self) -> dict[int, float]:
        """The model's softmax temperature per question type index."""
        return self.model.config.temperatures

    def score(self, rows: Iterable[Row], require_gold: bool = False) -> tuple[list[ScoredQuestion], list[Dropped]]:
        """Encode rows as the model reads them and score every question.

        Args:
            rows: Rows; gold answers are optional and, when present, carried into each question's target and label.
            require_gold: Require a gold answer for every question.

        Returns:
            The scored questions in row order, and the questions longer than `max_length`.

        Raises:
            ValueError: If a row is invalid; the message names its index.
        """
        items, dropped = build_items(rows, self.encoder, self.max_length, joint=self.questions == "joint",
                                     require_gold=require_gold)
        return score_items(self.model, items, self.max_tokens), dropped

    @overload
    def predict(self, rows: Row) -> dict[str, Prediction | None]: ...

    @overload
    def predict(self, rows: Iterable[Row]) -> list[dict[str, Prediction | None]]: ...

    def predict(self, rows):
        """Answer every question of one row or of several.

        Args:
            rows: A row, or rows: `{"state", "questions"}`; an "id" and "gold" may be present and are not used.

        Returns:
            For each row, `{question id: prediction}` in the row's question order. A prediction is
            `{"answer": option id, "probabilities": {option id: probability}}`, options in canonical order (choice
            criteria as listed, score levels from "0", noul "true" then "false"), at the model's temperature for the
            question's type. None for a question longer than `max_length`. One row in gives one dict out.

        Raises:
            ValueError: If a row is invalid.
        """
        single = isinstance(rows, dict)
        rows = [rows] if single else list(rows)
        scored, _ = self.score(rows)
        out: list[dict[str, Prediction | None]] = [dict.fromkeys(map(str, row["questions"])) for row in rows]
        for q in scored:
            out[q.row][q.qid] = q.prediction(self.temperatures.get(q.qtype, 1.0))
        return out[0] if single else out
