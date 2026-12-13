"""The decision row format: a state, typed questions about it, and their gold answers.

A row::

    {"id": "ticket-17",
     "state": "Order 114 arrived broken; the customer asks for a refund.",
     "questions": {"refund": {"type": "noul", "instructions": "Should we refund the order?"},
                   "team": {"type": "choice", "instructions": "Which team handles it?",
                            "criteria": {"billing": "payments and refunds", "logistics": null}}},
     "gold": {"refund": true, "team": {"billing": 0.8, "logistics": 0.2}},
     "meta": {"source": "support"}}

`state` is a string or a JSON object. `id` and `meta` are optional; `meta` is never read. `instructions` falls back to
the question id when missing.

Question types, and their option ids in canonical order:

    noul    yes/no. Options "true", "false". `criteria`: null, or descriptions {"true": ..., "false": ...}.
    choice  one of named options. Options: the keys of `criteria`, {option id: description or null}.
    score   a level on an ordered scale. Options "0", "1", ...: `criteria` lists the levels' descriptions.

A gold answer is hard, naming one option (a boolean for noul, an option id for choice, a level for score), or soft:
a probability for every option, {option id: p}, summing to 1.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal, NamedTuple, TypedDict

from ..utils import require

QuestionType = Literal["noul", "choice", "score"]
QUESTION_TYPES: tuple[QuestionType, ...] = ("noul", "choice", "score")
NOUL_OPTIONS = ("true", "false")
SOFT_GOLD_TOLERANCE = 1e-6


class Question(TypedDict, total=False):
    type: QuestionType
    instructions: Any
    criteria: dict[str, Any] | list[Any] | None


class Row(TypedDict, total=False):
    id: str
    state: str | dict[str, Any]
    questions: dict[str, Question]
    gold: dict[str, Any]
    meta: Any


class Option(NamedTuple):
    """One option of a question: its id, and its description (None, text, or any JSON value)."""

    id: str
    description: Any


def type_id(question: Question) -> int:
    """Index of the question's type in `QUESTION_TYPES`."""
    return QUESTION_TYPES.index(question["type"])


def options(question: Question) -> list[Option]:
    """The question's options in canonical order.

    Args:
        question: A valid question (see `check_row`).

    Returns:
        noul: "true", then "false". score: "0", "1", ... in level order. choice: the keys of `criteria`, in order.
    """
    kind, criteria = question["type"], question.get("criteria")
    if kind == "noul":
        criteria = criteria or {}
        return [Option(o, criteria.get(o)) for o in NOUL_OPTIONS]
    if kind == "score":
        return [Option(str(level), description) for level, description in enumerate(criteria)]
    return [Option(str(key), description) for key, description in criteria.items()]


def hard_label(question: Question, gold: Any) -> str:
    """The option id that a hard gold answer names: `True` -> "true", level 2 -> "2", "joy" -> "joy"."""
    if question["type"] == "noul" and isinstance(gold, bool):
        return "true" if gold else "false"
    return str(gold)


def target(question: Question, gold: Any, order: Iterable[str] | None = None) -> tuple[list[float], int]:
    """The probability target over a question's options, and the index of its label.

    Args:
        question: A valid question.
        gold: Its gold answer, hard or soft.
        order: Option ids in the order to follow, such as a shuffled order shown in training. None uses `options`.

    Returns:
        A pair `(target, label)`. `target` has one probability per option in `order`: one-hot for a hard answer,
        the given probabilities for a soft one. `label` indexes the hard answer, or the first most likely option of
        a soft one.
    """
    order = list(order) if order is not None else [option.id for option in options(question)]
    if isinstance(gold, dict):
        gold = {str(key): p for key, p in gold.items()}
        probabilities = [float(gold[option]) for option in order]
        return probabilities, probabilities.index(max(probabilities))
    label = order.index(hard_label(question, gold))
    return [float(i == label) for i in range(len(order))], label


def check_row(row: Row, index: int | None = None, require_gold: bool = True) -> None:
    """Check a row's structure, its questions and its gold answers.

    Args:
        row: The row.
        index: Its position in the dataset, named in errors when the row has no id.
        require_gold: Require a gold answer for every question (training and evaluation). If False (inference),
            only the gold answers present are checked.

    Raises:
        ValueError: On the first problem found, naming the row and question.
    """
    where = f"row {index}" if index is not None else "row"
    require(isinstance(row, dict), f"{where}: a row must be a JSON object")
    where = str(row.get("id") or where)
    require(isinstance(row.get("state"), (str, dict)), f"{where}: state must be a string or a JSON object")
    questions = row.get("questions")
    require(isinstance(questions, dict) and len(questions) > 0, f"{where}: questions must be a non-empty object")
    golds = row.get("gold")
    require(isinstance(golds, dict) or (golds is None and not require_gold), f"{where}: gold must be an object")
    golds = golds or {}
    for qid, question in questions.items():
        _check_question(question, f"{where}/{qid}")
        if qid in golds:
            _check_gold(question, golds[qid], f"{where}/{qid}")
        else:
            require(not require_gold, f"{where}/{qid}: no gold answer")
    unknown = sorted(set(golds) - set(questions))
    require(not unknown, f"{where}: gold for unknown question {', '.join(unknown)}")


def check_rows(rows: Iterable[Row], require_gold: bool = True) -> None:
    """`check_row` on every row, and check that row ids are unique.

    Raises:
        ValueError: On the first problem found.
    """
    seen: set[str] = set()
    for index, row in enumerate(rows):
        check_row(row, index, require_gold)
        rid = row.get("id")
        if rid is not None:
            require(rid not in seen, f"row {index}: duplicate id {rid!r}")
            seen.add(rid)


def _check_question(question: Any, where: str) -> None:
    require(isinstance(question, dict), f"{where}: a question must be a JSON object")
    kind, criteria = question.get("type"), question.get("criteria")
    require(kind in QUESTION_TYPES, f"{where}: type must be one of {', '.join(QUESTION_TYPES)}, got {kind!r}")
    if kind == "noul":
        require(criteria is None or (isinstance(criteria, dict) and set(criteria) <= set(NOUL_OPTIONS)),
                f"{where}: noul criteria must be null or an object with keys true and false")
    elif kind == "choice":
        require(isinstance(criteria, dict) and len(criteria) >= 2,
                f"{where}: choice criteria must be an object with at least 2 options")
    else:
        require(isinstance(criteria, list) and len(criteria) >= 2,
                f"{where}: score criteria must be a list of at least 2 levels")


def _check_gold(question: Question, gold: Any, where: str) -> None:
    ids = [option.id for option in options(question)]
    if isinstance(gold, dict):
        require(set(map(str, gold)) == set(ids), f"{where}: soft gold needs a probability for each of {ids}")
        values = list(gold.values())
        require(all(isinstance(p, (int, float)) and not isinstance(p, bool) and p >= 0 for p in values),
                f"{where}: soft gold probabilities must be non-negative numbers")
        require(abs(sum(values) - 1) <= SOFT_GOLD_TOLERANCE,
                f"{where}: soft gold probabilities sum to {sum(values):.6g}, not 1")
    elif question["type"] == "noul":
        require(isinstance(gold, bool) or gold in NOUL_OPTIONS, f"{where}: noul gold must be true or false, got {gold!r}")
    else:
        valid = isinstance(gold, (str, int)) and not isinstance(gold, bool) and str(gold) in ids
        require(valid, f"{where}: gold {gold!r} is not one of the options {ids}")
