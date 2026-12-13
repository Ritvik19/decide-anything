"""Turning rows into items: token sequences, each with what the loss and the metrics need per question.

With `joint=False` every question gets its own sequence. With `joint=True` a row's questions are packed into as few
sequences as fit in `max_length`, the state written once per sequence.

Training passes a seed. Choice options are then shuffled and JSON states re-rendered (`encoding.render_state`), from
the seed, the row id and the question id only: a question is shown the same way in every run with that seed, whatever
other rows the data holds. Without a seed (evaluation, inference) options keep their canonical order and states are
rendered as stored.

A question that does not fit in `max_length` even alone is dropped and reported.
"""

from __future__ import annotations

import random
from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from .encoding import Encoded, PromptEncoder, render_state
from .schema import Option, Question, Row, check_row, options, target, type_id

Dropped = tuple[str, str]
"""A dropped question: `(row id, question id)`."""

_Entry = tuple[str, Question, list[Option]]


@dataclass(slots=True)
class ItemQuestion:
    """One question of an item: where to read it in the sequence, and its target.

    Attributes:
        qid: The question id.
        qtype: The question type's index in `schema.QUESTION_TYPES`.
        read: Position of the ":" ending its answer line.
        spans: Token span `[start, end)` of each option, in the order shown.
        qspan: Token span of its instructions.
        option_ids: Option ids, in the order shown.
        target: Probability of each option, in the order shown. None without a gold answer.
        label: Index of the gold option in the order shown. None without a gold answer.
    """

    qid: str
    qtype: int
    read: int
    spans: list[tuple[int, int]]
    qspan: tuple[int, int]
    option_ids: list[str]
    target: list[float] | None
    label: int | None


@dataclass(slots=True)
class Item:
    """One token sequence and the questions it holds.

    Attributes:
        id: The row's id.
        row: The row's index in the input rows.
        ids: Token ids, as 32-bit integers.
        questions: Its questions, in the order they appear in the sequence.
    """

    id: str
    row: int
    ids: array[int]
    questions: list[ItemQuestion]


def row_id(row: Row, index: int) -> str:
    """A row's id: its `id` field as a string, or `"row-{index}"` when it has none."""
    return f"row-{index}" if row.get("id") is None else str(row["id"])


def shown_options(question: Question, rng: random.Random | None = None) -> list[Option]:
    """A question's options in the order shown.

    Args:
        question: A valid question.
        rng: Random source. Shuffles choice options when given. Noul and score options keep their canonical order
            (yes before no, levels ascending), which carries meaning.

    Returns:
        The options.
    """
    shown = options(question)
    if rng is not None and question["type"] == "choice":
        rng.shuffle(shown)
    return shown


def row_items(
    index: int,
    row: Row,
    encoder: PromptEncoder,
    max_length: int,
    *,
    seed: int | None = None,
    json_aug: float = 0.0,
    joint: bool = False,
    require_gold: bool = True,
) -> tuple[list[Item], list[Dropped]]:
    """One row's items.

    Args:
        index: The row's index in its dataset.
        row: The row.
        encoder: The prompt encoder.
        max_length: Most tokens per sequence.
        seed: Seed for shuffling choice options and re-rendering JSON states (and, if joint, the question order).
            None shows everything in canonical order.
        json_aug: With a seed, the probability of re-rendering a JSON state. A re-rendered state that makes a question
            too long falls back to the stored rendering.
        joint: Pack the row's questions into shared sequences: in order, while they fit; a question that does not fit
            starts the next sequence.
        require_gold: Require a gold answer for every question. If False, questions without one get target and label
            None.

    Returns:
        The items and the dropped questions.

    Raises:
        ValueError: If the row is invalid (`schema.check_row`).
    """
    check_row(row, index, require_gold)
    rid, golds = row_id(row, index), row.get("gold") or {}
    stored = render_state(row["state"])
    cache: dict[str, list[int]] = {}

    def state_ids(text: str) -> list[int]:
        if text not in cache:
            cache[text] = encoder.text(text)
        return cache[text]

    def make(group: Sequence[_Entry], encoded: Encoded) -> Item:
        questions = []
        for (qid, question, shown), read, spans, qspan in zip(group, encoded.reads, encoded.spans, encoded.qspans):
            option_ids = [option.id for option in shown]
            probs, label = target(question, golds[qid], option_ids) if qid in golds else (None, None)
            questions.append(ItemQuestion(qid, type_id(question), read, spans, qspan, option_ids, probs, label))
        return Item(rid, index, array("i", encoded.ids), questions)

    def alone(entry: _Entry, text: str) -> Item | None:
        """The question alone, falling back to the stored state if `text` is a re-rendering that does not fit."""
        encoded = encoder.encode(state_ids(text), [entry], max_length)
        if encoded is None and text != stored:
            encoded = encoder.encode(state_ids(stored), [entry], max_length)
        return None if encoded is None else make([entry], encoded)

    items: list[Item] = []
    dropped: list[Dropped] = []

    def add(entry: _Entry, text: str) -> None:
        item = alone(entry, text)
        if item is None:
            dropped.append((rid, entry[0]))
        else:
            items.append(item)

    if not joint:
        for qid, question in row["questions"].items():
            rng = _rng(seed, rid, qid)
            entry = (qid, question, shown_options(question, rng))
            add(entry, render_state(row["state"], rng, json_aug))
        return items, dropped

    rng = _rng(seed, rid)
    qids = list(row["questions"])
    if rng is not None:
        rng.shuffle(qids)
    entries = [(qid, row["questions"][qid], shown_options(row["questions"][qid], _rng(seed, rid, qid))) for qid in qids]
    text = render_state(row["state"], rng, json_aug)
    group: list[_Entry] = []
    encoded: Encoded | None = None
    for entry in entries:
        trial = encoder.encode(state_ids(text), group + [entry], max_length)
        if trial is None and group:
            items.append(make(group, encoded))
            group, trial = [], encoder.encode(state_ids(text), [entry], max_length)
        if trial is None:
            add(entry, text)
            continue
        group, encoded = group + [entry], trial
    if group:
        items.append(make(group, encoded))
    return items, dropped


def build_items(
    rows: Iterable[Row],
    encoder: PromptEncoder,
    max_length: int,
    *,
    seed: int | None = None,
    json_aug: float = 0.0,
    joint: bool = False,
    require_gold: bool = True,
) -> tuple[list[Item], list[Dropped]]:
    """Every row's items, in row order. Arguments are as in `row_items`.

    Returns:
        The items and the dropped questions.

    Raises:
        ValueError: If a row is invalid.
    """
    items: list[Item] = []
    dropped: list[Dropped] = []
    for index, row in enumerate(rows):
        row_its, row_dropped = row_items(index, row, encoder, max_length, seed=seed, json_aug=json_aug, joint=joint,
                                         require_gold=require_gold)
        items += row_its
        dropped += row_dropped
    return items, dropped


def count_questions(items: Iterable[Item]) -> int:
    """The number of questions in some items."""
    return sum(len(item.questions) for item in items)


def _rng(seed: int | None, *keys: Any) -> random.Random | None:
    return None if seed is None else random.Random("-".join(map(str, (seed, *keys))))
