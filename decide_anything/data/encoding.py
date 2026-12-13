"""Encoding questions into token ids: the sequence a model reads, and the positions in it that a head reads.

The layout of one sequence, around the prompt template's pieces (`templates.py`)::

    {prefix}STATE{state_close}
    Question: INSTRUCTIONS
     A. option — description{option_end}
     B. option{option_end}
    {answer}:

Several questions about the same state share a sequence: the state once, "Question 1: ...", "Question 2: ...", and one
answer line each ("Answer 1:", "Answer 2:", ...).

Every piece is tokenized on its own and the ids are concatenated, so every position is known exactly. Data text
(state, instructions, options) is tokenized with special tokens split, so a literal special token inside the data
stays plain text.
"""

from __future__ import annotations

import itertools
import json
import random
import string
from collections.abc import Sequence
from typing import Any, NamedTuple

from transformers import PreTrainedTokenizerBase

from ..config import TemplateName
from ..utils import require
from .schema import Option, Question
from .templates import ANSWER, PromptTemplate, build_template

MAX_OPTIONS = 255
NOUL_SHOWN = {"true": "yes", "false": "no"}
_JSON_STYLES = (
    {"separators": (",", ":")},
    {"separators": (", ", ": ")},
    {"indent": 2},
    {"indent": 1},
)


class Encoded(NamedTuple):
    """One token sequence, holding one question or several about the same state. Spans are `[start, end)`.

    Attributes:
        ids: Token ids.
        reads: Per question, the position of the ":" ending its answer line.
        spans: Per question, the tokens of each option in the order shown. Position `end - 1` is the option's last
            token.
        qspans: Per question, the tokens of its instructions.
    """

    ids: list[int]
    reads: list[int]
    spans: list[list[tuple[int, int]]]
    qspans: list[tuple[int, int]]


def render(value: Any) -> str:
    """Text as is; any other JSON value as compact JSON with sorted keys."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def render_state(state: str | dict[str, Any], rng: random.Random | None = None, json_aug: float = 0.0) -> str:
    """A row's state as text.

    Args:
        state: A string, used as is, or a JSON object.
        rng: Random source for augmentation. None renders deterministically.
        json_aug: With `rng`, the probability of rendering a JSON state with shuffled keys in a random spacing style.

    Returns:
        The text.
    """
    if isinstance(state, str):
        return state
    if rng is not None and rng.random() < json_aug:
        style = rng.choice(_JSON_STYLES)
        return json.dumps(_shuffle_keys(state, rng), ensure_ascii=False, **style)
    return render(state)


def answer_codes(tokenizer: PreTrainedTokenizerBase, n: int = MAX_OPTIONS) -> list[str]:
    """The first `n` of A..Z, AA..ZZ whose text with a leading space is a single token.

    Raises:
        ValueError: If the tokenizer has fewer than `n` such codes.
    """
    letters, codes = string.ascii_uppercase, []
    for code in itertools.chain(letters, ("".join(p) for p in itertools.product(letters, repeat=2))):
        if len(tokenizer(" " + code, add_special_tokens=False).input_ids) == 1:
            codes.append(code)
            if len(codes) == n:
                return codes
    raise ValueError(f"the tokenizer has {len(codes)} single-token answer codes, fewer than {n}")


def shown_text(question: Question, option: Option) -> str:
    """The text an option is shown with: "yes" / "no" for noul questions, the option id otherwise."""
    return NOUL_SHOWN[option.id] if question["type"] == "noul" else option.id


class PromptEncoder:
    """Builds token sequences for one tokenizer and prompt template.

    Args:
        tokenizer: The backbone's tokenizer.
        template: The prompt template (`templates.build_template`).

    Example:
        >>> encoder = PromptEncoder.from_tokenizer(tokenizer)
        >>> state = encoder.text(render_state(row["state"]))
        >>> encoded = encoder.encode(state, [(qid, q, options(q)) for qid, q in row["questions"].items()])
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, template: PromptTemplate):
        self.tokenizer = tokenizer
        self.template = template
        self.codes = answer_codes(tokenizer)
        pieces = template.token_ids(tokenizer)
        self._prefix, self._state_close, self._option_end = pieces.prefix, pieces.state_close, pieces.option_end
        self._answer_one = pieces.answer
        self._answer_first_of_many = tokenizer(template.answer + " 1", add_special_tokens=False).input_ids
        self._colon = self.text(":")

    @classmethod
    def from_tokenizer(cls, tokenizer: PreTrainedTokenizerBase, template: TemplateName = "auto") -> PromptEncoder:
        """An encoder with the template `build_template(tokenizer, template)`."""
        return cls(tokenizer, build_template(tokenizer, template))

    def text(self, text: str) -> list[int]:
        """Token ids of data text. Special-token strings inside it are tokenized as plain text."""
        return self.tokenizer(text, add_special_tokens=False, split_special_tokens=True).input_ids

    def encode(
        self,
        state_ids: list[int],
        questions: Sequence[tuple[str, Question, Sequence[Option]]],
        max_length: int | None = None,
    ) -> Encoded | None:
        """Build one sequence for one or more questions about a state.

        Args:
            state_ids: The state's token ids: `text(render_state(state))`.
            questions: `(question id, question, its options in the order to show them)` per question.
            max_length: Most tokens allowed. None allows any length.

        Returns:
            The sequence and its read positions, or None if it is longer than `max_length`.

        Raises:
            ValueError: If a question has more options than there are answer codes, or empty instructions.
        """
        many = len(questions) > 1
        ids = self._prefix + state_ids + self._state_close
        spans: list[list[tuple[int, int]]] = []
        qspans: list[tuple[int, int]] = []
        for number, (qid, question, shown) in enumerate(questions, 1):
            require(len(shown) <= len(self.codes), f"{qid}: {len(shown)} options; at most {len(self.codes)}")
            ids += self.text(f"\nQuestion {number}: " if many else "\nQuestion: ")
            start = len(ids)
            ids += self.text(render(question.get("instructions") or qid))
            require(len(ids) > start, f"{qid}: empty instructions")
            qspans.append((start, len(ids)))
            ids += self.text("\n")
            spans.append([])
            for code, option in zip(self.codes, shown):
                start = len(ids)
                description = "" if option.description is None else f" — {render(option.description)}"
                ids += self.text(f" {code}. {shown_text(question, option)}{description}") + self._option_end
                spans[-1].append((start, len(ids)))
                ids += self.text("\n")
        ids += (self._answer_first_of_many if many else self._answer_one) + self._colon
        reads = [len(ids) - 1]
        for number in range(2, len(questions) + 1):
            ids += self.text(f"\n{ANSWER} {number}") + self._colon
            reads.append(len(ids) - 1)
        if max_length is not None and len(ids) > max_length:
            return None
        return Encoded(ids, reads, spans, qspans)

    def show(self, encoded: Encoded) -> str:
        """The sequence as text, with a marker after every token a head reads: "◀question" and "◀A", "◀B", ... for
        one question; "◀answer 1", "◀1A", "◀1B", ... for several."""
        one = len(encoded.reads) == 1
        marks: dict[int, str] = {}
        for number, (read, spans) in enumerate(zip(encoded.reads, encoded.spans), 1):
            marks[read] = "◀question" if one else f"◀answer {number}"
            prefix = "" if one else str(number)
            marks |= {end - 1: f"◀{prefix}{code}" for code, (_, end) in zip(self.codes, spans)}
        parts, previous = [], 0
        for position in sorted(marks):  # decode between marks so that multi-token characters stay whole
            parts += [self.tokenizer.decode(encoded.ids[previous:position + 1]), marks[position]]
            previous = position + 1
        return "".join(parts + [self.tokenizer.decode(encoded.ids[previous:])])


def _shuffle_keys(value: Any, rng: random.Random) -> Any:
    if isinstance(value, dict):
        keys = list(value)
        rng.shuffle(keys)
        return {key: _shuffle_keys(value[key], rng) for key in keys}
    if isinstance(value, list):
        return [_shuffle_keys(item, rng) for item in value]
    return value
