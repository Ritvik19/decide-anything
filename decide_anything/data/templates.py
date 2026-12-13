"""Prompt templates: the fixed text around a row's state, questions and answers, for one tokenizer.

A template is built from the tokenizer's own chat template (a system turn, the user turn, and the opening of the
assistant turn with thinking disabled) plus three markers:

    <system turn><user turn opens> state_open STATE state_close
    Question: ...
     A. option option_end
     B. option option_end
    <user turn closes><assistant turn opens>Answer:

Model families that reserve unused special tokens get those as single-token markers; any other tokenizer gets
plain-text markers. A tokenizer without a chat template gets a plain layout. The built template is a set of strings,
saved with a trained model so that inference reads exactly the prompt the model was trained on.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

from transformers import PreTrainedTokenizerBase

from ..config import TemplateName
from ..utils import require

SYSTEM_PROMPT = "Read the state and the question. Answer with exactly one of the listed options."
ANSWER = "Answer"
_USER_SLOT = ""  # a private-use character standing in for the user message while splitting the chat template


@dataclass(frozen=True)
class Markers:
    """The strings that open and close the state and close each option.

    Attributes:
        name: The marker set's name.
        state_open: Opens the state.
        state_close: Closes the state.
        option_end: Closes every option; a head reads an option at its last token.
        special: Whether each marker must be a single special token of the tokenizer.
    """

    name: str
    state_open: str
    state_close: str
    option_end: str
    special: bool = True

    def supported_by(self, tokenizer: PreTrainedTokenizerBase) -> bool:
        """Whether the tokenizer has every marker as a single token (always true for plain-text markers)."""
        vocab = tokenizer.get_vocab()
        return not self.special or all(m in vocab for m in (self.state_open, self.state_close, self.option_end))


MARKERS: dict[str, Markers] = {
    "qwen": Markers("qwen", "<|fim_prefix|>", "<|fim_middle|>", "<|box_end|>"),
    "lfm3": Markers("lfm3", "<|fim_pre|>", "<|fim_mid|>", "<|text_end|>"),
    "plain": Markers("plain", "<state>", "</state>", "</option>", special=False),
}


class TemplateIds(NamedTuple):
    """A template's pieces as token ids."""

    prefix: list[int]
    state_close: list[int]
    option_end: list[int]
    answer: list[int]


@dataclass(frozen=True)
class PromptTemplate:
    """The fixed text of a prompt. Strings may contain the tokenizer's special tokens.

    Attributes:
        name: Name of the marker set used.
        prefix: Everything before the state, ending with the state's opening marker.
        state_close: Closes the state.
        option_end: Closes every option.
        answer: Closes the user turn and opens the assistant turn, up to the word before each answer's ":".
    """

    name: str
    prefix: str
    state_close: str
    option_end: str
    answer: str

    def token_ids(self, tokenizer: PreTrainedTokenizerBase) -> TemplateIds:
        """Tokenize each piece, with the tokenizer's special tokens read as single tokens.

        Raises:
            ValueError: If a piece tokenizes to nothing.
        """
        pieces = [tokenizer(text, add_special_tokens=False).input_ids
                  for text in (self.prefix, self.state_close, self.option_end, self.answer)]
        require(all(pieces), f"template {self.name!r}: a piece tokenizes to no tokens")
        return TemplateIds(*pieces)

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> PromptTemplate:
        return cls(**values)


def build_template(
    tokenizer: PreTrainedTokenizerBase,
    name: TemplateName = "auto",
    system: str = SYSTEM_PROMPT,
) -> PromptTemplate:
    """Build the prompt template for a tokenizer.

    Args:
        tokenizer: The backbone's tokenizer.
        name: Marker set. "auto" picks the first of `MARKERS` the tokenizer supports, ending with "plain".
        system: The system prompt.

    Returns:
        The template.

    Raises:
        ValueError: If `name` is unknown, or its special tokens are missing from the tokenizer.
    """
    if name == "auto":
        markers = next(m for m in MARKERS.values() if m.supported_by(tokenizer))
    else:
        require(name in MARKERS, f"unknown template {name!r}; choose 'auto' or one of {sorted(MARKERS)}")
        markers = MARKERS[name]
        require(markers.supported_by(tokenizer), f"template {name!r} needs the special tokens "
                                                 f"{markers.state_open}, {markers.state_close} and "
                                                 f"{markers.option_end}, which the tokenizer does not have")
    before, after = _chat_turns(tokenizer, system)
    return PromptTemplate(markers.name, before + markers.state_open, markers.state_close, markers.option_end,
                          after + ANSWER)


def _chat_turns(tokenizer: PreTrainedTokenizerBase, system: str) -> tuple[str, str]:
    """The text before and after the user message: the chat template's turns, or a plain layout without one."""
    if not tokenizer.chat_template:
        return _bos(tokenizer) + system + "\n\n", "\n\n"
    render = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    try:
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": _USER_SLOT}], **render)
    except Exception:  # chat templates without a system role raise; put the system prompt in the user turn
        text = tokenizer.apply_chat_template([{"role": "user", "content": system + "\n\n" + _USER_SLOT}], **render)
    require(text.count(_USER_SLOT) == 1, "the chat template did not render the user message exactly once")
    before, after = text.split(_USER_SLOT)
    if tokenizer.bos_token and not before.startswith(tokenizer.bos_token):
        before = _bos(tokenizer) + before
    return before, after


def _bos(tokenizer: PreTrainedTokenizerBase) -> str:
    """The BOS token's text if the tokenizer adds one when encoding, else an empty string."""
    bos_id = tokenizer.bos_token_id
    adds_bos = bos_id is not None and tokenizer("a").input_ids[:1] == [bos_id]
    return tokenizer.bos_token if adds_bos else ""
