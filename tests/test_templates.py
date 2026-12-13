import copy
from typing import get_args

import pytest

from conftest import legacy, tokenizer
from decide_anything.config import TemplateName
from decide_anything.data.templates import MARKERS, SYSTEM_PROMPT, PromptTemplate, build_template

NO_SYSTEM_ROLE = (
    "{% for m in messages %}{% if m['role'] == 'system' %}{{ raise_exception('System role not supported') }}"
    "{% endif %}<turn>{{ m['role'] }}\n{{ m['content'] }}</turn>\n{% endfor %}"
    "{% if add_generation_prompt %}<turn>model\n{% endif %}"
)


def test_names_match_config():
    assert set(get_args(TemplateName)) == {"auto", *MARKERS}


@pytest.mark.parametrize("key, name", [("qwen3", "qwen"), ("qwen35", "qwen"), ("lfm3", "lfm3"),
                                       ("lfm2", "plain"), ("smollm2", "plain"), ("gemma4", "plain"),
                                       ("ministral3", "plain")])
def test_auto_detects_markers(key, name):
    assert build_template(tokenizer(key)).name == name


@pytest.mark.parametrize("key", ["qwen3", "qwen35", "lfm3"])
def test_matches_legacy_prompt(key):
    tok = tokenizer(key)
    old = legacy("prompts").Prompt(tok)
    ids = build_template(tok).token_ids(tok)
    assert ids.prefix == old.head
    assert ids.state_close == [old.state_close]
    assert ids.option_end == [old.option_end]
    assert ids.answer == old.turn + old.text(old.assistant)


def test_special_markers_are_single_tokens():
    tok = tokenizer("qwen3")
    ids = build_template(tok).token_ids(tok)
    assert ids.option_end == [tok.convert_tokens_to_ids("<|box_end|>")]
    assert ids.state_close == [tok.convert_tokens_to_ids("<|fim_middle|>")]


def test_plain_template_from_chat_template():
    template = build_template(tokenizer("smollm2"))
    assert template.prefix == f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n<state>"
    assert template.answer == "<|im_end|>\n<|im_start|>assistant\nAnswer"
    assert (template.state_close, template.option_end) == ("</state>", "</option>")


def test_forced_names():
    assert build_template(tokenizer("qwen3"), "plain").option_end == "</option>"
    with pytest.raises(ValueError, match="needs the special tokens"):
        build_template(tokenizer("smollm2"), "qwen")
    with pytest.raises(ValueError, match="unknown template"):
        build_template(tokenizer("smollm2"), "llama")


def test_without_chat_template():
    tok = copy.deepcopy(tokenizer("smollm2"))
    tok.chat_template = None
    template = build_template(tok, system="Decide.")
    assert template.prefix == "Decide.\n\n<state>"
    assert template.answer == "\n\nAnswer"


def test_chat_template_without_system_role():
    tok = copy.deepcopy(tokenizer("smollm2"))
    tok.chat_template = NO_SYSTEM_ROLE
    template = build_template(tok, system="Decide.")
    assert template.prefix == "<turn>user\nDecide.\n\n<state>"
    assert template.answer == "</turn>\n<turn>model\nAnswer"


def test_round_trip():
    template = build_template(tokenizer("qwen3"))
    assert PromptTemplate.from_dict(template.to_dict()) == template
