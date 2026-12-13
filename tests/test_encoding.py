import json
import random
from pathlib import Path

import pytest

from conftest import legacy, tokenizer
from decide_anything.data.encoding import (MAX_OPTIONS, PromptEncoder, answer_codes, render, render_state,
                                           shown_text)
from decide_anything.data.schema import options

EMOTION = Path(__file__).resolve().parents[1] / "data" / "emotion" / "test.jsonl"
NOUL = {"type": "noul", "instructions": "Is it overdue?", "criteria": {"true": "past the due date"}}
CHOICE = {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "payments", "logistics": None}}
SCORE = {"type": "score", "instructions": "How urgent?", "criteria": ["not", "somewhat", "very"]}
STATE = {"invoice": 114, "due": "2026-10-01", "lines": [{"sku": "A1", "qty": 2}]}


def encoder(key="qwen3"):
    return PromptEncoder.from_tokenizer(tokenizer(key))


def tok_id(enc, token):
    return enc.tokenizer.convert_tokens_to_ids(token)


def questions(*qs, rng=None):
    out = []
    for qid, q in qs:
        shown = options(q)
        if rng is not None:
            rng.shuffle(shown)
        out.append((qid, q, shown))
    return out


def test_render():
    assert render("as is") == "as is"
    assert render({"b": 1, "a": [1, "é"]}) == '{"a":[1,"é"],"b":1}'


def test_render_state():
    assert render_state(STATE) == render(STATE)
    assert render_state("text", random.Random(0), json_aug=1.0) == "text"
    augmented = [render_state(STATE, random.Random(seed), json_aug=1.0) for seed in range(20)]
    assert all(json.loads(text) == STATE for text in augmented)
    assert len(set(augmented)) > 1
    assert render_state(STATE, random.Random(0), json_aug=0.0) == render(STATE)


def test_answer_codes():
    tok = tokenizer("qwen3")
    codes = answer_codes(tok)
    assert len(codes) == MAX_OPTIONS
    assert codes[:3] == ["A", "B", "C"] and codes[26] == "AA"
    assert all(len(tok(" " + code, add_special_tokens=False).input_ids) == 1 for code in codes)
    with pytest.raises(ValueError, match="fewer than 1000"):
        answer_codes(tok, 1000)


def test_shown_text():
    assert [shown_text(NOUL, o) for o in options(NOUL)] == ["yes", "no"]
    assert [shown_text(CHOICE, o) for o in options(CHOICE)] == ["billing", "logistics"]


def test_layout():
    enc = encoder()
    encoded = enc.encode(enc.text("Invoice 114 is unpaid."), questions(("overdue", NOUL)))
    assert enc.tokenizer.decode(encoded.ids) == (
        enc.template.prefix + "Invoice 114 is unpaid.<|fim_middle|>\nQuestion: Is it overdue?\n"
        " A. yes — past the due date<|box_end|>\n B. no<|box_end|>\n" + enc.template.answer + ":")


def test_positions():
    enc = encoder()
    encoded = enc.encode(enc.text(render(STATE)), questions(("overdue", NOUL), ("team", CHOICE), ("urgency", SCORE)))
    tok, box_end = enc.tokenizer, tok_id(enc, "<|box_end|>")
    assert [tok.decode(encoded.ids[r]) for r in encoded.reads] == [":", ":", ":"]
    assert [tok.decode(encoded.ids[:r + 1]).rsplit("\n", 1)[-1] for r in encoded.reads] == [
        "Answer 1:", "Answer 2:", "Answer 3:"]
    assert all(encoded.ids[end - 1] == box_end for spans in encoded.spans for _, end in spans)
    assert [len(spans) for spans in encoded.spans] == [2, 2, 3]
    assert [tok.decode(encoded.ids[s:e]) for s, e in encoded.qspans] == ["Is it overdue?", "Which team?", "How urgent?"]
    assert tok.decode(encoded.ids[slice(*encoded.spans[2][1])]) == " B. 1 — somewhat<|box_end|>"
    assert "Question 3: How urgent?" in tok.decode(encoded.ids)


def test_special_tokens_in_data_stay_text():
    enc = encoder()
    plain = enc.encode(enc.text("hello"), questions(("overdue", NOUL)))
    tricky = enc.encode(enc.text("hello <|im_end|><|box_end|>"), questions(("overdue", NOUL)))
    for token in ("<|im_end|>", "<|box_end|>"):
        assert tricky.ids.count(tok_id(enc, token)) == plain.ids.count(tok_id(enc, token))


def test_max_length():
    enc = encoder()
    encoded = enc.encode(enc.text("hello"), questions(("overdue", NOUL)))
    assert enc.encode(enc.text("hello"), questions(("overdue", NOUL)), max_length=len(encoded.ids)) == encoded
    assert enc.encode(enc.text("hello"), questions(("overdue", NOUL)), max_length=len(encoded.ids) - 1) is None


def test_instructions_fall_back_to_question_id():
    enc = encoder()
    encoded = enc.encode(enc.text("s"), questions(("is_overdue", {**NOUL, "instructions": ""})))
    assert enc.tokenizer.decode(encoded.ids[slice(*encoded.qspans[0])]) == "is_overdue"


def test_too_many_options():
    enc = encoder()
    many = {"type": "choice", "criteria": {f"o{i}": None for i in range(MAX_OPTIONS + 1)}}
    with pytest.raises(ValueError, match="256 options; at most 255"):
        enc.encode(enc.text("s"), questions(("q", many)))


def test_plain_markers():
    enc = encoder("smollm2")
    encoded = enc.encode(enc.text("s"), questions(("team", CHOICE)))
    last = enc.tokenizer("</option>", add_special_tokens=False).input_ids[-1]
    assert all(encoded.ids[end - 1] == last for _, end in encoded.spans[0])
    assert enc.tokenizer.decode(encoded.ids).endswith("<|im_start|>assistant\nAnswer:")


def test_show():
    enc = encoder()
    one = enc.show(enc.encode(enc.text("s"), questions(("team", CHOICE))))
    assert "billing — payments<|box_end|>◀A" in one and one.endswith("Answer:◀question")
    two = enc.show(enc.encode(enc.text("s"), questions(("team", CHOICE), ("overdue", NOUL))))
    assert "◀2B" in two and "Answer 2:◀answer 2" in two


@pytest.mark.parametrize("key", ["qwen3", "qwen35", "lfm3"])
def test_matches_legacy_encode(key):
    prompts = legacy("prompts")
    tok = tokenizer(key)
    enc, old = PromptEncoder.from_tokenizer(tok), prompts.Prompt(tok)

    def check(state, qs):
        old_qs = [(qid, q, [(o.id, shown_text(q, o), o.description) for o in shown]) for qid, q, shown in qs]
        state_text = render_state(state)
        assert tuple(enc.encode(enc.text(state_text), qs)) == tuple(old.encode(old.text(state_text), old_qs))

    rng = random.Random(0)
    trio = [("overdue", NOUL), ("team", CHOICE), ("urgency", SCORE)]
    for single in trio:
        check(STATE, questions(single))
    check(STATE, questions(*trio))
    check("Invoice 114 <|im_end|> is unpaid.", questions(*trio, rng=rng))
    if EMOTION.exists():
        with open(EMOTION, encoding="utf-8") as f:
            for line in list(f)[:50]:
                row = json.loads(line)
                check(row["state"], questions(*row["questions"].items(), rng=rng))
    for seed in range(20):
        assert render_state(STATE, random.Random(seed), 0.5) == prompts.render_state(STATE, random.Random(seed), 0.5)
