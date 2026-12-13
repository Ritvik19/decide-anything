import json
import random
from pathlib import Path

import pytest

from conftest import legacy, tokenizer
from decide_anything.data.encoding import PromptEncoder, render_state
from decide_anything.data.items import build_items, count_questions, row_items, shown_options
from decide_anything.data.schema import QUESTION_TYPES, options

EMOTION = Path(__file__).resolve().parents[1] / "data" / "emotion" / "test.jsonl"
NOUL = {"type": "noul", "instructions": "Is it overdue?", "criteria": {"true": "past the due date"}}
CHOICE = {"type": "choice", "instructions": "Which team?",
          "criteria": {"billing": "payments", "logistics": None, "support": "accounts", "sales": "new orders"}}
SCORE = {"type": "score", "instructions": "How urgent?", "criteria": ["not", "somewhat", "very"]}
STATE = {"invoice": 114, "due": "2026-10-01", "customer": {"name": "Acme", "tier": "gold"}, "lines": [1, 2, 3]}


def row(id="r1", state=STATE, **gold):
    questions = {"overdue": NOUL, "team": CHOICE, "urgency": SCORE}
    gold = gold or {"overdue": True, "team": "support", "urgency": {"0": 0.1, "1": 0.3, "2": 0.6}}
    return {"id": id, "state": state, "questions": questions, "gold": gold}


@pytest.fixture(scope="module")
def encoder():
    return PromptEncoder.from_tokenizer(tokenizer("qwen3"))


def test_shown_options():
    for question in (NOUL, SCORE):
        assert shown_options(question, random.Random(0)) == options(question)
    assert shown_options(CHOICE) == options(CHOICE)
    shuffled = [tuple(o.id for o in shown_options(CHOICE, random.Random(seed))) for seed in range(10)]
    assert len(set(shuffled)) > 1 and all(sorted(s) == sorted(CHOICE["criteria"]) for s in shuffled)


def test_separate(encoder):
    items, dropped = row_items(0, row(), encoder, 4096)
    assert dropped == [] and len(items) == 3 and count_questions(items) == 3
    by_qid = {item.questions[0].qid: item.questions[0] for item in items}
    assert [items[i].id for i in range(3)] == ["r1"] * 3 and {item.row for item in items} == {0}
    assert by_qid["overdue"].option_ids == ["true", "false"] and by_qid["overdue"].label == 0
    assert by_qid["team"].target == [0.0, 0.0, 1.0, 0.0] and by_qid["team"].label == 2
    assert by_qid["urgency"].target == [0.1, 0.3, 0.6] and by_qid["urgency"].label == 2
    assert [q.qtype for q in by_qid.values()] == [QUESTION_TYPES.index(t) for t in ("noul", "choice", "score")]
    for item in items:
        q = item.questions[0]
        assert encoder.tokenizer.decode(item.ids[q.read]) == ":"
        assert len(q.spans) == len(q.option_ids) == len(q.target)


def test_unseeded_is_canonical(encoder):
    items, _ = row_items(0, row(), encoder, 4096)
    team = next(item for item in items if item.questions[0].qid == "team")
    assert team.questions[0].option_ids == list(CHOICE["criteria"])
    assert render_state(STATE) in encoder.tokenizer.decode(team.ids)


def test_seeded_targets_follow_the_shown_order(encoder):
    for seed in range(5):
        items, _ = row_items(0, row(), encoder, 4096, seed=seed)
        team = next(item.questions[0] for item in items if item.questions[0].qid == "team")
        assert team.option_ids[team.label] == "support" and team.target[team.label] == 1.0


def test_seeding_is_per_question(encoder):
    def ids(rows, **kwargs):
        items, _ = build_items(rows, encoder, 4096, seed=7, json_aug=0.5, **kwargs)
        return {(item.id, item.questions[0].qid): list(item.ids) for item in items}

    alone, with_others = ids([row("b")]), ids([row("a"), row("b")])
    assert all(with_others[key] == value for key, value in alone.items())
    assert ids([row("b")]) == alone
    assert build_items([row()], encoder, 4096, seed=1)[0] != build_items([row()], encoder, 4096, seed=2)[0]


def test_joint(encoder):
    items, dropped = row_items(0, row(), encoder, 4096, joint=True)
    assert dropped == [] and len(items) == 1
    assert [q.qid for q in items[0].questions] == ["overdue", "team", "urgency"]
    text = encoder.tokenizer.decode(items[0].ids)
    assert text.count(render_state(STATE)) == 1 and "Answer 3:" in text
    separate, _ = row_items(0, row(), encoder, 4096, seed=3)
    joint, _ = row_items(0, row(), encoder, 4096, seed=3, joint=True)
    order = {item.questions[0].qid: item.questions[0].option_ids for item in separate}
    assert all(q.option_ids == order[q.qid] for q in joint[0].questions)
    orders = {tuple(q.qid for q in row_items(0, row(), encoder, 4096, seed=s, joint=True)[0][0].questions)
              for s in range(10)}
    assert len(orders) > 1


def test_joint_packing(encoder):
    full = row_items(0, row(), encoder, 4096, joint=True)[0][0]
    items, dropped = row_items(0, row(), encoder, len(full.ids) - 1, joint=True)
    assert dropped == [] and [len(item.questions) for item in items] == [2, 1]
    assert all(len(item.ids) < len(full.ids) for item in items)


def test_drops_questions_too_long_alone(encoder):
    lengths = {item.questions[0].qid: len(item.ids) for item in row_items(0, row(), encoder, 4096)[0]}
    limit = lengths["overdue"]
    for joint in (False, True):
        items, dropped = row_items(0, row(), encoder, limit, joint=joint)
        assert dropped == [("r1", "team"), ("r1", "urgency")]
        assert [q.qid for item in items for q in item.questions] == ["overdue"]


def test_augmented_state_falls_back_to_stored(encoder):
    question_row = {"id": "r", "state": STATE, "questions": {"overdue": NOUL}, "gold": {"overdue": False}}
    stored = row_items(0, question_row, encoder, 4096)[0][0]
    fallbacks = 0
    for seed in range(20):
        items, dropped = row_items(0, question_row, encoder, len(stored.ids), seed=seed, json_aug=1.0)
        assert dropped == [] and len(items[0].ids) <= len(stored.ids)
        fallbacks += list(items[0].ids) == list(stored.ids)
    assert fallbacks > 0


def test_without_gold(encoder):
    unlabeled = {"id": "u", "state": "text", "questions": {"overdue": NOUL, "team": CHOICE}, "gold": {"team": "sales"}}
    with pytest.raises(ValueError, match="overdue"):
        row_items(0, unlabeled, encoder, 4096)
    items, _ = row_items(0, unlabeled, encoder, 4096, require_gold=False)
    assert [(q.target is None, q.label) for item in items for q in item.questions] == [(True, None), (False, 3)]


def test_row_ids(encoder):
    items, _ = build_items([{**row(), "id": None}, {**row(), "id": 5}], encoder, 4096)
    assert [item.id for item in items] == ["row-0"] * 3 + ["5"] * 3 and [item.row for item in items] == [0] * 3 + [1] * 3


def synthetic_rows(n=40):
    rng = random.Random(0)
    rows = []
    for i in range(n):
        state = {f"field_{k}": " ".join(rng.choice(["alpha", "beta", "gamma", "delta"]) for _ in range(rng.randint(1, 60)))
                 for k in range(rng.randint(1, 5))}
        gold = {"overdue": rng.random() < 0.5, "team": rng.choice(list(CHOICE["criteria"])),
                "urgency": {"0": 0.2, "1": 0.5, "2": 0.3}}
        rows.append(row(f"s{i}", state, **gold))
    return rows


@pytest.mark.parametrize("key", ["qwen3", "lfm3"])
def test_matches_legacy_build_items(key):
    dataloader, prompts = legacy("dataloader"), legacy("prompts")
    tok = tokenizer(key)
    enc, old = PromptEncoder.from_tokenizer(tok), prompts.Prompt(tok)

    def as_legacy(item):
        return {"id": item.id, "row": item.row, "ids": list(item.ids), "questions": [
            {"qid": q.qid, "read": q.read, "spans": q.spans, "qspan": q.qspan, "target": q.target, "label": q.label,
             "qtype": q.qtype, "option_ids": q.option_ids} for q in item.questions]}

    datasets = [synthetic_rows()]
    if EMOTION.exists():
        with open(EMOTION, encoding="utf-8") as f:
            datasets.append([json.loads(line) for line in list(f)[:100]])
    for rows in datasets:
        for joint in (False, True):
            for seed, json_aug, max_length in ((None, 0.0, 4096), (1, 0.5, 4096), (2, 1.0, 300), (3, 0.3, 250)):
                new_items, new_dropped = build_items(rows, enc, max_length, seed=seed, json_aug=json_aug, joint=joint)
                old_items, old_dropped = dataloader.build_items(rows, old, max_length, seed, json_aug, joint=joint)
                assert new_dropped == old_dropped
                assert [as_legacy(item) for item in new_items] == [{**it, "ids": list(it["ids"])} for it in old_items]
