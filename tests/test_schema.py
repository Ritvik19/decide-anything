import copy
import json
from pathlib import Path

import pytest

from decide_anything.data.schema import Option, check_row, check_rows, options, target, type_id

MIX15 = Path(__file__).resolve().parents[1] / "data" / "mix15"

NOUL = {"type": "noul", "instructions": "Is it overdue?"}
CHOICE = {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "payments", "logistics": None}}
SCORE = {"type": "score", "instructions": "How urgent?", "criteria": ["not", "somewhat", "very"]}

ROW = {
    "id": "r1",
    "state": {"invoice": 114, "due": "2026-10-01"},
    "questions": {"overdue": NOUL, "team": CHOICE, "urgency": SCORE},
    "gold": {"overdue": True, "team": {"billing": 0.8, "logistics": 0.2}, "urgency": 2},
}


def test_options():
    assert options(NOUL) == [Option("true", None), Option("false", None)]
    assert options({**NOUL, "criteria": {"true": "paid late"}})[0] == Option("true", "paid late")
    assert options(CHOICE) == [Option("billing", "payments"), Option("logistics", None)]
    assert [o.id for o in options(SCORE)] == ["0", "1", "2"]


def test_type_id():
    assert [type_id(q) for q in (NOUL, CHOICE, SCORE)] == [0, 1, 2]


def test_target_hard():
    assert target(NOUL, True) == ([1.0, 0.0], 0)
    assert target(NOUL, "false") == ([0.0, 1.0], 1)
    assert target(CHOICE, "logistics") == ([0.0, 1.0], 1)
    assert target(SCORE, 2) == ([0.0, 0.0, 1.0], 2)


def test_target_soft_and_order():
    gold = {"billing": 0.8, "logistics": 0.2}
    assert target(CHOICE, gold) == ([0.8, 0.2], 0)
    assert target(CHOICE, gold, order=["logistics", "billing"]) == ([0.2, 0.8], 1)
    assert target(SCORE, {0: 0.25, 1: 0.5, 2: 0.25}) == ([0.25, 0.5, 0.25], 1)


def test_check_row_accepts():
    check_row(ROW)
    check_row({"state": "text", "questions": {"q": NOUL}}, require_gold=False)


def mutate(path, value):
    row = copy.deepcopy(ROW)
    node = row
    for key in path[:-1]:
        node = node[key]
    if value is DELETE:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return row


DELETE = object()


@pytest.mark.parametrize("path, value, message", [
    (["state"], 5, "state must be a string or a JSON object"),
    (["questions"], {}, "questions must be a non-empty object"),
    (["questions", "team", "type"], "multi", "type must be one of noul, choice, score"),
    (["questions", "team", "criteria"], {"billing": None}, "at least 2 options"),
    (["questions", "urgency", "criteria"], {"low": None}, "score criteria must be a list"),
    (["questions", "overdue", "criteria"], {"yes": "paid"}, "noul criteria must be null"),
    (["gold", "urgency"], DELETE, "r1/urgency: no gold answer"),
    (["gold", "extra"], 1, "gold for unknown question extra"),
    (["gold", "overdue"], "yes", "noul gold must be true or false"),
    (["gold", "team"], "sales", "gold 'sales' is not one of the options"),
    (["gold", "urgency"], 3, "gold 3 is not one of the options"),
    (["gold", "urgency"], True, "gold True is not one of the options"),
    (["gold", "team"], {"billing": 1.0}, "soft gold needs a probability for each"),
    (["gold", "team"], {"billing": 0.7, "logistics": 0.2}, "sum to 0.9, not 1"),
    (["gold", "team"], {"billing": 1.2, "logistics": -0.2}, "must be non-negative"),
])
def test_check_row_rejects(path, value, message):
    with pytest.raises(ValueError, match=message):
        check_row(mutate(path, value))


def test_check_rows_unique_ids():
    with pytest.raises(ValueError, match="row 1: duplicate id 'r1'"):
        check_rows([ROW, ROW])


@pytest.mark.parametrize("split", ["train", "calib", "test"])
def test_emotion_rows(split):
    path = MIX15 / split / "emotion.jsonl"
    if not path.exists():
        pytest.skip("run python -m examples.datasets.mix15 --sources emotion first")
    with open(path, encoding="utf-8") as f:
        check_rows(json.loads(line) for line in f)
