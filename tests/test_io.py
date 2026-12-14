import json
from pathlib import Path

import pytest
from datasets import ClassLabel, Dataset, Features, Value

from decide_anything.data.io import expand_paths, load_rows, rows_from_dataset, save_rows

EMOTION = {split: Path(__file__).resolve().parents[1] / "data" / "mix15" / split / "emotion.jsonl"
           for split in ("train", "calib", "test")}
QUESTION = {"type": "choice", "instructions": "Which sentiment?", "criteria": {"neg": None, "pos": None}}


def make_row(rid, gold="pos"):
    return {"id": rid, "state": f"text {rid}", "questions": {"s": QUESTION}, "gold": {"s": gold}}


def write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path):
    a = write(tmp_path / "a.jsonl", [json.dumps(make_row("a0")), "", json.dumps(make_row("a1"))])
    write(tmp_path / "folder" / "z.jsonl", [json.dumps(make_row("z0"))])
    write(tmp_path / "folder" / "sub" / "b.jsonl", [json.dumps(make_row("b0"))])
    return a, tmp_path / "folder"


def test_expand_paths(files):
    a, folder = files
    assert expand_paths(a) == [a]
    assert expand_paths([a, folder]) == [a, folder / "sub" / "b.jsonl", folder / "z.jsonl"]


def test_expand_paths_errors(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        expand_paths(tmp_path / "missing.jsonl")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="holds no .jsonl file"):
        expand_paths(tmp_path / "empty")


def test_load_rows_order_and_max_rows(files):
    a, folder = files
    assert [r["id"] for r in load_rows([a, folder])] == ["a0", "a1", "b0", "z0"]
    assert [r["id"] for r in load_rows([a, folder], max_rows=3)] == ["a0", "a1", "b0"]


def test_load_rows_errors_name_file_and_line(tmp_path):
    bad_json = write(tmp_path / "bad.jsonl", [json.dumps(make_row("r0")), "{not json"])
    with pytest.raises(ValueError, match=r"bad\.jsonl:2: "):
        load_rows(bad_json)
    bad_row = write(tmp_path / "row.jsonl", [json.dumps(make_row("r0", gold="meh"))])
    with pytest.raises(ValueError, match=r"row\.jsonl:1: r0/s: gold 'meh' is not one of the options"):
        load_rows(bad_row)


def test_load_rows_duplicate_ids_across_files(tmp_path):
    a = write(tmp_path / "a.jsonl", [json.dumps(make_row("r0"))])
    b = write(tmp_path / "b.jsonl", [json.dumps(make_row("r0"))])
    with pytest.raises(ValueError, match=r"b\.jsonl:1: duplicate id 'r0'"):
        load_rows([a, b])


def test_load_rows_without_checks_or_gold(tmp_path):
    no_gold = {"id": "q", "state": "s", "questions": {"s": QUESTION}}
    path = write(tmp_path / "x.jsonl", [json.dumps(no_gold)])
    assert load_rows(path, require_gold=False) == [no_gold]
    with pytest.raises(ValueError, match="gold must be an object"):
        load_rows(path)
    assert load_rows(write(tmp_path / "y.jsonl", ["[1, 2]"]), check=False) == [[1, 2]]


def test_save_rows_round_trip(tmp_path):
    rows = [make_row("r0"), make_row("r1", gold="neg")]
    assert save_rows(rows, tmp_path / "out" / "rows.jsonl") == 2
    assert load_rows(tmp_path / "out" / "rows.jsonl") == rows


def test_rows_from_dataset_columns_and_callables():
    data = [{"text": "great", "stars": 5}, {"text": "awful", "stars": 1}]
    rows = list(rows_from_dataset(data, QUESTION, state="text", gold=lambda ex: "pos" if ex["stars"] > 3 else "neg",
                                  question_id="s", id_prefix="reviews", meta={"source": "toy"}))
    assert rows[1] == {"id": "reviews-000001", "state": "awful", "questions": {"s": QUESTION},
                       "gold": {"s": "neg"}, "meta": {"source": "toy"}}
    rows = list(rows_from_dataset(data, QUESTION, state=["text", "stars"], gold=lambda ex: "pos"))
    assert rows[0]["state"] == {"text": "great", "stars": 5}
    assert rows[0]["id"] == "row-000000" and "meta" not in rows[0]
    assert list(rows_from_dataset(data, QUESTION, state=lambda ex: ex["text"].upper(), gold=lambda ex: "pos"))[0][
        "state"] == "GREAT"


def test_rows_from_dataset_class_label():
    features = Features({"text": Value("string"), "label": ClassLabel(names=["neg", "pos"])})
    dataset = Dataset.from_dict({"text": ["bad", "good"], "label": [0, 1]}, features=features)
    rows = list(rows_from_dataset(dataset, QUESTION, state=["text"], gold="label", question_id="s"))
    assert [r["gold"]["s"] for r in rows] == ["neg", "pos"]


@pytest.mark.skipif(not EMOTION["train"].exists(),
                    reason="run python -m examples.datasets.mix15 --sources emotion first")
def test_load_emotion():
    rows = load_rows(EMOTION["train"], max_rows=2000)
    assert len(rows) == 2000 and all(r["id"].startswith("emotion-train-") for r in rows)
    # Ids are unique across the files, so no calibration row is also a train row.
    assert len(load_rows([p for p in EMOTION.values() if p.exists()])) == 18_000
