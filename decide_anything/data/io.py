"""Reading and writing rows, and mapping datasets such as Hugging Face's into rows."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from ..utils import require
from .schema import Question, Row, check_row

Example = dict[str, Any]


def expand_paths(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    """Files as given, and every `*.jsonl` file below each folder in sorted order.

    Args:
        paths: One path, or several.

    Returns:
        The files, in order.

    Raises:
        ValueError: If a path does not exist, or a folder holds no `.jsonl` file.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files: list[Path] = []
    for path in map(Path, paths):
        require(path.exists(), f"{path} does not exist")
        if path.is_dir():
            found = sorted(path.rglob("*.jsonl"))
            require(bool(found), f"{path} holds no .jsonl file")
            files += found
        else:
            files.append(path)
    return files


def load_rows(
    paths: str | Path | Iterable[str | Path],
    max_rows: int = 0,
    check: bool = True,
    require_gold: bool = True,
) -> list[Row]:
    """Read rows from `.jsonl` files and folders, in a fixed order.

    Files are read in the order given, the files below a folder in sorted order. Blank lines are skipped.

    Args:
        paths: Files or folders.
        max_rows: Stop after this many rows. 0 reads every row.
        check: Validate each row with `schema.check_row`, and require row ids to be unique across all files.
        require_gold: Require a gold answer for every question. False for rows to predict on.

    Returns:
        The rows.

    Raises:
        ValueError: If a path does not exist, a line is not valid JSON, or a row fails validation. The message
            starts with the file and line.
    """
    rows: list[Row] = []
    seen: set[str] = set()
    for path in expand_paths(paths):
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if check:
                        check_row(row, require_gold=require_gold)
                        rid = row.get("id")
                        if rid is not None:
                            require(rid not in seen, f"duplicate id {rid!r}")
                            seen.add(rid)
                except ValueError as error:  # json.JSONDecodeError is a ValueError
                    raise ValueError(f"{path}:{line_number}: {error}") from None
                rows.append(row)
                if max_rows and len(rows) == max_rows:
                    return rows
    return rows


def save_rows(rows: Iterable[Row], path: str | Path) -> int:
    """Write rows to a `.jsonl` file, one JSON object per line, creating its parent folders.

    Returns:
        The number of rows written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def rows_from_dataset(
    dataset: Iterable[Example],
    question: Question,
    *,
    state: str | Sequence[str] | Callable[[Example], str | dict[str, Any]],
    gold: str | Callable[[Example], Any],
    question_id: str = "answer",
    id_prefix: str = "row",
    meta: dict[str, Any] | None = None,
) -> Iterator[Row]:
    """Map the examples of a dataset, such as a Hugging Face `datasets.Dataset`, into rows of one question each.

    Args:
        dataset: Examples as dicts.
        question: The question asked about every example.
        state: Where each row's state comes from. A column name uses that column's value; a list of column names
            builds a JSON object of those columns; a callable builds the state from the example.
        gold: Where each row's gold answer comes from. A column name uses its value, mapped to the label's name when
            the column is a `datasets.ClassLabel`. A callable computes the answer from the example.
        question_id: The question's id in every row.
        id_prefix: Row ids are `f"{id_prefix}-{index:06d}"`.
        meta: Copied into every row's `meta`.

    Yields:
        One row per example, in dataset order. Rows are not validated; `schema.check_rows` does that.

    Example:
        >>> test = load_dataset("dair-ai/emotion", split="test")
        >>> rows = rows_from_dataset(test, question, state=["text"], gold="label", question_id="emotion")
    """
    names = _class_names(dataset, gold) if isinstance(gold, str) else None
    for index, example in enumerate(dataset):
        if callable(state):
            value = state(example)
        elif isinstance(state, str):
            value = example[state]
        else:
            value = {column: example[column] for column in state}
        answer = gold(example) if callable(gold) else example[gold]
        if names is not None:
            answer = names[answer]
        row: Row = {
            "id": f"{id_prefix}-{index:06d}",
            "state": value,
            "questions": {question_id: question},
            "gold": {question_id: answer},
        }
        if meta is not None:
            row["meta"] = dict(meta)
        yield row


def _class_names(dataset: Any, column: str) -> list[str] | None:
    """The label names of a `datasets.ClassLabel` column, or None for any other column or dataset."""
    features = getattr(dataset, "features", None)
    feature = features.get(column) if features is not None else None
    return getattr(feature, "names", None)
