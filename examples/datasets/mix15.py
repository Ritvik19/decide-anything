"""Download dair-ai/decide-anything-mix15, the decide-anything paper's 15 training sources, as decision rows.

    python -m examples.datasets.mix15 --out data/mix15
    python -m examples.datasets.mix15 --out data/mix15 --sources emotion sst5
    python -m examples.datasets.mix15 --out data/mix15-10k --max-train-rows 10000 --calib-rows 400

Writes <out>/train/<source>.jsonl and <out>/test/<source>.jsonl in the Hub files' row order. The Hub files store
`state`, `questions`, `gold` and `meta` as JSON strings; the rows written here hold them decoded, without `meta`
where it is null. With --calib-rows, a seeded random sample of each source's train rows moves to
<out>/calib/<source>.jsonl, the held-out rows for fitting temperatures. With --max-train-rows, each source's train
file keeps a seeded random sample of that many of the remaining rows. Samples keep file order; test files are kept
whole. The 15 sources take 2.3 GB, 1.1 GB of it procedural_typed_decisions/train.jsonl. Downloads stay in the
Hugging Face cache.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from decide_anything.data.io import save_rows
from decide_anything.data.schema import Row, check_row

DATASET = "dair-ai/decide-anything-mix15"
SOURCES = ("boolq", "sst5", "emotion", "snli", "mnli", "massive_en", "banking77", "clinc150", "tydiqa", "cosmosqa",
           "squad2", "helpsteer2", "oasst1", "typed_decisions", "procedural_typed_decisions")
SPLITS = ("train", "test")


def decode(record: dict[str, Any]) -> Row:
    """A Hub record as a row: `id`, and the JSON-string fields decoded, leaving out the null ones."""
    row: Row = {"id": record["id"]}
    for key in ("state", "questions", "gold", "meta"):
        if record.get(key) is not None:
            row[key] = json.loads(record[key])
    return row


def read_rows(path: str | Path) -> Iterator[Row]:
    """Decode and check the records of a Hub `.jsonl` file, in order.

    Raises:
        ValueError: If a line is not valid JSON or a row fails `schema.check_row`. The message starts with the file
            and line.
    """
    with Path(path).open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = decode(json.loads(line))
                check_row(row)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from None
            yield row


def split_train(total: int, calib_rows: int, max_train_rows: int, seed: int) -> tuple[set[int], set[int]]:
    """Positions of the calibration rows and of the train rows kept, out of `total` train rows.

    One generator seeded with `seed` draws `calib_rows` positions for calibration, then `max_train_rows` of the rest
    for training. With `calib_rows` 0, the train rows are `random.Random(seed).sample(range(total), max_train_rows)`.

    Args:
        total: Train rows in the file.
        calib_rows: Rows to hold out for calibration, fewer than `total`.
        max_train_rows: Train rows to keep of the rest. 0, or at least what is left, keeps them all.
        seed: The generator's seed.

    Returns:
        The calibration positions and the train positions; the two never overlap.

    Raises:
        ValueError: If `calib_rows` is not 0 and not below `total`.
    """
    if calib_rows and calib_rows >= total:
        raise ValueError(f"--calib-rows {calib_rows} leaves no train rows: the file has {total:,}")
    rng = random.Random(seed)
    calib = set(rng.sample(range(total), calib_rows))
    rest = [index for index in range(total) if index not in calib]
    if max_train_rows and max_train_rows < len(rest):
        return calib, {rest[index] for index in rng.sample(range(len(rest)), max_train_rows)}
    return calib, set(rest)


def take(rows: Iterable[Row], positions: set[int]) -> Iterator[Row]:
    """The rows at `positions`, in order."""
    return (row for index, row in enumerate(rows) if index in positions)


def write(rows: Iterable[Row], path: Path) -> None:
    """Save rows to `path` by way of a `.part` file, so an interrupted run leaves no partial `.jsonl` file."""
    partial = path.with_name(path.name + ".part")  # not a *.jsonl file, so never read as data
    count = save_rows(rows, partial)
    partial.replace(path)
    print(f"{path}: {count:,} rows")


def count_lines(path: str | Path) -> int:
    with Path(path).open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=f"Download {DATASET} as decision rows.")
    parser.add_argument("--out", default="data/mix15", help="output folder")
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES, metavar="SOURCE",
                        help=f"sources to download (default: all): {', '.join(SOURCES)}")
    parser.add_argument("--revision", default=None, help="dataset revision on the Hub")
    parser.add_argument("--max-train-rows", type=int, default=0,
                        help="keep a seeded random sample of this many train rows per source (default 0: all)")
    parser.add_argument("--calib-rows", type=int, default=0,
                        help="move a seeded random sample of this many train rows per source to <out>/calib "
                             "(default 0: none)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the --calib-rows and --max-train-rows samples")
    args = parser.parse_args(argv)
    if args.max_train_rows < 0 or args.calib_rows < 0:
        parser.error("--max-train-rows and --calib-rows must be at least 0")

    out = Path(args.out)
    for source in args.sources:
        for split in SPLITS:
            hub_file = hf_hub_download(DATASET, f"{source}/{split}.jsonl", repo_type="dataset",
                                       revision=args.revision)
            rows = read_rows(hub_file)
            if split == "train":
                calib_path = out / "calib" / f"{source}.jsonl"
                if args.calib_rows or args.max_train_rows:
                    try:
                        calib, keep = split_train(count_lines(hub_file), args.calib_rows, args.max_train_rows,
                                                  args.seed)
                    except ValueError as error:
                        parser.error(f"{source}: {error}")
                    if calib:
                        write(take(read_rows(hub_file), calib), calib_path)
                    rows = take(rows, keep)
                if not args.calib_rows and calib_path.exists():
                    calib_path.unlink()  # held out by an earlier run, and now part of train
                    print(f"{calib_path}: removed")
            write(rows, out / split / f"{source}.jsonl")


if __name__ == "__main__":
    main()
