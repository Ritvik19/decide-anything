"""Download dair-ai/decide-anything-mix15, the decide-anything paper's 15 training sources, as decision rows.

    python -m examples.datasets.mix15 --out data/mix15
    python -m examples.datasets.mix15 --out data/mix15 --sources emotion sst5
    python -m examples.datasets.mix15 --out data/mix15-10k --max-train-rows 10000

Writes <out>/train/<source>.jsonl and <out>/test/<source>.jsonl in the Hub files' row order. The Hub files store
`state`, `questions`, `gold` and `meta` as JSON strings; the rows written here hold them decoded, without `meta`
where it is null. With --max-train-rows, each source's train file keeps a seeded random sample of that many rows,
in file order; test files are kept whole. The 15 sources take 2.3 GB, 1.1 GB of it
procedural_typed_decisions/train.jsonl. Downloads stay in the Hugging Face cache.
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


def sample(rows: Iterable[Row], total: int, keep: int, seed: int) -> Iterator[Row]:
    """A seeded random sample of `keep` of `total` rows, in their original order. All of them if `keep` >= `total`."""
    chosen = set(random.Random(seed).sample(range(total), keep)) if keep < total else None
    return (row for index, row in enumerate(rows) if chosen is None or index in chosen)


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
    parser.add_argument("--seed", type=int, default=0, help="seed of the --max-train-rows sample")
    args = parser.parse_args(argv)

    for source in args.sources:
        for split in SPLITS:
            hub_file = hf_hub_download(DATASET, f"{source}/{split}.jsonl", repo_type="dataset",
                                       revision=args.revision)
            path = Path(args.out) / split / f"{source}.jsonl"
            partial = path.with_name(path.name + ".part")  # not a *.jsonl file, so never read as data
            rows = read_rows(hub_file)
            if split == "train" and args.max_train_rows:
                rows = sample(rows, count_lines(hub_file), args.max_train_rows, args.seed)
            count = save_rows(rows, partial)
            partial.replace(path)
            print(f"{path}: {count:,} rows")


if __name__ == "__main__":
    main()
