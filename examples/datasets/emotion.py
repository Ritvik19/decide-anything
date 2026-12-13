"""Convert dair-ai/emotion into decision rows.

    python -m examples.datasets.emotion --out data/emotion

Writes train.jsonl, validation.jsonl and test.jsonl. Each row holds one tweet as its state and one choice question
over six emotions, worded as in the decide-anything paper's training mix.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset

from decide_anything.data.io import rows_from_dataset, save_rows
from decide_anything.data.schema import check_rows

DATASET = "dair-ai/emotion"
QUESTION = {
    "type": "choice",
    "instructions": "Which emotion does the writer express?",
    "criteria": {
        "sadness": "sad, lonely, guilty or ashamed",
        "joy": "glad, hopeful, pleased or satisfied",
        "love": "loving, tender, romantic or sympathetic",
        "anger": "annoyed, frustrated, resentful or bitter",
        "fear": "scared, nervous, anxious or frightened",
        "surprise": "surprised, amazed, shocked or curious",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert dair-ai/emotion into decision rows.")
    parser.add_argument("--out", default="data/emotion", help="output folder")
    parser.add_argument("--revision", default=None, help="dataset revision on the Hub")
    args = parser.parse_args()

    for split, data in load_dataset(DATASET, "split", revision=args.revision).items():
        rows = list(rows_from_dataset(data, QUESTION, state=["text"], gold="label", question_id="emotion",
                                      id_prefix=f"emotion-{split}", meta={"source": DATASET, "split": split}))
        check_rows(rows)
        path = Path(args.out) / f"{split}.jsonl"
        print(f"{path}: {save_rows(rows, path):,} rows")


if __name__ == "__main__":
    main()
