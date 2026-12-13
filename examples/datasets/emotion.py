"""Convert dair-ai/emotion into decision rows.

    python examples/datasets/emotion.py --out data/emotion

Writes train.jsonl, validation.jsonl and test.jsonl. Each row holds one tweet as its state and one choice question
over six emotions, worded as in the decide-anything paper's training mix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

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


def to_row(split: str, index: int, example: dict, names: list[str]) -> dict:
    return {
        "id": f"emotion-{split}-{index:06d}",
        "state": {"text": example["text"]},
        "questions": {"emotion": QUESTION},
        "gold": {"emotion": names[example["label"]]},
        "meta": {"source": DATASET, "split": split},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert dair-ai/emotion into decision rows.")
    parser.add_argument("--out", default="data/emotion", help="output folder")
    parser.add_argument("--revision", default=None, help="dataset revision on the Hub")
    args = parser.parse_args()

    dataset = load_dataset(DATASET, "split", revision=args.revision)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, data in dataset.items():
        names = data.features["label"].names
        if set(names) != set(QUESTION["criteria"]):
            raise ValueError(f"{DATASET} labels {names} do not match the question's options")
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for index, example in enumerate(data):
                f.write(json.dumps(to_row(split, index, example, names), ensure_ascii=False) + "\n")
        print(f"{path}: {len(data):,} rows")


if __name__ == "__main__":
    main()
