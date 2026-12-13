"""A head of your own: register it under a name, then select it with `head.kind`.

    python -m examples.custom_head configs/tiny.yaml [KEY=VALUE ...]

`PairMLPHead` scores each option with a small MLP over its projected vector, its question's, and their product.
The trainer, checkpoints and predictor need no change. A saved folder records `head.kind: pair_mlp`; the module that
registers the head must be imported before the folder is loaded.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch
import torch.nn as nn

from decide_anything import DecisionHead, HeadInputs, register_head
from decide_anything.heads import pad_scores
from decide_anything.heads.pooling import Pool, pool
from examples.quickstart import main as quickstart


@register_head("pair_mlp")
class PairMLPHead(DecisionHead):
    """An MLP over each option's vector, its question's vector and their elementwise product.

    Args:
        hidden_size: Width of the backbone's hidden states.
        width: Width of the projected vectors and of the MLP's hidden layer.
        pool: "last" or "mean" (`heads.pooling.pool`).
    """

    def __init__(self, hidden_size: int, *, width: int = 128, pool: Pool = "last"):
        super().__init__()
        self.pool = pool
        self.norm = nn.RMSNorm(hidden_size)
        self.question = nn.Linear(hidden_size, width)
        self.option = nn.Linear(hidden_size, width)
        self.score = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, inputs: HeadInputs) -> torch.Tensor:
        pooled = pool(inputs.hidden, inputs.seqs, inputs.reads, inputs.spans, inputs.qspans, self.pool,
                      transform=self.norm)
        counts = torch.tensor(pooled.counts, device=pooled.questions.device)
        questions = self.question(pooled.questions).repeat_interleave(counts, dim=0)
        options = self.option(pooled.options)
        scores = self.score(torch.cat([questions, options, questions * options], dim=-1)).squeeze(-1)
        return pad_scores(scores, pooled.counts)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and query a decision model with the pair_mlp head.")
    parser.add_argument("config", help="a YAML recipe")
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE", help="dotted settings, applied last")
    args = parser.parse_args(argv)
    quickstart([args.config, "head.kind=pair_mlp", *args.overrides])


if __name__ == "__main__":
    main()
