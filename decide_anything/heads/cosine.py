"""The cosine head: scores each option by the scaled cosine between its vector and its question's.

    question vector  = pooled hidden state ── RMSNorm ── question projection (H -> width) ── RMSNorm
    option vector    = pooled hidden state ── RMSNorm ── option projection   (H -> width) ── RMSNorm
    logit(option)    = scale * mean(question vector * option vector)

An RMSNorm with unit gain leaves a vector with mean square 1, so the mean of the product of two normed vectors is
their cosine. The norms' learned gains weight the dimensions. The scale, learned in log space and capped, sets how
sharp the softmax over options is.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..utils import require
from .base import DecisionHead, HeadInputs, pad_scores, register_head
from .pooling import POOLS, Pool, pool


@register_head("cosine")
class CosineHead(DecisionHead):
    """Scaled cosine between projected question and option vectors.

    Args:
        hidden_size: Width of the backbone's hidden states.
        width: Width of the projected vectors.
        pool: How vectors are read (`pooling.pool`): "last" or "mean".
        init_scale: Initial scale.
        max_scale: Upper bound on the scale.
        eps: Epsilon of the RMSNorms.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        width: int = 256,
        pool: Pool = "last",
        init_scale: float = 10.0,
        max_scale: float = 100.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        require(pool in POOLS, f"pool must be one of {POOLS}, got {pool!r}")
        require(width > 0, f"width must be positive, got {width}")
        require(0 < init_scale <= max_scale, f"need 0 < init_scale <= max_scale, got {init_scale} and {max_scale}")
        self.pool = pool
        self.max_scale = max_scale
        self.hidden_norm = nn.RMSNorm(hidden_size, eps=eps)
        self.question_projection = nn.Linear(hidden_size, width, bias=False)
        self.option_projection = nn.Linear(hidden_size, width, bias=False)
        self.question_norm = nn.RMSNorm(width, eps=eps)
        self.option_norm = nn.RMSNorm(width, eps=eps)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(init_scale)))

    @property
    def scale(self) -> torch.Tensor:
        """The scale in use: `exp(logit_scale)`, capped at `max_scale`."""
        return self.logit_scale.clamp(max=math.log(self.max_scale)).exp()

    def forward(self, inputs: HeadInputs) -> torch.Tensor:
        """Score every question's options.

        Args:
            inputs: Hidden states and positions.

        Returns:
            Logits, `[questions, max options]`, each in `[-scale, scale]` and `PAD_LOGIT` past a question's options.
        """
        pooled = pool(inputs.hidden, inputs.seqs, inputs.reads, inputs.spans, inputs.qspans, self.pool,
                      transform=self.hidden_norm)
        questions = self.question_norm(self.question_projection(pooled.questions))
        options = self.option_norm(self.option_projection(pooled.options))
        counts = torch.tensor(pooled.counts, device=questions.device)
        cosines = (questions.repeat_interleave(counts, dim=0) * options).mean(-1)
        return pad_scores(self.scale * cosines, pooled.counts)
