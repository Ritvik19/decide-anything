"""The candidate head: scores each option with a bilinear term plus a one-layer MLP over its vector and its question's.

    c = LayerNorm_c(option vector),  q = LayerNorm_q(question vector)
    logit(option) = <key(c), query(q)> / sqrt(width)  +  scalar(gelu(candidate_mlp(c) + query_mlp(q)))

This is the CandidateHead of Decision 1.0 / 2.0, with the same parameter names. The bilinear term compares the two
vectors; the MLP term scores interactions a dot product cannot express. The MLP's output layer starts near zero, so
at initialization the head is almost purely bilinear. Unlike the cosine head, logits are unbounded.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import require
from .base import DecisionHead, HeadInputs, pad_scores, register_head
from .pooling import POOLS, Pool, pool


@register_head("candidate")
class CandidateHead(DecisionHead):
    """Bilinear plus MLP scorer over projected question and option vectors.

    Args:
        hidden_size: Width of the backbone's hidden states.
        width: Width of the bilinear and MLP projections.
        pool: How vectors are read (`pooling.pool`): "last" or "mean". The LayerNorms apply to the pooled vectors.
        scalar_init_std: Standard deviation of the MLP output layer's initial weights.
        eps: Epsilon of the LayerNorms.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        width: int = 256,
        pool: Pool = "last",
        scalar_init_std: float = 0.01,
        eps: float = 1e-5,
    ):
        super().__init__()
        require(pool in POOLS, f"pool must be one of {POOLS}, got {pool!r}")
        require(width > 0, f"width must be positive, got {width}")
        self.pool = pool
        self.width = width
        self.candidate_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.query_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.key = nn.Linear(hidden_size, width, bias=False)
        self.query = nn.Linear(hidden_size, width, bias=False)
        self.candidate_mlp = nn.Linear(hidden_size, width)
        self.query_mlp = nn.Linear(hidden_size, width, bias=False)
        self.scalar = nn.Linear(width, 1, bias=False)
        nn.init.normal_(self.scalar.weight, mean=0.0, std=scalar_init_std)

    def forward(self, inputs: HeadInputs) -> torch.Tensor:
        """Score every question's options.

        Args:
            inputs: Hidden states and positions.

        Returns:
            Logits, `[questions, max options]`, `PAD_LOGIT` past each question's options.
        """
        pooled = pool(inputs.hidden, inputs.seqs, inputs.reads, inputs.spans, inputs.qspans, self.pool)
        candidates = self.candidate_norm(pooled.options)
        queries = self.query_norm(pooled.questions)
        counts = torch.tensor(pooled.counts, device=candidates.device)
        query_keys = self.query(queries).repeat_interleave(counts, dim=0)
        query_mlp = self.query_mlp(queries).repeat_interleave(counts, dim=0)
        bilinear = (self.key(candidates) * query_keys).sum(-1) / math.sqrt(self.width)
        mlp = self.scalar(F.gelu(self.candidate_mlp(candidates) + query_mlp)).squeeze(-1)
        return pad_scores(bilinear + mlp, pooled.counts)
