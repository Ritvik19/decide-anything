"""Decision heads: the part of a decision model that scores options, built by name from a registry."""

from .base import PAD_LOGIT, DecisionHead, HeadInputs, build_head, head_class, pad_scores, register_head
from .candidate import CandidateHead
from .code_readout import CodeReadoutHead
from .cosine import CosineHead

__all__ = [
    "PAD_LOGIT",
    "CandidateHead",
    "CodeReadoutHead",
    "CosineHead",
    "DecisionHead",
    "HeadInputs",
    "build_head",
    "head_class",
    "pad_scores",
    "register_head",
]
