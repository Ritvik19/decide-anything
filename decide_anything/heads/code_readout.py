"""The code readout head: scores options with the LM head's logits for their answer codes.

Options are shown with codes (" A", " B", ...; `data.encoding.answer_codes`), and the answer line ends with ":". The
LM's next-token logits there, for each option's code token, are the scores a chat model would give when asked to
answer with a letter:

    logit(option k) = lm_head(hidden state at ":")[id of code k]

capped as the LM caps its logits, if it does (Gemma's `final_logit_softcapping` c: c * tanh(logit / c)).

The head keeps a copy of the LM head's rows for the codes. Frozen (`learned=False`), it is a zero-shot readout that
needs no training of its own, and is meaningful under causal reading, the reading the LM was trained with. Learned,
the rows start from the LM's and train.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from ..backbones.loading import hidden_size, text_model
from ..data.encoding import answer_codes
from ..utils import require
from .base import PAD_LOGIT, DecisionHead, HeadInputs, register_head
from .pooling import last_token


def code_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """Token ids of the answer codes with a leading space (" A", " B", ...), in the order options are labeled."""
    return [tokenizer(" " + code, add_special_tokens=False).input_ids[0] for code in answer_codes(tokenizer)]


@register_head("code_readout")
class CodeReadoutHead(DecisionHead):
    """Scores each option by the LM head's logit for its code token at the answer ":".

    Args:
        hidden_size: Width of the backbone's hidden states.
        code_weights: The LM head's rows for the code tokens, `[codes, hidden_size]`.
        code_bias: The LM head's bias for the code tokens, `[codes]`, if it has a bias.
        softcap: The LM's final logit softcap, if it has one.
        learned: Train the rows. If False they stay as copied.
    """

    def __init__(
        self,
        hidden_size: int,
        code_weights: torch.Tensor,
        code_bias: torch.Tensor | None = None,
        softcap: float | None = None,
        *,
        learned: bool = False,
    ):
        super().__init__()
        require(softcap is None or softcap > 0, f"softcap must be positive, got {softcap}")
        self.softcap = softcap
        require(code_weights.ndim == 2 and code_weights.shape[1] == hidden_size,
                f"code_weights must be [codes, {hidden_size}], got {list(code_weights.shape)}")
        weights = code_weights.detach().float().clone()
        bias = torch.zeros(len(weights)) if code_bias is None else code_bias.detach().float().clone()
        if learned:
            self.code_weights = nn.Parameter(weights)
            self.code_bias = nn.Parameter(bias)
        else:
            self.register_buffer("code_weights", weights)
            self.register_buffer("code_bias", bias)

    @classmethod
    def from_backbone(
        cls, backbone: nn.Module, tokenizer: PreTrainedTokenizerBase | None = None, **args
    ) -> CodeReadoutHead:
        """Copy the LM head's rows for the tokenizer's answer codes, and the LM's logit softcap.

        Raises:
            ValueError: If no tokenizer is given.
        """
        require(tokenizer is not None, "the code readout head needs the backbone's tokenizer")
        model = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
        lm_head = model.get_output_embeddings()
        ids = torch.tensor(code_token_ids(tokenizer), device=lm_head.weight.device)
        bias = lm_head.bias[ids] if getattr(lm_head, "bias", None) is not None else None
        softcap = getattr(text_model(backbone).config, "final_logit_softcapping", None)
        return cls(hidden_size(backbone), lm_head.weight[ids], bias, softcap, **args)

    def forward(self, inputs: HeadInputs) -> torch.Tensor:
        """Score every question's options.

        Args:
            inputs: Hidden states and positions. Only the answer ":" positions are read.

        Returns:
            Logits, `[questions, max options]`, `PAD_LOGIT` past each question's options.
        """
        counts = inputs.counts
        width = max(counts)
        require(width <= len(self.code_weights), f"{width} options; the head has {len(self.code_weights)} codes")
        questions = last_token(inputs.hidden, inputs.seqs, inputs.reads)
        logits = questions @ self.code_weights[:width].T + self.code_bias[:width]
        if self.softcap is not None:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        filled = torch.arange(width, device=logits.device) < torch.tensor(counts, device=logits.device)[:, None]
        return logits.masked_fill(~filled, PAD_LOGIT)
