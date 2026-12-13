"""The decision model: a backbone reads encoded questions, and a head scores their options.

    Batch ──backbone (bf16 autocast)──> hidden states [sequences, length, H] ──head (fp32)──> logits [questions, K]

What trains (`DecisionModel.prepare_training`):
    full fine-tuning   the decoder layers and the final norm; the embeddings and the LM head stay frozen
    LoRA               the adapters only (`backbones.lora`)
    frozen backbone    nothing in the backbone
and the head's parameters in every case.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from .backbones.attention import get_attention, hidden_states, set_attention
from .backbones.loading import decoder_layers, final_norm, load_backbone, load_tokenizer, text_model
from .backbones.lora import add_lora, is_lora
from .config import Attention, DecisionConfig
from .data.batching import Batch
from .heads import DecisionHead, HeadInputs, build_head
from .utils import require


class DecisionModel(nn.Module):
    """A backbone and a decision head.

    Args:
        backbone: A causal LM, or a peft model wrapping one. Its reading (`backbones.attention.set_attention`) is
            kept as it is.
        head: A decision head on the backbone's device.
        tokenizer: The backbone's tokenizer.

    Example:
        >>> model = DecisionModel.from_config(DecisionConfig.load("configs/tiny.yaml"))
        >>> logits = model(batch)                                  # [questions, max options]
    """

    def __init__(self, backbone: nn.Module, head: DecisionHead, tokenizer: PreTrainedTokenizerBase):
        super().__init__()
        require(isinstance(head, DecisionHead), f"head must be a DecisionHead, got {type(head).__name__}")
        self.backbone = backbone
        self.head = head
        self.tokenizer = tokenizer

    @classmethod
    def from_config(cls, config: DecisionConfig) -> DecisionModel:
        """Load `config.model`'s backbone and tokenizer and add a new head, and LoRA adapters if configured.

        The head and the adapters are initialized from `config.train.seed`.

        Args:
            config: The run's settings.

        Returns:
            The model, in eval mode, with every parameter trainable until `prepare_training` is called.
        """
        tokenizer = load_tokenizer(config.model)
        backbone = load_backbone(config.model)
        set_attention(backbone, config.model.attention)
        head = build_head(config.head, backbone, tokenizer, seed=config.train.seed)
        if config.model.lora is not None:
            backbone = add_lora(backbone, config.model.lora, seed=config.train.seed)
        return cls(backbone, head.to(backbone.device), tokenizer).eval()

    @property
    def device(self) -> torch.device:
        """The device of the backbone's weights."""
        return next(self.backbone.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        """The dtype of the backbone's weights."""
        return text_model(self.backbone).dtype

    @property
    def attention(self) -> Attention:
        """How the backbone reads: "causal" or "noncausal"."""
        return get_attention(self.backbone)

    def autocast(self) -> contextlib.AbstractContextManager:
        """bf16 autocast on the model's device when the backbone is bf16; a no-op otherwise.

        Under it, fp32 LoRA adapters compute in bf16, as the weights they sit next to.
        """
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16)

    def forward(self, batch: Batch) -> torch.Tensor:
        """Score every question in a batch.

        Args:
            batch: A collated batch, on any device.

        Returns:
            Logits, `[questions, max options]`, float32, `PAD_LOGIT` past each question's options.
        """
        batch = batch.to(self.device)
        with self.autocast():
            hidden = hidden_states(self.backbone, batch.input_ids, batch.attention_mask)
        return self.head(HeadInputs.from_batch(hidden, batch))

    def prepare_training(self, *, freeze_backbone: bool = False, gradient_checkpointing: bool = True) -> None:
        """Choose what trains and how activations are kept.

        Args:
            freeze_backbone: Train the head only. Otherwise LoRA adapters train if the backbone has them, else the
                decoder layers and the final norm.
            gradient_checkpointing: Keep only each decoder layer's input in the forward pass and recompute the rest
                in the backward pass.

        Raises:
            ValueError: If `freeze_backbone` is set on a backbone with LoRA adapters, or if nothing would train.
        """
        require(not (freeze_backbone and is_lora(self.backbone)),
                "freeze_backbone with LoRA adapters would train neither the backbone nor the adapters")
        self.backbone.requires_grad_(False)
        if is_lora(self.backbone):
            for name, parameter in self.backbone.named_parameters():
                parameter.requires_grad_("lora_" in name)
        elif not freeze_backbone:
            model = text_model(self.backbone)
            decoder_layers(model).requires_grad_(True)
            final_norm(model).requires_grad_(True)
        self.head.requires_grad_(True)
        require(self.num_parameters(only_trainable=True) > 0,
                f"nothing to train: the {self.head.kind} head has no parameters and the backbone is frozen")
        if gradient_checkpointing and not freeze_backbone:
            self.backbone.activation_checkpointing_enable({"use_reentrant": False})
        elif self.backbone.is_activation_checkpointing:
            self.backbone.activation_checkpointing_disable()

    def num_parameters(self, only_trainable: bool = False) -> int:
        """Number of parameters, backbone and head; only those that train if `only_trainable`."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not only_trainable)
