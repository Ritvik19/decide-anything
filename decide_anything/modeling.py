"""The decision model: a backbone reads encoded questions, and a head scores their options.

    Batch ──backbone (bf16 autocast)──> hidden states [sequences, length, H] ──head (fp32)──> logits [questions, K]

What trains (`DecisionModel.prepare_training`):
    full fine-tuning   the decoder layers and the final norm; the embeddings and the LM head stay frozen
    LoRA               the adapters only (`backbones.lora`)
    frozen backbone    nothing in the backbone
and the head's parameters in every case.

`save_pretrained` and `from_pretrained` write and read the folder format of `checkpoint`.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from .backbones.attention import get_attention, hidden_states, set_attention
from .backbones.loading import decoder_layers, final_norm, load_backbone, load_tokenizer, text_model
from .backbones.lora import add_lora, is_lora
from .checkpoint import DecisionModelConfig, is_saved, load, save
from .config import Attention, DecisionConfig, Dtype
from .data.batching import Batch
from .data.templates import build_template
from .heads import DecisionHead, HeadInputs, build_head
from .utils import require


class DecisionModel(nn.Module):
    """A backbone and a decision head.

    Args:
        backbone: A causal LM, or a peft model wrapping one. Its reading (`backbones.attention.set_attention`) is
            kept as it is.
        head: A decision head on the backbone's device.
        tokenizer: The backbone's tokenizer.
        config: The template, temperatures and provenance. None uses the tokenizer's "auto" template, separate
            questions and uncalibrated temperatures.

    Example:
        >>> model = DecisionModel.from_config(DecisionConfig.load("configs/tiny.yaml"))
        >>> logits = model(batch)                                  # [questions, max options]
        >>> model.save_pretrained("runs/tiny/model")
        >>> model = DecisionModel.from_pretrained("runs/tiny/model")
    """

    def __init__(
        self,
        backbone: nn.Module,
        head: DecisionHead,
        tokenizer: PreTrainedTokenizerBase,
        config: DecisionModelConfig | None = None,
    ):
        super().__init__()
        require(isinstance(head, DecisionHead), f"head must be a DecisionHead, got {type(head).__name__}")
        self.backbone = backbone
        self.head = head
        self.tokenizer = tokenizer
        self.config = config or DecisionModelConfig(template=build_template(tokenizer),
                                                    base_model=getattr(backbone, "name_or_path", ""))

    @classmethod
    def from_config(cls, config: DecisionConfig) -> DecisionModel:
        """The model a run trains: a new one on `config.model.name`, or a saved one to continue.

        A new model gets a new head, and LoRA adapters if `config.model.lora` is set, initialized from
        `config.train.seed`. A saved model keeps its head, template and LoRA adapters; with `config.model.lora` set,
        a saved full model gets new adapters, and a saved LoRA model must have the same rank and alpha.

        Args:
            config: The run's settings.

        Returns:
            The model, in eval mode, with every parameter trainable until `prepare_training` is called.

        Raises:
            ValueError: If the config contradicts the saved model: another head kind or head setting, a template other
                than "auto" or the saved one, or LoRA settings other than its own.
        """
        if is_saved(config.model.name):
            return cls._continue(config)
        m = config.model
        tokenizer = load_tokenizer(m)
        backbone = load_backbone(m)
        set_attention(backbone, m.attention or "causal")
        head = build_head(config.head, backbone, tokenizer, seed=config.train.seed)
        if m.lora is not None:
            backbone = add_lora(backbone, m.lora, seed=config.train.seed, revision=m.revision)
        model_config = DecisionModelConfig(template=build_template(tokenizer, config.data.template),
                                           questions=config.data.questions or "separate",
                                           base_model=m.name, revision=m.revision)
        return cls(backbone, head.to(backbone.device), tokenizer, model_config).eval()

    @classmethod
    def _continue(cls, config: DecisionConfig) -> DecisionModel:
        m, folder = config.model, config.model.name
        model = cls.from_pretrained(folder, device=m.device, dtype=m.dtype, attention=m.attention,
                                    trust_remote_code=m.trust_remote_code)
        saved = model.head.config
        require(config.head.kind == saved.kind,
                f"{folder} has a {saved.kind!r} head; set head.kind: {saved.kind} to continue it")
        differ = [f"{k}={saved.args.get(k)!r}" for k, v in config.head.args.items() if saved.args.get(k) != v]
        require(not differ, f"{folder}'s head has {', '.join(differ)}; leave these head.args out or match them")
        template = model.config.template.name
        require(config.data.template in ("auto", template),
                f"{folder} reads the {template!r} template; set data.template to auto or {template}")
        if config.data.questions is not None:
            model.config.questions = config.data.questions
        if m.lora is not None and is_lora(model.backbone):
            pc = model.backbone.peft_config[model.backbone.active_adapter]
            require((pc.r, pc.lora_alpha) == (m.lora.r, m.lora.alpha),
                    f"{folder} has LoRA adapters with r {pc.r}, alpha {pc.lora_alpha}; set model.lora to match, or "
                    "remove model.lora to continue them")
        elif m.lora is not None:
            model.backbone = add_lora(model.backbone, m.lora, seed=config.train.seed)
        return model

    @classmethod
    def from_pretrained(
        cls,
        folder: str | Path,
        *,
        device: str = "auto",
        dtype: Dtype = "auto",
        attention: Attention | None = None,
        trust_remote_code: bool = False,
    ) -> DecisionModel:
        """Load a saved decision model (`checkpoint`).

        Args:
            folder: A folder written by `save_pretrained`.
            device: "auto" (CUDA, then MPS, then CPU) or an explicit device such as "cuda:1".
            dtype: Backbone weight dtype, as `config.ModelConfig.dtype`.
            attention: Read differently from how the model was saved. None reads as saved.
            trust_remote_code: Run modeling code shipped with the backbone's repository.

        Returns:
            The model, in eval mode.

        Raises:
            ValueError: If `folder` holds no saved decision model.
        """
        return cls(*load(folder, device=device, dtype=dtype, attention=attention,
                         trust_remote_code=trust_remote_code)).eval()

    def save_pretrained(self, folder: str | Path) -> None:
        """Save the model as a folder that `from_pretrained` loads back to the same scores (`checkpoint.save`).

        Raises:
            ValueError: If the head has no config, or `folder` holds the backbone under the LoRA adapters.
        """
        save(folder, self.backbone, self.head, self.tokenizer, self.config)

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
