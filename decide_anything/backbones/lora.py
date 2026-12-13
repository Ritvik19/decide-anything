"""LoRA: low-rank adapters on a frozen backbone.

Next to each adapted linear layer `W` sits a trainable pair `A` (`[r, in]`) and `B` (`[out, r]`), and the layer
computes `W x + (alpha / r) B A x`. `A` starts random and `B` starts at zero, so before training the adapted backbone
computes exactly what the backbone does. Only the pairs train, which keeps the optimizer state small.

Adapters are added with peft. By default every linear layer inside the text decoder's layers is adapted: attention,
MLP and recurrent-layer projections alike, whatever the family names them. The LM head, the embeddings and the towers
of a multimodal model are not.
"""

from __future__ import annotations

import re

import peft
import torch.nn as nn
from peft.tuners.lora import LoraLayer
from transformers import PreTrainedModel

from ..config import LoraConfig
from ..utils import require, seeded
from .loading import decoder_layers, text_model


def default_targets(backbone: nn.Module) -> str:
    """A pattern for the module names of every linear layer inside the backbone's text decoder layers.

    Args:
        backbone: A language model (`loading.load_backbone`).

    Returns:
        A regex for peft's `target_modules`, fully matched against module names, such as
        `r"model\\.layers\\.\\d+\\.(?:.*\\.)?(?:down_proj|gate_proj|k_proj|o_proj|q_proj|up_proj|v_proj)"`. It is
        anchored at the decoder's layer list (`model.language_model.layers` in a multimodal model), so a tower's layers
        never match.

    Raises:
        ValueError: If the decoder layers hold no linear layer.
    """
    layers = decoder_layers(text_model(backbone))
    path = next(name for name, module in backbone.named_modules() if module is layers)
    names = sorted({name.rsplit(".", 1)[-1] for name, module in layers.named_modules()
                    if isinstance(module, nn.Linear)})
    require(names, f"{type(backbone).__name__}: no linear layers to adapt")
    return rf"{re.escape(path)}\.\d+\.(?:.*\.)?(?:{'|'.join(map(re.escape, names))})"


def add_lora(backbone: PreTrainedModel, config: LoraConfig, seed: int, revision: str | None = None) -> peft.PeftModel:
    """Add LoRA adapters to a backbone.

    The backbone's modules are adapted in place, so settings made on them before (such as `attention.set_attention`)
    carry over. Adapters on a bfloat16 backbone are kept in float32.

    Args:
        backbone: A causal LM.
        config: Rank, scaling, dropout and targets (`config.targets`, else `default_targets`).
        seed: Seed for the initial `A` matrices. The global random state is left as it was.
        revision: The backbone's Hub revision, recorded with the adapters (`peft_config.revision`) next to its name
            (`peft_config.base_model_name_or_path`).

    Returns:
        The backbone wrapped as a peft model.

    Raises:
        ValueError: If the backbone already has adapters, or the targets match no module.
    """
    require(not is_lora(backbone), "the backbone already has LoRA adapters")
    peft_config = peft.LoraConfig(
        r=config.r,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        bias="none",
        target_modules=config.targets or default_targets(backbone),
    )
    with seeded(seed):
        return peft.get_peft_model(backbone, peft_config, revision=revision)


def is_lora(backbone: nn.Module) -> bool:
    """Whether the backbone carries peft adapters."""
    return isinstance(backbone, peft.PeftModel)


def lora_modules(backbone: nn.Module) -> list[str]:
    """Names of the adapted modules, in model order. Empty for a backbone without adapters."""
    if not is_lora(backbone):
        return []
    prefix = "base_model.model."
    return [name.removeprefix(prefix) for name, module in backbone.named_modules()
            if isinstance(module, LoraLayer)]


def merge_lora(backbone: peft.PeftModel) -> PreTrainedModel:
    """Fold each adapter into its layer (`W + (alpha / r) B A`) and return the plain causal LM.

    The result computes what the adapted backbone did, up to rounding in the backbone's dtype.

    Raises:
        ValueError: If the backbone has no adapters.
    """
    require(is_lora(backbone), "the backbone has no LoRA adapters to merge")
    return backbone.merge_and_unload()
