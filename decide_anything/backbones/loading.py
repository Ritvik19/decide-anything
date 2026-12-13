"""Loading a backbone and its tokenizer, and finding the parts of a causal LM that a decision model uses.

A backbone is a Hugging Face causal LM, loaded whole so that a trained one saves as a standard causal LM checkpoint.
Only its decoder stack runs (`text_model`): embeddings, layers and final norm, giving one hidden state per token. The
LM head is never run.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from ..config import ModelConfig
from ..utils import require, resolve_device, resolve_dtype

FINAL_NORM_NAMES = ("norm", "embedding_norm", "final_layernorm", "final_layer_norm", "ln_f")


def hub_kwargs(config: ModelConfig) -> dict[str, Any]:
    """Keyword arguments for `from_pretrained`: the revision and whether to run the repository's own code."""
    return {"revision": config.revision, "trust_remote_code": config.trust_remote_code}


def load_tokenizer(config: ModelConfig) -> PreTrainedTokenizerBase:
    """The tokenizer of `config.name`, a Hub id or a local folder."""
    return AutoTokenizer.from_pretrained(config.name, **hub_kwargs(config))


def load_backbone(config: ModelConfig) -> PreTrainedModel:
    """Load the causal LM of `config.name` onto `config.device`, in `config.dtype`.

    Multimodal checkpoints load as their text-only causal LM where transformers maps one (Qwen3.5). The KV cache is
    turned off: every forward pass reads whole sequences.

    Args:
        config: The model settings. `device` and `dtype` "auto" resolve through `utils.resolve_device` and
            `utils.resolve_dtype`.

    Returns:
        The causal LM, in eval mode.
    """
    device = resolve_device(config.device)
    backbone = AutoModelForCausalLM.from_pretrained(
        config.name, dtype=resolve_dtype(config.dtype, device), device_map=device, **hub_kwargs(config)
    )
    backbone.config.use_cache = False
    return backbone


def text_model(backbone: nn.Module) -> nn.Module:
    """The decoder stack of a causal LM: embeddings, layers and final norm, without the LM head.

    Args:
        backbone: A causal LM, or a peft model wrapping one.

    Returns:
        The decoder module. Called with `input_ids` and `attention_mask`, its `last_hidden_state` is what the LM head
        would read.
    """
    if hasattr(backbone, "get_base_model"):
        backbone = backbone.get_base_model()
    return backbone.get_decoder()


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The layers of a decoder stack (`text_model`).

    Raises:
        ValueError: If it has no `layers` list.
    """
    layers = getattr(model, "layers", None)
    require(isinstance(layers, nn.ModuleList), f"{type(model).__name__} has no `layers` list")
    return layers


def final_norm(model: nn.Module) -> nn.Module:
    """The norm a decoder stack (`text_model`) applies after its last layer.

    Raises:
        ValueError: If it has none of the `FINAL_NORM_NAMES`.
    """
    for name in FINAL_NORM_NAMES:
        module = getattr(model, name, None)
        if isinstance(module, nn.Module):
            return module
    raise ValueError(f"{type(model).__name__} has no final norm; looked for {', '.join(FINAL_NORM_NAMES)}")


def hidden_size(backbone: nn.Module) -> int:
    """The width of the backbone's hidden states."""
    return text_model(backbone).config.hidden_size
