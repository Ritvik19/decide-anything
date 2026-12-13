"""How a backbone reads a sequence: left to right ("causal"), or in both directions ("noncausal").

Causal reading is how the LM was pretrained: a token sees only the tokens before it, so a state is read before the
question about it. Noncausal reading lets every full-attention layer see the whole sequence. Other layer kinds keep
their own reading: recurrent layers (linear attention, short convolutions) are left to right by construction, and
sliding-window layers keep their causal window. A model with no full-attention layer cannot read noncausally.

The reading is a property of the backbone, set once with `set_attention`. `hidden_states` runs the backbone in
whichever reading is set, with masks that keep padding invisible.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers.masking_utils import (create_bidirectional_mask, create_recurrent_attention_mask,
                                        create_sliding_window_causal_mask)

from ..config import Attention
from ..utils import require
from .loading import decoder_layers, text_model

FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"
RECURRENT_LAYER_TYPES = ("linear_attention", "conv")


def full_attention_layers(backbone: nn.Module) -> list[int]:
    """Indices of the backbone's full-attention layers: those typed "full_attention" in `config.layer_types`, or every
    layer with self-attention when the config has no layer types."""
    model = text_model(backbone)
    types = getattr(model.config, "layer_types", None)
    return [i for i, layer in enumerate(decoder_layers(model))
            if hasattr(layer, "self_attn") and (not types or types[i] == FULL_ATTENTION)]


def set_attention(backbone: nn.Module, attention: Attention) -> list[int]:
    """Set how the backbone's full-attention layers read.

    Args:
        backbone: A causal LM, or a peft model wrapping one.
        attention: "causal" or "noncausal".

    Returns:
        The indices of the layers set.

    Raises:
        ValueError: If `attention` is unknown, or is "noncausal" for a backbone without full-attention layers.
    """
    require(attention in ("causal", "noncausal"), f"attention must be 'causal' or 'noncausal', got {attention!r}")
    indices = full_attention_layers(backbone)
    require(attention == "causal" or indices, f"{type(text_model(backbone)).__name__} has no full-attention layer "
                                              "to read noncausally")
    layers = decoder_layers(text_model(backbone))
    for i in indices:
        layers[i].self_attn.is_causal = attention == "causal"
    return indices


def get_attention(backbone: nn.Module) -> Attention:
    """How the backbone's full-attention layers read: "causal" (as loaded) or "noncausal".

    Raises:
        ValueError: If some full-attention layers are causal and others are not.
    """
    layers = decoder_layers(text_model(backbone))
    causal = {getattr(layers[i].self_attn, "is_causal", True) for i in full_attention_layers(backbone)}
    require(len(causal) <= 1, "full-attention layers disagree on is_causal: call set_attention")
    return "noncausal" if causal == {False} else "causal"


def noncausal_masks(
    model: nn.Module, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor
) -> dict[str, Any] | torch.Tensor | None:
    """Attention masks for noncausal reading, which a decoder stack takes in place of its own causal ones.

    Args:
        model: A decoder stack (`loading.text_model`).
        inputs_embeds: Its input embeddings, `[batch, length, hidden]`. Only the shape's first two sizes, the dtype
            and the device are read.
        attention_mask: 1 on tokens, 0 on padding, `[batch, length]`.

    Returns:
        With `config.layer_types`, one mask per layer type: padding only for full attention, the causal window for
        sliding attention, the padding mask for recurrent layers. Without, one padding-only 4D mask.

    Raises:
        ValueError: For a layer type not listed above.
    """
    kwargs = {"config": model.config, "inputs_embeds": inputs_embeds, "attention_mask": attention_mask}
    types = getattr(model.config, "layer_types", None)
    if not types:
        return create_bidirectional_mask(**kwargs, allow_is_bidirectional_skip=False)
    masks: dict[str, Any] = {}
    for kind in dict.fromkeys(types):
        if kind == FULL_ATTENTION:
            masks[kind] = create_bidirectional_mask(**kwargs)
        elif kind == SLIDING_ATTENTION:
            masks[kind] = create_sliding_window_causal_mask(**kwargs, cache=None)
        elif kind in RECURRENT_LAYER_TYPES:
            masks[kind] = create_recurrent_attention_mask(**kwargs)
        else:
            raise ValueError(f"noncausal reading does not support layer type {kind!r}")
    return masks


def hidden_states(backbone: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Run the backbone's decoder stack in its current reading (`get_attention`).

    The decoder always embeds `input_ids` itself: some families add more than the token embedding, such as Gemma 4's
    per-layer embeddings of the token ids.

    Args:
        backbone: A causal LM, or a peft model wrapping one.
        input_ids: Token ids, `[batch, length]`, padded on the right.
        attention_mask: 1 on tokens, 0 on padding, `[batch, length]`.

    Returns:
        The final hidden states, `[batch, length, hidden]`.
    """
    model = text_model(backbone)
    if get_attention(backbone) == "causal":
        return model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    shape_only = torch.empty(*input_ids.shape, 0, dtype=model.dtype, device=input_ids.device)
    masks = noncausal_masks(model, shape_only, attention_mask)
    return model(input_ids=input_ids, attention_mask=masks, use_cache=False).last_hidden_state
