import functools
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

# Load weights on one thread: transformers' threaded loading can deadlock inside safetensors (0.8.0) when a test
# session loads many models.
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

# key: (Hub id, revision); the tokenizer and config of each, never the weights. Gemma 4 and Ministral 3 at the
# revisions the decide-anything paper trained.
TOKENIZERS = {
    "qwen3": ("Qwen/Qwen3-0.6B-Base", None),
    "qwen35": ("Qwen/Qwen3.5-4B", None),
    "lfm3": ("LiquidAI/LFM3-1.7B", None),
    "lfm2": ("LiquidAI/LFM2-350M", None),
    "smollm2": ("HuggingFaceTB/SmolLM2-135M-Instruct", None),
    "gemma4": ("google/gemma-4-E2B-it", "3e22461f65e89153144f8adb70e3b8c2cc9845a7"),
    "ministral3": ("mistralai/Ministral-3-3B-Instruct-2512-BF16", "b6d637bef2393152b3da2b2fde72eecdee30557e"),
}
TINY_SIZES = {
    "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "conv_dim": 64, "conv_dim_out": 64, "hidden_size_per_layer_input": 8,
}
TINY_TOWER_SIZES = {
    "depth": 1, "num_hidden_layers": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
    "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16, "global_head_dim": 16, "out_hidden_size": 64,
    "output_proj_dims": 32,
}


@functools.cache
def _load_tokenizer(key):
    from transformers import AutoTokenizer
    name, revision = TOKENIZERS[key]
    return AutoTokenizer.from_pretrained(name, revision=revision)


def tokenizer(key):
    """A real tokenizer from the Hub (cached after the first download); skips the test if it cannot be loaded."""
    try:
        return _load_tokenizer(key)
    except OSError as error:
        pytest.skip(f"tokenizer {TOKENIZERS[key][0]} unavailable: {error}")


def legacy(module):
    """A module of the legacy code base, e.g. legacy("prompts"); skips the test unless $DECIDE_LEGACY_ROOT points at
    the folder holding legacy/src."""
    root = os.environ.get("DECIDE_LEGACY_ROOT")
    if not root or not (Path(root) / "legacy" / "src").is_dir():
        pytest.skip("set DECIDE_LEGACY_ROOT to the folder holding legacy/src for parity tests")
    if root not in sys.path:
        sys.path.append(root)
    return importlib.import_module(f"legacy.src.{module}")


def legacy_file(path):
    """A single Python file under $DECIDE_LEGACY_ROOT, e.g. legacy_file("paper/code/decision_model/candidate_head.py"),
    loaded on its own; skips the test unless the file exists."""
    root = os.environ.get("DECIDE_LEGACY_ROOT")
    if not root or not (Path(root) / path).is_file():
        pytest.skip(f"set DECIDE_LEGACY_ROOT to the folder holding {path} for parity tests")
    spec = importlib.util.spec_from_file_location(Path(path).stem, Path(root) / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _shrink(config, sizes):
    """Set each of `sizes` that `config` has. Membership is read from `to_dict`, as `hasattr` raises for per-layer
    attributes of a heterogeneous config."""
    present = config.to_dict()
    for name, value in sizes.items():
        if name in present:
            setattr(config, name, value)


def _shared_kv_layers(types, layers):
    """The most trailing layers, at most half, that can share K/V: each needs an unshared layer of its type before."""
    for shared in range(layers // 2, 0, -1):
        if set(types[layers - shared:]) <= set(types[:layers - shared]):
            return shared
    return 0


@pytest.fixture(scope="session")
def tiny_backbone(tmp_path_factory):
    """Build tiny_backbone(key, layers=6): a folder with a small random model made from the real model's config
    (hidden size 64, its first `layers` layer types, per-layer overrides and shared K/V layers kept, towers of one
    layer) and the real tokenizer, saved as the real checkpoint is (multimodal for Qwen3.5, Gemma 4 and Ministral 3).
    Built once per session; no weights are downloaded."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    folders = {}

    def build(key, layers=6):
        if (key, layers) not in folders:
            tok = tokenizer(key)
            name, revision = TOKENIZERS[key]
            try:
                config = AutoConfig.from_pretrained(name, revision=revision)
            except OSError as error:
                pytest.skip(f"config of {name} unavailable: {error}")
            text = config.get_text_config()
            types = list(getattr(text, "layer_types", None) or [])
            overrides = text.to_dict().get("per_layer_config") or {}
            by_type = {types[int(i)]: {k: 2 * TINY_SIZES["head_dim"] if k == "head_dim" else v for k, v in layer.items()}
                       for i, layer in overrides.items()}
            if overrides:
                text.per_layer_config = None
            _shrink(text, TINY_SIZES)
            text.num_hidden_layers = layers
            if types:
                text.layer_types = types[:layers]
            if getattr(text, "full_attn_idxs", None) is not None:
                text.full_attn_idxs = [i for i in text.full_attn_idxs if i < layers]
            for tower in filter(None, (getattr(config, name, None) for name in ("vision_config", "audio_config"))):
                _shrink(tower, TINY_TOWER_SIZES)
            # A config may normalize its layer types when it is built (Gemma 4 makes the last layer full attention).
            config = type(config).from_dict(config.to_dict())
            text = config.get_text_config()
            if getattr(text, "num_kv_shared_layers", 0):
                text.num_kv_shared_layers = _shared_kv_layers(text.layer_types, layers)
            if by_type:
                text.per_layer_config = {i: by_type[t] for i, t in enumerate(text.layer_types) if t in by_type}
            towers = [getattr(config, name, None) for name in ("vision_config", "audio_config")]
            torch.manual_seed(0)
            auto = AutoModelForImageTextToText if towers[0] is not None else AutoModelForCausalLM
            folder = tmp_path_factory.mktemp(f"tiny-{key}-{layers}")
            auto.from_config(config).save_pretrained(folder)
            tok.save_pretrained(folder)
            folders[key, layers] = folder
        return folders[key, layers]

    return build
