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

TOKENIZERS = {
    "qwen3": "Qwen/Qwen3-0.6B-Base",
    "qwen35": "Qwen/Qwen3.5-4B",
    "lfm3": "LiquidAI/LFM3-1.7B",
    "lfm2": "LiquidAI/LFM2-350M",
    "smollm2": "HuggingFaceTB/SmolLM2-135M-Instruct",
}
TINY_SIZES = {
    "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "conv_dim": 64, "conv_dim_out": 64,
}
TINY_VISION_SIZES = {"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64}


@functools.cache
def _load_tokenizer(key):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZERS[key])


def tokenizer(key):
    """A real tokenizer from the Hub (cached after the first download); skips the test if it cannot be loaded."""
    try:
        return _load_tokenizer(key)
    except OSError as error:
        pytest.skip(f"tokenizer {TOKENIZERS[key]} unavailable: {error}")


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


@pytest.fixture(scope="session")
def tiny_backbone(tmp_path_factory):
    """Build tiny_backbone(key, layers=6): a folder with a small random causal LM made from the real model's config
    (hidden size 64, its first `layers` layer types) and the real tokenizer, saved as the real checkpoint is
    (multimodal for Qwen3.5). Built once per session; no weights are downloaded."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    folders = {}

    def build(key, layers=6):
        if (key, layers) not in folders:
            tok = tokenizer(key)
            try:
                config = AutoConfig.from_pretrained(TOKENIZERS[key])
            except OSError as error:
                pytest.skip(f"config of {TOKENIZERS[key]} unavailable: {error}")
            text = config.get_text_config()
            for name, value in TINY_SIZES.items():
                if hasattr(text, name):
                    setattr(text, name, value)
            text.num_hidden_layers = layers
            if getattr(text, "layer_types", None):
                text.layer_types = text.layer_types[:layers]
            if getattr(text, "full_attn_idxs", None) is not None:
                text.full_attn_idxs = [i for i in text.full_attn_idxs if i < layers]
            vision = getattr(config, "vision_config", None)
            for name, value in TINY_VISION_SIZES.items():
                if vision is not None and hasattr(vision, name):
                    setattr(vision, name, value)
            torch.manual_seed(0)
            auto = AutoModelForImageTextToText if vision is not None else AutoModelForCausalLM
            folder = tmp_path_factory.mktemp(f"tiny-{key}-{layers}")
            auto.from_config(config).save_pretrained(folder)
            tok.save_pretrained(folder)
            folders[key, layers] = folder
        return folders[key, layers]

    return build
