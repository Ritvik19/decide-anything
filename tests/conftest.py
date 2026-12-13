import functools
import importlib
import os
import sys
from pathlib import Path

import pytest

TOKENIZERS = {
    "qwen3": "Qwen/Qwen3-0.6B-Base",
    "qwen35": "Qwen/Qwen3.5-4B",
    "lfm3": "LiquidAI/LFM3-1.7B",
    "lfm2": "LiquidAI/LFM2-350M",
    "smollm2": "HuggingFaceTB/SmolLM2-135M-Instruct",
}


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
