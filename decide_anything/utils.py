"""Shared helpers: argument checks, seeding, and device and dtype selection."""

from __future__ import annotations

import contextlib
import random
from collections.abc import Iterator

import torch

DTYPES = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp32": torch.float32, "float32": torch.float32}


def require(condition: bool, message: str) -> None:
    """Raise `ValueError(message)` unless `condition` holds.

    Args:
        condition: The requirement to check.
        message: The error message if it fails.

    Raises:
        ValueError: If `condition` is false.
    """
    if not condition:
        raise ValueError(message)


def set_seed(seed: int) -> None:
    """Seed Python's `random`, NumPy (if installed) and torch on every device.

    Args:
        seed: The seed.
    """
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(seed)
    torch.manual_seed(seed)


@contextlib.contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed torch for the enclosed block, then restore the random state it had before.

    Makes one initialization reproducible (a new head, LoRA adapters) without shifting the random stream that the
    code after the block sees. The CPU, CUDA and MPS generators are all saved and restored.

    Args:
        seed: The seed for the block.

    Example:
        >>> with seeded(1):
        ...     head = torch.nn.Linear(8, 2)
    """
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    torch.manual_seed(seed)
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        if mps is not None:
            torch.mps.set_rng_state(mps)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Return the device to run on.

    Args:
        device: A device such as "cuda", "cuda:1", "mps" or "cpu". None or "auto" picks the first available of CUDA,
            MPS and CPU.

    Returns:
        The device.
    """
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def resolve_dtype(dtype: str | torch.dtype | None, device: str | torch.device) -> torch.dtype:
    """Return the dtype to load a backbone in.

    None or "auto" picks bfloat16 on a CUDA device with native bfloat16 support, and float32 on any other device.
    float16 is not supported: it needs loss scaling, and training keeps float32 master weights for bfloat16 only.

    Args:
        dtype: "auto", "bf16", "bfloat16", "fp32", "float32", `torch.bfloat16`, `torch.float32` or None.
        device: The device the backbone runs on.

    Returns:
        `torch.bfloat16` or `torch.float32`.

    Raises:
        ValueError: If `dtype` is anything else.
    """
    if dtype is None or dtype == "auto":
        device = torch.device(device)
        native_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        return torch.bfloat16 if native_bf16 else torch.float32
    if isinstance(dtype, torch.dtype):
        require(dtype in DTYPES.values(), f"unsupported dtype {dtype}: use torch.bfloat16 or torch.float32")
        return dtype
    require(dtype in DTYPES, f"unsupported dtype {dtype!r}: use 'auto' or one of {sorted(DTYPES)}")
    return DTYPES[dtype]
