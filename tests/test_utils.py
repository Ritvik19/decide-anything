import random

import pytest
import torch

from decide_anything.utils import require, resolve_device, resolve_dtype, seeded, set_seed

ACCELERATORS = [d for d, ok in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())) if ok]


def test_require():
    require(True, "unused")
    with pytest.raises(ValueError, match="pool must be"):
        require(False, "pool must be last or mean")


def test_set_seed_repeats():
    set_seed(3)
    first = (random.random(), torch.rand(4))
    set_seed(3)
    second = (random.random(), torch.rand(4))
    assert first[0] == second[0]
    assert torch.equal(first[1], second[1])


@pytest.mark.parametrize("device", ["cpu", *ACCELERATORS])
def test_seeded_is_reproducible(device):
    with seeded(5):
        a = torch.rand(8, device=device)
    with seeded(5):
        b = torch.rand(8, device=device)
    assert torch.equal(a, b)


@pytest.mark.parametrize("device", ["cpu", *ACCELERATORS])
def test_seeded_restores_state(device):
    torch.manual_seed(0)
    expected = torch.rand(8, device=device)
    torch.manual_seed(0)
    with seeded(99):
        torch.rand(100, device=device)
    assert torch.equal(torch.rand(8, device=device), expected)


def test_resolve_device():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(None) == resolve_device("auto")
    assert resolve_device().type == (ACCELERATORS[0] if ACCELERATORS else "cpu")


def test_resolve_dtype():
    assert resolve_dtype("auto", "cpu") == torch.float32
    assert resolve_dtype(None, "mps") == torch.float32
    assert resolve_dtype("bf16", "cpu") == torch.bfloat16
    assert resolve_dtype("float32", "cuda") == torch.float32
    assert resolve_dtype(torch.bfloat16, "cpu") == torch.bfloat16


@pytest.mark.parametrize("dtype", ["fp16", "float16", torch.float16, "int8"])
def test_resolve_dtype_rejects(dtype):
    with pytest.raises(ValueError, match="unsupported dtype"):
        resolve_dtype(dtype, "cpu")
