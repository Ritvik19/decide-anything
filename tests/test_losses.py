import math

import pytest
import torch
import torch.nn.functional as F

from conftest import legacy
from decide_anything.losses import entropy, log_probs, soft_cross_entropy

LOGITS = torch.tensor([[2.0, 1.0, 0.0], [0.0, 0.0, 50.0]])
MASK = torch.tensor([[True, True, True], [True, True, False]])
TARGET = torch.tensor([[1.0, 0.0, 0.0], [0.7, 0.3, 0.0]])


def random_case(seed, questions=12, width=6):
    generator = torch.Generator().manual_seed(seed)
    counts = torch.randint(2, width + 1, (questions,), generator=generator)
    mask = torch.arange(width) < counts[:, None]
    logits = 5 * torch.randn(questions, width, generator=generator)
    target = torch.rand(questions, width, generator=generator).masked_fill(~mask, 0)
    target[::3] = F.one_hot(torch.zeros(len(target[::3]), dtype=torch.long), width).float()
    return logits, target / target.sum(-1, keepdim=True), mask


def test_log_probs_by_hand():
    lse = math.log(math.e ** 2 + math.e + 1)
    probs = log_probs(LOGITS, MASK).exp()
    torch.testing.assert_close(probs[0], torch.tensor([math.exp(2 - lse), math.exp(1 - lse), math.exp(-lse)]))
    assert probs[1].tolist() == [0.5, 0.5, 0.0]
    assert log_probs(LOGITS.bfloat16(), MASK).dtype == torch.float32


def test_temperature():
    flat = log_probs(LOGITS, MASK, 2.0)
    torch.testing.assert_close(flat, log_probs(LOGITS / 2, MASK))
    per_question = log_probs(LOGITS, MASK, torch.tensor([2.0, 0.5]))
    torch.testing.assert_close(per_question[0], flat[0])
    torch.testing.assert_close(per_question[1], log_probs(LOGITS * 2, MASK)[1])


def test_by_hand():
    lse = math.log(math.e ** 2 + math.e + 1)
    first, second = lse - 2, math.log(2)
    torch.testing.assert_close(soft_cross_entropy(LOGITS, TARGET, MASK, "none"), torch.tensor([first, second]))
    torch.testing.assert_close(soft_cross_entropy(LOGITS, TARGET, MASK), torch.tensor((first + second) / 2))
    torch.testing.assert_close(soft_cross_entropy(LOGITS, TARGET, MASK, "sum"), torch.tensor(first + second))


def test_hard_targets_give_cross_entropy():
    logits, _, _ = random_case(0)
    labels = torch.randint(0, 6, (12,), generator=torch.Generator().manual_seed(1))
    full = torch.ones_like(logits, dtype=torch.bool)
    torch.testing.assert_close(soft_cross_entropy(logits, F.one_hot(labels, 6).float(), full),
                               F.cross_entropy(logits, labels))


def test_gradient_is_p_minus_target():
    logits, target, mask = random_case(2)
    logits.requires_grad_(True)
    soft_cross_entropy(logits, target, mask).backward()
    expected = (log_probs(logits.detach(), mask).exp() - target) / len(target)
    torch.testing.assert_close(logits.grad, expected)
    assert (logits.grad[~mask] == 0).all()


def test_floor_is_the_target_entropy():
    _, target, mask = random_case(3)
    at_target = target.clamp(min=1e-30).log()
    torch.testing.assert_close(soft_cross_entropy(at_target, target, mask, "none"), entropy(target))
    logits, _, _ = random_case(4)
    loss = soft_cross_entropy(logits, target, mask, "none")
    kl = (target * (target.clamp(min=1e-30).log() - log_probs(logits, mask))).sum(-1)
    torch.testing.assert_close(loss, entropy(target) + kl)
    assert (loss >= entropy(target)).all()
    assert entropy(TARGET)[0] == 0 and entropy(TARGET)[1] == pytest.approx(-(0.7 * math.log(0.7) + 0.3 * math.log(0.3)))


def test_questions_without_a_target():
    target = torch.cat([TARGET, torch.zeros(1, 3)])
    logits, mask = torch.cat([LOGITS, torch.zeros(1, 3)]), torch.cat([MASK, torch.ones(1, 3, dtype=torch.bool)])
    losses = soft_cross_entropy(logits, target, mask, "none")
    assert losses[2] == 0 and entropy(target)[2] == 0
    torch.testing.assert_close(soft_cross_entropy(logits, target, mask), losses[:2].mean())
    assert soft_cross_entropy(logits, torch.zeros(3, 3), mask) == 0


def test_errors():
    with pytest.raises(ValueError, match=r"must have one shape, got \[2, 3\], \[2, 2\] and \[2, 3\]"):
        soft_cross_entropy(LOGITS, TARGET[:, :2], MASK)
    with pytest.raises(ValueError, match="reduction must be"):
        soft_cross_entropy(LOGITS, TARGET, MASK, "max")


def test_matches_legacy():
    old = legacy("losses")
    for seed in range(5):
        logits, target, mask = random_case(seed)
        torch.testing.assert_close(soft_cross_entropy(logits, target, mask), old.soft_ce(logits, target, mask))
        torch.testing.assert_close(log_probs(logits, mask, 1.7), old.log_probs(logits, mask, 1.7))
        torch.testing.assert_close(entropy(target), old.entropy(target))
