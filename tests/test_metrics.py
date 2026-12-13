import math
import random

import pytest
import torch

from conftest import legacy
from decide_anything.inference import ScoredQuestion
from decide_anything.metrics import METRICS, compute_metrics, expected_calibration_error


def question(row, qtype, logits, label=None, target=None):
    n = len(logits)
    target = target or [float(i == label) for i in range(n)]
    label = target.index(max(target)) if label is None else label
    return ScoredQuestion(row, f"r{row}", f"q{qtype}", qtype, [str(i) for i in range(n)], torch.tensor(logits),
                          target, label)


def assert_metrics_close(a, b, rel=1e-6):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], dict):
            assert_metrics_close(a[key], b[key], rel)
        else:
            assert a[key] == pytest.approx(b[key], rel=rel, abs=1e-9), key


def test_expected_calibration_error():
    confidence = torch.tensor([0.95, 0.9, 0.62, 0.6, 0.3], dtype=torch.float64)
    correct = torch.tensor([1, 1, 0, 1, 0])
    # bins of width 0.1, right edges included: 0.95 | 0.9 | 0.62 | 0.6 | 0.3 each alone
    assert expected_calibration_error(confidence, correct, bins=10) == pytest.approx((0.05 + 0.1 + 0.62 + 0.4 + 0.3) / 5)
    assert expected_calibration_error(torch.full((4,), 0.75), torch.tensor([1, 1, 1, 0])) == pytest.approx(0.0)
    assert expected_calibration_error(torch.zeros(0), torch.zeros(0)) == 0.0


def test_compute_metrics():
    scored = [question(0, 0, [2.0, 0.0], label=0),               # right, 2 options
              question(0, 1, [0.0, 1.0, 0.0], label=2),          # wrong, 3 options
              question(1, 1, [0.0, 0.0, 3.0], label=2),          # right
              question(1, 2, [1.0, 0.0, 0.0], target=[0.5, 0.5, 0.0])]  # soft gold, label 0: right
    nll = [-torch.log_softmax(torch.tensor([2.0, 0.0]), -1)[0],
           -torch.log_softmax(torch.tensor([0.0, 1.0, 0.0]), -1)[2],
           -torch.log_softmax(torch.tensor([0.0, 0.0, 3.0]), -1)[2],
           -(torch.log_softmax(torch.tensor([1.0, 0.0, 0.0]), -1)[:2] * 0.5).sum()]
    m = compute_metrics(scored)
    assert list(m) == [*METRICS, "by_type"] and list(m["by_type"]) == ["noul", "choice", "score"]
    assert (m["questions"], m["accuracy"], m["row_accuracy"]) == (4, 0.75, 0.5)
    assert m["cc_accuracy"] == pytest.approx(100 * (3 - 1.5) / (4 - 1.5))
    assert m["nll"] == pytest.approx(float(sum(nll)) / 4)
    choice = m["by_type"]["choice"]
    assert (choice["questions"], choice["accuracy"], choice["row_accuracy"]) == (2, 0.5, 0.5)
    assert choice["cc_accuracy"] == pytest.approx(100 * (1 - 2 / 3) / (2 - 2 / 3))

    hot = compute_metrics(scored, {1: 2.0})
    assert hot["accuracy"] == m["accuracy"] and hot["by_type"]["noul"] == m["by_type"]["noul"]
    assert hot["by_type"]["choice"]["nll"] == pytest.approx(
        float(-torch.log_softmax(torch.tensor([0.0, 0.5, 0.0]), -1)[2] - torch.log_softmax(torch.tensor([0.0, 0.0, 1.5]), -1)[2]) / 2)


def test_matches_legacy_metrics():
    old = legacy("evaluate")
    rng = random.Random(0)
    torch.manual_seed(0)
    scored = []
    for i in range(300):
        n = rng.randint(2, 6)
        target = None
        if rng.random() < 0.3:
            weights = [rng.random() for _ in range(n)]
            target = [w / sum(weights) for w in weights]
        scored.append(question(i // 3, rng.randrange(3), (3 * torch.randn(n)).tolist(),
                               label=None if target else rng.randrange(n), target=target))
    temperatures = {0: 1.3, 1: 0.7, 2: 2.5}
    expected = old.metrics([{"row": q.row, "qtype": q.qtype, "label": q.label, "target": q.target, "logits": q.logits}
                            for q in scored], temperatures)
    assert_metrics_close(compute_metrics(scored, temperatures), expected, rel=1e-5)


def test_errors():
    assert compute_metrics([]) == {"questions": 0}
    unlabelled = ScoredQuestion(0, "r", "q", 1, ["a", "b"], torch.zeros(2), None, None)
    with pytest.raises(ValueError, match="metrics need gold answers: score the rows with require_gold=True"):
        compute_metrics([unlabelled])
    assert math.isfinite(compute_metrics([question(0, 1, [100.0, -100.0], label=1)])["nll"])
