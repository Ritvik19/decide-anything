import json
import math

import pytest
import torch

from conftest import legacy
from decide_anything.calibration import (CalibrationResult, calibrate, fit_temperature, fit_temperatures)
from decide_anything.callbacks import Callback
from decide_anything.evaluation import PREDICTIONS_DIR, load_predictions
from decide_anything.inference import Predictor, ScoredQuestion
from decide_anything.metrics import compute_metrics
from decide_anything.trainer import DecisionTrainer
from test_checkpoint import config, new_model, perturb
from test_items import row
from test_trainer import WORDS, mood_row


def synthetic(n, true_temperature, qtype=1, options=4, seed=0):
    """Questions whose labels are drawn from softmax(logits / true_temperature)."""
    generator = torch.Generator().manual_seed(seed)
    logits = 3 * torch.randn(n, options, generator=generator)
    labels = torch.multinomial((logits / true_temperature).softmax(-1), 1, generator=generator)[:, 0].tolist()
    return [ScoredQuestion(i, f"r{i}", "q", qtype, [str(j) for j in range(options)], logits[i].clone(),
                           [float(j == y) for j in range(options)], y) for i, y in enumerate(labels)]


def overconfident(folder):
    model = perturb(new_model(folder))
    with torch.no_grad():
        model.head.logit_scale.fill_(math.log(80.0))
    return model


def calib_rows():
    return [mood_row(i) for i in range(30)] + [row(f"r{i}") for i in range(3)]


def test_fit_temperature_recovers_the_true_temperature():
    for true_temperature, tolerance in ((2.5, 0.2), (0.5, 0.05)):
        scored = synthetic(4000, true_temperature)
        fitted = fit_temperature(scored)
        assert fitted == pytest.approx(true_temperature, abs=tolerance)
        nll = {t: compute_metrics(scored, {1: t})["nll"] for t in (fitted / 1.1, fitted, fitted * 1.1)}
        assert nll[fitted] < nll[fitted / 1.1] and nll[fitted] < nll[fitted * 1.1]


def test_fit_temperatures_clamps_and_skips():
    scored = synthetic(5, 3.0, qtype=0) + synthetic(2000, 3.0, qtype=1, seed=1) + synthetic(2000, 0.5, qtype=2, seed=2)
    temperatures, fitted = fit_temperatures(scored)
    assert set(fitted) == {1, 2} and temperatures[0] == 1.0
    assert temperatures[1] == fitted[1] == pytest.approx(3.0, abs=0.3)
    assert fitted[2] == pytest.approx(0.5, abs=0.05) and temperatures[2] == 1.0
    assert fit_temperatures(scored, max_temperature=2.0)[0][1] == 2.0
    assert fit_temperatures(scored, min_temperature=0.1)[0][2] == fitted[2]
    assert 0 in fit_temperatures(scored, min_questions=5)[1]
    kept, _ = fit_temperatures(scored, current={0: 1.7, 1: 9.0, 2: 1.2})
    assert kept[0] == 1.7 and kept[1] == temperatures[1] and kept[2] == 1.0


def test_matches_legacy_calibrate():
    old = legacy("calibrate")
    scored = synthetic(8, 2.0, qtype=0) + synthetic(500, 2.0, qtype=1, seed=1) + synthetic(400, 1.4, 2, 3, seed=2)
    expected = old.calibrate([{"qtype": q.qtype, "target": q.target, "logits": q.logits} for q in scored])
    temperatures, fitted = fit_temperatures(scored)
    assert temperatures == pytest.approx(expected[0], rel=1e-4) and fitted == pytest.approx(expected[1], rel=1e-4)


def test_calibrate(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    model = overconfident(folder)
    model.config.temperatures = {0: 1.2, 1: 1.3, 2: 0.9}
    scored, _ = Predictor(model).score(calib_rows(), require_gold=True)

    result = calibrate(model, config(folder, f"output_dir={tmp_path}"), calib_rows())
    assert model.config.temperatures == result.temperatures and set(result.fitted) == {1}
    assert (result.temperatures[0], result.temperatures[2]) == (1.2, 0.9)  # 3 questions each: kept
    assert result.temperatures[1] == min(20.0, result.fitted[1]) and result.fitted[1] > 1.3
    assert result.before == compute_metrics(scored, {0: 1.2, 1: 1.3, 2: 0.9})
    assert result.after == compute_metrics(scored, result.temperatures)
    assert result.after["accuracy"] == result.before["accuracy"]
    assert result.after["by_type"]["choice"]["nll"] < result.before["by_type"]["choice"]["nll"]
    assert result.missing_above_max_length == 0
    assert len(load_predictions(tmp_path / PREDICTIONS_DIR / "calib.jsonl")) == result.after["questions"] == 39


def test_calibrate_reads_the_config(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    model = overconfident(folder)
    path = tmp_path / "calib.jsonl"
    rows = [mood_row(i) for i in range(14)] + [mood_row(14, " ".join(WORDS * 40))]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = calibrate(model, config(folder, f"data.calib={path}", "eval.limit=12"))
    assert result.after["questions"] == 12 and set(result.fitted) == {1}
    result = calibrate(model, config(folder, f"data.calib={path}", "eval.max_length=200"))
    assert result.after["questions"] == 14 and result.missing_above_max_length == 1
    assert not (tmp_path / PREDICTIONS_DIR).exists()


def test_trainer_calibrate(tiny_backbone, tmp_path):
    class Metrics(Callback):
        def on_evaluate(self, state, metrics):
            self.metrics = metrics

    folder = tiny_backbone("qwen3")
    cfg = config(folder, "train.batch_size=2", "train.grad_accum=1", "train.max_steps=1")
    recorder = Metrics()
    trainer = DecisionTrainer(overconfident(folder), cfg, [mood_row(i) for i in range(4)], [recorder])
    trainer.train()
    result = trainer.calibrate(calib_rows())
    assert {k: v for k, v in recorder.metrics.items() if k.startswith("temperature/")} == \
           {"temperature/noul": 1.0, "temperature/choice": result.temperatures[1], "temperature/score": 1.0}
    assert recorder.metrics["calib_before/ece"] == result.before["ece"]
    assert recorder.metrics["calib/choice/nll"] == result.after["by_type"]["choice"]["nll"]
    assert recorder.metrics["calib/missing_above_max_length"] == 0
    saved = json.loads((trainer.save_model(tmp_path / "m") / "decision_config.json").read_text())
    assert saved["temperatures"] == {str(k): v for k, v in result.temperatures.items()}


def test_describe():
    result = CalibrationResult({0: 1.052, 1: 1.837, 2: 1.0}, {1: 1.837, 2: 0.912}, {}, {})
    assert result.describe() == "noul 1.052 (kept: too few to fit), choice 1.837, score 1.000 (fitted 0.912)"


def test_errors(tiny_backbone):
    folder = tiny_backbone("qwen3")
    model = new_model(folder)
    with pytest.raises(ValueError, match="set data.calib, or pass rows"):
        calibrate(model, config(folder))
    with pytest.raises(ValueError, match=r"no calibration question fits in eval.max_length \(8 tokens\)"):
        calibrate(model, config(folder, "eval.max_length=8"), calib_rows())
    with pytest.raises(ValueError, match="fitting a temperature needs at least one question"):
        fit_temperature([])
