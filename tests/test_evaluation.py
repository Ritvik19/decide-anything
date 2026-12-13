import json

import pytest

from decide_anything.callbacks import Callback
from decide_anything.evaluation import (PREDICTIONS_DIR, evaluate, flatten_metrics, load_predictions, report,
                                        save_predictions)
from decide_anything.inference import Predictor
from decide_anything.metrics import compute_metrics
from decide_anything.trainer import DecisionTrainer
from test_checkpoint import config, new_model, perturb
from test_items import row
from test_metrics import assert_metrics_close
from test_trainer import WORDS, mood_row


def sets():
    return {"mixed": [row("a"), row("b"), mood_row(1)], "moods": [mood_row(i) for i in range(5)]}


def test_evaluate(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    model = perturb(new_model(folder))
    model.config.temperatures = {0: 1.0, 1: 1.5, 2: 0.8}
    results = evaluate(model, config(folder, f"output_dir={tmp_path}"), sets())
    assert list(results) == ["mixed", "moods"]

    predictor = Predictor(model)
    for name, rows in sets().items():
        scored, _ = predictor.score(rows, require_gold=True)
        assert results[name] == {**compute_metrics(scored, model.config.temperatures), "missing_above_max_length": 0}
        path = tmp_path / PREDICTIONS_DIR / f"{name}.jsonl"
        assert len(path.read_text().splitlines()) == results[name]["questions"] == len(scored)
        loaded = load_predictions(path)
        assert [(q.row, q.id, q.qid, q.qtype, q.option_ids, q.target, q.label) for q in loaded] == \
               [(q.row, q.id, q.qid, q.qtype, q.option_ids, q.target, q.label) for q in scored]
        assert all(max(abs(a - b) for a, b in zip(p.logits.tolist(), q.logits.tolist())) <= 5e-6
                   for p, q in zip(loaded, scored))
        assert_metrics_close(compute_metrics(loaded, model.config.temperatures), compute_metrics(scored,
                             model.config.temperatures), rel=1e-4)
    assert results["mixed"]["questions"] == 7 and list(results["mixed"]["by_type"]) == ["noul", "choice", "score"]


def test_evaluate_reads_the_config(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    model = perturb(new_model(folder))
    path = tmp_path / "moods.jsonl"
    rows = [mood_row(i) for i in range(6)] + [mood_row(6, " ".join(WORDS * 40))]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    results = evaluate(model, config(folder, f"data.eval.moods={path}", "eval.limit=4"))
    assert results["moods"]["questions"] == 4 and results["moods"]["missing_above_max_length"] == 0
    results = evaluate(model, config(folder, f"data.eval.moods={path}", "eval.max_length=200"))
    assert results["moods"]["questions"] == 6 and results["moods"]["missing_above_max_length"] == 1
    assert not (tmp_path / PREDICTIONS_DIR).exists()

    separate = evaluate(model, config(folder, "data.questions=separate"), {"mixed": sets()["mixed"]})
    scored, _ = Predictor(model, questions="separate").score(sets()["mixed"], require_gold=True)
    assert separate["mixed"] == {**compute_metrics(scored, model.config.temperatures), "missing_above_max_length": 0}


def test_flatten_metrics_and_report():
    block = {"questions": 2, "accuracy": 0.5, "cc_accuracy": 25.0, "ece": 0.125, "nll": 0.75, "row_accuracy": 0.5}
    results = {"emotion": {**block, "by_type": {"choice": block}, "missing_above_max_length": 3},
               "empty": {"questions": 0, "missing_above_max_length": 0}}
    flat = flatten_metrics(results)
    assert flat["emotion/accuracy"] == 0.5 and flat["emotion/choice/nll"] == 0.75
    assert flat["emotion/missing_above_max_length"] == 3 and flat["empty/questions"] == 0
    assert not any(key.endswith("by_type") for key in flat)
    assert report(results).splitlines() == [
        "                 questions  accuracy  cc acc %     ece     nll    rows",
        "emotion                  2    0.5000     25.00  0.1250  0.7500  0.5000   3 too long",
        "  choice                 2    0.5000     25.00  0.1250  0.7500  0.5000",
        "empty             no questions",
    ]


def test_trainer_evaluate(tiny_backbone):
    class Metrics(Callback):
        def on_evaluate(self, state, metrics):
            self.metrics = metrics

    folder = tiny_backbone("qwen3")
    cfg = config(folder, "train.batch_size=2", "train.grad_accum=1", "train.max_steps=1")
    recorder = Metrics()
    trainer = DecisionTrainer(new_model(folder), cfg, [mood_row(i) for i in range(4)], [recorder])
    trainer.train()
    results = trainer.evaluate({"moods": [mood_row(i) for i in range(5)]})
    assert recorder.metrics == flatten_metrics(results) and recorder.metrics["moods/questions"] == 5
    assert "moods/choice/accuracy" in recorder.metrics


def test_errors(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    model = new_model(folder)
    unlabelled = {k: v for k, v in row("a").items() if k != "gold"}
    with pytest.raises(ValueError, match="a: gold must be an object"):
        evaluate(model, config(folder), {"x": [unlabelled]})
    save_predictions(tmp_path / "deep" / "p.jsonl", [])
    assert load_predictions(tmp_path / "deep" / "p.jsonl") == []
