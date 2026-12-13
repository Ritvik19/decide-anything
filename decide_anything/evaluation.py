"""Evaluating a model on labelled sets.

Each set's rows are read as the model was trained to read them, every question is scored (`inference.score_items`)
and the metrics (`metrics.compute_metrics`) are computed at the model's temperatures. A question longer than
`eval.max_length` is not scored: it counts as "missing_above_max_length", not as wrong.

With an output folder, each set's questions go to `<output_dir>/predictions/<set>.jsonl`, one JSON line per question:
its row, id, qid, qtype, label, target, option_ids and raw logits (before any temperature). `load_predictions` reads
them back, so the metrics can be recomputed at other temperatures without the model.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import torch

from .config import DecisionConfig
from .data.io import load_rows
from .data.schema import Row
from .inference import Predictor, ScoredQuestion
from .metrics import METRICS, Metrics, compute_metrics
from .modeling import DecisionModel

PREDICTIONS_DIR = "predictions"


def evaluate(
    model: DecisionModel,
    config: DecisionConfig,
    eval_sets: Mapping[str, Iterable[Row]] | None = None,
) -> dict[str, Metrics]:
    """Evaluate a model on labelled sets at its temperatures.

    Args:
        model: The model.
        config: The run's settings: `eval` for scoring (`max_length`, `chunk_tokens`, `limit`), `data.questions` for
            packing (None reads as the model was trained), `data.eval` for the sets when `eval_sets` is None, and
            `output_dir` for the predictions files (none are written when it is empty).
        eval_sets: Rows by set name. None reads `config.data.eval`, keeping the first `config.eval.limit` rows of
            each set.

    Returns:
        Each set's metrics with "missing_above_max_length", in set order.

    Raises:
        ValueError: If a row is invalid or a question has no gold answer.
    """
    e = config.eval
    predictor = Predictor(model, questions=config.data.questions, max_length=e.max_length, max_tokens=e.chunk_tokens)
    sets = eval_sets if eval_sets is not None else config.data.eval
    results = {}
    for name, source in sets.items():
        rows = source if eval_sets is not None else load_rows(source, e.limit or 0)
        results[name], scored = evaluate_rows(predictor, rows)
        if config.output_dir:
            save_predictions(Path(config.output_dir) / PREDICTIONS_DIR / f"{name}.jsonl", scored)
    return results


def evaluate_rows(
    predictor: Predictor,
    rows: Iterable[Row],
    temperatures: Mapping[int, float] | None = None,
) -> tuple[Metrics, list[ScoredQuestion]]:
    """Score labelled rows and compute their metrics.

    Args:
        predictor: The predictor to score with.
        rows: Rows with a gold answer for every question.
        temperatures: Temperatures for the metrics. None uses the predictor's.

    Returns:
        The metrics with "missing_above_max_length", and the scored questions.

    Raises:
        ValueError: If a row is invalid or a question has no gold answer.
    """
    scored, dropped = predictor.score(rows, require_gold=True)
    metrics = compute_metrics(scored, predictor.temperatures if temperatures is None else temperatures)
    metrics["missing_above_max_length"] = len(dropped)
    return metrics, scored


def save_predictions(path: str | Path, scored: Iterable[ScoredQuestion]) -> None:
    """Write scored questions as JSON lines, logits rounded to 5 decimals, creating the parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in scored:
            f.write(json.dumps({"row": q.row, "id": q.id, "qid": q.qid, "qtype": q.qtype, "label": q.label,
                                "target": q.target, "option_ids": q.option_ids,
                                "logits": [round(x, 5) for x in q.logits.tolist()]}) + "\n")


def load_predictions(path: str | Path) -> list[ScoredQuestion]:
    """Read a file written by `save_predictions`."""
    scored = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                v = json.loads(line)
                scored.append(ScoredQuestion(v["row"], v["id"], v["qid"], v["qtype"], v["option_ids"],
                                             torch.tensor(v["logits"], dtype=torch.float32), v["target"], v["label"]))
    return scored


def flatten_metrics(results: Mapping[str, Metrics]) -> dict[str, float]:
    """Results as flat keys for logging: "<set>/<metric>", and "<set>/<type>/<metric>" per question type."""
    flat: dict[str, float] = {}
    for name, metrics in results.items():
        for key, value in metrics.items():
            if key == "by_type":
                for qtype, block in value.items():
                    flat.update({f"{name}/{qtype}/{k}": v for k, v in block.items()})
            else:
                flat[f"{name}/{key}"] = value
    return flat


def report(results: Mapping[str, Metrics]) -> str:
    """Results as a table: a line per set, then a line per question type."""
    header = f"{'':16}{'questions':>10}{'accuracy':>10}{'cc acc %':>10}{'ece':>8}{'nll':>8}{'rows':>8}"
    lines = [header]

    def line(label: str, m: Metrics) -> str:
        return (f"{label:16}{m['questions']:>10,}{m['accuracy']:>10.4f}{m['cc_accuracy']:>10.2f}{m['ece']:>8.4f}"
                f"{m['nll']:>8.4f}{m['row_accuracy']:>8.4f}")

    for name, metrics in results.items():
        if not metrics.get("questions"):
            lines.append(f"{name:16}  no questions")
            continue
        missing = metrics.get("missing_above_max_length", 0)
        lines.append(line(name, metrics) + (f"   {missing:,} too long" if missing else ""))
        lines += [line(f"  {qtype}", block) for qtype, block in metrics.get("by_type", {}).items()
                  if all(k in block for k in METRICS)]
    return "\n".join(lines)
