"""The command line: `python -m decide_anything COMMAND`.

    train      [CONFIG] [KEY=VALUE ...]     train model.name, calibrate on data.calib, save, evaluate on data.eval
    eval       [CONFIG] [KEY=VALUE ...]     evaluate model.name on data.eval
    calibrate  [CONFIG] [KEY=VALUE ...]     fit the temperatures of the saved model.name on data.calib, in its folder
    predict    MODEL DATA ...               a saved model's predictions for rows, as JSON lines
    average    FOLDER FOLDER ... --out OUT  the uniform average of saved models
    merge      FOLDER OUT                   a saved LoRA model with its adapters folded into the backbone
    serve      FOLDER                       answer System One requests over HTTP (`serving`)
    show       FOLDER                       what a saved model holds, read without loading its weights

The run commands (train, eval, calibrate) take an optional YAML recipe followed by dotted overrides, as
`DecisionConfig.load`. With `output_dir` set they write the full config there as config.yaml, their results as
metrics.json and the scored questions under predictions/.

Errors in settings, files or rows are printed as one line, with exit status 1. Modules are imported by the command
that needs them, so the help is shown without loading torch.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import __version__

if TYPE_CHECKING:
    from .calibration import CalibrationResult
    from .config import DecisionConfig
    from .modeling import DecisionModel

PROG = "python -m decide_anything"
RUN_CONFIG_FILE = "config.yaml"
METRICS_FILE = "metrics.json"
PREDICT_CHUNK_ROWS = 256
USER_ERRORS = (ValueError, OSError, FloatingPointError)


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command.

    Args:
        argv: The arguments after the program name. None reads `sys.argv[1:]`.

    Returns:
        The exit status: 0 on success, 1 on an error in a setting, a file or a row, 130 when interrupted. Invalid
        arguments exit with status 2, from argparse.
    """
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except USER_ERRORS as error:
        print(f"{PROG} {args.command}: error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"{PROG} {args.command}: interrupted", file=sys.stderr)
        return 130
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The argument parser: a subcommand per command, each storing the function that runs it as `run`."""
    parser = argparse.ArgumentParser(prog=PROG, description="Train, evaluate and run decision models.")
    parser.add_argument("--version", action="version", version=f"decide_anything {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    run_commands = (
        ("train", _train, "Train, calibrate, save and evaluate a model.",
         "Train model.name (a Hub model, or a saved one to continue), calibrate it on data.calib, save it to "
         "<output_dir>/model and evaluate it on data.eval."),
        ("eval", _evaluate, "Evaluate a model on data.eval.",
         "Evaluate model.name on data.eval at its temperatures."),
        ("calibrate", _calibrate, "Fit a saved model's temperatures.",
         "Fit the temperatures of the saved model model.name on data.calib and write them into its folder."),
    )
    for name, run, short, text in run_commands:
        p = commands.add_parser(name, help=short, description=text, usage=f"{PROG} {name} [CONFIG] [KEY=VALUE ...]")
        p.add_argument("settings", nargs="*", metavar="CONFIG KEY=VALUE",
                       help="a YAML recipe, then dotted settings on top of it, such as train.lr=1e-5")
        p.set_defaults(run=run)

    p = commands.add_parser("predict", help="A saved model's predictions for rows, as JSON lines.",
                            description="Write one JSON line per row: its id, and each question's answer and option "
                                        "probabilities (null when the question is longer than --max-length).")
    p.add_argument("model", help="a saved decision model folder")
    p.add_argument("data", nargs="+", help=".jsonl files or folders of rows; gold answers are not needed")
    p.add_argument("-o", "--output", help="write the lines to this file instead of standard output")
    p.add_argument("--limit", type=int, default=0, help="predict the first N rows only (default: all)")
    p.add_argument("--questions", choices=("separate", "joint"), help="default: as the model was trained")
    p.add_argument("--max-length", type=int, default=32_768, help="longer questions are not scored")
    p.add_argument("--max-tokens", type=int, default=65_536, help="most padded tokens per forward pass")
    p.add_argument("--device", default="auto", help="auto (CUDA, then MPS, then CPU) or a device such as cuda:1")
    p.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp32"))
    p.set_defaults(run=_predict)

    p = commands.add_parser("average", help="The uniform average of saved models.",
                            description="Average saved models of the same setup: full models weight by weight, LoRA "
                                        "models by stacking their adapters. The average is uncalibrated.")
    p.add_argument("folders", nargs="+", metavar="FOLDER", help="two or more saved decision models")
    p.add_argument("--out", required=True, help="the folder to write")
    p.set_defaults(run=_average)

    p = commands.add_parser("merge", help="Fold a saved LoRA model's adapters into a full model.",
                            description="Fold a saved LoRA model's adapters into its backbone and save a full model.")
    p.add_argument("folder", help="a saved decision model with LoRA adapters")
    p.add_argument("out", help="the folder to write")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp32"))
    p.set_defaults(run=_merge)

    p = commands.add_parser("serve", help="Answer System One requests over HTTP.",
                            description="Serve a saved model: POST rows to /v1/systemone; requests that arrive "
                                        "together are scored together. Stop with Ctrl-C.")
    p.add_argument("model", help="a saved decision model folder")
    p.add_argument("--name", help="the model's name in responses (default: the folder's name)")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0: every interface)")
    p.add_argument("--port", type=int, default=8810, help="0 picks a free port")
    p.add_argument("--max-batch", type=int, default=16, help="most requests scored together")
    p.add_argument("--max-length", type=int, default=32_768, help="longer questions are refused, not truncated")
    p.add_argument("--max-tokens", type=int, default=32_768, help="most padded tokens per forward pass")
    p.add_argument("--questions", choices=("separate", "joint"), help="default: as the model was trained")
    p.add_argument("--device", default="auto", help="auto (CUDA, then MPS, then CPU) or a device such as cuda:1")
    p.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp32"))
    p.set_defaults(run=_serve)

    p = commands.add_parser("show", help="What a saved model holds.",
                            description="Show what a saved decision model holds, without loading its weights.")
    p.add_argument("folder", help="a saved decision model")
    p.add_argument("--json", action="store_true", help="print its decision_config.json, in the current format")
    p.set_defaults(run=_show)
    return parser


def _train(args: argparse.Namespace) -> None:
    """train: metrics.json is written after saving and again after evaluating, so a failed evaluation keeps the
    training record."""
    from .modeling import DecisionModel
    from .trainer import DecisionTrainer
    from .utils import require

    start = time.perf_counter()
    config = _config(args)
    require(bool(config.output_dir), "set output_dir: the run's model, metrics and predictions go there")
    out = _save_run_config(config)
    model = DecisionModel.from_config(config)
    with DecisionTrainer(model, config) as trainer:
        state = trainer.train()
        record: dict[str, Any] = {
            "run": trainer.info,
            "train": {"steps": state.step, "seconds": round(state.seconds, 3), "tokens": state.tokens,
                      "tokens_per_second": state.tokens_per_second},
            "environment": _environment(model),
        }
        if config.data.calib:
            record["calibration"] = _calibration_record(trainer.calibrate())
        record["temperatures"] = _named(model.config.temperatures)
        if config.train.save_model:
            record["model"] = str(trainer.save_model())
        record["history"] = state.log_history
        _write_json(out / METRICS_FILE, record)
        if config.data.eval:
            record["results"] = trainer.evaluate()
            _write_json(out / METRICS_FILE, record)
            _print_report(record["results"])
    print(f"done in {(time.perf_counter() - start) / 60:.1f} min: {out}")


def _evaluate(args: argparse.Namespace) -> None:
    """eval: a saved model is scored as saved; any other model.name gets a new model built from the config, such as
    a zero-shot `code_readout` head on a Hub model."""
    from .evaluation import evaluate, flatten_metrics
    from .utils import require

    config = _config(args)
    require(bool(config.data.eval), "set data.eval: a name for each set, and its files")
    out = _save_run_config(config)
    model = _load_model(config)
    results = evaluate(model, config)
    _print_report(results)
    _log_to_wandb(config, "evaluate", flatten_metrics(results))
    if out is not None:
        _write_json(out / METRICS_FILE, {"model": config.model.name, "temperatures": _named(model.config.temperatures),
                                         "results": results, "environment": _environment(model)})


def _calibrate(args: argparse.Namespace) -> None:
    """calibrate: only the temperatures in the folder's decision_config.json change."""
    from .calibration import CALIB_SET, calibrate
    from .checkpoint import CONFIG_FILE, is_saved, set_temperatures
    from .utils import require

    config = _config(args)
    folder = config.model.name
    require(is_saved(folder), f"model.name must be a saved decision model folder, not {folder!r}")
    require(bool(config.data.calib), "set data.calib: the held-out rows to fit the temperatures on")
    out = _save_run_config(config)
    model = _load_model(config)
    before = _named(model.config.temperatures)
    result = calibrate(model, config)
    set_temperatures(folder, result.temperatures)
    print(f"temperatures: {result.describe()}")
    _print_report({f"{CALIB_SET} before": result.before,
                   CALIB_SET: {**result.after, "missing_above_max_length": result.missing_above_max_length}})
    _log_to_wandb(config, "calibrate", result.to_metrics())
    if out is not None:
        _write_json(out / METRICS_FILE, {"model": folder, "temperatures_before": before,
                                         **_calibration_record(result), "environment": _environment(model)})
    print(f"wrote the temperatures into {Path(folder) / CONFIG_FILE}")


def _predict(args: argparse.Namespace) -> None:
    """predict: rows are read and checked before the model loads, then scored PREDICT_CHUNK_ROWS at a time."""
    from .data.io import load_rows
    from .inference import Predictor
    from .utils import require

    require(args.limit >= 0, f"--limit must not be negative, got {args.limit}")
    rows = load_rows(args.data, args.limit, require_gold=False)
    predictor = Predictor(args.model, questions=args.questions, max_length=args.max_length,
                          max_tokens=args.max_tokens, device=args.device, dtype=args.dtype)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    stream = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    unscored = 0
    try:
        for start in range(0, len(rows), PREDICT_CHUNK_ROWS):
            chunk = rows[start:start + PREDICT_CHUNK_ROWS]
            for row, predictions in zip(chunk, predictor.predict(chunk)):
                unscored += sum(p is None for p in predictions.values())
                line = {"id": row.get("id"), "predictions": {
                    qid: None if p is None else
                    {"answer": p["answer"], "probabilities": {o: round(v, 6) for o, v in p["probabilities"].items()}}
                    for qid, p in predictions.items()}}
                stream.write(json.dumps(line, ensure_ascii=False) + "\n")
            stream.flush()
    finally:
        if args.output:
            stream.close()
    note = f"; {unscored:,} questions longer than --max-length were not scored" if unscored else ""
    print(f"predicted {len(rows):,} rows{note}" + (f": {args.output}" if args.output else ""), file=sys.stderr)


def _average(args: argparse.Namespace) -> None:
    from .averaging import average

    values = average(args.folders, args.out)
    lora = values.get("lora")
    kind = f"LoRA adapters stacked to rank {lora['r']}" if lora else "full models"
    print(f"averaged {len(args.folders)} models ({kind}) into {args.out}")
    print(f"its temperatures are 1; fit them with: {PROG} calibrate [CONFIG] model.name={args.out}")


def _merge(args: argparse.Namespace) -> None:
    from .checkpoint import merge

    merge(args.folder, args.out, device=args.device, dtype=args.dtype)
    print(f"merged the LoRA adapters of {args.folder} into a full model: {args.out}")


def _serve(args: argparse.Namespace) -> None:
    """serve: the address line is printed once the port is open, which is when requests can be sent."""
    from .data.schema import QUESTION_TYPES
    from .inference import Predictor
    from .serving import SYSTEM_ONE_PATH, make_server

    name = args.name or Path(args.model).resolve().name
    predictor = Predictor(args.model, questions=args.questions, max_length=args.max_length,
                          max_tokens=args.max_tokens, device=args.device, dtype=args.dtype)
    server = make_server(predictor, name=name, host=args.host, port=args.port, max_batch=args.max_batch)
    try:
        host, port = server.server_address[:2]
        temperatures = ", ".join(f"{QUESTION_TYPES[t]} {v:.3f}" for t, v in sorted(predictor.temperatures.items()))
        print(f"serving {name} at http://{host}:{port}{SYSTEM_ONE_PATH} on {predictor.model.device}; questions "
              f"{predictor.questions}; temperatures {temperatures}; batches of up to {args.max_batch}", flush=True)
        server.serve_forever()
    finally:
        server.server_close()


def _show(args: argparse.Namespace) -> None:
    from .checkpoint import ADAPTER_FILES, HEAD_FILE, OPTIMIZER_FILE, read_config
    from .data.schema import QUESTION_TYPES

    folder = Path(args.folder)
    values = read_config(folder)
    if args.json:
        print(json.dumps(values, indent=2))
        return
    head, lora = values["head"], values.get("lora")
    temperatures = {int(k): v for k, v in values["temperatures"].items()}
    uncalibrated = "  (all 1: not calibrated)" if all(v == 1 for v in temperatures.values()) else ""
    lines = [
        f"{folder}: a decision model on {values['base_model']}{_at(values.get('revision'))}",
        f"  reads         template {values['template']['name']}, questions {values['questions']}, "
        f"attention {values['attention']}",
        f"  head          {head['kind']} ({', '.join(f'{k} {v}' for k, v in head['args'].items())}): "
        f"{_count_parameters([folder / HEAD_FILE])}",
        "  temperatures  " + ", ".join(f"{QUESTION_TYPES[t]} {v:.3f}" for t, v in sorted(temperatures.items()))
        + uncalibrated,
    ]
    if lora:
        lines.append(f"  lora          r {lora['r']}, alpha {lora['alpha']}, targets {lora['targets']}, "
                     f"on {lora['base']}{_at(lora.get('revision'))}")
        lines.append(f"  adapters      {_count_parameters([folder / ADAPTER_FILES[1]])}")
    else:
        lines.append(f"  backbone      {_count_parameters(sorted(folder.glob('model*.safetensors')))}")
    lines += [f"  {key:<13} {value}" for key, value in values.get("extra", {}).items()]
    lines.append(f"  optimizer     {'saved' if (folder / OPTIMIZER_FILE).is_file() else 'not saved'}")
    lines.append("  files         " + ", ".join(f"{p.name} {p.stat().st_size / 2**20:,.1f} MiB"
                                                for p in sorted(folder.iterdir()) if p.is_file()))
    print("\n".join(lines))


def _config(args: argparse.Namespace) -> DecisionConfig:
    """The command's config: the first setting is a YAML file unless it holds "=", the rest are overrides."""
    from .config import DecisionConfig

    settings = list(args.settings)
    path = settings.pop(0) if settings and "=" not in settings[0] else None
    return DecisionConfig.load(path, settings)


def _save_run_config(config: DecisionConfig) -> Path | None:
    """Create `output_dir` and write the full config there; None without an output_dir."""
    if not config.output_dir:
        return None
    out = Path(config.output_dir)
    config.save(out / RUN_CONFIG_FILE)
    return out


def _load_model(config: DecisionConfig) -> DecisionModel:
    """The saved model `model.name` as it was saved, or a new model built from the config for any other name."""
    from .checkpoint import is_saved
    from .modeling import DecisionModel

    m = config.model
    if is_saved(m.name):
        return DecisionModel.from_pretrained(m.name, device=m.device, dtype=m.dtype, attention=m.attention,
                                             trust_remote_code=m.trust_remote_code)
    print(f"{m.name} is not a saved decision model: scoring with a new {config.head.kind} head", file=sys.stderr)
    return DecisionModel.from_config(config)


def _calibration_record(result: CalibrationResult) -> dict[str, Any]:
    return {"temperatures": _named(result.temperatures), "fitted": _named(result.fitted), "before": result.before,
            "after": result.after, "missing_above_max_length": result.missing_above_max_length}


def _named(temperatures: dict[int, float]) -> dict[str, float]:
    """Temperatures keyed by question type name."""
    from .data.schema import QUESTION_TYPES

    return {QUESTION_TYPES[t]: value for t, value in sorted(temperatures.items())}


def _environment(model: DecisionModel) -> dict[str, Any]:
    import torch
    import transformers

    values: dict[str, Any] = {"decide_anything": __version__, "torch": torch.__version__,
                              "transformers": transformers.__version__, "device": str(model.device),
                              "dtype": str(model.dtype).removeprefix("torch.")}
    if model.device.type == "cuda":
        values["gpu"] = torch.cuda.get_device_name(model.device)
        values["peak_memory_gib"] = round(torch.cuda.max_memory_allocated(model.device) / 2**30, 2)
    return values


def _log_to_wandb(config: DecisionConfig, job_type: str, metrics: dict[str, float]) -> None:
    """Log metrics as one W&B run, when a W&B project is set."""
    from .callbacks import TrainerState, WandbLogger, wandb_project

    if wandb_project(config) is None:
        return
    logger, state = WandbLogger(config, job_type), TrainerState()
    try:
        logger.on_evaluate(state, metrics)
    finally:
        logger.on_run_end(state)


def _print_report(results: dict[str, Any]) -> None:
    from .evaluation import report

    print(report(results))


def _count_parameters(files: Sequence[Path]) -> str:
    """The number of values in safetensors files, by dtype, read from their headers."""
    from safetensors import safe_open

    counts: dict[str, int] = {}
    for file in files:
        with safe_open(str(file), framework="pt") as f:
            for key in f.keys():
                tensor = f.get_slice(key)
                counts[tensor.get_dtype()] = counts.get(tensor.get_dtype(), 0) + math.prod(tensor.get_shape())
    return f"{sum(counts.values()):,} parameters (" + ", ".join(f"{d} {n:,}" for d, n in counts.items()) + ")"


def _write_json(path: Path, values: dict[str, Any]) -> None:
    path.write_text(json.dumps(values, indent=1) + "\n")


def _at(revision: str | None) -> str:
    return f" @ {revision}" if revision else ""
