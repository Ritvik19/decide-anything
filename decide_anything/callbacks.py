"""Callbacks: hooks the trainer calls as a run progresses, for logging and other work outside the training loop.

    on_train_begin   before the first optimizer step
    on_step_end      after every optimizer step
    on_train_end     after the last optimizer step
    on_evaluate      when metrics are computed: calibration, evaluation
    on_save          after the model is saved
    on_run_end       once, when the run is over, whether or not it failed

Every hook receives the `TrainerState`. A callback ends training early by setting `state.should_stop`.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from .config import DecisionConfig
from .utils import require


@dataclass
class TrainerState:
    """Progress of a run, updated by the trainer and read by callbacks.

    Attributes:
        total_steps: Optimizer steps planned.
        steps_per_epoch: Optimizer steps per pass over the training data.
        step: Optimizer steps done.
        epoch: Current epoch, from 0.
        tokens: Non-padding tokens trained on so far.
        seconds: Wall-clock seconds since training began.
        log_history: Every step's logs so far; the trainer appends a step's before calling `on_step_end`.
        should_stop: Set by a callback to end training after the current step.
    """

    total_steps: int = 0
    steps_per_epoch: int = 0
    step: int = 0
    epoch: int = 0
    tokens: int = 0
    seconds: float = 0.0
    log_history: list[dict[str, float]] = field(default_factory=list)
    should_stop: bool = False

    @property
    def tokens_per_second(self) -> float:
        """Training throughput so far; 0 before any time has passed."""
        return self.tokens / self.seconds if self.seconds > 0 else 0.0


class Callback:
    """Base class of callbacks. Every hook does nothing; subclasses override the ones they need."""

    def on_train_begin(self, state: TrainerState, info: dict[str, Any]) -> None:
        """Before the first optimizer step.

        Args:
            state: The run's progress, with `total_steps` and `steps_per_epoch` set.
            info: Facts about the run, such as the number of training questions.
        """

    def on_step_end(self, state: TrainerState, logs: dict[str, float]) -> None:
        """After every optimizer step.

        Args:
            state: The run's progress, `step` already counting this step.
            logs: The step's numbers, such as "loss", "grad_norm", "lr" and "head_lr".
        """

    def on_train_end(self, state: TrainerState) -> None:
        """After the last optimizer step, or the step after which a callback set `state.should_stop`."""

    def on_evaluate(self, state: TrainerState, metrics: dict[str, float]) -> None:
        """When metrics are computed.

        Args:
            state: The run's progress.
            metrics: Numbers keyed "<set>/<metric>", such as "emotion_test/accuracy" or "temperature/choice".
        """

    def on_save(self, state: TrainerState, folder: Path) -> None:
        """After the model is saved to `folder`."""

    def on_run_end(self, state: TrainerState) -> None:
        """Once, when the run is over, whether or not it failed. Release resources here."""


class CallbackList(Callback):
    """Calls each hook on every callback, in order.

    Args:
        callbacks: The callbacks.

    Raises:
        TypeError: If an element is not a `Callback`.
    """

    def __init__(self, callbacks: Iterable[Callback] = ()):
        self.callbacks: list[Callback] = []
        for callback in callbacks:
            self.add(callback)

    def add(self, callback: Callback) -> None:
        """Append a callback."""
        if not isinstance(callback, Callback):
            raise TypeError(f"callbacks must be Callback instances, got {type(callback).__name__}")
        self.callbacks.append(callback)

    def __iter__(self) -> Iterator[Callback]:
        return iter(self.callbacks)

    def __len__(self) -> int:
        return len(self.callbacks)

    def on_train_begin(self, state: TrainerState, info: dict[str, Any]) -> None:
        for callback in self.callbacks:
            callback.on_train_begin(state, info)

    def on_step_end(self, state: TrainerState, logs: dict[str, float]) -> None:
        for callback in self.callbacks:
            callback.on_step_end(state, logs)

    def on_train_end(self, state: TrainerState) -> None:
        for callback in self.callbacks:
            callback.on_train_end(state)

    def on_evaluate(self, state: TrainerState, metrics: dict[str, float]) -> None:
        for callback in self.callbacks:
            callback.on_evaluate(state, metrics)

    def on_save(self, state: TrainerState, folder: Path) -> None:
        for callback in self.callbacks:
            callback.on_save(state, folder)

    def on_run_end(self, state: TrainerState) -> None:
        """Call `on_run_end` on every callback, even after one raises; then raise the first error."""
        error = None
        for callback in self.callbacks:
            try:
                callback.on_run_end(state)
            except Exception as e:  # noqa: BLE001 - every callback gets to release its resources
                error = error or e
        if error is not None:
            raise error


class ConsoleLogger(Callback):
    """Prints a run's progress.

    Before training, the step plan and the run's facts; every `log_every` steps and at the last, the mean loss since
    the previous line with the gradient norm, learning rate, throughput and time left; then metrics, one line per set,
    and saves.

    Args:
        log_every: Print a step line every this many optimizer steps.
        stream: Where to print. None prints to `sys.stdout`.

    Raises:
        ValueError: If `log_every` is not positive.
    """

    def __init__(self, log_every: int = 25, stream: TextIO | None = None):
        require(log_every > 0, f"log_every must be positive, got {log_every}")
        self.log_every = log_every
        self.stream = stream
        self._losses: list[float] = []

    def on_train_begin(self, state: TrainerState, info: dict[str, Any]) -> None:
        self._losses = []
        self._print(f"training {state.total_steps:,} steps, {state.steps_per_epoch:,} per epoch")
        for key, value in info.items():
            self._print(f"  {key:<24} {_format(value)}")

    def on_step_end(self, state: TrainerState, logs: dict[str, float]) -> None:
        if "loss" in logs:
            self._losses.append(logs["loss"])
        if state.step % self.log_every and state.step != state.total_steps:
            return
        parts = [f"epoch {state.epoch}", f"step {state.step}/{state.total_steps}"]
        if self._losses:
            parts.append(f"loss {sum(self._losses) / len(self._losses):.4f}")
        if "grad_norm" in logs:
            parts.append(f"grad norm {logs['grad_norm']:.2f}")
        if "lr" in logs:
            parts.append(f"lr {logs['lr']:.2e}")
        parts.append(f"{state.tokens_per_second:,.0f} tok/s")
        left = state.seconds / state.step * (state.total_steps - state.step) if state.step else 0.0
        parts.append(f"{_duration(state.seconds)}, ~{_duration(left)} left")
        self._print("  ".join(parts))
        self._losses = []

    def on_train_end(self, state: TrainerState) -> None:
        stopped = " (stopped early)" if state.step < state.total_steps else ""
        self._print(f"trained {state.step:,} steps{stopped} in {_duration(state.seconds)}: {state.tokens:,} tokens, "
                    f"{state.tokens_per_second:,.0f} tok/s")

    def on_evaluate(self, state: TrainerState, metrics: dict[str, float]) -> None:
        groups: dict[str, list[str]] = {}
        for key, value in metrics.items():
            prefix, _, name = key.rpartition("/")
            groups.setdefault(prefix, []).append(f"{name} {_format(value)}")
        for prefix, values in groups.items():
            self._print(f"{prefix or 'metrics'}: {', '.join(values)}")

    def on_save(self, state: TrainerState, folder: Path) -> None:
        self._print(f"saved the model to {folder}")

    def _print(self, text: str) -> None:
        print(text, file=self.stream or sys.stdout, flush=True)


class WandbLogger(Callback):
    """Logs a run to Weights & Biases.

    Sent: the full config and the run's facts, every step's numbers under "train/", metrics (also kept in the run's
    summary) and the training totals. Never rows, prompts or predictions. The W&B run starts at the first hook called
    and finishes at `on_run_end`. Needs the `wandb` package and, unless offline, `wandb login`.

    Args:
        config: The run's settings. `config.wandb` chooses the project ($WANDB_PROJECT when unset), entity, group
            and mode ($WANDB_MODE when unset, else online). The run is named after `config.output_dir` unless
            `config.wandb.name` is set, and keeps its files there.
        job_type: The W&B job type, such as "train" or "evaluate".

    Raises:
        ValueError: If no project is set.
    """

    def __init__(self, config: DecisionConfig, job_type: str = "train"):
        require(wandb_project(config) is not None, "W&B logging needs wandb.project or $WANDB_PROJECT")
        self.config = config
        self.job_type = job_type
        self.run: Any = None

    def on_train_begin(self, state: TrainerState, info: dict[str, Any]) -> None:
        if self.run is None:
            self._start(info)
        else:
            self.run.config.update({"run": info})

    def on_step_end(self, state: TrainerState, logs: dict[str, float]) -> None:
        values = {**logs, "epoch": state.epoch, "tokens": state.tokens, "tokens_per_second": state.tokens_per_second}
        self._start().log({f"train/{k}": v for k, v in values.items()}, step=state.step)

    def on_train_end(self, state: TrainerState) -> None:
        self._start().summary.update({"train/steps": state.step, "train/seconds": state.seconds,
                                      "train/tokens": state.tokens, "train/tokens_per_second": state.tokens_per_second})

    def on_evaluate(self, state: TrainerState, metrics: dict[str, float]) -> None:
        run = self._start()
        run.log(dict(metrics))
        run.summary.update(dict(metrics))

    def on_run_end(self, state: TrainerState) -> None:
        if self.run is not None:
            self.run.finish()
            self.run = None

    def _start(self, info: dict[str, Any] | None = None) -> Any:
        if self.run is None:
            wandb = _import_wandb()
            w = self.config.wandb
            folder = Path(self.config.output_dir or ".").resolve()
            folder.mkdir(parents=True, exist_ok=True)
            self.run = wandb.init(project=wandb_project(self.config), entity=w.entity, name=w.name or folder.name,
                                  group=w.group, job_type=self.job_type, mode=w.mode, dir=str(folder),
                                  config={**self.config.to_dict(), "run": info or {}})
        return self.run


def wandb_project(config: DecisionConfig) -> str | None:
    """The W&B project: `config.wandb.project`, else $WANDB_PROJECT; None turns W&B logging off."""
    return config.wandb.project or os.environ.get("WANDB_PROJECT") or None


def default_callbacks(config: DecisionConfig, job_type: str = "train") -> list[Callback]:
    """A `ConsoleLogger` every `config.train.log_every` steps, and a `WandbLogger` when a W&B project is set."""
    callbacks: list[Callback] = [ConsoleLogger(config.train.log_every)]
    if wandb_project(config) is not None:
        callbacks.append(WandbLogger(config, job_type))
    return callbacks


def _format(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:.4f}" if abs(value) >= 1e-3 or value == 0 else f"{value:.3e}"


def _duration(seconds: float) -> str:
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def _import_wandb() -> Any:
    try:
        import wandb
    except ImportError as error:
        raise ImportError("W&B logging needs the wandb package: pip install wandb") from error
    return wandb
