"""The training loop.

One optimizer step:
1. `grad_accum` batches of `batch_size` sequences, from `length_grouped_batches` reshuffled every epoch with
   `seed + epoch`. A step never spans two epochs: batches left over after an epoch's last full step are skipped.
2. Each batch runs as forward and backward passes of at most `chunk_tokens` padded tokens (`token_chunks`). A pass's
   loss is the sum of its questions' soft cross-entropies divided by the number of questions in the whole step, so
   the accumulated gradient is that of the mean loss over the step's questions, however the step is cut into batches
   and passes.
3. The gradient norm is clipped to `max_grad_norm`. A loss or gradient norm that is not finite stops the run before
   the update.
4. The optimizer updates the weights, the learning rate moves to the next step, and the gradients are cleared.

With soft targets the loss cannot go below the targets' mean entropy (`target_entropy`), so that, not 0, is where a
run that fits its data levels off.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

from .calibration import CALIB_SET, CalibrationResult, calibrate
from .callbacks import Callback, CallbackList, TrainerState, default_callbacks
from .checkpoint import UNCALIBRATED, load_optimizer_state, save_optimizer
from .config import DecisionConfig
from .data.batching import collate, length_grouped_batches, pad_token_id, token_chunks
from .data.encoding import PromptEncoder
from .data.io import load_rows
from .data.items import Item, build_items, count_questions
from .data.schema import QUESTION_TYPES, Row
from .evaluation import evaluate, flatten_metrics
from .losses import soft_cross_entropy
from .metrics import Metrics
from .modeling import DecisionModel
from .optim import MasterAdamW, StepPlan, build_optimizer, build_scheduler, step_plan
from .utils import require, set_seed


class DecisionTrainer:
    """Trains a `DecisionModel` on decision rows.

    The rows are encoded once, when the trainer is built: with the model's template and question packing, and with
    `config.train.seed` for option shuffling and JSON-state augmentation.

    Args:
        model: The model to train, such as `DecisionModel.from_config(config)`.
        config: The run's settings: `data` for encoding, `train` for optimization, `output_dir` for saving.
        train_rows: Training rows. None reads `config.data.train`, keeping the first `config.data.max_rows`.
        callbacks: The run's callbacks. None uses `default_callbacks(config)`; pass
            `[*default_callbacks(config), mine]` to add to them.

    Attributes:
        items: The encoded training sequences.
        dropped: Questions left out for not fitting in `config.data.max_length`, as `(row id, question id)`.
        state: The run's progress.
        optimizer: After `train`, the optimizer when `config.train.save_optimizer` is set, else None.

    Raises:
        ValueError: If there are no training rows, a row is invalid, or no question fits in `config.data.max_length`.

    Example:
        >>> config = DecisionConfig.load("configs/tiny.yaml")
        >>> with DecisionTrainer(DecisionModel.from_config(config), config) as trainer:
        ...     trainer.train()
        ...     trainer.calibrate()
        ...     trainer.save_model()
        ...     trainer.evaluate()
    """

    def __init__(
        self,
        model: DecisionModel,
        config: DecisionConfig,
        train_rows: Iterable[Row] | None = None,
        callbacks: Iterable[Callback] | None = None,
    ):
        d = config.data
        if train_rows is None:
            require(bool(d.train), "set data.train, or pass train_rows")
            train_rows = load_rows(d.train, d.max_rows)
        rows = list(train_rows)
        require(bool(rows), "no training rows")
        encoder = PromptEncoder(model.tokenizer, model.config.template)
        self.items, self.dropped = build_items(rows, encoder, d.max_length, seed=config.train.seed,
                                               json_aug=d.json_aug, joint=model.config.questions == "joint")
        require(bool(self.items), f"no training question fits in data.max_length ({d.max_length} tokens)")
        self.model = model
        self.config = config
        self.num_rows = len(rows)
        self.lengths = [len(item.ids) for item in self.items]
        self.pad_id = pad_token_id(model.tokenizer)
        self.callbacks = CallbackList(default_callbacks(config) if callbacks is None else callbacks)
        self.state = TrainerState()
        self.optimizer: MasterAdamW | None = None
        self._closed = False

    def train(self) -> TrainerState:
        """Run the optimizer steps of the step plan (`optim.step_plan`), or until a callback sets `state.should_stop`.

        Afterwards the model is in eval mode with uncalibrated temperatures, since those fitted before training no
        longer apply; `calibrate` fits new ones.

        Returns:
            The final state, with every step's numbers in `log_history`.

        Raises:
            FloatingPointError: If a step's loss or gradient norm is not finite. That step's update is skipped.
            ValueError: If the data is smaller than one step, or `config.train.load_optimizer` holds no state for this
                model's trainable parameters.

            On any error the run ends (`close`).
        """
        t = self.config.train
        optimizer = None
        try:
            plan = step_plan(len(self.items), t)
            set_seed(t.seed)
            self.model.prepare_training(freeze_backbone=t.freeze_backbone,
                                        gradient_checkpointing=t.gradient_checkpointing)
            optimizer = build_optimizer(self.model, t)
            if t.load_optimizer:
                optimizer.load_state_dict(load_optimizer_state(t.load_optimizer))
            scheduler = build_scheduler(optimizer, t, plan)
            state = self.state = TrainerState(total_steps=plan.total, steps_per_epoch=plan.per_epoch)
            self.callbacks.on_train_begin(state, self._info(plan))
            self.model.train()
            optimizer.zero_grad()
            steps = self._step_batches(plan.per_epoch)
            start = time.perf_counter()
            while state.step < plan.total and not state.should_stop:
                epoch, batches = next(steps)
                loss, tokens = self._accumulate(batches)
                grad_norm = optimizer.clip_grad_norm(t.max_grad_norm)
                if not (math.isfinite(loss) and math.isfinite(grad_norm)):
                    raise FloatingPointError(f"step {state.step + 1}: loss {loss}, gradient norm {grad_norm}; "
                                             "stopping before the update")
                logs = {"loss": loss, "grad_norm": grad_norm, **_learning_rates(optimizer)}
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                state.step += 1
                state.epoch = epoch
                state.tokens += tokens
                state.seconds = time.perf_counter() - start
                state.log_history.append({"step": state.step, "epoch": epoch, **logs, "tokens": state.tokens,
                                          "seconds": round(state.seconds, 3)})
                self.callbacks.on_step_end(state, logs)
            self.model.config.temperatures = dict(UNCALIBRATED)
            self.callbacks.on_train_end(state)
        except BaseException:
            self.close()
            raise
        finally:
            if optimizer is not None:
                optimizer.remove_hooks()
            self.model.eval()
        self.optimizer = optimizer if t.save_optimizer else None
        return state

    def calibrate(self, rows: Iterable[Row] | None = None) -> CalibrationResult:
        """Fit the model's temperatures on held-out rows (`calibration.calibrate`) and pass them to `on_evaluate`.

        The metrics passed are "temperature/<type>", and the held-out questions' metrics before ("calib_before/...")
        and after ("calib/...").

        Args:
            rows: Held-out labelled rows. None reads `config.data.calib`.

        Returns:
            The calibration result.
        """
        result = calibrate(self.model, self.config, rows)
        metrics = {f"temperature/{QUESTION_TYPES[t]}": value for t, value in sorted(result.temperatures.items())}
        metrics.update(flatten_metrics({f"{CALIB_SET}_before": result.before,
                                        CALIB_SET: {**result.after,
                                                    "missing_above_max_length": result.missing_above_max_length}}))
        self.callbacks.on_evaluate(self.state, metrics)
        return result

    def evaluate(self, eval_sets: Mapping[str, Iterable[Row]] | None = None) -> dict[str, Metrics]:
        """Evaluate the model at its temperatures (`evaluation.evaluate`) and pass the metrics to `on_evaluate`.

        Args:
            eval_sets: Labelled rows by set name. None reads `config.data.eval`.

        Returns:
            Each set's metrics.
        """
        results = evaluate(self.model, self.config, eval_sets)
        self.callbacks.on_evaluate(self.state, flatten_metrics(results))
        return results

    def save_model(self, folder: str | Path | None = None) -> Path:
        """Save the model (`DecisionModel.save_pretrained`), and its optimizer state if `config.train.save_optimizer`.

        Args:
            folder: Where to save. None saves to `<output_dir>/model`.

        Returns:
            The folder.

        Raises:
            ValueError: If neither `folder` nor `config.output_dir` is set, or if the optimizer state is to be saved
                and `train` has not run.
        """
        if folder is None:
            require(bool(self.config.output_dir), "set output_dir, or pass a folder")
            folder = Path(self.config.output_dir) / "model"
        folder = Path(folder)
        save_state = self.config.train.save_optimizer
        require(not save_state or self.optimizer is not None, "no optimizer state to save: call train() first")
        self.model.save_pretrained(folder)
        if save_state:
            save_optimizer(self.optimizer, folder)
        self.callbacks.on_save(self.state, folder)
        return folder

    def close(self) -> None:
        """End the run: call every callback's `on_run_end`, once.

        `train` calls it when training fails; a `with` block calls it on exit.
        """
        if not self._closed:
            self._closed = True
            self.callbacks.on_run_end(self.state)

    def __enter__(self) -> DecisionTrainer:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _step_batches(self, per_epoch: int) -> Iterator[tuple[int, list[list[int]]]]:
        """(epoch, the step's batches of item indices) for every step, epoch after epoch."""
        t = self.config.train
        epoch = 0
        while True:
            batches = length_grouped_batches(self.lengths, t.batch_size, t.seed + epoch)
            for start in range(0, per_epoch * t.grad_accum, t.grad_accum):
                yield epoch, batches[start:start + t.grad_accum]
            epoch += 1

    def _accumulate(self, batches: list[list[int]]) -> tuple[float, int]:
        """Forward and backward passes over one step's batches: (mean loss over its questions, non-padding tokens)."""
        questions = sum(len(self.items[j].questions) for indices in batches for j in indices)
        total = torch.zeros((), device=self.model.device)
        tokens = 0
        for indices in batches:
            for chunk in token_chunks(self.lengths, indices, self.config.train.chunk_tokens):
                batch = collate([self.items[j] for j in chunk], self.pad_id)
                logits = self.model(batch)
                target, option_mask = batch.target.to(logits.device), batch.option_mask.to(logits.device)
                loss = soft_cross_entropy(logits, target, option_mask, reduction="sum") / questions
                loss.backward()
                total += loss.detach()
                tokens += batch.num_tokens
        return float(total), tokens

    def _info(self, plan: StepPlan) -> dict[str, Any]:
        t = self.config.train
        info = {
            "train_rows": self.num_rows,
            "train_questions": count_questions(self.items),
            "train_sequences": len(self.items),
            "train_tokens": sum(self.lengths),
            "dropped_questions": len(self.dropped),
            "questions": self.model.config.questions,
            "target_entropy": target_entropy(self.items),
            "trainable_parameters": self.model.num_parameters(only_trainable=True),
            "sequences_per_step": t.batch_size * t.grad_accum,
            "warmup_steps": plan.warmup,
        }
        if t.load_optimizer:
            info["optimizer_state"] = t.load_optimizer
        return info


def target_entropy(items: Iterable[Item]) -> float:
    """Mean entropy of the questions' targets (`losses.entropy`): the lowest mean loss training can reach.

    0 when every target is one-hot; questions without a target are skipped.
    """
    values = [-sum(p * math.log(p) for p in q.target if p > 0)
              for item in items for q in item.questions if q.target is not None]
    return sum(values) / len(values) if values else 0.0


def _learning_rates(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """The current learning rates: "lr" of the backbone's groups, "head_lr" of the head's, for those that train."""
    rates: dict[str, float] = {}
    for group in optimizer.param_groups:
        rates.setdefault("head_lr" if group.get("name", "").startswith("head") else "lr", group["lr"])
    return {key: rates[key] for key in ("lr", "head_lr") if key in rates}
