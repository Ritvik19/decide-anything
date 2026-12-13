import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from decide_anything.callbacks import (Callback, CallbackList, ConsoleLogger, TrainerState, WandbLogger,
                                       default_callbacks, wandb_project)
from decide_anything.config import DecisionConfig

HOOKS = ["on_train_begin", "on_step_end", "on_train_end", "on_evaluate", "on_save", "on_run_end"]


class Recorder(Callback):
    def __init__(self, name, calls):
        self.name = name
        for hook in HOOKS:
            setattr(self, hook, lambda *args, hook=hook: calls.append((name, hook)))


def call_every_hook(callback, state=None):
    state = state or TrainerState()
    callback.on_train_begin(state, {})
    callback.on_step_end(state, {})
    callback.on_train_end(state)
    callback.on_evaluate(state, {})
    callback.on_save(state, Path("m"))
    callback.on_run_end(state)


class FakeRun:
    def __init__(self, **kwargs):
        self.init = kwargs
        self.logged, self.summary, self.finished = [], {}, 0
        self.config = SimpleNamespace(update=lambda values: self.init["config"].update(values))

    def log(self, values, step=None):
        self.logged.append((values, step))

    def finish(self):
        self.finished += 1


@pytest.fixture
def fake_wandb(monkeypatch):
    runs = []
    module = SimpleNamespace(init=lambda **kwargs: runs.append(FakeRun(**kwargs)) or runs[-1])
    monkeypatch.setitem(sys.modules, "wandb", module)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    return runs


def config(tmp_path, *overrides):
    return DecisionConfig.load(None, ["model.name=m", f"output_dir={tmp_path / 'run-1'}", *overrides])


def test_tokens_per_second():
    assert TrainerState().tokens_per_second == 0.0
    assert TrainerState(tokens=3000, seconds=1.5).tokens_per_second == 2000.0


def test_base_callback_does_nothing():
    call_every_hook(Callback())


def test_callback_list_calls_in_order():
    calls = []
    callbacks = CallbackList([Recorder("a", calls)])
    callbacks.add(Recorder("b", calls))
    call_every_hook(callbacks)
    assert len(callbacks) == 2 and [c.name for c in callbacks] == ["a", "b"]
    assert calls == [(name, hook) for hook in HOOKS for name in ("a", "b")]
    with pytest.raises(TypeError, match="callbacks must be Callback instances, got object"):
        CallbackList([object()])


def test_run_end_reaches_every_callback():
    class Failing(Callback):
        def on_run_end(self, state):
            raise RuntimeError("disk full")

    class Closing(Callback):
        closed = False

        def on_run_end(self, state):
            self.closed = True

    closing = Closing()
    with pytest.raises(RuntimeError, match="disk full"):
        CallbackList([Failing(), closing]).on_run_end(TrainerState())
    assert closing.closed


def test_console_logger():
    out = io.StringIO()
    logger = ConsoleLogger(log_every=4, stream=out)
    state = TrainerState(total_steps=10, steps_per_epoch=5)
    logger.on_train_begin(state, {"train_questions": 2000, "target_entropy": 0.0, "lr": 1e-5, "joint": True})
    for step in range(1, 11):
        state.step, state.epoch = step, (step - 1) // 5
        state.tokens, state.seconds = 1000 * step, 6.0 * step
        logger.on_step_end(state, {"loss": float(step), "grad_norm": 0.5, "lr": 2e-5})
    logger.on_train_end(state)
    logger.on_evaluate(state, {"temperature/noul": 1.25, "emotion_test/accuracy": 0.9, "emotion_test/questions": 200,
                               "loss": 0.3})
    logger.on_save(state, Path("runs/tiny/model"))
    assert out.getvalue().splitlines() == [
        "training 10 steps, 5 per epoch",
        "  train_questions          2,000",
        "  target_entropy           0.0000",
        "  lr                       1.000e-05",
        "  joint                    True",
        "epoch 0  step 4/10  loss 2.5000  grad norm 0.50  lr 2.00e-05  167 tok/s  24s, ~36s left",
        "epoch 1  step 8/10  loss 6.5000  grad norm 0.50  lr 2.00e-05  167 tok/s  48s, ~12s left",
        "epoch 1  step 10/10  loss 9.5000  grad norm 0.50  lr 2.00e-05  167 tok/s  1m00s, ~0s left",
        "trained 10 steps in 1m00s: 10,000 tokens, 167 tok/s",
        "temperature: noul 1.2500",
        "emotion_test: accuracy 0.9000, questions 200",
        "metrics: loss 0.3000",
        "saved the model to runs/tiny/model",
    ]


def test_console_logger_stopped_early_and_stdout(capsys):
    logger = ConsoleLogger(log_every=1)
    state = TrainerState(total_steps=10, step=3, tokens=30, seconds=7530.0)
    logger.on_train_end(state)
    assert capsys.readouterr().out == "trained 3 steps (stopped early) in 2h05m: 30 tokens, 0 tok/s\n"
    with pytest.raises(ValueError, match="log_every must be positive, got 0"):
        ConsoleLogger(log_every=0)


def test_wandb_logger(tmp_path, fake_wandb):
    cfg = config(tmp_path, "wandb.project=decide", "wandb.mode=offline", "train.lr=1e-5")
    logger = WandbLogger(cfg)
    assert logger.run is None and not fake_wandb
    state = TrainerState(total_steps=2, steps_per_epoch=2)
    logger.on_train_begin(state, {"train_questions": 64})
    for step in (1, 2):
        state.step, state.tokens, state.seconds = step, 100 * step, 0.5 * step
        logger.on_step_end(state, {"loss": 1.0 / step, "lr": 1e-5})
    logger.on_train_end(state)
    logger.on_evaluate(state, {"emotion_test/accuracy": 0.75})
    logger.on_run_end(state)
    logger.on_run_end(state)

    (run,) = fake_wandb
    init = dict(run.init)
    sent = init.pop("config")
    assert init == {"project": "decide", "entity": None, "name": "run-1", "group": None, "job_type": "train",
                    "mode": "offline", "dir": str(tmp_path / "run-1")}
    assert sent == {**cfg.to_dict(), "run": {"train_questions": 64}} and sent["train"]["lr"] == 1e-5
    assert (tmp_path / "run-1").is_dir()
    assert run.logged == [
        ({"train/loss": 1.0, "train/lr": 1e-5, "train/epoch": 0, "train/tokens": 100, "train/tokens_per_second": 200.0},
         1),
        ({"train/loss": 0.5, "train/lr": 1e-5, "train/epoch": 0, "train/tokens": 200, "train/tokens_per_second": 200.0},
         2),
        ({"emotion_test/accuracy": 0.75}, None),
    ]
    assert run.summary == {"train/steps": 2, "train/seconds": 1.0, "train/tokens": 200,
                           "train/tokens_per_second": 200.0, "emotion_test/accuracy": 0.75}
    assert run.finished == 1 and logger.run is None


def test_wandb_logger_starts_at_any_hook(tmp_path, fake_wandb):
    logger = WandbLogger(config(tmp_path, "wandb.project=decide", "wandb.name=eval-1"), job_type="evaluate")
    logger.on_evaluate(TrainerState(), {"emotion_test/accuracy": 0.5})
    logger.on_train_begin(TrainerState(), {"rows": 3})
    (run,) = fake_wandb
    assert run.init["name"] == "eval-1" and run.init["job_type"] == "evaluate"
    assert run.init["config"]["run"] == {"rows": 3}


def test_wandb_project_and_default_callbacks(tmp_path, fake_wandb, monkeypatch):
    cfg = config(tmp_path)
    assert wandb_project(cfg) is None
    assert [type(c) for c in default_callbacks(cfg)] == [ConsoleLogger]
    with pytest.raises(ValueError, match=r"W&B logging needs wandb.project or \$WANDB_PROJECT"):
        WandbLogger(cfg)
    monkeypatch.setenv("WANDB_PROJECT", "from-env")
    assert wandb_project(cfg) == "from-env"
    callbacks = default_callbacks(cfg, job_type="evaluate")
    assert [type(c) for c in callbacks] == [ConsoleLogger, WandbLogger] and callbacks[1].job_type == "evaluate"
    assert wandb_project(config(tmp_path, "wandb.project=mine")) == "mine"
    assert callbacks[0].log_every == cfg.train.log_every


def test_wandb_package_missing(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    logger = WandbLogger(config(tmp_path, "wandb.project=decide"))
    with pytest.raises(ImportError, match="W&B logging needs the wandb package: pip install wandb"):
        logger.on_train_begin(TrainerState(), {})
