import json
import math

import pytest
import torch

from decide_anything.callbacks import Callback, ConsoleLogger
from decide_anything.checkpoint import CONFIG_FILE, OPTIMIZER_FILE, UNCALIBRATED, load_optimizer_state
from decide_anything.config import DecisionConfig
from decide_anything.data.batching import collate, length_grouped_batches
from decide_anything.data.encoding import PromptEncoder
from decide_anything.data.items import build_items
from decide_anything.losses import soft_cross_entropy
from decide_anything.modeling import DecisionModel
from decide_anything.trainer import DecisionTrainer, target_entropy
from test_items import row

MOOD = {"type": "choice", "instructions": "Which mood?", "criteria": {"calm": "relaxed", "glad": "happy", "sour": "upset"}}
WORDS = ["apple", "river", "cloud", "stone", "piano", "tiger", "maple", "ocean"]
URGENCY_ENTROPY = -(0.1 * math.log(0.1) + 0.3 * math.log(0.3) + 0.6 * math.log(0.6))


def mood_row(i, text=None):
    return {"id": f"m{i}", "state": {"text": text or f"note {i}: {WORDS[i % len(WORDS)]}"}, "questions": {"mood": MOOD},
            "gold": {"mood": ["calm", "glad", "sour"][i % 3]}}


def config(folder, *overrides):
    return DecisionConfig.load(None, [f"model.name={folder}", "model.device=cpu", "head.args.width=32",
                                      "data.json_aug=0", "train.batch_size=4", "train.grad_accum=1", "train.lr=1e-3",
                                      "train.head_lr=1e-2", "train.warmup_steps=0", *overrides])


class Recorder(Callback):
    def __init__(self, stop_at=None):
        self.calls, self.logs, self.info, self.saved, self.stop_at = [], [], None, None, stop_at

    def on_train_begin(self, state, info):
        self.calls.append("on_train_begin")
        self.info = info

    def on_step_end(self, state, logs):
        self.calls.append("on_step_end")
        self.logs.append(dict(logs))
        if state.step == self.stop_at:
            state.should_stop = True

    def on_train_end(self, state):
        self.calls.append("on_train_end")

    def on_save(self, state, folder):
        self.calls.append("on_save")
        self.saved = folder

    def on_run_end(self, state):
        self.calls.append("on_run_end")


def snapshot(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def changed(model, before):
    return {name for name, p in model.named_parameters() if not torch.equal(p, before[name])}


def test_train_runs_the_step_plan(tiny_backbone):
    cfg = config(tiny_backbone("qwen3"), "train.epochs=2", "train.grad_accum=2")
    model = DecisionModel.from_config(cfg)
    model.config.temperatures = {0: 2.0, 1: 2.0, 2: 2.0}
    before, recorder = snapshot(model), Recorder()
    trainer = DecisionTrainer(model, cfg, [mood_row(i) for i in range(18)], [recorder])
    state = trainer.train()

    # 18 sequences in batches of 4: 5 batches, 2 steps of 2 per epoch; each epoch's fifth batch is skipped.
    assert state is trainer.state and (state.total_steps, state.steps_per_epoch, state.step) == (4, 2, 4)
    assert recorder.calls == ["on_train_begin", *["on_step_end"] * 4, "on_train_end"]
    assert [h["epoch"] for h in state.log_history] == [0, 0, 1, 1] and state.epoch == 1
    used = [sum(trainer.lengths[j] for b in length_grouped_batches(trainer.lengths, 4, 1 + e)[:4] for j in b)
            for e in range(2)]
    assert state.tokens == sum(used) == state.log_history[-1]["tokens"]
    assert trainer.info == recorder.info == {"train_rows": 18, "train_questions": 18, "train_sequences": 18,
                                             "train_tokens": sum(trainer.lengths), "dropped_questions": 0,
                                             "questions": "separate", "target_entropy": 0.0,
                                             "trainable_parameters": model.num_parameters(only_trainable=True),
                                             "sequences_per_step": 8, "warmup_steps": 0}
    assert all(set(logs) == {"loss", "grad_norm", "lr", "head_lr"} for logs in recorder.logs)
    assert (recorder.logs[0]["lr"], recorder.logs[0]["head_lr"]) == (1e-3, 1e-2)
    assert recorder.logs[-1]["lr"] < recorder.logs[1]["lr"]
    assert [h["loss"] for h in state.log_history] == [logs["loss"] for logs in recorder.logs]
    assert not model.training and model.config.temperatures == UNCALIBRATED and trainer.optimizer is None
    assert {name.split(".")[0] for name in changed(model, before)} == {"backbone", "head"}

    trainer.close()
    trainer.close()
    assert recorder.calls[-2:] == ["on_train_end", "on_run_end"]


def test_loss_is_the_mean_over_the_step_questions(tiny_backbone):
    cfg = config(tiny_backbone("qwen3"), "data.questions=joint", "train.batch_size=2", "train.grad_accum=2",
                 "train.max_steps=1")
    rows = [row("a"), row("b"), mood_row(1), mood_row(2)]
    recorder = Recorder()
    trainer = DecisionTrainer(DecisionModel.from_config(cfg), cfg, rows, [recorder])
    assert [len(item.questions) for item in trainer.items] == [3, 3, 1, 1]

    fresh = DecisionModel.from_config(cfg)
    batch = collate(trainer.items, trainer.pad_id)
    with torch.no_grad():
        expected = soft_cross_entropy(fresh(batch), batch.target, batch.option_mask)
    trainer.train()
    assert recorder.logs[0]["loss"] == pytest.approx(float(expected), rel=1e-5)
    assert recorder.info["target_entropy"] == pytest.approx(2 * URGENCY_ENTROPY / 8)


def test_chunking_does_not_change_training(tiny_backbone):
    runs = []
    for chunk_tokens in (1, 100_000):  # one pass per sequence, one pass per batch
        cfg = config(tiny_backbone("qwen3"), f"train.chunk_tokens={chunk_tokens}", "train.grad_accum=2",
                     "train.max_steps=3")
        model = DecisionModel.from_config(cfg)
        trainer = DecisionTrainer(model, cfg, [mood_row(i) for i in range(24)], [])
        runs.append((model, trainer.train(), collate(trainer.items[:8], trainer.pad_id)))
    (a, sa, batch), (b, sb, _) = runs
    for x, y in zip(sa.log_history, sb.log_history):
        assert (x["loss"], x["grad_norm"], x["tokens"]) == pytest.approx((y["loss"], y["grad_norm"], y["tokens"]),
                                                                         rel=1e-4)
    # Adam moves a weight by about lr whatever its gradient's size, so the few weights whose gradients are rounding
    # noise can differ by up to lr; the model's outputs agree.
    with torch.no_grad():
        torch.testing.assert_close(a(batch), b(batch), atol=1e-4, rtol=1e-4)


def test_overfits_a_few_rows(tiny_backbone):
    cfg = config(tiny_backbone("qwen3"), "model.attention=noncausal", "train.batch_size=8", "train.head_lr=3e-2",
                 "train.lr_schedule=constant", "train.max_steps=30", "train.gradient_checkpointing=false")
    model = DecisionModel.from_config(cfg)
    state = DecisionTrainer(model, cfg, [mood_row(i) for i in range(8)], []).train()
    losses = [h["loss"] for h in state.log_history]
    assert losses[0] == pytest.approx(math.log(3), abs=0.1) and losses[-1] < 0.05


@pytest.mark.parametrize("mode", ["full", "lora", "frozen"])
def test_what_trains(tiny_backbone, mode):
    extra = {"full": [], "lora": ["model.lora.r=4"], "frozen": ["train.freeze_backbone=true"]}[mode]
    cfg = config(tiny_backbone("qwen3"), "train.max_steps=2", *extra)
    model = DecisionModel.from_config(cfg)
    before, recorder = snapshot(model), Recorder()
    DecisionTrainer(model, cfg, [mood_row(i) for i in range(8)], [recorder]).train()
    moved = changed(model, before)
    head = {name for name in before if name.startswith("head.")}
    assert head <= moved
    if mode == "full":
        assert any(".layers." in name for name in moved) and not any("embed_tokens" in name for name in moved)
    elif mode == "lora":
        assert moved - head and all("lora_" in name for name in moved - head)
    else:
        assert moved == head and "lr" not in recorder.logs[0]


def test_callback_stops_training(tiny_backbone, capsys):
    cfg = config(tiny_backbone("qwen3"), "train.max_steps=10")
    trainer = DecisionTrainer(DecisionModel.from_config(cfg), cfg, [mood_row(i) for i in range(8)],
                              [Recorder(stop_at=2), ConsoleLogger(log_every=1)])
    state = trainer.train()
    assert state.step == 2 and state.total_steps == 10
    assert "trained 2 steps (stopped early)" in capsys.readouterr().out


def test_non_finite_loss_stops_before_the_update(tiny_backbone):
    cfg = config(tiny_backbone("qwen3"))
    model = DecisionModel.from_config(cfg)
    with torch.no_grad():
        model.head.logit_scale.fill_(float("nan"))
    before, recorder = snapshot(model), Recorder()
    trainer = DecisionTrainer(model, cfg, [mood_row(i) for i in range(8)], [recorder])
    with pytest.raises(FloatingPointError, match="step 1: loss nan, gradient norm nan; stopping before the update"):
        trainer.train()
    assert recorder.calls == ["on_train_begin", "on_run_end"] and not model.training
    assert changed(model, before) == {"head.logit_scale"}  # nan != nan; nothing else moved
    trainer.close()
    assert recorder.calls.count("on_run_end") == 1


def test_save_and_continue(tiny_backbone, tmp_path):
    cfg = config(tiny_backbone("qwen3"), f"output_dir={tmp_path / 'run'}", "train.max_steps=2",
                 "train.save_optimizer=true")
    rows = [mood_row(i) for i in range(8)]
    recorder = Recorder()
    trainer = DecisionTrainer(DecisionModel.from_config(cfg), cfg, rows, [recorder])
    trainer.train()
    folder = trainer.save_model()
    assert folder == tmp_path / "run" / "model" and recorder.saved == folder and recorder.calls[-1] == "on_save"
    assert (folder / CONFIG_FILE).is_file() and (folder / OPTIMIZER_FILE).is_file()
    assert json.loads((folder / CONFIG_FILE).read_text())["temperatures"] == {"0": 1.0, "1": 1.0, "2": 1.0}
    assert {int(s["step"]) for s in load_optimizer_state(folder)["state"].values()} == {2}

    cfg = config(folder, f"output_dir={tmp_path / 'more'}", "train.max_steps=3", "train.save_optimizer=true",
                 f"train.load_optimizer={folder}")
    model = DecisionModel.from_config(cfg)
    recorder = Recorder()
    trainer = DecisionTrainer(model, cfg, rows, [recorder])
    trainer.train()
    assert recorder.info["optimizer_state"] == str(folder)
    assert {int(s["step"]) for s in trainer.optimizer.state_dict()["state"].values()} == {5}


def test_reads_the_configured_data(tiny_backbone, tmp_path):
    rows = [mood_row(i) for i in range(6)] + [mood_row(6, " ".join(WORDS * 40))]
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    folder = tiny_backbone("qwen3")
    cfg = config(folder, f"data.train={path}", "data.max_rows=5")
    trainer = DecisionTrainer(DecisionModel.from_config(cfg), cfg, callbacks=[])
    assert trainer.num_rows == len(trainer.items) == 5 and trainer.dropped == []

    cfg = config(folder, f"data.train={path}", "data.max_length=200")
    trainer = DecisionTrainer(DecisionModel.from_config(cfg), cfg, callbacks=[])
    assert trainer.num_rows == 7 and len(trainer.items) == 6 and trainer.dropped == [("m6", "mood")]


def test_default_callbacks_and_with_block(tiny_backbone, monkeypatch):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    cfg = config(tiny_backbone("qwen3"), "train.max_steps=1", "train.log_every=7")
    recorder = Recorder()
    trainer = DecisionTrainer(DecisionModel.from_config(cfg), cfg, [mood_row(i) for i in range(4)])
    assert [type(c) for c in trainer.callbacks] == [ConsoleLogger] and trainer.callbacks.callbacks[0].log_every == 7
    with DecisionTrainer(DecisionModel.from_config(cfg), cfg, [mood_row(i) for i in range(4)], [recorder]) as t:
        t.train()
    assert recorder.calls[-1] == "on_run_end"


def test_target_entropy(tiny_backbone):
    encoder = PromptEncoder.from_tokenizer(DecisionModel.from_config(config(tiny_backbone("qwen3"))).tokenizer)
    items, _ = build_items([row()], encoder, 4096)
    assert target_entropy(items) == pytest.approx(URGENCY_ENTROPY / 3)
    assert target_entropy([]) == 0.0


def test_errors(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    model = DecisionModel.from_config(config(folder))
    rows = [mood_row(i) for i in range(4)]
    with pytest.raises(ValueError, match="set data.train, or pass train_rows"):
        DecisionTrainer(model, config(folder))
    with pytest.raises(ValueError, match="no training rows"):
        DecisionTrainer(model, config(folder), [])
    with pytest.raises(ValueError, match=r"no training question fits in data.max_length \(8 tokens\)"):
        DecisionTrainer(model, config(folder, "data.max_length=8"), rows)

    recorder = Recorder()
    trainer = DecisionTrainer(model, config(folder, "train.grad_accum=2"), rows[:3], [recorder])
    with pytest.raises(ValueError, match="3 sequences are fewer than one step of 4 x 2"):
        trainer.train()
    assert recorder.calls == ["on_run_end"]

    trainer = DecisionTrainer(model, config(folder, "train.save_optimizer=true"), rows, [])
    with pytest.raises(ValueError, match="set output_dir, or pass a folder"):
        trainer.save_model()
    with pytest.raises(ValueError, match=r"no optimizer state to save: call train\(\) first"):
        trainer.save_model(tmp_path / "m")
    model.save_pretrained(tmp_path / "m")
    trainer = DecisionTrainer(model, config(folder, f"train.load_optimizer={tmp_path / 'm'}"), rows, [])
    with pytest.raises(ValueError, match="no optimizer state"):
        trainer.train()
