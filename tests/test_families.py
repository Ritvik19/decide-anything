import math

import pytest
import torch

from conftest import TOKENIZERS
from decide_anything.backbones.lora import lora_modules
from decide_anything.checkpoint import read_config
from decide_anything.inference import Predictor
from decide_anything.modeling import DecisionModel
from decide_anything.trainer import DecisionTrainer
from test_trainer import config, mood_row


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("key", TOKENIZERS)
def test_trains_saves_and_predicts(tiny_backbone, tmp_path, key, lora):
    settings = ["model.attention=noncausal", "train.max_steps=2", f"output_dir={tmp_path}"]
    run = config(tiny_backbone(key), *settings, *(["model.lora={r: 4, alpha: 8}"] if lora else []))
    rows = [mood_row(i) for i in range(8)]
    model = DecisionModel.from_config(run)
    before = {name: p.detach().clone() for name, p in model.backbone.named_parameters()}
    with DecisionTrainer(model, run, train_rows=rows, callbacks=[]) as trainer:
        trainer.train()
        folder = trainer.save_model()
    losses = [log["loss"] for log in trainer.state.log_history]
    assert trainer.state.step == 2 and all(math.isfinite(loss) for loss in losses)

    changed = {name for name, p in model.backbone.named_parameters() if not torch.equal(p, before[name])}
    assert changed and not any("tower" in name or "embed_tokens" in name for name in changed)
    if lora:
        assert all("lora_" in name for name in changed) and lora_modules(model.backbone)
        assert not any("tower" in name for name in lora_modules(model.backbone))
    assert ("lora" in read_config(folder)) == lora

    loaded = DecisionModel.from_pretrained(folder, device="cpu")
    for got, expected in zip(Predictor(loaded).predict(rows[:3]), Predictor(model).predict(rows[:3])):
        got, expected = got["mood"]["probabilities"], expected["mood"]["probabilities"]
        assert got == pytest.approx(expected, abs=1e-5)
