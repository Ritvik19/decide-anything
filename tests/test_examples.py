import json
from pathlib import Path

import pytest

from decide_anything.checkpoint import read_config
from decide_anything.config import DecisionConfig
from decide_anything.heads.base import head_class, head_settings
from decide_anything.inference import Predictor
from decide_anything.modeling import DecisionModel
from test_cli import recipe
from test_trainer import mood_row

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").rglob("*.yaml"))
PAPER = [ROOT / "configs" / f"{name}.yaml" for name in ("qwen3", "gemma4", "ministral3")]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT / "configs")))
def test_every_config_loads(path):
    config = DecisionConfig.load(path)
    settings = head_settings(head_class(config.head.kind))
    assert set(config.head.args) <= set(settings)
    paths = [*config.data.train, *config.data.calib, *(p for ps in config.data.eval.values() for p in ps)]
    assert all(p.startswith("data/") for p in paths) and config.output_dir.startswith("runs/")


def header_rates(path):
    """The header's table of Hub ids and the LoRA learning rate of each."""
    rows = [line.lstrip("#").split() for line in path.read_text().split("output_dir:")[0].splitlines()]
    return {row[0]: float(row[1]) for row in rows if len(row) == 2 and "/" in row[0]}


@pytest.mark.parametrize("path", PAPER, ids=lambda p: p.stem)
def test_paper_recipes(path):
    config = DecisionConfig.load(path)
    assert config.model.revision is None or len(config.model.revision) == 40
    assert config.model.attention == "causal" and (config.model.lora.r, config.model.lora.alpha) == (32, 64)
    assert (config.head.kind, config.train.head_lr, config.train.warmup_ratio) == ("cosine", 1e-3, 0.05)
    assert config.train.batch_size * config.train.grad_accum == 32
    # The recipe's own backbone is in its header's table, at the learning rate it trains with.
    assert header_rates(path)[config.model.name] == config.train.lr


def test_quickstart_and_custom_head(tiny_backbone, tmp_path, capsys):
    from examples.custom_head import PairMLPHead
    from examples.custom_head import main as custom_head
    from examples.quickstart import main as quickstart

    path = recipe(tmp_path, tiny_backbone("qwen3"))
    quickstart([str(path), "train.epochs=1"])
    printed = capsys.readouterr().out
    assert "temperatures: noul 1.000 (kept: too few to fit), choice" in printed and "emotion" not in printed
    assert f"saved the model to {tmp_path / 'run' / 'model'}" in printed
    shown = json.loads(printed[printed.index("{\n"):])
    first = mood_row(28)  # the recipe's first test row
    assert shown == {"state": first["state"], "predictions": shown["predictions"], "gold": first["gold"]}
    assert sum(shown["predictions"]["mood"]["probabilities"].values()) == pytest.approx(1.0)

    custom_head([str(path), "train.epochs=1", f"output_dir={tmp_path / 'pair'}"])
    saved = read_config(tmp_path / "pair" / "model")
    assert saved["head"] == {"kind": "pair_mlp", "args": {"width": 32, "pool": "last"}}
    model = DecisionModel.from_pretrained(tmp_path / "pair" / "model", device="cpu")
    assert isinstance(model.head, PairMLPHead) and model.head.score[0].in_features == 96
    prediction = Predictor(model).predict(mood_row(0))
    assert sum(prediction["mood"]["probabilities"].values()) == pytest.approx(1.0)
