import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from decide_anything.checkpoint import read_config
from decide_anything.config import DecisionConfig
from decide_anything.data.io import save_rows
from decide_anything.heads.base import head_class, head_settings
from decide_anything.inference import Predictor
from decide_anything.modeling import DecisionModel
from test_cli import recipe
from test_items import row
from test_trainer import mood_row

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").rglob("*.yaml"))
RECIPES = sorted(p for p in (ROOT / "configs").iterdir() if p.is_dir())


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT / "configs")))
def test_every_config_loads(path):
    config = DecisionConfig.load(path)
    settings = head_settings(head_class(config.head.kind))
    assert set(config.head.args) <= set(settings)
    paths = [*config.data.train, *config.data.calib, *(p for ps in config.data.eval.values() for p in ps)]
    assert all(p.startswith("data/") for p in paths) and config.output_dir.startswith("runs/")


@pytest.mark.parametrize("folder", RECIPES, ids=lambda p: p.name)
def test_recipes_chain_their_stages(folder):
    assert sorted(p.name for p in folder.iterdir()) == ["eval.yaml", "final.yaml", "stage1.yaml"]
    stage1, final, evaluation = (DecisionConfig.load(folder / f"{name}.yaml") for name in ("stage1", "final", "eval"))
    assert stage1.model.revision and stage1.model.attention and stage1.data.questions
    assert stage1.train.save_optimizer and stage1.data.eval and not stage1.data.calib
    # The final phase continues the main pass: its model and optimizer state, from the same peak, without warmup.
    saved = f"{stage1.output_dir}/model"
    assert final.model.name == final.train.load_optimizer == saved
    assert final.model.lora is None and final.head.args == {} and final.data.questions is None
    assert (final.train.lr, final.train.head_lr) == (stage1.train.lr, stage1.train.head_lr)
    assert final.train.warmup_steps == 0 and final.train.lr_schedule == "1-sqrt"
    assert evaluation.data.calib and len(evaluation.data.eval) == 6
    assert stage1.wandb.group == final.wandb.group == evaluation.wandb.group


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


def test_recipe_script(tiny_backbone, tmp_path):
    data, configs, run = tmp_path / "data", tmp_path / "configs", tmp_path / "run"
    save_rows([mood_row(i) for i in range(16)], data / "train.jsonl")
    save_rows([mood_row(i) for i in range(16, 32)], data / "stage2.jsonl")
    save_rows([mood_row(i) for i in range(32, 44)] + [row(f"c{i}") for i in range(2)], data / "calib.jsonl")
    save_rows([mood_row(i) for i in range(44, 50)], data / "test.jsonl")
    common = {"batch_size": 4, "grad_accum": 1, "lr": 1e-3, "head_lr": 1e-2, "warmup_steps": 0, "log_every": 2}
    stages = {
        "stage1": {"model": {"name": str(tiny_backbone("qwen3")), "device": "cpu", "attention": "noncausal",
                             "lora": {"r": 4, "alpha": 8}},
                   "head": {"kind": "cosine", "args": {"width": 32}},
                   "data": {"train": str(data / "train.jsonl"), "questions": "joint", "json_aug": 0,
                            "eval": {"test": str(data / "test.jsonl")}},
                   "train": {**common, "save_optimizer": True}},
        "final": {"model": {"name": "set-by-the-script", "device": "cpu"},
                  "data": {"train": str(data / "stage2.jsonl"), "json_aug": 0},
                  "train": {**common, "lr_schedule": "1-sqrt"}},
        "eval": {"model": {"name": "set-by-the-script", "device": "cpu"},
                 "data": {"calib": str(data / "calib.jsonl"), "eval": {"test": str(data / "test.jsonl")}}},
    }
    configs.mkdir()
    for name, values in stages.items():
        (configs / f"{name}.yaml").write_text(yaml.safe_dump(values))
    command = ["bash", "examples/recipe.sh", str(configs), str(run)]
    env = {"PATH": "/usr/bin:/bin", "PY": sys.executable, "SEEDS": "1 2", "HF_DEACTIVATE_ASYNC_LOAD": "1",
           "HOME": str(Path.home())}
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    final = read_config(run / "final")
    assert final["extra"] == {"averaged_from": [str(run / "final-s1" / "model"), str(run / "final-s2" / "model")]}
    assert (final["lora"]["r"], final["lora"]["alpha"]) == (8, 16)
    calibrated = json.loads((run / "final-calib" / "metrics.json").read_text())
    assert final["temperatures"]["1"] == pytest.approx(calibrated["temperatures"]["choice"])
    merged = read_config(run / "final-merged")
    assert "lora" not in merged and merged["temperatures"] == final["temperatures"]
    results = json.loads((run / "final-eval" / "metrics.json").read_text())
    assert results["model"] == str(run / "final-merged") and results["results"]["test"]["questions"] == 6
    log = (run / "recipe.log").read_text()
    assert [line.split()[1] for line in log.splitlines() if line.startswith("=== ")] == [
        "stage1", "final-s1", "final-s2", "average", "calibrate", "merge", "evaluate", "done"]

    # A second run skips every finished step.
    again = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    assert again.returncode == 0
    assert [line for line in again.stdout.splitlines() if line.startswith("skip")] == [
        f"skip {name} (done)" for name in ("stage1", "final-s1", "final-s2", "final", "final-calib", "final-merged",
                                           "final-eval")]
