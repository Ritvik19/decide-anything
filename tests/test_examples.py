import json
from pathlib import Path

import pytest

from decide_anything.checkpoint import read_config
from decide_anything.config import DecisionConfig
from decide_anything.data.io import load_rows
from decide_anything.heads.base import head_class, head_settings
from decide_anything.inference import Predictor
from decide_anything.modeling import DecisionModel
from examples.datasets.mix15 import SOURCES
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
    assert (config.data.train, config.data.calib) == (["data/mix15-10k/train"], [])
    assert config.data.eval == {s: [f"data/mix15-10k/test/{s}.jsonl"] for s in SOURCES}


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


def test_mix15(tmp_path, monkeypatch, capsys):
    import examples.datasets.mix15 as mix15

    rows = [
        {"id": "a-0", "state": {"text": "fine"}, "meta": {"genre": "fiction"},
         "questions": {"ok": {"type": "noul", "instructions": "Is it fine?"}},
         "gold": {"ok": {"true": 0.75, "false": 0.25}}},
        {"id": "a-1", "state": "plain text",
         "questions": {"level": {"type": "score", "instructions": "How good?", "criteria": ["bad", "good"]}},
         "gold": {"level": 1}},
    ]
    fields = ("state", "questions", "gold", "meta")
    records = [{"id": r["id"], **{k: json.dumps(r[k]) if k in r else None for k in fields}} for r in rows]
    hub = tmp_path / "hub"
    (hub / "sst5").mkdir(parents=True)
    for split in mix15.SPLITS:
        (hub / "sst5" / f"{split}.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    requested = []

    def download(repo, name, repo_type, revision):
        requested.append((repo, name, repo_type, revision))
        return str(hub / name)

    monkeypatch.setattr(mix15, "hf_hub_download", download)
    out = tmp_path / "mix15"
    mix15.main(["--out", str(out), "--sources", "sst5"])
    assert requested == [(mix15.DATASET, f"sst5/{split}.jsonl", "dataset", None) for split in mix15.SPLITS]
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.*")) == ["test/sst5.jsonl", "train/sst5.jsonl"]
    for split in mix15.SPLITS:
        assert load_rows(out / split) == rows  # decoded, without `meta` where it is null
    assert capsys.readouterr().out == f"{out / 'train' / 'sst5.jsonl'}: 2 rows\n{out / 'test' / 'sst5.jsonl'}: 2 rows\n"

    (hub / "sst5" / "train.jsonl").write_text(json.dumps({"id": "b-0", "state": "{}", "questions": "{}", "gold": "{}"}))
    with pytest.raises(ValueError, match=r"train\.jsonl:1: b-0: questions must be a non-empty object"):
        mix15.main(["--out", str(tmp_path / "bad"), "--sources", "sst5"])
    assert not list((tmp_path / "bad").rglob("*.jsonl"))
    with pytest.raises(SystemExit):
        mix15.main(["--sources", "imdb"])


def test_mix15_sample():
    from examples.datasets.mix15 import sample

    picked = list(sample(range(100), 100, 10, seed=0))
    assert len(picked) == 10 and picked == sorted(picked) == list(sample(range(100), 100, 10, seed=0))
    assert picked != list(sample(range(100), 100, 10, seed=1))
    assert list(sample(range(5), 5, 10, seed=0)) == list(range(5))
