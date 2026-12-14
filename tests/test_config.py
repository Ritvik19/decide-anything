from pathlib import Path

import pytest

from decide_anything.config import DecisionConfig, LoraConfig, ModelConfig

TINY = Path(__file__).resolve().parents[1] / "configs" / "tiny.yaml"


def load(*overrides):
    return DecisionConfig.load(TINY, overrides)


def test_defaults():
    cfg = DecisionConfig()
    assert cfg.model.attention is None
    assert cfg.model.lora is None
    assert cfg.head.kind == "cosine"
    assert cfg.data.template == "auto"
    assert cfg.train.lr == 2e-6


def test_load_yaml():
    cfg = load()
    assert cfg.model.name == "Qwen/Qwen3-0.6B-Base"
    assert cfg.head.args == {"pool": "last", "width": 256}
    assert cfg.data.train == ["data/mix15/train/emotion.jsonl"]
    assert cfg.data.calib == ["data/mix15/calib/emotion.jsonl"]
    assert cfg.data.eval == {"emotion_test": ["data/mix15/test/emotion.jsonl"]}
    assert cfg.data.max_rows == 2000
    assert cfg.train.lr == 1e-5 and isinstance(cfg.train.lr, float)
    assert cfg.train.grad_accum == 2


def test_overrides():
    cfg = load("train.lr=3e-5", "head.args.pool=mean", "model.attention=noncausal", "eval.limit=null")
    assert cfg.train.lr == 3e-5
    assert cfg.head.args["pool"] == "mean"
    assert cfg.model.attention == "noncausal"
    assert cfg.eval.limit is None


def test_override_adds_and_removes_lora():
    cfg = load("model.lora.r=8")
    assert cfg.model.lora == LoraConfig(r=8)
    assert load("model.lora.r=8", "model.lora=null").model.lora is None


def test_empty_section_keeps_defaults():
    cfg = DecisionConfig.from_dict({"model": {"name": "m"}, "train": None})
    assert cfg.train.batch_size == 16


def test_round_trip(tmp_path):
    cfg = load("model.lora.r=4")
    cfg.save(tmp_path / "run" / "config.yaml")
    assert DecisionConfig.load(tmp_path / "run" / "config.yaml") == cfg


@pytest.mark.parametrize("override, message", [
    ("train.lrr=1e-5", "unknown setting lrr"),
    ("train.batch_size=2.5", "expected int"),
    ("train.lr=fast", "expected float"),
    ("model.name=123", "expected a string"),
    ("train.save_model=1", "expected true or false"),
    ("model.attention=sideways", "choose one of 'causal', 'noncausal'"),
    ("data.template=llama", "data.template is 'llama'"),
    ("train.batch_size=0", "must be positive"),
    ("train.lr=-1e-5", "must not be negative"),
    ("data.max_rows=-1", "data.max_rows must not be negative"),
    ("data.max_questions=10", "unknown setting max_questions"),
    ("data.json_aug=1.5", r"must be in \[0, 1\]"),
    ("model.lora.dropout=1", r"model.lora.dropout must be in \[0, 1\)"),
    ("train.lr.peak=1", "lr is a setting, not a section"),
    ("train.lr", "not key=value"),
])
def test_rejects(override, message):
    with pytest.raises(ValueError, match=message):
        load(override)


def test_model_name_required():
    with pytest.raises(ValueError, match="model.name is required"):
        DecisionConfig.load()


def test_validate_python_config():
    cfg = DecisionConfig(model=ModelConfig(name="m", attention="sideways"))
    with pytest.raises(ValueError, match="model.attention is 'sideways'"):
        cfg.validate()
