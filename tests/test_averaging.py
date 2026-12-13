import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from conftest import legacy, tokenizer
from decide_anything.averaging import average
from decide_anything.backbones.loading import load_backbone
from decide_anything.backbones.lora import add_lora
from decide_anything.checkpoint import (ADAPTER_FILES, CONFIG_FILE, HEAD_FILE, OPTIMIZER_FILE, UNCALIBRATED, merge,
                                        save_optimizer)
from decide_anything.config import LoraConfig, ModelConfig
from decide_anything.inference import Predictor
from decide_anything.modeling import DecisionModel
from decide_anything.optim import build_optimizer
from test_checkpoint import new_model, perturb
from test_inference import rows


def save_runs(folder, tmp_path, *overrides_per_run):
    """Save one perturbed model per overrides list, each with its own temperatures."""
    paths = []
    for i, overrides in enumerate(overrides_per_run):
        model = perturb(new_model(folder, *overrides), seed=i)
        model.config.temperatures = {0: 1.0 + i, 1: 1.5 + i, 2: 2.0 + i}
        model.save_pretrained(tmp_path / f"run{i}")
        paths.append(tmp_path / f"run{i}")
    return paths


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_average_full_models(tiny_backbone, tmp_path, dtype):
    folder = tiny_backbone("qwen3")
    paths = save_runs(folder, tmp_path, [f"model.dtype={dtype}"], [f"model.dtype={dtype}"])
    model = DecisionModel.from_pretrained(paths[0], device="cpu")
    save_optimizer(build_optimizer(model, SimpleNamespace(lr=1e-5, head_lr=1e-4, weight_decay=0.0)), paths[0])

    values = average(paths, tmp_path / "avg")
    out = tmp_path / "avg"
    assert values == json.loads((out / CONFIG_FILE).read_text())
    assert values["temperatures"] == {str(k): v for k, v in UNCALIBRATED.items()}
    assert values["extra"] == {"averaged_from": [str(p) for p in paths]}
    assert not (out / OPTIMIZER_FILE).exists() and (out / "tokenizer.json").is_file()
    first = json.loads((paths[0] / CONFIG_FILE).read_text())
    assert {k: v for k, v in values.items() if k not in ("temperatures", "extra")} == \
           {k: v for k, v in first.items() if k not in ("temperatures", "extra")}
    for name in ("model.safetensors", HEAD_FILE):
        a, b, avg = (load_file(str(p / name)) for p in (*paths, out))
        assert a.keys() == avg.keys()
        for key in a:
            assert avg[key].dtype == a[key].dtype
            assert torch.equal(avg[key], ((a[key].float() + b[key].float()) / 2).to(a[key].dtype))

    averaged = DecisionModel.from_pretrained(out, device="cpu")
    assert averaged.config.temperatures == UNCALIBRATED and averaged.attention == "noncausal"
    prediction = Predictor(averaged).predict(rows())
    assert all(sum(p["probabilities"].values()) == pytest.approx(1.0) for r in prediction for p in r.values())


def test_average_lora_models(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    paths = save_runs(folder, tmp_path, ["model.lora.r=4", "model.lora.alpha=16"],
                      ["model.lora.r=8", "model.lora.alpha=8"])
    values = average(paths, tmp_path / "avg")
    assert (values["lora"]["r"], values["lora"]["alpha"]) == (12, 48)  # the first run's scale, 16 / 4, kept
    adapter = json.loads((tmp_path / "avg" / ADAPTER_FILES[0]).read_text())
    assert (adapter["r"], adapter["lora_alpha"]) == (12, 48)

    # The average's merged weights are the mean of the runs' merged weights.
    for path, name in [*zip(paths, ("m0", "m1")), (tmp_path / "avg", "mavg")]:
        merge(path, tmp_path / name, device="cpu")
    m0, m1, mavg = (load_file(str(tmp_path / name / "model.safetensors")) for name in ("m0", "m1", "mavg"))
    for key in m0:
        torch.testing.assert_close(mavg[key], (m0[key] + m1[key]) / 2, atol=1e-6, rtol=1e-5)
    heads = [load_file(str(p / HEAD_FILE)) for p in (*paths, tmp_path / "avg")]
    assert all(torch.equal(heads[2][k], (heads[0][k] + heads[1][k]) / 2) for k in heads[0])
    assert DecisionModel.from_pretrained(tmp_path / "avg", device="cpu").config.temperatures == UNCALIBRATED


@pytest.mark.parametrize("lora", [False, True])
def test_matches_legacy_average(tiny_backbone, tmp_path, lora):
    checkpoint, old, prompts, old_average = legacy("checkpoint"), legacy("model"), legacy("prompts"), legacy("average")
    folder = tiny_backbone("qwen3")
    paths = []
    for i in range(2):
        backbone = load_backbone(ModelConfig(name=str(folder), device="cpu"))
        if lora:
            backbone = add_lora(backbone, LoraConfig(r=4), seed=1)
        decision = perturb(old.DecisionModel(backbone, old.CosineHead(64, 32), "noncausal"), seed=i)
        run = SimpleNamespace(model=SimpleNamespace(name=str(folder), revision=None),
                              data=SimpleNamespace(questions="joint"))
        checkpoint.save(decision, prompts.Prompt(tokenizer("qwen3")), tmp_path / f"old{i}", run, {0: 1.0, 1: 1.0, 2: 1.0})
        paths.append(tmp_path / f"old{i}")
    old_average.average(paths, tmp_path / "legacy-avg")
    average(paths, tmp_path / "avg")
    names = [*ADAPTER_FILES[1:], HEAD_FILE] if lora else ["model.safetensors", HEAD_FILE]
    for name in names:
        expected, got = load_file(str(tmp_path / "legacy-avg" / name)), load_file(str(tmp_path / "avg" / name))
        assert expected.keys() == got.keys() and all(torch.equal(expected[k], got[k]) for k in expected)
    expected = DecisionModel.from_pretrained(tmp_path / "legacy-avg", device="cpu")
    got = DecisionModel.from_pretrained(tmp_path / "avg", device="cpu")
    assert got.config.template == expected.config.template and got.head.config == expected.head.config


def test_replaces_an_earlier_average(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    full = save_runs(folder, tmp_path / "full", [], [])
    average(full, tmp_path / "avg")
    loras = save_runs(folder, tmp_path / "lora", ["model.lora.r=4"], ["model.lora.r=4"])
    average(loras, tmp_path / "avg")
    files = {p.name for p in (tmp_path / "avg").iterdir()}
    assert set(ADAPTER_FILES) <= files and "model.safetensors" not in files


def test_errors(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    a, b = save_runs(folder, tmp_path, [], ["head.args.width=16"])
    with pytest.raises(ValueError, match="averaging needs at least two saved models"):
        average([a], tmp_path / "avg")
    with pytest.raises(ValueError, match="is one of the averaged folders"):
        average([a, a], a)
    with pytest.raises(ValueError, match="the models differ in head"):
        average([a, b], tmp_path / "avg")
    (c,) = save_runs(folder, tmp_path / "lora", ["model.lora.r=4"])
    with pytest.raises(ValueError, match="the models mix LoRA and full fine-tunes; merge the LoRA ones first"):
        average([a, c], tmp_path / "avg")
    (d,) = save_runs(folder, tmp_path / "lora-q", ["model.lora.r=4", "model.lora.targets=.*q_proj"])
    with pytest.raises(ValueError, match="the LoRA models differ in targets"):
        average([c, d], tmp_path / "avg")
    with pytest.raises(ValueError, match="holds the backbone under the LoRA adapters"):
        average([c, c], folder)
    assert not (tmp_path / "avg").exists()
