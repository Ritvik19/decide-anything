import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from conftest import legacy, tokenizer
from decide_anything.backbones.loading import load_backbone
from decide_anything.backbones.lora import add_lora, default_targets, is_lora
from decide_anything.checkpoint import (ADAPTER_FILES, CONFIG_FILE, FORMAT_VERSION, OPTIMIZER_FILE,
                                        DecisionModelConfig, is_saved, load_optimizer_state, merge, read_config,
                                        save_optimizer, set_temperatures)
from decide_anything.config import DecisionConfig, LoraConfig, ModelConfig, TrainConfig
from decide_anything.data.templates import build_template
from decide_anything.heads import CosineHead
from decide_anything.modeling import DecisionModel
from decide_anything.optim import build_optimizer
from test_modeling import batch_for, loss


def config(folder, *overrides):
    return DecisionConfig.load(None, [f"model.name={folder}", "model.device=cpu", "train.seed=1", *overrides])


def new_model(folder, *overrides):
    return DecisionModel.from_config(config(folder, "model.attention=noncausal", "data.questions=joint",
                                            "head.args.width=32", *overrides))


def perturb(model, seed=0):
    """Move every weight a save must keep: all of them, or the adapters and the head on a LoRA backbone."""
    generator = torch.Generator().manual_seed(seed)
    lora = is_lora(model.backbone)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not lora or "lora_" in name or name.startswith("head."):
                p.add_(0.05 * torch.randn(p.shape, generator=generator).to(p.dtype))
    return model


def logits(model):
    with torch.no_grad():
        return model(batch_for(model.tokenizer))


def assert_same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)


@pytest.mark.parametrize("key", ["qwen3", "qwen35", "gemma4", "ministral3"])
@pytest.mark.parametrize("lora", [False, True])
def test_round_trip(tiny_backbone, tmp_path, key, lora):
    model = perturb(new_model(tiny_backbone(key), *(["model.lora.r=4"] if lora else [])))
    model.config.temperatures = {0: 1.5, 1: 0.8, 2: 2.0}
    model.save_pretrained(tmp_path / "m")

    files = {p.name for p in (tmp_path / "m").iterdir()}
    assert {CONFIG_FILE, "head.safetensors", "tokenizer.json"} <= files
    if lora:
        assert set(ADAPTER_FILES) <= files and "model.safetensors" not in files
    else:
        assert {"config.json", "model.safetensors"} <= files and not set(ADAPTER_FILES) & files

    loaded = DecisionModel.from_pretrained(tmp_path / "m", device="cpu")
    assert not loaded.training and is_lora(loaded.backbone) == lora
    assert loaded.config == model.config and loaded.head.config == model.head.config
    assert loaded.attention == "noncausal"
    assert_same_weights(loaded, model)
    assert torch.equal(logits(loaded), logits(model))


@pytest.mark.parametrize("head", ["kind=cosine,pool=mean", "kind=candidate", "kind=code_readout",
                                  "kind=code_readout,learned=true"])
def test_every_head_round_trips(tiny_backbone, tmp_path, head):
    kind, *args = head.split(",")
    overrides = [f"head.{kind}", "head.args={}", *(f"head.args.{a}" for a in args)]
    if kind != "kind=code_readout":
        overrides.append("head.args.width=16")
    model = perturb(DecisionModel.from_config(config(tiny_backbone("qwen3"), *overrides)))
    model.save_pretrained(tmp_path / "m")
    loaded = DecisionModel.from_pretrained(tmp_path / "m", device="cpu")
    assert type(loaded.head) is type(model.head) and loaded.head.config == model.head.config
    assert_same_weights(loaded.head, model.head)
    assert torch.equal(logits(loaded), logits(model))


def test_decision_config_file(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    model = new_model(folder, "model.lora.r=4")
    model.save_pretrained(tmp_path / "m")
    values = json.loads((tmp_path / "m" / CONFIG_FILE).read_text())
    assert values == read_config(tmp_path / "m")
    assert list(values) == ["format_version", "base_model", "revision", "head", "attention", "questions", "template",
                            "temperatures", "lora"]
    assert values["format_version"] == FORMAT_VERSION
    assert (values["base_model"], values["revision"]) == (str(folder), None)
    assert values["head"] == {"kind": "cosine", "args": model.head.config.args} and values["head"]["args"]["width"] == 32
    assert (values["attention"], values["questions"]) == ("noncausal", "joint")
    assert values["template"] == build_template(tokenizer("qwen3")).to_dict() and values["template"]["name"] == "qwen"
    assert values["temperatures"] == {"0": 1.0, "1": 1.0, "2": 1.0}
    targets = default_targets(load_backbone(ModelConfig(name=str(folder), device="cpu")))
    assert values["lora"] == {"base": str(folder), "revision": None, "r": 4, "alpha": 16, "targets": targets}


def test_default_model_config(tiny_backbone):
    folder = tiny_backbone("qwen3")
    model = new_model(folder)
    bare = DecisionModel(model.backbone, model.head, model.tokenizer)
    assert bare.config == DecisionModelConfig(build_template(model.tokenizer), base_model=str(folder))


def test_save_replaces_an_earlier_save(tiny_backbone, tmp_path):
    folder, out = tiny_backbone("qwen3"), tmp_path / "m"
    full, adapted = new_model(folder), perturb(new_model(folder, "model.lora.r=4"))
    adapted.save_pretrained(out)
    full.save_pretrained(out)
    save_optimizer(torch.optim.SGD(full.parameters(), lr=0.1), out)
    assert not any((out / name).exists() for name in ADAPTER_FILES) and (out / OPTIMIZER_FILE).is_file()
    assert not is_lora(DecisionModel.from_pretrained(out, device="cpu").backbone)
    adapted.save_pretrained(out)
    assert not (out / "model.safetensors").exists() and not (out / OPTIMIZER_FILE).exists()
    assert torch.equal(logits(DecisionModel.from_pretrained(out, device="cpu")), logits(adapted))


def test_an_interrupted_save_is_not_a_saved_model(tiny_backbone, tmp_path, monkeypatch):
    model = new_model(tiny_backbone("qwen3"))
    model.save_pretrained(tmp_path / "m")
    monkeypatch.setattr(model.tokenizer, "save_pretrained", lambda folder: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        model.save_pretrained(tmp_path / "m")
    assert not is_saved(tmp_path / "m")


def test_merge(tiny_backbone, tmp_path):
    model = perturb(new_model(tiny_backbone("qwen3"), "model.lora.r=4"))
    model.save_pretrained(tmp_path / "lora")
    values = merge(tmp_path / "lora", tmp_path / "merged", device="cpu")
    assert "lora" not in values and values["extra"] == {"merged_from": str(tmp_path / "lora")}
    assert (tmp_path / "merged" / "model.safetensors").is_file()
    assert not any((tmp_path / "merged" / name).exists() for name in ADAPTER_FILES)
    merged = DecisionModel.from_pretrained(tmp_path / "merged", device="cpu")
    assert not is_lora(merged.backbone) and merged.config.template == model.config.template
    torch.testing.assert_close(logits(merged), logits(model), rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="is a full model already"):
        merge(tmp_path / "merged", tmp_path / "again", device="cpu")


def test_optimizer_state_continues(tiny_backbone, tmp_path):
    def step(model, optimizer):
        model.train()
        batch = batch_for(model.tokenizer)
        loss(model(batch), batch).backward()
        optimizer.step()
        optimizer.zero_grad()

    model = new_model(tiny_backbone("qwen3"))
    model.prepare_training()
    optimizer = build_optimizer(model, TrainConfig(lr=1e-3, head_lr=1e-2))
    step(model, optimizer)
    model.save_pretrained(tmp_path / "m")
    save_optimizer(optimizer, tmp_path / "m")

    loaded = DecisionModel.from_pretrained(tmp_path / "m", device="cpu")
    loaded.prepare_training()
    resumed = build_optimizer(loaded, TrainConfig(lr=1e-3, head_lr=1e-2))
    resumed.load_state_dict(load_optimizer_state(tmp_path / "m"))
    step(model, optimizer)
    step(loaded, resumed)
    assert_same_weights(loaded, model)
    with pytest.raises(ValueError, match="no optimizer state"):
        load_optimizer_state(tmp_path)


def test_from_config_continues_a_saved_model(tiny_backbone, tmp_path):
    folder, saved = tiny_backbone("qwen3"), tmp_path / "saved"
    model = perturb(new_model(folder))
    model.save_pretrained(saved)

    continued = DecisionModel.from_config(config(saved))
    assert continued.attention == "noncausal" and continued.config == model.config
    assert continued.config.base_model == str(folder)
    assert torch.equal(logits(continued), logits(model))
    assert DecisionModel.from_config(config(saved, "data.questions=separate")).config.questions == "separate"
    assert DecisionModel.from_config(config(saved, "model.attention=causal")).attention == "causal"
    assert DecisionModel.from_config(config(saved, "head.args.width=32")).head.config == model.head.config

    adapted = perturb(DecisionModel.from_config(config(saved, "model.lora.r=4")), seed=1)
    assert is_lora(adapted.backbone) and adapted.backbone.peft_config["default"].base_model_name_or_path == str(saved)
    with pytest.raises(ValueError, match="holds the backbone under the LoRA adapters"):
        adapted.save_pretrained(saved)
    adapted.save_pretrained(tmp_path / "adapted")
    assert read_config(tmp_path / "adapted")["lora"]["base"] == str(saved)
    reloaded = DecisionModel.from_config(config(tmp_path / "adapted"))
    assert is_lora(reloaded.backbone) and torch.equal(logits(reloaded), logits(adapted))


@pytest.mark.parametrize(("overrides", "message"), [
    (["head.kind=candidate"], "has a 'cosine' head; set head.kind: cosine"),
    (["head.args.width=16"], "head has width=32; leave these head.args out or match them"),
    (["data.template=plain"], "reads the 'qwen' template; set data.template to auto or qwen"),
])
def test_continuing_checks_the_config(tiny_backbone, tmp_path, overrides, message):
    new_model(tiny_backbone("qwen3")).save_pretrained(tmp_path / "m")
    with pytest.raises(ValueError, match=message):
        DecisionModel.from_config(config(tmp_path / "m", *overrides))


def test_continuing_lora_checks_its_settings(tiny_backbone, tmp_path):
    new_model(tiny_backbone("qwen3"), "model.lora.r=4").save_pretrained(tmp_path / "m")
    with pytest.raises(ValueError, match="has LoRA adapters with r 4, alpha 16; set model.lora to match"):
        DecisionModel.from_config(config(tmp_path / "m", "model.lora.r=8"))
    assert is_lora(DecisionModel.from_config(config(tmp_path / "m", "model.lora.r=4")).backbone)
    assert is_lora(DecisionModel.from_config(config(tmp_path / "m")).backbone)


def test_reads_legacy_folders(tiny_backbone, tmp_path):
    model = perturb(new_model(tiny_backbone("qwen3")))
    out = tmp_path / "legacy"
    model.backbone.save_pretrained(out)
    model.tokenizer.save_pretrained(out)
    save_file({k: v.contiguous() for k, v in model.head.state_dict().items()}, str(out / "head.safetensors"))
    (out / CONFIG_FILE).write_text(json.dumps({
        "base_model": "Qwen/Qwen3-0.6B-Base", "revision": "abc", "prompt": "qwen", "questions": "joint",
        "attention": "noncausal", "head_width": 32, "temperatures": {"0": 1.1, "1": 1.2, "2": 1.3},
        "averaged_from": ["runs/a/model", "runs/b/model"]}))

    loaded = DecisionModel.from_pretrained(out, device="cpu")
    assert loaded.head.config == model.head.config and loaded.attention == "noncausal"
    assert loaded.config == DecisionModelConfig(model.config.template, "joint", {0: 1.1, 1: 1.2, 2: 1.3},
                                                "Qwen/Qwen3-0.6B-Base", "abc",
                                                {"averaged_from": ["runs/a/model", "runs/b/model"]})
    assert torch.equal(logits(loaded), logits(model))
    loaded.save_pretrained(tmp_path / "new")
    assert read_config(tmp_path / "new")["format_version"] == FORMAT_VERSION


@pytest.mark.parametrize("lora", [False, True])
def test_reads_folders_saved_by_legacy_code(tiny_backbone, tmp_path, lora):
    checkpoint, old, prompts = legacy("checkpoint"), legacy("model"), legacy("prompts")
    folder = tiny_backbone("qwen3")
    backbone = load_backbone(ModelConfig(name=str(folder), device="cpu"))
    if lora:
        backbone = add_lora(backbone, LoraConfig(r=4), seed=1)
    decision = perturb(old.DecisionModel(backbone, old.CosineHead(64, 32), "noncausal"))
    run = SimpleNamespace(model=SimpleNamespace(name=str(folder), revision=None),
                          data=SimpleNamespace(questions="joint"))
    checkpoint.save(decision, prompts.Prompt(tokenizer("qwen3")), tmp_path / "old", run, {0: 1.1, 1: 1.2, 2: 1.3})

    model = DecisionModel.from_pretrained(tmp_path / "old", device="cpu")
    assert is_lora(model.backbone) == lora and model.config.temperatures == {0: 1.1, 1: 1.2, 2: 1.3}
    batch = batch_for(model.tokenizer)
    with torch.no_grad():
        expected = decision({"input_ids": batch.input_ids, "attention_mask": batch.attention_mask, "seqs": batch.seqs,
                             "reads": batch.reads, "spans": batch.spans, "qspans": batch.qspans})
        torch.testing.assert_close(model(batch), expected)


def test_set_temperatures(tiny_backbone, tmp_path):
    new_model(tiny_backbone("qwen3")).save_pretrained(tmp_path / "m")
    before = json.loads((tmp_path / "m" / CONFIG_FILE).read_text())
    set_temperatures(tmp_path / "m", {2: 1.3, 0: 1.1, 1: 1.2})
    after = json.loads((tmp_path / "m" / CONFIG_FILE).read_text())
    assert after == {**before, "temperatures": {"0": 1.1, "1": 1.2, "2": 1.3}}
    assert DecisionModel.from_pretrained(tmp_path / "m", device="cpu").config.temperatures == {0: 1.1, 1: 1.2, 2: 1.3}
    assert sorted(p.name for p in (tmp_path / "m").iterdir() if "partial" in p.name) == []

    # A legacy folder's config is changed in place, without conversion.
    (tmp_path / "old").mkdir()
    legacy_values = {"prompt": "qwen", "head_width": 32, "temperatures": {"0": 1.0, "1": 1.0, "2": 1.0}}
    (tmp_path / "old" / CONFIG_FILE).write_text(json.dumps(legacy_values))
    set_temperatures(tmp_path / "old", {0: 1.0, 1: 2.5, 2: 1.0})
    assert json.loads((tmp_path / "old" / CONFIG_FILE).read_text()) == {
        **legacy_values, "temperatures": {"0": 1.0, "1": 2.5, "2": 1.0}}

    with pytest.raises(ValueError, match="is not a saved decision model"):
        set_temperatures(tmp_path, {0: 1.0, 1: 1.0, 2: 1.0})
    with pytest.raises(ValueError, match=r"given for the question types \[0, 1, 2\], got \[0, 1\]"):
        set_temperatures(tmp_path / "m", {0: 1.0, 1: 1.0})
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="must be positive and finite"):
            set_temperatures(tmp_path / "m", {0: 1.0, 1: bad, 2: 1.0})
    assert json.loads((tmp_path / "m" / CONFIG_FILE).read_text()) == after


def test_errors(tiny_backbone, tmp_path):
    folder = tiny_backbone("qwen3")
    assert not is_saved(folder)
    with pytest.raises(ValueError, match="is not a saved decision model"):
        read_config(folder)
    new_model(folder).save_pretrained(tmp_path / "m")
    values = read_config(tmp_path / "m")
    (tmp_path / "m" / CONFIG_FILE).write_text(json.dumps({**values, "format_version": FORMAT_VERSION + 1}))
    with pytest.raises(ValueError, match=f"saved in format {FORMAT_VERSION + 1}; this version reads up to"):
        read_config(tmp_path / "m")
    model = new_model(folder)
    bare = DecisionModel(model.backbone, CosineHead(64, width=8), model.tokenizer)
    with pytest.raises(ValueError, match="the CosineHead has no config to save: build heads with heads.build_head"):
        bare.save_pretrained(tmp_path / "bare")
    assert not (tmp_path / "bare").exists()
