import copy
import io
import math

import pytest
import torch
import torch.nn as nn

from conftest import legacy
from decide_anything.config import TrainConfig
from decide_anything.optim import (GROUP_NAMES, MasterAdamW, StepPlan, build_optimizer, build_scheduler, lr_factor,
                                   parameter_groups, step_plan)
from test_modeling import make


class Tiny(nn.Module):
    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        torch.manual_seed(0)
        self.body = nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 4)).to(dtype)
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.body(x.to(self.body[0].weight.dtype)).float())


def train(model, optimizer, steps, seed=0, max_norm=1.0):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x = torch.randn(32, 8, generator=generator)
        model(x).pow(2).mean().backward()
        if hasattr(optimizer, "clip_grad_norm"):
            optimizer.clip_grad_norm(max_norm)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        optimizer.zero_grad()


@pytest.mark.parametrize("key", ["qwen3", "qwen35", "lfm3"])
def test_parameter_groups(tiny_backbone, key):
    model = make(tiny_backbone(key), key)
    model.prepare_training()
    groups = parameter_groups(model, 1e-5, 1e-3, 0.1)
    assert [g["name"] for g in groups] == list(GROUP_NAMES)
    assert [(g["lr"], g["weight_decay"]) for g in groups] == [(1e-5, 0.0), (1e-5, 0.1), (1e-3, 0.0), (1e-3, 0.1)]
    names = {id(p): n for n, p in model.named_parameters()}
    head_no_decay = {names[id(p)] for p in groups[2]["params"]}
    assert head_no_decay == {"head.logit_scale", "head.hidden_norm.weight", "head.question_norm.weight",
                             "head.option_norm.weight"}
    assert all("norm" in names[id(p)] or "bias" in names[id(p)] or "A_log" in names[id(p)]
               for p in groups[0]["params"])
    assert sum(len(g["params"]) for g in groups) == sum(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("key", ["qwen3", "qwen35", "lfm3"])
def test_parameter_groups_match_legacy(tiny_backbone, key):
    old = legacy("optim")
    model = make(tiny_backbone(key), key)
    model.prepare_training()
    ours = [[id(p) for p in g["params"]] for g in parameter_groups(model, 1e-5, 1e-3, 0.1)]
    theirs = [[id(p) for p in g["params"]] for g in old.param_groups(model, 1e-5, 1e-3, 0.1)]
    assert ours == theirs


def test_bf16_updates_are_kept():
    weight = nn.Parameter(torch.full((4,), 0.02, dtype=torch.bfloat16))
    plain = nn.Parameter(weight.detach().clone())
    optimizer = MasterAdamW([weight], lr=2e-6, weight_decay=0.0)
    plain_optimizer = torch.optim.AdamW([plain], lr=2e-6, weight_decay=0.0)
    for _ in range(100):
        for p, opt in ((weight, optimizer), (plain, plain_optimizer)):
            (p.float() * 1.0).sum().backward()
            opt.step()
            opt.zero_grad()
    master, start = optimizer.pairs[0][1], torch.tensor(0.02, dtype=torch.bfloat16)
    assert (plain == start).all()
    torch.testing.assert_close(master, torch.full((4,), start.item() - 100 * 2e-6), rtol=0, atol=1e-7)
    assert torch.equal(weight, master.bfloat16()) and (weight < start).all()


def test_fp32_parameters_are_plain_adamw():
    model, reference = Tiny(torch.float32), Tiny(torch.float32)
    optimizer = MasterAdamW(model.parameters(), lr=1e-2)
    train(model, optimizer, 5)
    train(reference, torch.optim.AdamW(reference.parameters(), lr=1e-2), 5)
    assert optimizer.pairs == []
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), reference.parameters()))


def test_gradients_accumulate_in_fp32():
    model = Tiny()
    optimizer = MasterAdamW(model.parameters(), lr=1e-3)
    x = torch.randn(16, 8)
    reference = copy.deepcopy(model).float()
    for _ in range(2):
        model(x).sum().backward()
        reference(x).sum().backward()
    for (parameter, master), expected in zip(optimizer.pairs, [p.grad for p in reference.body.parameters()]):
        assert parameter.grad is None and master.grad.dtype == torch.float32
        torch.testing.assert_close(master.grad, expected, rtol=0.05, atol=0.05)


def test_clip_grad_norm():
    model = Tiny()
    optimizer = MasterAdamW(model.parameters(), lr=1e-3)
    (100 * model(torch.randn(16, 8))).sum().backward()
    norm = optimizer.clip_grad_norm(None)
    assert norm > 1 and optimizer.clip_grad_norm(1.0) == pytest.approx(norm)
    total = torch.cat([m.grad.flatten() for m in optimizer.master_parameters()]).norm()
    assert total == pytest.approx(1.0, rel=1e-4)


def test_remove_hooks():
    model = Tiny()
    optimizer = MasterAdamW(model.parameters(), lr=1e-3)
    optimizer.remove_hooks()
    model(torch.randn(4, 8)).sum().backward()
    assert all(p.grad is not None and p.grad.dtype == torch.bfloat16 for p, _ in optimizer.pairs)
    assert all(m.grad is None for _, m in optimizer.pairs)
    second = MasterAdamW(model.parameters(), lr=1e-3)
    second.zero_grad()
    model(torch.randn(4, 8)).sum().backward()
    assert all(p.grad is None and m.grad is not None for p, m in second.pairs)
    assert len(optimizer.pairs) == 6 and len(optimizer.state_dict()["masters"]) == 8


def test_state_dict_continues_exactly():
    model = Tiny()
    optimizer = MasterAdamW(model.parameters(), lr=1e-3)
    train(model, optimizer, 3)
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    state = torch.load(io.BytesIO(buffer.getvalue()))
    resumed = Tiny()
    resumed_optimizer = MasterAdamW(resumed.parameters(), lr=5e-4)
    resumed_optimizer.load_state_dict(state)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), resumed.parameters()))
    assert resumed_optimizer.param_groups[0]["lr"] == 5e-4
    resumed_optimizer.param_groups[0]["lr"] = 1e-3
    train(model, optimizer, 2, seed=1)
    train(resumed, resumed_optimizer, 2, seed=1)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), resumed.parameters()))
    with pytest.raises(ValueError, match="the optimizer state has 8 tensors, this optimizer 6"):
        MasterAdamW(Tiny().body.parameters()).load_state_dict(state)
    swapped = {**state, "masters": [state["masters"][2]] + state["masters"][1:]}
    with pytest.raises(ValueError, match=r"a \[16\] tensor for a \[16, 8\] parameter"):
        MasterAdamW(Tiny().parameters()).load_state_dict(swapped)


def test_vectors_do_not_decay_whatever_their_names():
    model = Tiny()
    names = {id(p): n for n, p in model.named_parameters()}
    groups = {g["name"]: sorted(names[id(p)] for p in g["params"]) for g in parameter_groups(model, 1e-3, 1e-2, 0.1)}
    assert groups["backbone"] == ["body.0.weight", "body.2.weight"]
    assert "body.1.weight" in groups["backbone_no_decay"]


def test_matches_legacy_optimizer():
    old = legacy("optim")
    model, reference = Tiny(), Tiny()
    train(model, MasterAdamW(parameter_groups(model, 1e-3, 1e-2, 0.1), betas=(0.9, 0.999), eps=1e-8), 5)
    train(reference, old.MasterAdamW(parameter_groups(reference, 1e-3, 1e-2, 0.1), betas=(0.9, 0.999), eps=1e-8), 5)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), reference.parameters()))


def test_lr_factor():
    assert [lr_factor("cosine", s, 4, 14) for s in (0, 3, 4, 9, 14)] == pytest.approx([0.25, 1.0, 1.0, 0.5, 0.0])
    assert lr_factor("linear", 9, 4, 14) == pytest.approx(0.5)
    assert lr_factor("1-sqrt", 9, 4, 14) == pytest.approx(1 - math.sqrt(0.5))
    assert lr_factor("constant", 13, 4, 14) == 1.0
    assert lr_factor("cosine", 20, 4, 14) == 0.0
    with pytest.raises(ValueError, match="unknown lr_schedule 'step'"):
        lr_factor("step", 5, 4, 14)
    old = legacy("optim")
    for schedule in ("constant", "cosine", "linear", "1-sqrt"):
        assert [lr_factor(schedule, s, 10, 100) for s in range(100)] == \
               pytest.approx([old.lr_factor(schedule, s, 10, 100) for s in range(100)])


def test_step_plan():
    config = TrainConfig(batch_size=8, grad_accum=2, epochs=3, warmup_ratio=0.1)
    assert step_plan(2000, config) == StepPlan(total=375, warmup=38, per_epoch=125)
    assert step_plan(2001, config).per_epoch == 125
    assert step_plan(2000, TrainConfig(batch_size=8, grad_accum=2, max_steps=50, warmup_steps=5)) == (50, 5, 125)
    with pytest.raises(ValueError, match="8 sequences are fewer than one step of 8 x 2"):
        step_plan(8, config)
    with pytest.raises(ValueError, match="8 sequences are fewer than one step of 8 x 2"):
        step_plan(8, TrainConfig(batch_size=8, grad_accum=2, max_steps=5))


def test_scheduler():
    model = Tiny(torch.float32)
    config = TrainConfig(lr=1e-3, head_lr=1e-2, weight_decay=0.0, lr_schedule="linear", warmup_steps=2)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, StepPlan(total=10, warmup=2, per_epoch=10))
    seen = []
    for _ in range(10):
        seen.append({g["name"]: g["lr"] for g in optimizer.param_groups})
        optimizer.step()
        scheduler.step()
    assert [s["backbone"] for s in seen] == pytest.approx([1e-3 * lr_factor("linear", i, 2, 10) for i in range(10)])
    assert all(s["head"] == pytest.approx(10 * s["backbone"]) for s in seen)


def test_build_optimizer_needs_trainable_parameters():
    model = Tiny()
    model.requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable parameters"):
        build_optimizer(model, TrainConfig())
