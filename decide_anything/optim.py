"""The optimizer and the learning rate per step.

- `parameter_groups`: trainable parameters by (backbone or head) x (weight decay or not). Matrices decay; vectors and
  scalars (norm gains, biases, the cosine head's scale, recurrent decay rates) do not.
- `MasterAdamW`: AdamW that keeps an fp32 master copy of every non-fp32 parameter. bf16 has 8 significant bits, so an
  update smaller than about 0.4% of a weight rounds away; the masters keep every update and the bf16 weights get the
  rounded result after each step.
- `lr_factor` and `build_scheduler`: linear warmup to the peak, then a decay to 0 at the last step.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from typing import Any, NamedTuple

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle

from .config import LrSchedule, TrainConfig
from .utils import require

BETAS = (0.9, 0.999)
EPS = 1e-8
GROUP_NAMES = ("backbone_no_decay", "backbone", "head_no_decay", "head")


def parameter_groups(model: nn.Module, lr: float, head_lr: float, weight_decay: float) -> list[dict[str, Any]]:
    """Group the trainable parameters for AdamW.

    Args:
        model: A model whose head's parameters are named "head.*".
        lr: Learning rate of the backbone's parameters.
        head_lr: Learning rate of the head's parameters.
        weight_decay: Weight decay of parameters with two or more dimensions.

    Returns:
        Non-empty groups in `GROUP_NAMES` order, each with "name", "params", "lr" and "weight_decay". A saved optimizer
        state relies on this order.
    """
    groups: dict[str, list[nn.Parameter]] = {name: [] for name in GROUP_NAMES}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            part = "head" if name.startswith("head.") else "backbone"
            groups[part if parameter.ndim >= 2 else f"{part}_no_decay"].append(parameter)
    return [{"name": name, "params": params, "lr": head_lr if name.startswith("head") else lr,
             "weight_decay": 0.0 if name.endswith("no_decay") else weight_decay}
            for name, params in groups.items() if params]


class MasterAdamW(torch.optim.AdamW):
    """AdamW on fp32 master copies of low-precision parameters.

    A float32 parameter is its own master. For any other parameter, an fp32 copy is what AdamW updates: each gradient
    is added into the copy's fp32 gradient as soon as autograd has accumulated it, and freed, so gradient accumulation
    is in fp32 too. After each step the parameter takes the copy's rounded value.

    Memory per bf16 parameter: 2 bytes (weight) + 4 (master) + 4 (gradient) + 8 (two moments) = 18.

    Args:
        params: Parameters, or groups as from `parameter_groups`.
        **kwargs: AdamW settings, such as `lr`, `betas`, `eps` and `weight_decay`.
    """

    def __init__(self, params: Iterable[nn.Parameter] | Iterable[dict[str, Any]], **kwargs: Any):
        groups = list(params)
        if groups and not isinstance(groups[0], dict):
            groups = [{"params": groups}]
        self.pairs: list[tuple[nn.Parameter, torch.Tensor]] = []
        self._hooks: list[RemovableHandle] = []
        master_groups = []
        for group in groups:
            masters = []
            for parameter in group["params"]:
                if parameter.dtype == torch.float32:
                    masters.append(parameter)
                    continue
                master = parameter.detach().float().clone().requires_grad_(True)
                self._hooks.append(parameter.register_post_accumulate_grad_hook(self._move_grad(master)))
                self.pairs.append((parameter, master))
                masters.append(master)
            master_groups.append({**group, "params": masters})
        super().__init__(master_groups, **kwargs)

    @staticmethod
    def _move_grad(master: torch.Tensor):
        def hook(parameter: nn.Parameter) -> None:
            grad = parameter.grad.float()
            master.grad = grad if master.grad is None else master.grad.add_(grad)
            parameter.grad = None

        return hook

    def master_parameters(self) -> Iterator[torch.Tensor]:
        """The tensors AdamW updates, in group order: masters, and fp32 parameters themselves."""
        for group in self.param_groups:
            yield from group["params"]

    def clip_grad_norm(self, max_norm: float | None) -> float:
        """Scale all gradients together so that their norm is at most `max_norm` (None: leave them).

        Returns:
            The gradient norm before clipping.
        """
        masters = [m for m in self.master_parameters() if m.grad is not None]
        return float(torch.nn.utils.clip_grad_norm_(masters, math.inf if max_norm is None else max_norm))

    @torch.no_grad()
    def step(self, closure=None):
        """Update the masters, then copy them into their parameters."""
        loss = super().step(closure)
        for parameter, master in self.pairs:
            parameter.copy_(master)
        return loss

    def remove_hooks(self) -> None:
        """Stop moving the parameters' gradients into the masters.

        Call it when training is over: the parameters' gradients stay on them again, so another optimizer can train
        them. `state_dict` still works; `step` no longer sees new gradients.
        """
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear the masters' gradients and any gradient left on their parameters."""
        for parameter, _ in self.pairs:
            parameter.grad = None
        super().zero_grad(set_to_none)

    def state_dict(self) -> dict[str, Any]:
        """AdamW's state (moments and groups) and the fp32 masters, on CPU."""
        return {**super().state_dict(), "masters": [m.detach().cpu() for m in self.master_parameters()]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Continue from a saved state: the masters, and so the parameters, and the moments.

        Learning rates and weight decay stay this optimizer's own.

        Raises:
            ValueError: If the saved state belongs to differently shaped parameters.
        """
        state_dict = dict(state_dict)
        saved = state_dict.pop("masters")
        masters = list(self.master_parameters())
        require(len(saved) == len(masters), f"the optimizer state has {len(saved)} tensors, this optimizer "
                                            f"{len(masters)}")
        for master, value in zip(masters, saved):
            require(master.shape == value.shape, f"the optimizer state has a {list(value.shape)} tensor for a "
                                                 f"{list(master.shape)} parameter")
        own = [{k: g[k] for k in ("lr", "weight_decay", "initial_lr") if k in g} for g in self.param_groups]
        super().load_state_dict(state_dict)
        for group, settings in zip(self.param_groups, own):
            group.pop("initial_lr", None)
            group.update(settings)
        with torch.no_grad():
            for master, value in zip(masters, saved):
                master.copy_(value)
            for parameter, master in self.pairs:
                parameter.copy_(master)


def build_optimizer(model: nn.Module, config: TrainConfig) -> MasterAdamW:
    """MasterAdamW over the model's trainable parameters, with `config`'s learning rates and weight decay."""
    groups = parameter_groups(model, config.lr, config.head_lr, config.weight_decay)
    require(bool(groups), "the model has no trainable parameters")
    return MasterAdamW(groups, betas=BETAS, eps=EPS)


class StepPlan(NamedTuple):
    """How long a run is, in optimizer steps."""

    total: int
    warmup: int
    per_epoch: int


def step_plan(num_sequences: int, config: TrainConfig) -> StepPlan:
    """The optimizer steps of a run over `num_sequences` training sequences.

    A step is `grad_accum` micro-batches of `batch_size` sequences; an epoch's last partial step is dropped.

    Raises:
        ValueError: If the data is smaller than one step.
    """
    per_epoch = math.ceil(num_sequences / config.batch_size) // config.grad_accum
    require(per_epoch > 0, f"{num_sequences} sequences are fewer than one step of {config.batch_size} x "
                           f"{config.grad_accum}")
    total = config.max_steps or config.epochs * per_epoch
    warmup = config.warmup_steps if config.warmup_steps is not None else round(total * config.warmup_ratio)
    return StepPlan(total, min(warmup, total), per_epoch)


def lr_factor(schedule: LrSchedule, step: int, warmup: int, total: int) -> float:
    """The multiplier of the peak learning rate at `step` (counted from 0).

    Linear warmup over `warmup` steps, then "constant", or a "cosine", "linear" or "1-sqrt" decay that reaches 0 at
    step `total`.
    """
    if step < warmup:
        return (step + 1) / warmup
    x = min(1.0, (step - warmup) / max(1, total - warmup))
    if schedule == "constant":
        return 1.0
    if schedule == "cosine":
        return 0.5 * (1 + math.cos(math.pi * x))
    if schedule == "linear":
        return 1 - x
    if schedule == "1-sqrt":
        return 1 - math.sqrt(x)
    raise ValueError(f"unknown lr_schedule {schedule!r}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: TrainConfig, plan: StepPlan) -> torch.optim.lr_scheduler.LambdaLR:
    """Set each group's learning rate to its peak times `lr_factor`; call its `step()` after each optimizer step."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(config.lr_schedule, step, plan.warmup, plan.total)
    )
