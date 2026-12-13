"""The saved-folder format of a decision model: one folder that loads back to the same scores, with no run config.

    folder/
      config.json, model*.safetensors                 the backbone, a loadable causal LM      (full fine-tuning)
      adapter_config.json, adapter_model.safetensors  the LoRA adapters only                   (LoRA)
      tokenizer.json, tokenizer_config.json, ...      the tokenizer
      head.safetensors                                the head's parameters and buffers, float32
      decision_config.json                            everything else, below; written last, so it marks a complete save
      optimizer.pt                                    optional: the optimizer state (`save_optimizer`)

decision_config.json:
    format_version   `FORMAT_VERSION`
    base_model       the Hub id or folder the first training run started from
    revision         its Hub revision
    head             {"kind": ..., "args": {...}}: the registered head and its full settings
    attention        how the backbone reads: "causal" or "noncausal"
    questions        how rows are packed into sequences: "separate" or "joint"
    template         the prompt template's strings
    temperatures     one per question type: {"0": noul, "1": choice, "2": score}
    lora             LoRA only: {"base", "revision", "r", "alpha", "targets"}. `base` is the backbone under the adapters:
                     a Hub id, or a saved full model folder, which then has to stay where it is
    extra            other provenance, such as the folders an average was made from

Folders saved by the legacy code (no format_version; "prompt", "head_width" and "pool" in place of "template" and
"head") are read as well.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn as nn
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import PreTrainedTokenizerBase

from .backbones.attention import get_attention, set_attention
from .backbones.loading import load_backbone, load_tokenizer
from .backbones.lora import is_lora, merge_lora
from .config import Attention, Dtype, HeadConfig, ModelConfig, Questions
from .data.schema import QUESTION_TYPES
from .data.templates import PromptTemplate, build_template
from .heads import DecisionHead, build_head
from .utils import require

FORMAT_VERSION = 1
CONFIG_FILE = "decision_config.json"
HEAD_FILE = "head.safetensors"
OPTIMIZER_FILE = "optimizer.pt"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
UNCALIBRATED: dict[int, float] = dict.fromkeys(range(len(QUESTION_TYPES)), 1.0)

_LEGACY_KEYS = ("base_model", "revision", "prompt", "questions", "attention", "head_width", "pool", "temperatures",
                "lora")


@dataclass
class DecisionModelConfig:
    """What a decision model carries besides its modules: how it reads rows, its temperatures and where it came from.

    Saved in decision_config.json, together with what the modules themselves record: the head's kind and settings,
    the backbone's attention and the LoRA adapters' base.

    Attributes:
        template: The prompt template the model reads.
        questions: "separate" or "joint": how rows are packed into sequences.
        temperatures: Softmax temperature per question type index (`data.schema.QUESTION_TYPES`); all 1 until
            calibrated.
        base_model: The Hub id or folder the first training run started from.
        revision: Its Hub revision.
        extra: Other provenance, kept as given.
    """

    template: PromptTemplate
    questions: Questions = "separate"
    temperatures: dict[int, float] = field(default_factory=lambda: dict(UNCALIBRATED))
    base_model: str = ""
    revision: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The JSON form: the template as a mapping of strings, temperature keys as strings."""
        return {
            "base_model": self.base_model,
            "revision": self.revision,
            "questions": self.questions,
            "template": self.template.to_dict(),
            "temperatures": {str(k): float(v) for k, v in sorted(self.temperatures.items())},
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> DecisionModelConfig:
        """Read this config's fields from a decision_config.json mapping; other keys are ignored."""
        return cls(
            template=PromptTemplate.from_dict(values["template"]),
            questions=values.get("questions", "separate"),
            temperatures={int(k): float(v) for k, v in values["temperatures"].items()},
            base_model=values.get("base_model", ""),
            revision=values.get("revision"),
            extra=dict(values.get("extra", {})),
        )


class LoadedModel(NamedTuple):
    """The parts of a saved decision model."""

    backbone: nn.Module
    head: DecisionHead
    tokenizer: PreTrainedTokenizerBase
    config: DecisionModelConfig


def is_saved(folder: str | Path) -> bool:
    """Whether `folder` holds a saved decision model (not a Hub id or a plain causal LM)."""
    return (Path(folder) / CONFIG_FILE).is_file()


def read_config(folder: str | Path) -> dict[str, Any]:
    """Read a saved folder's decision_config.json, without loading weights.

    Args:
        folder: A saved decision model.

    Returns:
        The mapping, in the current format; a legacy folder's is converted (which loads its tokenizer).

    Raises:
        ValueError: If `folder` holds no saved decision model, or one saved in a newer format.
    """
    require(is_saved(folder), f"{folder} is not a saved decision model (no {CONFIG_FILE})")
    values = json.loads((Path(folder) / CONFIG_FILE).read_text())
    if "format_version" not in values:
        return _from_legacy(values, folder)
    require(values["format_version"] <= FORMAT_VERSION,
            f"{folder} was saved in format {values['format_version']}; this version reads up to {FORMAT_VERSION}")
    return values


def set_temperatures(folder: str | Path, temperatures: Mapping[int, float]) -> None:
    """Replace the temperatures in a saved folder's decision_config.json, leaving the rest of the folder as it is.

    Works on folders saved by the legacy code too, without converting them. The file is replaced in one step, so an
    interrupted write leaves the old file.

    Args:
        folder: A saved decision model.
        temperatures: A positive, finite temperature for every question type index.

    Raises:
        ValueError: If `folder` holds no saved decision model, or a temperature is missing or out of range.
    """
    require(is_saved(folder), f"{folder} is not a saved decision model (no {CONFIG_FILE})")
    require(sorted(temperatures) == sorted(UNCALIBRATED),
            f"temperatures must be given for the question types {sorted(UNCALIBRATED)}, got {sorted(temperatures)}")
    require(all(math.isfinite(v) and v > 0 for v in temperatures.values()),
            f"temperatures must be positive and finite, got {dict(temperatures)}")
    path = Path(folder) / CONFIG_FILE
    values = json.loads(path.read_text())
    values["temperatures"] = {str(k): float(v) for k, v in sorted(temperatures.items())}
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(values, indent=2) + "\n")
    os.replace(partial, path)


def lora_info(backbone: nn.Module) -> dict[str, Any] | None:
    """The "lora" section of decision_config.json for a backbone with adapters; None for one without."""
    if not is_lora(backbone):
        return None
    peft_config = backbone.peft_config[backbone.active_adapter]
    targets = peft_config.target_modules
    return {
        "base": peft_config.base_model_name_or_path,
        "revision": peft_config.revision,
        "r": peft_config.r,
        "alpha": peft_config.lora_alpha,
        "targets": targets if isinstance(targets, str) else sorted(targets),
    }


def describe(backbone: nn.Module, head: DecisionHead, config: DecisionModelConfig) -> dict[str, Any]:
    """The decision_config.json mapping of a model's parts.

    Raises:
        ValueError: If the head has no `config` (heads get theirs from `heads.build_head`).
    """
    head_config = getattr(head, "config", None)
    require(isinstance(head_config, HeadConfig),
            f"the {type(head).__name__} has no config to save: build heads with heads.build_head")
    own = config.to_dict()
    values = {
        "format_version": FORMAT_VERSION,
        "base_model": own["base_model"],
        "revision": own["revision"],
        "head": {"kind": head_config.kind, "args": head_config.args},
        "attention": get_attention(backbone),
        "questions": own["questions"],
        "template": own["template"],
        "temperatures": own["temperatures"],
    }
    lora = lora_info(backbone)
    if lora is not None:
        values["lora"] = lora
    if own["extra"]:
        values["extra"] = own["extra"]
    return values


def save(
    folder: str | Path,
    backbone: nn.Module,
    head: DecisionHead,
    tokenizer: PreTrainedTokenizerBase,
    config: DecisionModelConfig,
) -> dict[str, Any]:
    """Save a model's parts as a decision model folder.

    The weights keep their dtype. A backbone with LoRA adapters saves the adapters only. Files an earlier save left
    in `folder` (weights of either kind, the head, an optimizer state) are removed first, so a folder never mixes
    two saves.

    Args:
        folder: The folder to write; created if missing.
        backbone: The causal LM, or a peft model wrapping one.
        head: The head, built with `heads.build_head`.
        tokenizer: The backbone's tokenizer.
        config: The model's template, temperatures and provenance.

    Returns:
        The decision_config.json mapping written.

    Raises:
        ValueError: If the head has no config, or `folder` holds the backbone under the LoRA adapters.
    """
    folder = Path(folder)
    values = describe(backbone, head, config)
    text = json.dumps(values, indent=2) + "\n"  # fails on settings JSON cannot hold, before anything is removed
    lora = values.get("lora")
    require(lora is None or Path(lora["base"]).resolve() != folder.resolve(),
            f"{folder} holds the backbone under the LoRA adapters; save them to another folder")
    folder.mkdir(parents=True, exist_ok=True)
    clear_saved(folder)
    backbone.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    save_file({name: t.detach().cpu().contiguous() for name, t in head.state_dict().items()}, str(folder / HEAD_FILE))
    (folder / CONFIG_FILE).write_text(text)
    return values


def load(
    folder: str | Path,
    *,
    device: str = "auto",
    dtype: Dtype = "auto",
    attention: Attention | None = None,
    trust_remote_code: bool = False,
) -> LoadedModel:
    """Load a saved decision model's parts.

    Args:
        folder: A saved decision model.
        device: "auto" (CUDA, then MPS, then CPU) or an explicit device such as "cuda:1".
        dtype: Backbone weight dtype, as `config.ModelConfig.dtype`. LoRA adapters load in float32.
        attention: Read differently from how the model was saved. None reads as saved.
        trust_remote_code: Run modeling code shipped with the backbone's repository.

    Returns:
        The backbone (wrapped with its trainable adapters for a LoRA folder), the head on the backbone's device, the
        tokenizer and the model config.

    Raises:
        ValueError: If `folder` holds no saved decision model.
    """
    values = read_config(folder)
    lora = values.get("lora")
    source = ModelConfig(name=lora["base"] if lora else str(folder), revision=lora.get("revision") if lora else None,
                         trust_remote_code=trust_remote_code, dtype=dtype, device=device)
    tokenizer = load_tokenizer(ModelConfig(name=str(folder), trust_remote_code=trust_remote_code))
    backbone = load_backbone(source)
    set_attention(backbone, attention or values["attention"])
    head = build_head(HeadConfig(**values["head"]), backbone, tokenizer)
    head.load_state_dict(load_file(str(Path(folder) / HEAD_FILE)))
    if lora:
        backbone = PeftModel.from_pretrained(backbone, str(folder), is_trainable=True)
        peft_config = backbone.peft_config[backbone.active_adapter]
        peft_config.base_model_name_or_path, peft_config.revision = lora["base"], lora.get("revision")
    head = head.to(next(backbone.parameters()).device)
    return LoadedModel(backbone, head, tokenizer, DecisionModelConfig.from_dict(values))


def merge(
    folder: str | Path,
    out: str | Path,
    *,
    device: str = "auto",
    dtype: Dtype = "auto",
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Fold a saved LoRA model's adapters into its backbone (`W + (alpha / r) B A`) and save a full model.

    Args:
        folder: A saved decision model with LoRA adapters.
        out: The folder to write the full model to.
        device: Where to merge.
        dtype: Dtype of the merged weights; each is rounded to it once.
        trust_remote_code: Run modeling code shipped with the backbone's repository.

    Returns:
        The decision_config.json mapping of `out`, with `extra.merged_from` set to `folder`.

    Raises:
        ValueError: If `folder` has no LoRA adapters.
    """
    require("lora" in read_config(folder), f"{folder} is a full model already; only a LoRA model merges")
    backbone, head, tokenizer, config = load(folder, device=device, dtype=dtype, trust_remote_code=trust_remote_code)
    config.extra["merged_from"] = str(folder)
    return save(out, merge_lora(backbone), head, tokenizer, config)


def save_optimizer(optimizer: torch.optim.Optimizer, folder: str | Path) -> None:
    """Write an optimizer's state into a saved folder, so that a later run can continue it.

    Call it after `save`, which removes an earlier state.
    """
    torch.save(optimizer.state_dict(), Path(folder) / OPTIMIZER_FILE)


def load_optimizer_state(folder: str | Path) -> dict[str, Any]:
    """The optimizer state saved in `folder`, on the CPU, for `optimizer.load_state_dict`.

    Raises:
        ValueError: If `folder` has no optimizer state.
    """
    path = Path(folder) / OPTIMIZER_FILE
    require(path.is_file(), f"{path}: no optimizer state (runs save one with train.save_optimizer: true)")
    return torch.load(path, map_location="cpu", weights_only=True)


def clear_saved(folder: str | Path) -> None:
    """Remove the files of a saved model from `folder`: its config, head, optimizer state and weights of either kind.

    Other files stay. The files are unlinked rather than overwritten, so weights still memory-mapped from them stay
    intact.
    """
    folder = Path(folder)
    stale = [folder / CONFIG_FILE, folder / HEAD_FILE, folder / OPTIMIZER_FILE, folder / "model.safetensors.index.json",
             *(folder / name for name in ADAPTER_FILES), *folder.glob("model*.safetensors")]
    for path in stale:
        path.unlink(missing_ok=True)


def _from_legacy(values: dict[str, Any], folder: str | Path) -> dict[str, Any]:
    tokenizer = load_tokenizer(ModelConfig(name=str(folder)))
    converted = {
        "format_version": FORMAT_VERSION,
        "base_model": values["base_model"],
        "revision": values.get("revision"),
        "head": {"kind": "cosine", "args": {"width": values["head_width"], "pool": values.get("pool", "last")}},
        "attention": values["attention"],
        "questions": values.get("questions", "separate"),
        "template": build_template(tokenizer, values["prompt"]).to_dict(),
        "temperatures": values["temperatures"],
    }
    if values.get("lora"):
        converted["lora"] = values["lora"]
    extra = {k: v for k, v in values.items() if k not in _LEGACY_KEYS}
    if extra:
        converted["extra"] = extra
    return converted
