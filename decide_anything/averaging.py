"""Uniform weight averaging of saved decision models, run file by file without loading a model.

The runs must start from the same model and agree on everything but their weights: base model, revision, head,
attention, question packing and template; for LoRA runs also the backbone under the adapters and their targets. The
average's temperatures are reset to 1, since each run's were fitted to that run: calibrate the average.

Full models: every floating-point tensor of the weight files and the head is averaged in fp32 and stored in its
original dtype. Tokenizer, model config and shard index come from the first folder. Memory: one file's averaged
tensors, plus one tensor per run while it is averaged.

LoRA models: averaging A and B separately would be wrong. A layer's change is the product s B A (s = alpha / r), and
the average of products is not the product of averages: (B1 A1 + B2 A2) / 2 != ((B1 + B2) / 2)((A1 + A2) / 2). The
runs' pairs are stacked instead into one adapter of rank r1 + ... + rn:

    A = [A1; A2; ...; An]                               (rows stacked)
    B = [B1 s1, B2 s2, ..., Bn sn] / (n s)              (columns stacked; s = s1, the new adapter's scale)

so that s B A = (s1 B1 A1 + ... + sn Bn An) / n exactly: the average of the runs' weight changes on the same backbone.
The result is again a LoRA folder, n times the adapter's size; `checkpoint.merge` folds it into full weights.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .checkpoint import ADAPTER_FILES, CONFIG_FILE, HEAD_FILE, OPTIMIZER_FILE, UNCALIBRATED, clear_saved, read_config
from .utils import require

SHARED_KEYS = ("base_model", "revision", "head", "attention", "questions", "template")
SHARED_LORA_KEYS = ("base", "revision", "targets")


def average(folders: Sequence[str | Path], out: str | Path) -> dict[str, Any]:
    """Average saved decision models, full or LoRA (not mixed), into a new saved folder.

    Args:
        folders: Two or more folders saved by `DecisionModel.save_pretrained` (or by the legacy code).
        out: The folder to write. A model saved there before is replaced; other files stay.

    Returns:
        The decision_config.json mapping written: the first model's, with uncalibrated temperatures, the stacked rank
        and alpha for LoRA, and `extra.averaged_from` listing `folders`.

    Raises:
        ValueError: If fewer than two folders are given, `out` is one of them, the models differ in a setting that
            must be shared, mix LoRA and full fine-tunes, or hold different tensors.
    """
    folders, out = [Path(f) for f in folders], Path(out)
    require(len(folders) >= 2, "averaging needs at least two saved models")
    require(out.resolve() not in {f.resolve() for f in folders}, f"{out} is one of the averaged folders")
    configs = [read_config(f) for f in folders]
    _require_shared(configs, SHARED_KEYS, "the models")
    loras = [c.get("lora") for c in configs]
    require(all(loras) or not any(loras), "the models mix LoRA and full fine-tunes; merge the LoRA ones first "
                                          "(checkpoint.merge)")
    if loras[0]:
        _require_shared(loras, SHARED_LORA_KEYS, "the LoRA models")
        require(Path(loras[0]["base"]).resolve() != out.resolve(),
                f"{out} holds the backbone under the LoRA adapters; write the average to another folder")

    out.mkdir(parents=True, exist_ok=True)
    clear_saved(out)
    values = {**configs[0], "temperatures": {str(k): v for k, v in UNCALIBRATED.items()},
              "extra": {"averaged_from": [str(f) for f in folders]}}
    if loras[0]:
        rank, alpha = stack_lora(folders, out)
        values["lora"] = {**loras[0], "r": rank, "alpha": alpha}
    else:
        average_files(folders, out, sorted(p.name for p in folders[0].glob("model*.safetensors")))
    average_files(folders, out, [HEAD_FILE])
    skip = {CONFIG_FILE, OPTIMIZER_FILE, *ADAPTER_FILES}
    for path in folders[0].iterdir():  # tokenizer, model config, shard index
        if path.is_file() and path.suffix != ".safetensors" and path.name not in skip:
            shutil.copy2(path, out / path.name)
    (out / CONFIG_FILE).write_text(json.dumps(values, indent=2) + "\n")  # last: marks a complete folder
    return values


def average_files(folders: Sequence[Path], out: Path, names: Sequence[str]) -> None:
    """Average each named safetensors file across `folders`, tensor by tensor, into `out`.

    Floating-point tensors are averaged in fp32 and stored in their dtype; other tensors are taken from the first
    folder.

    Raises:
        ValueError: If a folder lacks a file, or the files hold different tensor names or shapes.
    """
    for name in names:
        require(all((f / name).is_file() for f in folders), f"not every folder has {name}")
        handles = [safe_open(str(f / name), framework="pt") for f in folders]
        keys = list(handles[0].keys())
        for handle, folder in zip(handles[1:], folders[1:]):
            require(sorted(handle.keys()) == sorted(keys), f"{folder / name} holds other tensors than "
                                                           f"{folders[0] / name}")
        averaged = {}
        for key in keys:
            tensors = [h.get_tensor(key) for h in handles]
            require(all(t.shape == tensors[0].shape for t in tensors), f"{name}: {key} differs in shape")
            if tensors[0].is_floating_point():
                averaged[key] = (sum(t.float() for t in tensors) / len(tensors)).to(tensors[0].dtype).contiguous()
            else:
                averaged[key] = tensors[0]
        save_file(averaged, str(out / name), metadata={"format": "pt"})


def stack_lora(folders: Sequence[Path], out: Path) -> tuple[int, float]:
    """Stack the runs' LoRA pairs into one adapter whose weight change is their average, written to `out`.

    Returns:
        The new adapter's rank and alpha.

    Raises:
        ValueError: If an adapter is not plain LoRA (rsLoRA, DoRA, per-module ranks), or the adapters sit on
            different modules.
    """
    adapter_configs = [json.loads((f / ADAPTER_FILES[0]).read_text()) for f in folders]
    for c, folder in zip(adapter_configs, folders):
        require(not (c.get("use_rslora") or c.get("use_dora") or c.get("rank_pattern") or c.get("alpha_pattern")),
                f"{folder}: only plain LoRA adapters (no rsLoRA, DoRA or per-module ranks) can be averaged")
    scales = [c["lora_alpha"] / c["r"] for c in adapter_configs]
    n, scale, rank = len(folders), scales[0], sum(c["r"] for c in adapter_configs)
    pairs = [load_file(str(f / ADAPTER_FILES[1])) for f in folders]
    keys = sorted(pairs[0])
    for p, folder in zip(pairs[1:], folders[1:]):
        require(sorted(p) == keys, f"{folder}: its adapters sit on other modules than {folders[0]}'s")
    stacked = {}
    for key in keys:
        dtype = pairs[0][key].dtype
        if ".lora_A." in key:
            stacked[key] = torch.cat([p[key].float() for p in pairs], 0).to(dtype)
        else:
            require(".lora_B." in key, f"unexpected adapter tensor {key}")
            stacked[key] = torch.cat([p[key].float() * (s / (n * scale)) for p, s in zip(pairs, scales)], 1).to(dtype)
    save_file(stacked, str(out / ADAPTER_FILES[1]), metadata={"format": "pt"})
    alpha = scale * rank
    alpha = int(alpha) if float(alpha).is_integer() else alpha
    (out / ADAPTER_FILES[0]).write_text(json.dumps({**adapter_configs[0], "r": rank, "lora_alpha": alpha}, indent=2))
    return rank, alpha


def _require_shared(configs: Sequence[dict[str, Any]], keys: Sequence[str], what: str) -> None:
    for key in keys:
        values = {json.dumps(c.get(key), sort_keys=True) for c in configs}
        require(len(values) == 1, f"{what} differ in {key}: {' vs '.join(sorted(values))}")
