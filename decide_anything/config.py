"""Run configuration: a tree of dataclasses, loaded from YAML with dotted overrides."""

from __future__ import annotations

import types
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import yaml

from .utils import require

Attention = Literal["causal", "noncausal"]
Dtype = Literal["auto", "bf16", "bfloat16", "fp32", "float32"]
TemplateName = Literal["auto", "qwen", "lfm3", "plain"]
Questions = Literal["separate", "joint"]
LrSchedule = Literal["cosine", "constant", "linear", "1-sqrt"]
WandbMode = Literal["online", "offline"]


@dataclass
class LoraConfig:
    """LoRA adapters on the backbone's projections. The backbone's own weights stay frozen.

    Attributes:
        r: Rank of each adapter pair.
        alpha: Scaling numerator: an adapter's update is multiplied by `alpha / r`.
        dropout: Dropout probability on each adapter's input.
        targets: Regex fully matched against module names, such as "model.layers.0.self_attn.q_proj", to choose the
            adapted layers. None adapts every linear layer inside the decoder layers.
    """

    r: int = 16
    alpha: int = 16
    dropout: float = 0.0
    targets: str | None = None


@dataclass
class ModelConfig:
    """The backbone: which causal LM, how it reads, where it runs and what trains.

    Attributes:
        name: A Hugging Face Hub model id or a local folder: a causal LM, or a saved decision model to continue (its
            head, template and LoRA adapters are kept).
        revision: Hub commit, branch or tag to load. Ignored for local folders.
        trust_remote_code: Run modeling code shipped with the model's repository.
        attention: "causal" reads left to right, as the LM was pretrained. "noncausal" lets every full-attention
            layer read the whole sequence. None reads as the saved model did when continuing one, else causally.
        dtype: Weight dtype. "auto" is bfloat16 on CUDA devices with native support, float32 elsewhere.
        device: "auto" (CUDA, then MPS, then CPU) or an explicit device such as "cuda:1".
        lora: LoRA settings. None fine-tunes the full backbone.
    """

    name: str = ""
    revision: str | None = None
    trust_remote_code: bool = False
    attention: Attention | None = None
    dtype: Dtype = "auto"
    device: str = "auto"
    lora: LoraConfig | None = None


@dataclass
class HeadConfig:
    """The decision head.

    Attributes:
        kind: Name of a registered head, such as "cosine".
        args: Keyword arguments for that head's constructor, such as `{"pool": "mean", "width": 256}`. Checked
            against the head's signature when the head is built. When continuing a saved model, `kind` and any
            `args` given must match its head.
    """

    kind: str = "cosine"
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataConfig:
    """Datasets and how rows become sequences.

    Attributes:
        train: Training files or folders (every `*.jsonl` below a folder).
        calib: Held-out files for fitting temperatures.
        eval: Evaluation sets, by name.
        template: Prompt markers. "auto" uses the tokenizer family's reserved special tokens when it has them
            ("qwen", "lfm3"), plain-text markers otherwise ("plain"). When continuing a saved model, "auto" keeps
            its template.
        questions: "separate" puts each question in its own sequence; "joint" packs a row's questions into one.
            None uses the saved model's setting when continuing from one, otherwise "separate".
        max_length: Training questions longer than this many tokens are dropped.
        max_rows: Keep only the first N training rows, in file order. 0 keeps all.
        json_aug: Probability of re-rendering a JSON state with shuffled keys and spacing during training.
    """

    train: list[str] = field(default_factory=list)
    calib: list[str] = field(default_factory=list)
    eval: dict[str, list[str]] = field(default_factory=dict)
    template: TemplateName = "auto"
    questions: Questions | None = None
    max_length: int = 8192
    max_rows: int = 0
    json_aug: float = 0.3


@dataclass
class TrainConfig:
    """Optimization.

    Attributes:
        seed: Seed for the batch order, option shuffling, JSON augmentation and the new head's initialization.
        epochs: Passes over the training data.
        max_steps: Stop after this many optimizer steps. 0 lets `epochs` decide.
        lr: Peak learning rate of the backbone (or of the LoRA adapters).
        head_lr: Peak learning rate of the head.
        lr_schedule: Shape of the learning rate after warmup; every shape except "constant" decays to 0.
        warmup_steps: Linear warmup steps. None uses `warmup_ratio` of all steps.
        warmup_ratio: Fraction of all steps spent warming up when `warmup_steps` is None.
        weight_decay: AdamW weight decay. Never applied to norms, biases or the head's logit scale.
        max_grad_norm: Clip the gradient norm to this value. None disables clipping.
        batch_size: Sequences per micro-batch.
        grad_accum: Micro-batches per optimizer step.
        chunk_tokens: Most padded tokens per forward pass; larger micro-batches are split.
        freeze_backbone: Train the head only. Not with `model.lora`.
        gradient_checkpointing: Recompute activations in the backward pass to save memory.
        log_every: Log every N optimizer steps.
        save_model: Save the trained model to `<output_dir>/model`.
        save_optimizer: Also save the optimizer state, so a later run can continue it.
        load_optimizer: A saved model folder whose optimizer state to continue.
    """

    seed: int = 1
    epochs: int = 1
    max_steps: int = 0
    lr: float = 2e-6
    head_lr: float = 1e-4
    lr_schedule: LrSchedule = "cosine"
    warmup_steps: int | None = None
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float | None = 1.0
    batch_size: int = 16
    grad_accum: int = 4
    chunk_tokens: int = 32_768
    freeze_backbone: bool = False
    gradient_checkpointing: bool = True
    log_every: int = 25
    save_model: bool = True
    save_optimizer: bool = False
    load_optimizer: str | None = None


@dataclass
class EvalConfig:
    """Scoring for calibration and evaluation.

    Attributes:
        max_length: Questions longer than this many tokens are not scored and reported as missing.
        chunk_tokens: Most padded tokens per forward pass.
        limit: Score only the first N rows of each set. None scores all.
    """

    max_length: int = 32_768
    chunk_tokens: int = 65_536
    limit: int | None = None


@dataclass
class WandbConfig:
    """Weights & Biases logging. Off unless a project is set here or in `$WANDB_PROJECT`.

    Attributes:
        project: Project name.
        entity: Team or user.
        name: Run name. None uses the name of `output_dir`.
        group: Run group.
        mode: "online" or "offline". None uses `$WANDB_MODE`, else "online".
    """

    project: str | None = None
    entity: str | None = None
    name: str | None = None
    group: str | None = None
    mode: WandbMode | None = None


@dataclass
class DecisionConfig:
    """Every setting of a run.

    Build one in Python, or load one from YAML. A YAML file lists only the settings it changes; the rest keep their
    defaults. Unknown keys are errors, values are converted to their field's type, and dotted overrides apply on
    top of the file.

    Attributes:
        output_dir: Folder for the run's model, metrics and predictions.
        model: The backbone.
        head: The decision head.
        data: Datasets.
        train: Optimization.
        eval: Calibration and evaluation scoring.
        wandb: Weights & Biases logging.

    Example:
        >>> cfg = DecisionConfig.load("configs/tiny.yaml", ["train.lr=1e-5", "head.args.pool=mean"])
        >>> cfg.train.lr
        1e-05
    """

    output_dir: str = ""
    model: ModelConfig = field(default_factory=ModelConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    @classmethod
    def load(cls, path: str | Path | None = None, overrides: Iterable[str] = ()) -> DecisionConfig:
        """Load a YAML file and apply dotted overrides on top of it.

        Args:
            path: YAML file. None starts from the defaults.
            overrides: Settings as "section.key=value", the value written in YAML syntax: "train.lr=1e-5",
                "model.lora.r=8" (adds a LoRA section if there is none), "model.lora=null" (removes it).

        Returns:
            The validated config.

        Raises:
            ValueError: If a key is unknown, a value has the wrong type, or a setting is out of range.
        """
        raw = yaml.safe_load(Path(path).read_text()) if path else None
        raw = {} if raw is None else raw
        require(isinstance(raw, dict), f"{path}: expected a mapping of settings, got {type(raw).__name__}")
        for item in overrides:
            _apply_override(raw, item)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> DecisionConfig:
        """Build and validate a config from a nested mapping, such as a parsed YAML file.

        Raises:
            ValueError: If a key is unknown, a value has the wrong type, or a setting is out of range.
        """
        config = _build(cls, values, "")
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        """Every setting, defaults included, as a nested dict."""
        return asdict(self)

    def to_yaml(self) -> str:
        """Every setting as YAML. `load` reads it back to an equal config."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False, width=120)

    def save(self, path: str | Path) -> None:
        """Write `to_yaml()` to `path`, creating its parent folders."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml())

    def validate(self) -> None:
        """Check choices and ranges. Whether files exist is checked by whatever reads them.

        Raises:
            ValueError: On the first setting that is out of range.
        """
        _check_choices(self, "")
        m, d, t, e = self.model, self.data, self.train, self.eval
        require(bool(m.name), "model.name is required: a Hub model id or a local folder")
        require(bool(self.head.kind), "head.kind is required")
        positive = [("data.max_length", d.max_length), ("train.epochs", t.epochs),
                    ("train.batch_size", t.batch_size), ("train.grad_accum", t.grad_accum),
                    ("train.chunk_tokens", t.chunk_tokens), ("train.log_every", t.log_every),
                    ("eval.max_length", e.max_length), ("eval.chunk_tokens", e.chunk_tokens)]
        if t.max_grad_norm is not None:
            positive.append(("train.max_grad_norm", t.max_grad_norm))
        if m.lora is not None:
            positive += [("model.lora.r", m.lora.r), ("model.lora.alpha", m.lora.alpha)]
        for where, value in positive:
            require(value > 0, f"{where} must be positive, got {value}")
        non_negative = [("data.max_rows", d.max_rows), ("train.max_steps", t.max_steps),
                        ("train.lr", t.lr), ("train.head_lr", t.head_lr), ("train.weight_decay", t.weight_decay)]
        if t.warmup_steps is not None:
            non_negative.append(("train.warmup_steps", t.warmup_steps))
        if e.limit is not None:
            non_negative.append(("eval.limit", e.limit))
        for where, value in non_negative:
            require(value >= 0, f"{where} must not be negative, got {value}")
        require(0 <= d.json_aug <= 1, f"data.json_aug must be in [0, 1], got {d.json_aug}")
        require(0 <= t.warmup_ratio < 1, f"train.warmup_ratio must be in [0, 1), got {t.warmup_ratio}")
        if m.lora is not None:
            require(0 <= m.lora.dropout < 1, f"model.lora.dropout must be in [0, 1), got {m.lora.dropout}")
        require(not (t.freeze_backbone and m.lora is not None),
                "train.freeze_backbone and model.lora exclude each other: frozen adapters would never change")


def _apply_override(raw: dict[str, Any], item: str) -> None:
    key, sep, text = item.partition("=")
    require(bool(sep and key), f"override {item!r} is not key=value")
    *sections, last = key.split(".")
    node = raw
    for name in sections:
        if node.get(name) is None:
            node[name] = {}
        node = node[name]
        require(isinstance(node, dict), f"override {item!r}: {name} is a setting, not a section")
    node[last] = yaml.safe_load(text)


def _unwrap_optional(hint: Any) -> tuple[Any, bool]:
    """(X, True) for `X | None`, else (hint, False)."""
    if get_origin(hint) in (Union, types.UnionType):
        args = get_args(hint)
        rest = [a for a in args if a is not type(None)]
        if len(args) == 2 and len(rest) == 1:
            return rest[0], True
    return hint, False


def _build(cls: type, values: Any, where: str) -> Any:
    require(isinstance(values, dict), f"{where or 'config'}: expected a mapping, got {values!r}")
    hints = get_type_hints(cls)
    unknown = sorted(set(values) - set(hints), key=str)
    require(not unknown, f"{where or 'config'}: unknown setting {', '.join(map(str, unknown))} "
                         f"(known: {', '.join(f.name for f in fields(cls))})")
    return cls(**{k: _convert(v, hints[k], f"{where}.{k}" if where else k) for k, v in values.items()})


def _convert(value: Any, hint: Any, where: str) -> Any:
    hint, optional = _unwrap_optional(hint)
    if value is None:
        if optional:
            return None
        if is_dataclass(hint):  # an empty YAML section keeps its defaults
            return hint()
        raise ValueError(f"{where}: must not be null")
    if hint is Any:
        return value
    if get_origin(hint) is Literal:  # the type here; membership in validate()
        hint = type(get_args(hint)[0])
    if is_dataclass(hint):
        return _build(hint, value, where)
    if get_origin(hint) is list:
        value = [value] if isinstance(value, str) else value
        require(isinstance(value, list), f"{where}: expected a list, got {value!r}")
        return [_convert(v, get_args(hint)[0], f"{where}[{i}]") for i, v in enumerate(value)]
    if get_origin(hint) is dict:
        require(isinstance(value, dict), f"{where}: expected a mapping, got {value!r}")
        return {str(k): _convert(v, get_args(hint)[1], f"{where}.{k}") for k, v in value.items()}
    if hint is bool:
        require(isinstance(value, bool), f"{where}: expected true or false, got {value!r}")
        return value
    if hint in (int, float):
        if isinstance(value, str):  # PyYAML reads 1e-5 (no dot) as a string
            try:
                value = float(value)
            except ValueError:
                pass
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        require(is_number and (hint is float or float(value).is_integer()),
                f"{where}: expected {hint.__name__}, got {value!r}")
        return hint(value)
    if hint is str:
        require(isinstance(value, str), f"{where}: expected a string, got {value!r} (quote it)")
        return value
    raise TypeError(f"{where}: no conversion for {hint}")


def _check_choices(config: Any, prefix: str) -> None:
    hints = get_type_hints(type(config))
    for f in fields(config):
        value, where = getattr(config, f.name), prefix + f.name
        hint, _ = _unwrap_optional(hints[f.name])
        if value is None:
            continue
        if get_origin(hint) is Literal:
            choices = get_args(hint)
            require(value in choices, f"{where} is {value!r}; choose one of {', '.join(map(repr, choices))}")
        elif is_dataclass(hint):
            _check_choices(value, where + ".")
