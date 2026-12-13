"""Train, run and evaluate decision models: a language-model backbone and a head that scores a question's options.

    from decide_anything import DecisionConfig, DecisionModel, DecisionTrainer, Predictor

    config = DecisionConfig.load("configs/tiny.yaml")
    with DecisionTrainer(DecisionModel.from_config(config), config) as trainer:
        trainer.train()
        trainer.calibrate()
        trainer.save_model()
        trainer.evaluate()
    Predictor("runs/tiny/model").predict(row)

The names below are imported on first use (PEP 562), so `import decide_anything` and the command line's help do not
load torch and transformers.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

_EXPORTS = {
    "DecisionConfig": "config",
    "DecisionModel": "modeling",
    "DecisionModelConfig": "checkpoint",
    "DecisionTrainer": "trainer",
    "Predictor": "inference",
    "ScoredQuestion": "inference",
    "evaluate": "evaluation",
    "report": "evaluation",
    "calibrate": "calibration",
    "CalibrationResult": "calibration",
    "average": "averaging",
    "make_server": "serving",
    "merge": "checkpoint",
    "load_rows": "data.io",
    "save_rows": "data.io",
    "rows_from_dataset": "data.io",
    "Callback": "callbacks",
    "ConsoleLogger": "callbacks",
    "TrainerState": "callbacks",
    "WandbLogger": "callbacks",
    "DecisionHead": "heads",
    "HeadInputs": "heads",
    "register_head": "heads",
}

__all__ = ["__version__", *_EXPORTS]

if TYPE_CHECKING:
    from .averaging import average
    from .calibration import CalibrationResult, calibrate
    from .callbacks import Callback, ConsoleLogger, TrainerState, WandbLogger
    from .checkpoint import DecisionModelConfig, merge
    from .config import DecisionConfig
    from .data.io import load_rows, rows_from_dataset, save_rows
    from .evaluation import evaluate, report
    from .heads import DecisionHead, HeadInputs, register_head
    from .inference import Predictor, ScoredQuestion
    from .modeling import DecisionModel
    from .serving import make_server
    from .trainer import DecisionTrainer


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{module}", __name__), name)
    globals()[name] = value  # later lookups find it without calling __getattr__
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})
