"""Train, calibrate, save, evaluate and query a decision model with the Python API.

    python -m examples.quickstart configs/tiny.yaml [KEY=VALUE ...]

The same steps as `python -m decide_anything train`, then one prediction with the trained model. In another process,
`Predictor(folder)` loads the saved folder instead.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from decide_anything import DecisionConfig, DecisionModel, DecisionTrainer, Predictor, load_rows, report


def run(config: DecisionConfig) -> DecisionModel:
    """Train the model `config` describes, calibrate it on `data.calib`, save it and evaluate it on `data.eval`.

    Returns:
        The trained model, with the temperatures it was saved with.
    """
    model = DecisionModel.from_config(config)
    with DecisionTrainer(model, config) as trainer:
        trainer.train()
        if config.data.calib:
            print("temperatures:", trainer.calibrate().describe())
        trainer.save_model()
        if config.data.eval:
            print(report(trainer.evaluate()))
    return model


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a decision model with the Python API, then query it.")
    parser.add_argument("config", help="a YAML recipe")
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE", help="dotted settings, such as train.lr=1e-5")
    args = parser.parse_args(argv)
    config = DecisionConfig.load(args.config, args.overrides)
    predictor = Predictor(run(config))
    sets = list(config.data.eval.values()) or [config.data.train]
    row = load_rows(sets[0], 1)[0]
    print(json.dumps({"state": row["state"], "predictions": predictor.predict(row), "gold": row.get("gold")},
                     indent=1))


if __name__ == "__main__":
    main()
