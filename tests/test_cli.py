import json
import shutil

import pytest
import yaml

from decide_anything.checkpoint import CONFIG_FILE, read_config, set_temperatures
from decide_anything.cli import main
from decide_anything.config import DecisionConfig
from decide_anything.data.io import load_rows, save_rows
from decide_anything.evaluation import PREDICTIONS_DIR
from decide_anything.inference import Predictor
from decide_anything.modeling import DecisionModel
from test_averaging import save_runs
from test_items import row
from test_metrics import assert_metrics_close
from test_trainer import mood_row


def assert_same_lines(a, b):
    """Prediction lines equal up to the batch-dependent last digit."""
    assert [x["id"] for x in a] == [y["id"] for y in b]
    for x, y in zip(a, b):
        assert x["predictions"].keys() == y["predictions"].keys()
        for qid, p in x["predictions"].items():
            q = y["predictions"][qid]
            assert (p is None) == (q is None)
            if p is not None:
                assert p["answer"] == q["answer"]
                assert p["probabilities"] == pytest.approx(q["probabilities"], abs=1e-5)


def recipe(tmp_path, folder):
    """A YAML recipe on the tiny backbone, with train, calib and eval files."""
    data = tmp_path / "data"
    save_rows([mood_row(i) for i in range(16)], data / "train.jsonl")
    save_rows([mood_row(i) for i in range(16, 28)] + [row(f"c{i}") for i in range(2)], data / "calib.jsonl")
    save_rows([mood_row(i) for i in range(28, 34)] + [row("t0")], data / "test.jsonl")
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump({
        "output_dir": str(tmp_path / "run"),
        "model": {"name": str(folder), "device": "cpu"},
        "head": {"kind": "cosine", "args": {"width": 32}},
        "data": {"train": str(data / "train.jsonl"), "calib": str(data / "calib.jsonl"),
                 "eval": {"test": str(data / "test.jsonl")}, "json_aug": 0},
        "train": {"epochs": 2, "batch_size": 4, "grad_accum": 1, "lr": 1e-3, "head_lr": 1e-2, "warmup_steps": 0,
                  "log_every": 4},
    }))
    return path


def test_train_then_every_command(tiny_backbone, tmp_path, capsys):
    path = recipe(tmp_path, tiny_backbone("qwen3"))
    data, run, model_folder = tmp_path / "data", tmp_path / "run", tmp_path / "run" / "model"

    # train: the recipe end to end.
    assert main(["train", str(path), "train.seed=3"]) == 0
    printed = capsys.readouterr().out
    assert DecisionConfig.load(run / "config.yaml") == DecisionConfig.load(path, ["train.seed=3"])
    record = json.loads((run / "metrics.json").read_text())
    assert list(record) == ["run", "train", "environment", "calibration", "temperatures", "model", "history",
                            "results"]
    assert (record["run"]["train_rows"], record["train"]["steps"], len(record["history"])) == (16, 8, 8)
    assert record["environment"]["device"] == "cpu" and record["model"] == str(model_folder)
    saved = DecisionModel.from_pretrained(model_folder, device="cpu")
    choice = saved.config.temperatures[1]
    assert record["temperatures"] == record["calibration"]["temperatures"] == {"noul": 1.0, "choice": choice,
                                                                                "score": 1.0}
    assert list(record["calibration"]["fitted"]) == ["choice"]
    assert record["results"]["test"]["questions"] == 9
    assert sorted(p.name for p in (run / PREDICTIONS_DIR).iterdir()) == ["calib.jsonl", "test.jsonl"]
    assert "step 8/8" in printed and "  choice" in printed and "done in" in printed

    # eval: the saved model, settings given as overrides only, scores as it did at the end of training.
    assert main(["eval", f"model.name={model_folder}", "model.device=cpu", f"data.eval.test={data / 'test.jsonl'}",
                 f"output_dir={tmp_path / 'eval'}"]) == 0
    evaluated = json.loads((tmp_path / "eval" / "metrics.json").read_text())
    assert_metrics_close(evaluated["results"], record["results"])
    assert evaluated["temperatures"] == record["temperatures"]

    # predict: JSON lines equal to the Predictor's, to a file or to standard output.
    capsys.readouterr()
    assert main(["predict", str(model_folder), str(data / "test.jsonl"), "-o", str(tmp_path / "p" / "out.jsonl"),
                 "--device", "cpu"]) == 0
    assert capsys.readouterr().err.splitlines()[-1] == f"predicted 7 rows: {tmp_path / 'p' / 'out.jsonl'}"
    lines = [json.loads(line) for line in (tmp_path / "p" / "out.jsonl").read_text().splitlines()]
    rows = load_rows(data / "test.jsonl")
    expected = Predictor(model_folder, device="cpu").predict(rows)
    assert_same_lines(lines, [{"id": r["id"], "predictions": p} for r, p in zip(rows, expected)])
    # Mood questions are 76 tokens long, the invoice row's 100 to 111.
    assert main(["predict", str(model_folder), str(data / "test.jsonl"), "--device", "cpu", "--max-length", "90"]) == 0
    out, err = capsys.readouterr()
    assert_same_lines([json.loads(line) for line in out.splitlines()],
                      [*lines[:6], {"id": "t0", "predictions": {"overdue": None, "team": None, "urgency": None}}])
    assert err.splitlines()[-1] == "predicted 7 rows; 3 questions longer than --max-length were not scored"
    assert main(["predict", str(model_folder), str(data / "test.jsonl"), "--limit", "2", "--device", "cpu"]) == 0
    assert_same_lines([json.loads(line) for line in capsys.readouterr().out.splitlines()], lines[:2])

    # calibrate: only the temperatures of the folder change; types without data keep theirs.
    copy = tmp_path / "copy"
    shutil.copytree(model_folder, copy)
    set_temperatures(copy, {0: 2.0, 1: 2.0, 2: 2.0})
    before = json.loads((copy / CONFIG_FILE).read_text())
    assert main(["calibrate", str(path), f"model.name={copy}", f"output_dir={tmp_path / 'calib'}"]) == 0
    printed = capsys.readouterr().out
    after = json.loads((copy / CONFIG_FILE).read_text())
    assert {k: v for k, v in after.items() if k != "temperatures"} == \
           {k: v for k, v in before.items() if k != "temperatures"}
    assert (after["temperatures"]["0"], after["temperatures"]["2"]) == (2.0, 2.0)
    assert after["temperatures"]["1"] == pytest.approx(choice, rel=1e-4)
    calibrated = json.loads((tmp_path / "calib" / "metrics.json").read_text())
    assert calibrated["temperatures_before"] == {"noul": 2.0, "choice": 2.0, "score": 2.0}
    assert "noul 2.000 (kept: too few to fit)" in printed and "calib before" in printed
    assert f"wrote the temperatures into {copy / CONFIG_FILE}" in printed

    # show: the folder's settings and sizes, or its decision config as JSON.
    assert main(["show", str(model_folder)]) == 0
    shown = capsys.readouterr().out
    assert shown.startswith(f"{model_folder}: a decision model on {tiny_backbone('qwen3')}")
    for text in ("template qwen, questions separate, attention causal", "head          cosine (",
                 f"choice {choice:.3f}", "backbone      ", "optimizer     not saved", "head.safetensors"):
        assert text in shown
    assert main(["show", str(model_folder), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == read_config(model_folder)


def test_average_merge_and_show_lora(tiny_backbone, tmp_path, capsys):
    a, b = save_runs(tiny_backbone("qwen3"), tmp_path, ["model.lora.r=4"], ["model.lora.r=4"])
    assert main(["average", str(a), str(b), "--out", str(tmp_path / "avg")]) == 0
    printed = capsys.readouterr().out
    assert f"averaged 2 models (LoRA adapters stacked to rank 8) into {tmp_path / 'avg'}" in printed
    assert main(["show", str(tmp_path / "avg")]) == 0
    shown = capsys.readouterr().out
    assert "lora          r 8, alpha 32" in shown and "adapters      " in shown and "averaged_from" in shown
    assert "(all 1: not calibrated)" in shown

    assert main(["merge", str(tmp_path / "avg"), str(tmp_path / "merged"), "--device", "cpu"]) == 0
    assert "lora" not in read_config(tmp_path / "merged")
    assert read_config(tmp_path / "merged")["extra"]["merged_from"] == str(tmp_path / "avg")


def test_errors(tiny_backbone, tmp_path, capsys):
    folder = tiny_backbone("qwen3")
    (full,) = save_runs(folder, tmp_path, [])

    def error(*argv):
        assert main(list(argv)) == 1
        err = capsys.readouterr().err.splitlines()[-1]  # after any weight-loading progress
        assert err.startswith(f"python -m decide_anything {argv[0]}: error: ")
        return err

    assert "set output_dir" in error("train", f"model.name={folder}")
    assert "unknown setting nope" in error("eval", f"model.name={folder}", "train.nope=1")
    assert "override 'lr' is not key=value" in error("eval", f"model.name={folder}", "lr")
    assert "No such file or directory" in error("train", str(tmp_path / "missing.yaml"))
    assert "set data.eval" in error("eval", f"model.name={full}")
    assert "model.name must be a saved decision model folder" in error("calibrate", f"model.name={folder}")
    assert "set data.calib" in error("calibrate", f"model.name={full}")
    assert "does not exist" in error("predict", str(full), str(tmp_path / "rows.jsonl"))
    assert "--limit must not be negative" in error("predict", str(full), str(tmp_path), "--limit", "-1")
    assert "is not a saved decision model" in error("show", str(tmp_path))
    assert "averaging needs at least two saved models" in error("average", str(full), "--out", str(tmp_path / "a"))
    assert "only a LoRA model merges" in error("merge", str(full), str(tmp_path / "m"))
    for argv in ([], ["train", "--lr", "1"], ["predict", str(full)], ["average", str(full)]):
        with pytest.raises(SystemExit) as exit_info:
            main(argv)
        assert exit_info.value.code == 2
