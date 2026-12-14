import re
import subprocess
import sys
from pathlib import Path

import pytest

import decide_anything

ROOT = Path(__file__).resolve().parents[1]


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", decide_anything.__version__)


def test_exports_load_on_first_use():
    import decide_anything.trainer

    assert decide_anything.DecisionTrainer is decide_anything.trainer.DecisionTrainer
    assert all(getattr(decide_anything, name) is not None for name in decide_anything.__all__)
    assert set(decide_anything.__all__) <= set(dir(decide_anything))
    with pytest.raises(AttributeError, match="module 'decide_anything' has no attribute 'Trainer'"):
        decide_anything.Trainer


def test_importing_the_package_and_the_command_line_does_not_load_torch():
    code = ("import sys, decide_anything, decide_anything.cli\n"
            "print(sorted(m for m in ('torch', 'transformers', 'peft') if m in sys.modules))")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_python_dash_m():
    run = lambda *args: subprocess.run([sys.executable, "-m", "decide_anything", *args], cwd=ROOT,
                                       capture_output=True, text=True)
    result = run("--help")
    assert result.returncode == 0
    assert all(c in result.stdout for c in ("train", "eval", "calibrate", "predict", "average", "merge", "serve",
                                            "show"))
    assert run("--version").stdout.strip() == f"decide-anything {decide_anything.__version__}"
    result = run("show", str(ROOT / "no-such-folder"))
    assert result.returncode == 1
    assert result.stderr.strip() == (f"python -m decide_anything show: error: {ROOT / 'no-such-folder'} is not a saved "
                                     "decision model (no decision_config.json)")
