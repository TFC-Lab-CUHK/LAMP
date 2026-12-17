import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_importing_lamp_has_no_logging_side_effects(tmp_path):
    code = ("import logging, lamp, lamp.run_lamp, lamp.run_model_training; "
            "print(len(logging.getLogger().handlers))")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "0"
    assert list(tmp_path.iterdir()) == []


def test_importing_lamp_leaves_warning_filters_untouched(tmp_path):
    # numpy/scipy register their own narrow filters on import; load them first so only lamp's effect is measured
    code = ("import warnings, numpy, pandas, scipy, sklearn.metrics, sklearn.mixture, xgboost, Bio.SeqIO, pysam, joblib; "
            "before = list(warnings.filters); "
            "import lamp, lamp.run_lamp, lamp.run_model_training; "
            "print(warnings.filters == before)")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "True"
