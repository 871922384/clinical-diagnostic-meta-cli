"""Run the independent R cross-verification when R is available.

These tests are skipped on machines without ``Rscript`` (for example the
pure-Python CI matrix); the dedicated R job in GitHub Actions runs the same
script explicitly.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"
RSCRIPT = shutil.which("Rscript")

pytestmark = pytest.mark.skipif(RSCRIPT is None, reason="Rscript is not installed")


@pytest.mark.parametrize(
    "dataset,method",
    [
        ("lymph_node_ct.csv", "ml"),
        ("lymph_node_ct.csv", "reml"),
        ("moderate.csv", "ml"),
        ("zero_cells.csv", "ml"),
        ("homogeneous.csv", "ml"),
        ("high_rho.csv", "ml"),
    ],
)
def test_r_cross_verification(dataset, method):
    proc = subprocess.run(
        [RSCRIPT, str(REPO_ROOT / "tests" / "r_verify.R"), str(DATA_DIR / dataset), method],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "RESULT: PASS" in output
    assert "maximum absolute difference" in output
