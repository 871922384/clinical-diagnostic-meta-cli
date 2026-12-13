"""Shared fixtures for the clinical-dta test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
DATA_DIR = Path(__file__).resolve().parent / "data"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from clinical_dta import analyze, load_studies  # noqa: E402


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA_DIR


@pytest.fixture(scope="session")
def lymph():
    return load_studies(DATA_DIR / "lymph_node_ct.csv")


@pytest.fixture(scope="session")
def lymph_analysis(lymph):
    return analyze(lymph)


@pytest.fixture(scope="session")
def zero_analysis():
    return analyze(load_studies(DATA_DIR / "zero_cells.csv"))
