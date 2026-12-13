"""Tests for the command line interface."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from clinical_dta import __version__
from clinical_dta.cli import build_parser, main

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
SMALL = str(REPO_ROOT / "tests" / "data" / "small.csv")
LYMPH = str(REPO_ROOT / "tests" / "data" / "lymph_node_ct.csv")
ZERO = str(REPO_ROOT / "tests" / "data" / "zero_cells.csv")


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def test_parser_prog():
    assert build_parser().prog == "clinical-dta"


def test_parser_defaults():
    args = build_parser().parse_args(["analyze", LYMPH])
    assert args.method == "ml"
    assert args.cc == 0.5
    assert args.alpha == 0.05
    assert args.pauc_fpr == 0.1
    assert args.format == "text"


def test_parser_reml_choice():
    args = build_parser().parse_args(["analyze", LYMPH, "--method", "reml"])
    assert args.method == "reml"


def test_parser_rejects_bad_method():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["analyze", LYMPH, "--method", "em"])


def test_version_action(capsys):
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_prints_help(capsys):
    assert main([]) == 2
    assert "usage" in capsys.readouterr().out.lower()


def test_unknown_command_exits():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["nonsense"])


# ---------------------------------------------------------------------------
# successful runs
# ---------------------------------------------------------------------------
def test_analyze_text(capsys):
    assert main(["analyze", SMALL]) == 0
    out = capsys.readouterr().out
    assert "Diagnostic Test Accuracy" in out
    assert "Studies: 4" in out


def test_analyze_json(capsys):
    assert main(["analyze", LYMPH, "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_studies"] == 14


def test_analyze_reml(capsys):
    assert main(["analyze", LYMPH, "--method", "reml"]) == 0
    assert "REML" in capsys.readouterr().out


def test_analyze_alpha(capsys):
    assert main(["analyze", LYMPH, "--alpha", "0.1"]) == 0
    assert "Alpha: 0.1" in capsys.readouterr().out


def test_analyze_zero_cells(capsys):
    assert main(["analyze", ZERO]) == 0
    assert "Continuity correction applied" in capsys.readouterr().out


def test_analyze_custom_pauc(capsys):
    assert main(["analyze", LYMPH, "--pauc-fpr", "0.2"]) == 0
    assert "FPR <= 0.2" in capsys.readouterr().out


def test_outdir_writes_all_artifacts(tmp_path, capsys):
    outdir = tmp_path / "results"
    assert main(["analyze", LYMPH, "--outdir", str(outdir), "--quiet"]) == 0
    for name in ("sroc.svg", "forest.svg", "prisma_dta.txt", "results.json"):
        assert (outdir / name).exists(), name
    assert capsys.readouterr().err == ""


def test_outdir_svgs_are_parseable(tmp_path):
    import xml.etree.ElementTree as ET

    outdir = tmp_path / "svg"
    main(["analyze", LYMPH, "--outdir", str(outdir), "--quiet"])
    for name in ("sroc.svg", "forest.svg"):
        ET.fromstring((outdir / name).read_text(encoding="utf-8"))


def test_outdir_json_valid(tmp_path):
    outdir = tmp_path / "json"
    main(["analyze", LYMPH, "--outdir", str(outdir), "--quiet"])
    payload = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert payload["n_studies"] == 14


def test_explicit_paths(tmp_path):
    sroc = tmp_path / "a" / "curve.svg"
    forest = tmp_path / "b" / "forest.svg"
    prisma = tmp_path / "c" / "prisma.txt"
    result = tmp_path / "d" / "result.json"
    code = main(
        [
            "analyze",
            LYMPH,
            "--sroc",
            str(sroc),
            "--forest",
            str(forest),
            "--prisma",
            str(prisma),
            "--json",
            str(result),
            "--quiet",
        ]
    )
    assert code == 0
    assert sroc.exists() and forest.exists() and prisma.exists() and result.exists()


def test_written_message_on_stderr(tmp_path, capsys):
    outdir = tmp_path / "out"
    main(["analyze", LYMPH, "--outdir", str(outdir)])
    assert "wrote" in capsys.readouterr().err


def test_quiet_suppresses_messages(tmp_path, capsys):
    outdir = tmp_path / "out"
    main(["analyze", LYMPH, "--outdir", str(outdir), "--quiet"])
    assert capsys.readouterr().err == ""


def test_delimiter_option(tmp_path, capsys):
    path = tmp_path / "semi.csv"
    path.write_text(
        "studlab;tp;fp;fn;tn\nA;10;2;3;20\nB;12;4;5;18\nC;8;1;2;25\nD;9;3;4;21\n",
        encoding="utf-8",
    )
    assert main(["analyze", str(path), "--delimiter", ";"]) == 0
    assert "Studies: 4" in capsys.readouterr().out


def test_output_is_deterministic(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    main(["analyze", LYMPH, "--format", "json", "--json", str(a), "--quiet"])
    main(["analyze", LYMPH, "--format", "json", "--json", str(b), "--quiet"])
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# failure modes
# ---------------------------------------------------------------------------
def test_missing_file(capsys):
    assert main(["analyze", "/no/such/file.csv"]) == 1
    assert "error" in capsys.readouterr().err.lower()


def test_bad_cc(capsys):
    assert main(["analyze", LYMPH, "--cc", "-1"]) == 1
    assert "cc" in capsys.readouterr().err.lower()


def test_bad_alpha(capsys):
    assert main(["analyze", LYMPH, "--alpha", "1.5"]) == 1
    assert "alpha" in capsys.readouterr().err.lower()


def test_bad_pauc(capsys):
    assert main(["analyze", LYMPH, "--pauc-fpr", "0"]) == 1
    assert "pauc" in capsys.readouterr().err.lower()


def test_too_few_studies(tmp_path, capsys):
    path = tmp_path / "two.csv"
    path.write_text(
        "studlab,tp,fp,fn,tn\nA,10,2,3,20\nB,12,4,5,18\n", encoding="utf-8"
    )
    assert main(["analyze", str(path)]) == 1
    assert "at least 3" in capsys.readouterr().err


def test_malformed_csv(tmp_path, capsys):
    path = tmp_path / "bad.csv"
    path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    assert main(["analyze", str(path)]) == 1
    assert "missing required column" in capsys.readouterr().err


def test_no_output_flag_means_no_files(capsys):
    assert main(["analyze", SMALL]) == 0
    assert "wrote" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# python -m entry point
# ---------------------------------------------------------------------------
def test_python_m_runs():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "clinical_dta", "analyze", SMALL],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0
    assert "Studies: 4" in proc.stdout


def test_python_m_version():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "clinical_dta", "--version"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0
    assert __version__ in proc.stdout


def test_python_m_no_args_shows_help():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "clinical_dta"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 2
