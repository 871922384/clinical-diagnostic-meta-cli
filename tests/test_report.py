"""Tests for text reports, PRISMA-DTA output and JSON export."""

from __future__ import annotations

import json
import math

import pytest

from clinical_dta.report import format_p_value, format_report, prisma_paragraph, to_json


def test_p_value_nan():
    assert format_p_value(math.nan) == "NA"


def test_p_value_small():
    assert format_p_value(0.0004) == "< 0.001"


def test_p_value_boundary():
    assert format_p_value(0.001) == "0.001"


def test_p_value_typical():
    assert format_p_value(0.05) == "0.050"


def test_p_value_large():
    assert format_p_value(0.9876) == "0.988"


# ---------------------------------------------------------------------------
# text report
# ---------------------------------------------------------------------------
def test_report_title(lymph_analysis):
    assert "Diagnostic Test Accuracy" in format_report(lymph_analysis)


def test_report_study_count(lymph_analysis):
    assert "Studies: 14" in format_report(lymph_analysis)


def test_report_model(lymph_analysis):
    assert "ML" in format_report(lymph_analysis)


def test_report_lists_studies(lymph_analysis):
    text = format_report(lymph_analysis)
    for study in lymph_analysis.studies:
        assert study.studlab in text


def test_report_pooled_section(lymph_analysis):
    text = format_report(lymph_analysis)
    assert "Pooled estimates" in text
    assert "Sensitivity" in text
    assert "Specificity" in text


def test_report_heterogeneity(lymph_analysis):
    text = format_report(lymph_analysis)
    assert "Heterogeneity" in text
    assert "rho" in text


def test_report_sroc(lymph_analysis):
    text = format_report(lymph_analysis)
    assert "Summary ROC" in text
    assert "AUC" in text
    assert "Partial AUC" in text


def test_report_deeks(lymph_analysis):
    text = format_report(lymph_analysis)
    assert "Deeks" in text
    assert "Slope" in text


def test_report_correction_note(zero_analysis):
    assert "Continuity correction applied" in format_report(zero_analysis)


def test_report_no_correction_note(lymph_analysis):
    assert "Continuity correction applied" not in format_report(lymph_analysis)


def test_report_reml(lymph, lymph_analysis):
    from clinical_dta import analyze

    text = format_report(analyze(lymph, method="reml"))
    assert "REML" in text


# ---------------------------------------------------------------------------
# PRISMA-DTA paragraph
# ---------------------------------------------------------------------------
def test_prisma_mentions_reitsma(lymph_analysis):
    assert "Reitsma" in prisma_paragraph(lymph_analysis)


def test_prisma_mentions_study_count(lymph_analysis):
    assert "14 studies" in prisma_paragraph(lymph_analysis)


def test_prisma_mentions_pooled_sensitivity(lymph_analysis):
    sens = lymph_analysis.pooled["sensitivity"]
    text = prisma_paragraph(lymph_analysis)
    assert f"{sens.estimate:.3f}" in text


def test_prisma_mentions_auc(lymph_analysis):
    assert f"{lymph_analysis.auc:.3f}" in prisma_paragraph(lymph_analysis)


def test_prisma_mentions_deeks(lymph_analysis):
    assert "Deeks" in prisma_paragraph(lymph_analysis)


def test_prisma_reml_wording(lymph):
    from clinical_dta import analyze

    text = prisma_paragraph(analyze(lymph, method="reml"))
    assert "restricted maximum likelihood" in text


def test_prisma_correction_sentence(zero_analysis):
    assert "continuity correction" in prisma_paragraph(zero_analysis)


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------
def test_json_is_valid(lymph_analysis):
    payload = json.loads(to_json(lymph_analysis))
    assert payload["software"]["name"] == "clinical-dta"


def test_json_version(lymph_analysis):
    assert json.loads(to_json(lymph_analysis))["software"]["version"] == "1.0.0"


def test_json_has_prisma(lymph_analysis):
    payload = json.loads(to_json(lymph_analysis))
    assert "Reitsma" in payload["prisma_dta"]


def test_json_has_no_nan(lymph_analysis):
    text = to_json(lymph_analysis)
    assert "NaN" not in text
    assert "Infinity" not in text


def test_json_indent_respected(lymph_analysis):
    assert "\n  " in to_json(lymph_analysis, indent=2)


def test_json_roundtrip_values(lymph_analysis):
    payload = json.loads(to_json(lymph_analysis))
    assert payload["n_studies"] == 14
    assert payload["sroc"]["auc"] == pytest.approx(lymph_analysis.auc)
