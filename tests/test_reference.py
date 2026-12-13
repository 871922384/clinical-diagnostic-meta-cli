"""Regression tests pinned to independently verified reference values.

The pooled estimates for the bundled lymph-node CT dataset were cross-checked
with ``metafor::rma.mv`` (ML and REML) and with the base-R optimiser in
``tests/r_verify.R``.  These tests guard against accidental numerical drift.
"""

from __future__ import annotations

import math

import pytest

from clinical_dta import analyze, load_studies
from clinical_dta.studies import compute_study


# (name, tp, fp, fn, tn, sens, dor)
STUDY_CASES = [
    ("half", 50, 50, 50, 50, 0.5, 1.0),
    ("typical", 90, 10, 10, 90, 0.9, 81.0),
    ("low_sens", 20, 5, 80, 95, 0.2, 4.75),
    ("high_spec", 40, 2, 10, 98, 0.8, 196.0),
]


@pytest.mark.parametrize("name,tp,fp,fn,tn,sens,dor", STUDY_CASES)
def test_reference_study_sensitivity(name, tp, fp, fn, tn, sens, dor):
    from clinical_dta.data import Study

    assert compute_study(Study(name, tp, fp, fn, tn)).sens == pytest.approx(sens, rel=1e-12)


@pytest.mark.parametrize("name,tp,fp,fn,tn,sens,dor", STUDY_CASES)
def test_reference_study_v1(name, tp, fp, fn, tn, sens, dor):
    from clinical_dta.data import Study

    result = compute_study(Study(name, tp, fp, fn, tn))
    # v1 = 1/tp + 1/fn, using raw counts in the absence of a zero cell.
    assert result.v1 == pytest.approx(1.0 / tp + 1.0 / fn)


@pytest.mark.parametrize("name,tp,fp,fn,tn,sens,dor", STUDY_CASES)
def test_reference_study_dor(name, tp, fp, fn, tn, sens, dor):
    from clinical_dta.data import Study

    assert compute_study(Study(name, tp, fp, fn, tn)).dor == pytest.approx(dor, rel=1e-12)


# ---------------------------------------------------------------------------
# dataset-level goldens
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "path,expected",
    [
        ("lymph_node_ct.csv", (14, 0.8551214671329926)),
        ("moderate.csv", (20, 0.7896191334528705)),
        ("large.csv", (40, 0.8092547264721511)),
        ("asymmetric.csv", (18, 0.9017262802173891)),
    ],
)
def test_pooled_sensitivity_by_dataset(data_dir, path, expected):
    k, sens = expected
    analysis = analyze(load_studies(data_dir / path))
    assert analysis.k == k
    assert analysis.pooled["sensitivity"].estimate == pytest.approx(sens, rel=1e-6)


@pytest.mark.parametrize(
    "path,k",
    [
        ("lymph_node_ct.csv", 14),
        ("moderate.csv", 20),
        ("large.csv", 40),
        ("high_rho.csv", 15),
        ("homogeneous.csv", 12),
        ("small.csv", 4),
        ("zero_cells.csv", 9),
        ("asymmetric.csv", 18),
    ],
)
def test_study_counts(data_dir, path, k):
    assert analyze(load_studies(data_dir / path)).k == k


def test_lymph_ml_reference_block(lymph_analysis):
    fit = lymph_analysis.fit
    assert fit.mu[0] == pytest.approx(1.7753478386837085, abs=2e-6)
    assert fit.mu[1] == pytest.approx(1.546722351150174, abs=2e-6)
    assert fit.tau2[0] == pytest.approx(0.06235737242122133, rel=2e-6)
    assert fit.tau2[1] == pytest.approx(0.16042094724914552, rel=2e-6)
    assert fit.rho == pytest.approx(-0.9116593175410712, abs=2e-6)


def test_lymph_reml_reference_block(lymph):
    fit = analyze(lymph, method="reml").fit
    assert fit.tau2[0] == pytest.approx(0.07426797189696448, rel=2e-6)
    assert fit.tau2[1] == pytest.approx(0.17579686792333074, rel=2e-6)
    assert fit.rho == pytest.approx(-0.8494400742192415, abs=2e-6)


def test_lymph_auc_reference(lymph_analysis):
    assert lymph_analysis.auc == pytest.approx(0.9061148390314038, rel=1e-7)


def test_lymph_pauc_reference(lymph_analysis):
    assert lymph_analysis.pauc == pytest.approx(0.06836533362731144, rel=1e-7)


def test_lymph_deeks_reference(lymph_analysis):
    assert lymph_analysis.deeks.slope == pytest.approx(-6.836014699786097, rel=1e-9)
    assert lymph_analysis.deeks.p == pytest.approx(0.6769749695044234, rel=1e-9)


def test_lymph_first_study_reference(lymph):
    result = compute_study(lymph[0])
    assert result.sens == pytest.approx(0.8431372549019608, rel=1e-12)
    assert result.spec == pytest.approx(0.888, rel=1e-12)
    assert result.dor == pytest.approx(42.61607142857143, rel=1e-12)
    assert result.lr_pos == pytest.approx(7.5280112044817935, rel=1e-12)
    assert result.lr_neg == pytest.approx(0.17664723547076489, rel=1e-12)


def test_lymph_ess_reference(lymph):
    assert compute_study(lymph[0]).ess == pytest.approx(224.66960352422907, rel=1e-12)


def test_lymph_loglik_reference(lymph_analysis):
    assert lymph_analysis.fit.loglik == pytest.approx(-15.784329496712806, abs=1e-6)


def test_lymph_aic_bic_reference(lymph_analysis):
    assert lymph_analysis.fit.aic == pytest.approx(41.568658993425615, rel=1e-9)
    assert lymph_analysis.fit.bic == pytest.approx(48.22968154430163, rel=1e-9)


def test_zero_cells_reference(zero_analysis):
    assert zero_analysis.pooled["sensitivity"].estimate == pytest.approx(
        0.913077267982576, rel=1e-9
    )
    assert zero_analysis.pooled["specificity"].estimate == pytest.approx(
        0.8899994205718694, rel=1e-9
    )


def test_zero_cell_first_dor(data_dir):
    studies = load_studies(data_dir / "zero_cells.csv")
    assert compute_study(studies[0]).dor == pytest.approx(543.8571428571429, rel=1e-12)
