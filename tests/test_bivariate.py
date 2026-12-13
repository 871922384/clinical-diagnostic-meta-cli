"""Tests for the Reitsma bivariate random-effects model."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from clinical_dta import load_studies
from clinical_dta.bivariate import BivariateFit, fit_bivariate, nelder_mead
from clinical_dta.studies import compute_studies


# Values independently cross-checked with metafor::rma.mv (ML and REML) on the
# bundled lymph-node CT dataset; see tests/r_verify.R.
GOLD_ML = {
    "mu1": 1.7753478386837085,
    "mu2": 1.546722351150174,
    "tau2_1": 0.06235737242122133,
    "tau2_2": 0.16042094724914552,
    "rho": -0.9116593175410712,
    "loglik": -15.784329496712806,
}
GOLD_REML = {
    "mu1": 1.780979460331965,
    "mu2": 1.549240396449982,
    "tau2_1": 0.07426797189696448,
    "tau2_2": 0.17579686792333074,
    "rho": -0.8494400742192415,
}


DATA = Path(__file__).resolve().parent / "data"


def _arrays(studies):
    results = compute_studies(studies)
    return (
        [r.y1 for r in results],
        [r.y2 for r in results],
        [r.v1 for r in results],
        [r.v2 for r in results],
    )


@pytest.fixture(scope="module")
def lymph_arrays(lymph):
    return _arrays(lymph)


# ---------------------------------------------------------------------------
# golden values
# ---------------------------------------------------------------------------
def test_ml_mu_sensitivity(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="ml")
    assert fit.mu[0] == pytest.approx(GOLD_ML["mu1"], abs=2e-6)


def test_ml_mu_specificity(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="ml")
    assert fit.mu[1] == pytest.approx(GOLD_ML["mu2"], abs=2e-6)


def test_ml_tau2_sensitivity(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="ml")
    assert fit.tau2[0] == pytest.approx(GOLD_ML["tau2_1"], rel=2e-6)


def test_ml_tau2_specificity(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="ml")
    assert fit.tau2[1] == pytest.approx(GOLD_ML["tau2_2"], rel=2e-6)


def test_ml_rho(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="ml")
    assert fit.rho == pytest.approx(GOLD_ML["rho"], abs=2e-6)


def test_ml_loglik(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="ml")
    assert fit.loglik == pytest.approx(GOLD_ML["loglik"], abs=1e-6)


def test_reml_mu_sensitivity(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="reml")
    assert fit.mu[0] == pytest.approx(GOLD_REML["mu1"], abs=2e-6)


def test_reml_mu_specificity(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="reml")
    assert fit.mu[1] == pytest.approx(GOLD_REML["mu2"], abs=2e-6)


def test_reml_tau2_sensitivity(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="reml")
    assert fit.tau2[0] == pytest.approx(GOLD_REML["tau2_1"], rel=2e-6)


def test_reml_tau2_specificity(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="reml")
    assert fit.tau2[1] == pytest.approx(GOLD_REML["tau2_2"], rel=2e-6)


def test_reml_rho(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="reml")
    assert fit.rho == pytest.approx(GOLD_REML["rho"], abs=2e-6)


def test_ml_and_reml_differ(lymph_arrays):
    ml = fit_bivariate(*lymph_arrays, method="ml")
    reml = fit_bivariate(*lymph_arrays, method="reml")
    assert ml.tau2[0] != pytest.approx(reml.tau2[0])


def test_ml_loglik_at_least_reml(lymph_arrays):
    # ML maximises the likelihood, so its log-likelihood cannot be lower.
    ml = fit_bivariate(*lymph_arrays, method="ml")
    reml = fit_bivariate(*lymph_arrays, method="reml")
    assert ml.loglik >= reml.loglik


# ---------------------------------------------------------------------------
# structural properties
# ---------------------------------------------------------------------------
def test_method_normalised(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays, method="REML")
    assert fit.method == "reml"


def test_converged_flag(lymph_arrays):
    assert fit_bivariate(*lymph_arrays).converged is True


def test_k_matches_input(lymph_arrays):
    assert fit_bivariate(*lymph_arrays).k == 14


def test_n_starts_positive(lymph_arrays):
    assert fit_bivariate(*lymph_arrays).n_starts >= 27


def test_tau_is_sqrt_tau2(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    assert fit.tau[0] == pytest.approx(math.sqrt(fit.tau2[0]))
    assert fit.tau[1] == pytest.approx(math.sqrt(fit.tau2[1]))


def test_sigma_matches_tau_and_rho(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    assert fit.sigma[0][0] == pytest.approx(fit.tau2[0])
    assert fit.sigma[1][1] == pytest.approx(fit.tau2[1])
    assert fit.sigma[0][1] == pytest.approx(fit.rho * fit.tau[0] * fit.tau[1])


def test_sigma_positive_definite(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    det = fit.sigma[0][0] * fit.sigma[1][1] - fit.sigma[0][1] ** 2
    assert det > 0.0


def test_cov_mu_positive_definite(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    det = fit.cov_mu[0][0] * fit.cov_mu[1][1] - fit.cov_mu[0][1] ** 2
    assert det > 0.0


def test_cov_mu_symmetric(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    assert fit.cov_mu[0][1] == fit.cov_mu[1][0]


def test_rho_in_bounds(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    assert -1.0 < fit.rho < 1.0


def test_pooled_sens_matches_mu(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    assert fit.pooled_sens() == pytest.approx(1.0 / (1.0 + math.exp(-fit.mu[0])))


def test_pooled_spec_matches_mu(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    assert fit.pooled_spec() == pytest.approx(1.0 / (1.0 + math.exp(-fit.mu[1])))


def test_aic_formula(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    assert fit.aic == pytest.approx(-2.0 * fit.loglik + 10.0)


def test_bic_formula(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    assert fit.bic == pytest.approx(-2.0 * fit.loglik + 5.0 * math.log(2.0 * fit.k))


def test_i2_in_unit_interval(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    for value in fit.i2:
        assert 0.0 <= value < 1.0


def test_mean_v_positive(lymph_arrays):
    fit = fit_bivariate(*lymph_arrays)
    assert fit.mean_v[0] > 0.0
    assert fit.mean_v[1] > 0.0


def test_deterministic(lymph_arrays):
    a = fit_bivariate(*lymph_arrays)
    b = fit_bivariate(*lymph_arrays)
    assert a == b


# ---------------------------------------------------------------------------
# degeneracy / fixed-effect limit
# ---------------------------------------------------------------------------
def test_homogeneous_collapses_to_zero_tau():
    studies = load_studies(DATA / "homogeneous.csv")
    fit = fit_bivariate(*_arrays(studies))
    assert fit.tau2 == (0.0, 0.0)
    assert fit.rho == 0.0


def test_homogeneous_loglik_is_fixed_effect():
    studies = load_studies(DATA / "homogeneous.csv")
    y1, y2, v1, v2 = _arrays(studies)
    fit = fit_bivariate(y1, y2, v1, v2)
    n = len(y1)
    mu1 = sum(y / v for y, v in zip(y1, v1)) / sum(1.0 / v for v in v1)
    mu2 = sum(y / v for y, v in zip(y2, v2)) / sum(1.0 / v for v in v2)
    quad = sum((y - mu1) ** 2 / v for y, v in zip(y1, v1)) + sum(
        (y - mu2) ** 2 / v for y, v in zip(y2, v2)
    )
    expected = 0.5 * (sum(math.log(v1[i] * v2[i]) for i in range(n)) + quad) + n * math.log(
        2.0 * math.pi
    )
    assert fit.loglik == pytest.approx(-expected, abs=1e-9)


def test_homogeneous_cov_mu_fixed_effect():
    studies = load_studies(DATA / "homogeneous.csv")
    y1, y2, v1, v2 = _arrays(studies)
    fit = fit_bivariate(y1, y2, v1, v2)
    assert fit.cov_mu[0][0] == pytest.approx(1.0 / sum(1.0 / v for v in v1))
    assert fit.cov_mu[1][1] == pytest.approx(1.0 / sum(1.0 / v for v in v2))
    assert fit.cov_mu[0][1] == 0.0


def test_i2_zero_when_homogeneous():
    studies = load_studies(DATA / "homogeneous.csv")
    fit = fit_bivariate(*_arrays(studies))
    assert fit.i2 == (0.0, 0.0)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def test_rejects_short_input():
    with pytest.raises(ValueError, match="at least 3"):
        fit_bivariate([0.0, 0.1], [0.0, 0.1], [1.0, 1.0], [1.0, 1.0])


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        fit_bivariate([0.0, 1.0, 2.0], [0.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])


def test_rejects_bad_method():
    with pytest.raises(ValueError, match="'ml' or 'reml'"):
        fit_bivariate([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [1.0] * 3, [1.0] * 3, method="em")


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite(bad):
    with pytest.raises(ValueError, match="finite"):
        fit_bivariate([0.0, 1.0, bad], [0.0, 1.0, 2.0], [1.0] * 3, [1.0] * 3)


# ---------------------------------------------------------------------------
# Nelder-Mead
# ---------------------------------------------------------------------------
def test_nelder_mead_quadratic():
    x, value, ok = nelder_mead(lambda p: (p[0] - 1.0) ** 2 + (p[1] - 2.0) ** 2, [0.0, 0.0], [1.0, 1.0])
    assert ok is True
    assert x[0] == pytest.approx(1.0, abs=1e-5)
    assert x[1] == pytest.approx(2.0, abs=1e-5)
    assert value == pytest.approx(0.0, abs=1e-8)


def test_nelder_mead_one_dimension():
    x, value, ok = nelder_mead(lambda p: (p[0] - 3.0) ** 2, [0.0], [1.0])
    assert x[0] == pytest.approx(3.0, abs=1e-5)


def test_nelder_mead_reports_non_convergence():
    _, _, ok = nelder_mead(lambda p: p[0] ** 2, [1.0], [1.0], tol=0.0, max_iter=2)
    assert ok is False


def test_fit_returns_bivariate_fit(lymph_arrays):
    assert isinstance(fit_bivariate(*lymph_arrays), BivariateFit)
