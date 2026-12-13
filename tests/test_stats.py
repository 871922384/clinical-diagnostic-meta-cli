"""Tests for the standard-library numerical helpers."""

from __future__ import annotations

import math

import pytest

from clinical_dta.stats import (
    Z95,
    betainc,
    chi2_cdf,
    chi2_ppf,
    clamp,
    expit,
    gammainc,
    logit,
    norm_cdf,
    norm_pdf,
    norm_ppf,
    t_cdf,
    t_ppf,
    t_sf,
    wald_log_ci,
    wilson_ci,
)


# ---------------------------------------------------------------------------
# clamp
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value,lo,hi,expected",
    [
        (0.5, 0.0, 1.0, 0.5),
        (-0.1, 0.0, 1.0, 0.0),
        (1.1, 0.0, 1.0, 1.0),
        (0.0, 0.0, 1.0, 0.0),
        (1.0, 0.0, 1.0, 1.0),
        (-5.0, -2.0, 3.0, -2.0),
        (9.0, -2.0, 3.0, 3.0),
    ],
)
def test_clamp(value, lo, hi, expected):
    assert clamp(value, lo, hi) == expected


# ---------------------------------------------------------------------------
# logit / expit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("p", [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
def test_logit_expit_roundtrip(p):
    assert expit(logit(p)) == pytest.approx(p, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("x", [-8.0, -3.0, -0.5, 0.0, 0.5, 3.0, 8.0])
def test_expit_logit_roundtrip(x):
    assert logit(expit(x)) == pytest.approx(x, rel=1e-10, abs=1e-10)


def test_logit_half_is_zero():
    assert logit(0.5) == pytest.approx(0.0, abs=1e-15)


def test_expit_zero_is_half():
    assert expit(0.0) == pytest.approx(0.5, abs=1e-15)


def test_expit_large_positive_is_stable():
    assert expit(800.0) == pytest.approx(1.0, abs=1e-15)


def test_expit_large_negative_is_stable():
    assert expit(-800.0) == pytest.approx(0.0, abs=1e-15)


def test_expit_symmetry():
    for x in (0.3, 1.7, 4.2):
        assert expit(x) + expit(-x) == pytest.approx(1.0, abs=1e-15)


# ---------------------------------------------------------------------------
# normal distribution
# ---------------------------------------------------------------------------
def test_norm_pdf_zero():
    assert norm_pdf(0.0) == pytest.approx(1.0 / math.sqrt(2.0 * math.pi), rel=1e-14)


@pytest.mark.parametrize(
    "x,expected",
    [
        (0.0, 0.5),
        (1.0, 0.8413447460685429),
        (-1.0, 0.15865525393145707),
        (1.959963984540054, 0.975),
        (-1.959963984540054, 0.025),
        (2.0, 0.9772498680518208),
        (-2.0, 0.0227501319481792),
    ],
)
def test_norm_cdf_known_values(x, expected):
    assert norm_cdf(x) == pytest.approx(expected, rel=1e-10)


def test_norm_cdf_symmetry():
    for x in (0.2, 1.3, 3.1):
        assert norm_cdf(x) + norm_cdf(-x) == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("p", [0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999])
def test_norm_ppf_inverts_cdf(p):
    assert norm_cdf(norm_ppf(p)) == pytest.approx(p, rel=1e-9, abs=1e-9)


def test_norm_ppf_975_matches_z95():
    assert norm_ppf(0.975) == pytest.approx(Z95, rel=1e-10)


def test_norm_ppf_extremes():
    assert norm_ppf(0.0) == -math.inf
    assert norm_ppf(1.0) == math.inf


def test_norm_ppf_symmetry():
    assert norm_ppf(0.1) == pytest.approx(-norm_ppf(0.9), rel=1e-10)


# ---------------------------------------------------------------------------
# gamma / beta
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("x", [0.5, 1.0, 2.0, 5.0])
def test_gammainc_a1_is_exponential_cdf(x):
    assert gammainc(1.0, x) == pytest.approx(1.0 - math.exp(-x), rel=1e-12)


def test_gammainc_zero_is_zero():
    assert gammainc(2.5, 0.0) == 0.0


def test_gammainc_large_x_approaches_one():
    assert gammainc(3.0, 200.0) == pytest.approx(1.0, abs=1e-12)


def test_betainc_boundaries():
    assert betainc(2.0, 3.0, 0.0) == 0.0
    assert betainc(2.0, 3.0, 1.0) == 1.0


@pytest.mark.parametrize("x", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_betainc_symmetry(x):
    lhs = betainc(2.0, 5.0, x)
    rhs = 1.0 - betainc(5.0, 2.0, 1.0 - x)
    assert lhs == pytest.approx(rhs, abs=1e-12)


def test_betainc_uniform_is_identity():
    # Beta(1, 1) is the uniform distribution on [0, 1].
    for x in (0.05, 0.4, 0.75):
        assert betainc(1.0, 1.0, x) == pytest.approx(x, rel=1e-12)


# ---------------------------------------------------------------------------
# chi-squared
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("df", [1, 2, 5, 10, 30])
def test_chi2_cdf_ppf_roundtrip(df):
    assert chi2_cdf(chi2_ppf(0.95, df), df) == pytest.approx(0.95, abs=1e-9)


def test_chi2_ppf_known_df2():
    assert chi2_ppf(0.95, 2) == pytest.approx(5.991464547107979, rel=1e-9)


def test_chi2_ppf_known_df1():
    assert chi2_ppf(0.95, 1) == pytest.approx(3.841458820694124, rel=1e-9)


def test_chi2_cdf_zero_df_points():
    assert chi2_cdf(0.0, 3.0) == 0.0
    assert chi2_cdf(-1.0, 3.0) == 0.0


def test_chi2_ppf_extremes():
    assert chi2_ppf(0.0, 2) == 0.0
    assert chi2_ppf(1.0, 2) == math.inf


# ---------------------------------------------------------------------------
# Student's t
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("df", [1, 3, 10, 50])
def test_t_cdf_symmetry(df):
    for t in (0.5, 1.5, 2.5):
        assert t_cdf(t, df) + t_cdf(-t, df) == pytest.approx(1.0, abs=1e-11)


def test_t_cdf_zero_is_half():
    assert t_cdf(0.0, 7.0) == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize("df", [1, 5, 10, 30])
def test_t_ppf_cdf_roundtrip(df):
    assert t_cdf(t_ppf(0.975, df), df) == pytest.approx(0.975, abs=1e-9)


def test_t_ppf_known_df10():
    assert t_ppf(0.975, 10) == pytest.approx(2.2281388519862744, rel=1e-8)


def test_t_ppf_known_df1():
    assert t_ppf(0.975, 1) == pytest.approx(12.706204736174698, rel=1e-8)


def test_t_sf_upper_tail():
    assert t_sf(1.0, 10) == pytest.approx(1.0 - t_cdf(1.0, 10), abs=1e-14)


def test_t_ppf_lower_half_symmetry():
    assert t_ppf(0.1, 8) == pytest.approx(-t_ppf(0.9, 8), rel=1e-9)


# ---------------------------------------------------------------------------
# confidence intervals
# ---------------------------------------------------------------------------
def test_wilson_centre_at_half():
    lo, hi = wilson_ci(50, 100)
    assert (lo + hi) / 2.0 == pytest.approx(0.5, abs=1e-12)


def test_wilson_known_half():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.40383, abs=1e-4)
    assert hi == pytest.approx(0.59617, abs=1e-4)


def test_wilson_zero_successes():
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.27753, abs=1e-4)


def test_wilson_all_successes():
    lo, hi = wilson_ci(10, 10)
    assert hi == pytest.approx(1.0, abs=1e-12)
    assert lo == pytest.approx(0.72247, abs=1e-4)


def test_wilson_empty_table():
    assert wilson_ci(0, 0) == (0.0, 1.0)


def test_wilson_contains_point_estimate():
    for successes, total in [(3, 10), (17, 40), (95, 100)]:
        lo, hi = wilson_ci(successes, total)
        assert lo <= successes / total <= hi


def test_wilson_narrower_with_more_data():
    lo1, hi1 = wilson_ci(5, 10)
    lo2, hi2 = wilson_ci(500, 1000)
    assert (hi2 - lo2) < (hi1 - lo1)


def test_wald_log_ci_geometric_mean_is_estimate():
    est, se = 2.5, 0.4
    lo, hi = wald_log_ci(est, se)
    assert math.sqrt(lo * hi) == pytest.approx(est, rel=1e-12)


def test_wald_log_ci_width_formula():
    est, se = 1.7, 0.25
    lo, hi = wald_log_ci(est, se)
    assert hi / lo == pytest.approx(math.exp(2.0 * Z95 * se), rel=1e-12)


def test_wald_log_ci_bounds_applied():
    lo, hi = wald_log_ci(1.0, 5.0, lo_bound=0.1, hi_bound=10.0)
    assert lo == pytest.approx(0.1)
    assert hi == pytest.approx(10.0)


def test_wald_log_ci_degenerate_se():
    assert wald_log_ci(3.0, 0.0) == (0.0, math.inf)
    assert wald_log_ci(3.0, math.nan) == (0.0, math.inf)
