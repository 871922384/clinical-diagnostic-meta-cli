"""Tests for SROC curves, AUC, and confidence/prediction regions."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from clinical_dta import load_studies
from clinical_dta.analysis import analyze
from clinical_dta.sroc import (
    confidence_region,
    ellipse_points,
    prediction_region,
    sroc_auc,
    sroc_curve,
    sroc_intercept,
    sroc_pauc,
    sroc_sens,
    sroc_slope,
)

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def fit(lymph):
    return analyze(lymph).fit


def test_slope_matches_definition(fit):
    expected = fit.rho * math.sqrt(fit.tau2[0]) / math.sqrt(fit.tau2[1])
    assert sroc_slope(fit) == pytest.approx(expected)


def test_intercept_definition(fit):
    expected = fit.mu[0] - sroc_slope(fit) * fit.mu[1]
    assert sroc_intercept(fit) == pytest.approx(expected)


def test_curve_has_requested_points(fit):
    assert len(sroc_curve(fit, n=51)) == 51


def test_curve_rejects_small_n(fit):
    with pytest.raises(ValueError):
        sroc_curve(fit, n=1)


def test_curve_is_sorted_by_fpr(fit):
    points = sroc_curve(fit, n=101)
    fprs = [p[0] for p in points]
    assert fprs == sorted(fprs)


def test_curve_is_monotone_on_real_data(fit):
    points = sroc_curve(fit, n=101)
    sens = [p[1] for p in points]
    for a, b in zip(sens, sens[1:]):
        assert b >= a - 1e-12


def test_curve_within_unit_square(fit):
    for fpr, sens in sroc_curve(fit):
        assert 0.0 <= fpr <= 1.0
        assert 0.0 <= sens <= 1.0


def test_auc_in_unit_interval(fit):
    assert 0.0 < sroc_auc(fit) < 1.0


def test_auc_above_chance_for_real_data(fit):
    assert sroc_auc(fit) > 0.5


def test_auc_matches_analysis(lymph_analysis):
    assert sroc_auc(lymph_analysis.fit) == pytest.approx(lymph_analysis.auc)


def test_sroc_sens_at_pooled_spec(fit):
    # At the pooled specificity the SROC passes through pooled sensitivity.
    spec = fit.pooled_spec()
    assert sroc_sens(1.0 - spec, fit) == pytest.approx(fit.pooled_sens(), rel=1e-9)


def test_sroc_sens_endpoints(fit):
    assert sroc_sens(1e-9, fit) < 0.2
    assert sroc_sens(1.0 - 1e-9, fit) > 0.95


def test_pauc_below_auc(fit):
    raw, _ = sroc_pauc(fit, fpr_max=0.1)
    assert raw < sroc_auc(fit)


def test_pauc_standardised_definition(fit):
    raw, std = sroc_pauc(fit, fpr_max=0.2)
    assert std == pytest.approx(raw / 0.2)


def test_pauc_full_range_equals_auc(fit):
    raw, _ = sroc_pauc(fit, fpr_max=1.0)
    assert raw == pytest.approx(sroc_auc(fit), rel=1e-6)


def test_pauc_smaller_window_is_smaller(fit):
    small, _ = sroc_pauc(fit, fpr_max=0.05)
    large, _ = sroc_pauc(fit, fpr_max=0.25)
    assert small < large


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_pauc_rejects_bad_fpr(fit, bad):
    with pytest.raises(ValueError):
        sroc_pauc(fit, fpr_max=bad)


# ---------------------------------------------------------------------------
# ellipse and regions
# ---------------------------------------------------------------------------
def test_ellipse_point_count():
    points = ellipse_points((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)), n=64)
    assert len(points) == 64


def test_ellipse_rejects_small_n():
    with pytest.raises(ValueError):
        ellipse_points((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)), n=4)


def test_ellipse_centroid_is_mean():
    points = ellipse_points((2.0, -1.0), ((1.0, 0.0), (0.0, 1.0)), n=200)
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    assert cx == pytest.approx(2.0, abs=1e-9)
    assert cy == pytest.approx(-1.0, abs=1e-9)


def test_ellipse_radius_grows_with_level():
    low = ellipse_points((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)), level=0.5, n=100)
    high = ellipse_points((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)), level=0.95, n=100)
    r_low = max(math.hypot(x, y) for x, y in low)
    r_high = max(math.hypot(x, y) for x, y in high)
    assert r_high > r_low


def test_confidence_region_size(fit):
    assert len(confidence_region(fit, n=48)) == 48


def test_prediction_region_size(fit):
    assert len(prediction_region(fit, n=48)) == 48


def test_confidence_region_in_unit_square(fit):
    for fpr, sens in confidence_region(fit):
        assert -1e-9 <= fpr <= 1.0 + 1e-9
        assert -1e-9 <= sens <= 1.0 + 1e-9


def test_prediction_region_wider_than_confidence(fit):
    cr = confidence_region(fit, n=360)
    pr = prediction_region(fit, n=360)
    cr_area = (max(p[1] for p in cr) - min(p[1] for p in cr)) * (
        max(p[0] for p in cr) - min(p[0] for p in cr)
    )
    pr_area = (max(p[1] for p in pr) - min(p[1] for p in pr)) * (
        max(p[0] for p in pr) - min(p[0] for p in pr)
    )
    assert pr_area > cr_area


def test_region_contains_pooled_point(fit):
    cr = confidence_region(fit, n=360)
    sens = fit.pooled_sens()
    fpr = 1.0 - fit.pooled_spec()
    # The pooled point is the region centre; it must lie inside the bounding box.
    assert min(p[0] for p in cr) <= fpr <= max(p[0] for p in cr)
    assert min(p[1] for p in cr) <= sens <= max(p[1] for p in cr)


# ---------------------------------------------------------------------------
# degenerate fixed-effect fit
# ---------------------------------------------------------------------------
def test_degenerate_slope_is_zero():
    analysis = analyze(load_studies(DATA / "homogeneous.csv"))
    assert sroc_slope(analysis.fit) == 0.0


def test_degenerate_auc_equals_pooled_sensitivity():
    analysis = analyze(load_studies(DATA / "homogeneous.csv"))
    assert analysis.auc == pytest.approx(analysis.pooled["sensitivity"].estimate)


def test_degenerate_curve_is_flat():
    analysis = analyze(load_studies(DATA / "homogeneous.csv"))
    sens_values = [sens for _, sens in sroc_curve(analysis.fit, n=9)]
    assert max(sens_values) - min(sens_values) < 1e-12

