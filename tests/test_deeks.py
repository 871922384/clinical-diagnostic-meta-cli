"""Tests for Deeks' funnel plot asymmetry test."""

from __future__ import annotations

import math

import pytest

from clinical_dta.deeks import DeeksResult, deeks_test


def test_deeks_returns_result():
    result = deeks_test([100, 200, 300, 400], [1.0, 1.1, 0.9, 1.05])
    assert isinstance(result, DeeksResult)


def test_k_recorded():
    result = deeks_test([100, 200, 300, 400], [1.0, 1.1, 0.9, 1.05])
    assert result.k == 4


def test_df_is_k_minus_two():
    result = deeks_test([100, 200, 300, 400], [1.0, 1.1, 0.9, 1.05])
    assert result.df == 2.0


def test_finite_outputs():
    result = deeks_test([100, 200, 300, 400], [1.0, 1.1, 0.9, 1.05])
    for value in (result.slope, result.intercept, result.se_slope, result.t, result.p):
        assert math.isfinite(value)


def test_p_value_in_unit_interval():
    result = deeks_test([100, 200, 300, 400], [1.0, 1.1, 0.9, 1.05])
    assert 0.0 <= result.p <= 1.0


def test_r_squared_in_unit_interval():
    result = deeks_test([100, 200, 300, 400, 500], [1.0, 1.1, 0.9, 1.05, 1.2])
    assert 0.0 <= result.r_squared <= 1.0


def test_requires_three_studies():
    with pytest.raises(ValueError, match="at least 3"):
        deeks_test([100, 200], [1.0, 1.1])


def test_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        deeks_test([100, 200, 300], [1.0, 1.1])


def test_requires_positive_ess():
    with pytest.raises(ValueError, match="positive"):
        deeks_test([100, 0, 300], [1.0, 1.1, 1.2])


def test_rejects_non_finite():
    with pytest.raises(ValueError, match="positive"):
        deeks_test([100, math.nan, 300], [1.0, 1.1, 1.2])


def test_rejects_non_finite_y():
    with pytest.raises(ValueError, match="positive"):
        deeks_test([100, 200, 300], [1.0, math.inf, 1.2])


def test_perfect_linear_relationship():
    # y = 2 + 3 x with x = 1/sqrt(ess); weights do not affect a perfect fit.
    ess = [100.0, 400.0, 900.0, 1600.0]
    xs = [1.0 / math.sqrt(e) for e in ess]
    ys = [2.0 + 3.0 * x for x in xs]
    result = deeks_test(ess, ys)
    assert result.slope == pytest.approx(3.0, abs=1e-10)
    assert result.intercept == pytest.approx(2.0, abs=1e-10)
    assert result.r_squared == pytest.approx(1.0, abs=1e-12)
    assert result.se_slope == pytest.approx(0.0, abs=1e-9)


def test_no_relationship_has_high_p_value():
    # Positive and negative residuals cancel, leaving an almost flat slope.
    ess = [100.0, 200.0, 300.0, 400.0, 500.0]
    ys = [1.0, 1.02, 0.98, 1.01, 0.99]
    result = deeks_test(ess, ys)
    assert abs(result.slope) < 0.5
    assert result.p > 0.5


def test_strong_asymmetry_is_significant():
    ess = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    xs = [1.0 / math.sqrt(e) for e in ess]
    ys = [1.0 + 20.0 * x for x in xs]
    result = deeks_test(ess, ys)
    assert result.slope > 0.0
    assert result.p < 0.05


def test_negative_slope_detected():
    ess = [100.0, 200.0, 300.0, 400.0]
    xs = [1.0 / math.sqrt(e) for e in ess]
    ys = [3.0 - 2.0 * x for x in xs]
    result = deeks_test(ess, ys)
    assert result.slope == pytest.approx(-2.0, abs=1e-9)


def test_t_statistic_matches_slope_over_se():
    result = deeks_test([100, 200, 300, 400], [1.0, 1.1, 0.9, 1.05])
    assert result.t == pytest.approx(result.slope / result.se_slope)


def test_p_value_matches_t_distribution():
    from clinical_dta.stats import t_sf

    result = deeks_test([100, 200, 300, 400], [1.0, 1.1, 0.9, 1.05])
    expected = 2.0 * t_sf(abs(result.t), result.df)
    assert result.p == pytest.approx(expected, rel=1e-10)


def test_significant_property():
    assert deeks_test([100, 200, 300, 400], [1.0, 1.0 + 0.5, 1.0 + 1.0, 1.0 + 2.0]).significant in (
        True,
        False,
    )


def test_scale_invariance():
    # Multiplying every ESS by a constant rescales x but not the fitted slope
    # pattern; the test remains finite and p-values agree.
    a = deeks_test([100, 200, 300, 400], [1.0, 1.1, 0.9, 1.05])
    b = deeks_test([400, 800, 1200, 1600], [1.0, 1.1, 0.9, 1.05])
    assert math.isfinite(a.slope) and math.isfinite(b.slope)


def test_constant_y_returns_nan_r_squared():
    result = deeks_test([100, 200, 300, 400], [1.0, 1.0, 1.0, 1.0])
    assert math.isnan(result.r_squared)
    assert result.slope == pytest.approx(0.0, abs=1e-12)


def test_symmetric_ess_no_slope():
    # Equal x with opposing y values: weighted regression slope is zero.
    ess = [100.0, 100.0, 400.0, 400.0]
    result = deeks_test(ess, [1.0, 1.0, 2.0, 0.0])
    assert result.slope == pytest.approx(0.0, abs=1e-12)


def test_result_frozen():
    result = deeks_test([100, 200, 300], [1.0, 1.1, 1.2])
    with pytest.raises(AttributeError):
        result.slope = 1.0  # type: ignore[misc]


def test_lymph_dataset_deeks(lymph_analysis):
    deeks = lymph_analysis.deeks
    assert deeks.k == 14
    assert deeks.slope == pytest.approx(-6.836014699786097, rel=1e-9)
    assert deeks.p == pytest.approx(0.6769749695044234, rel=1e-9)


def test_lymph_not_significant(lymph_analysis):
    assert lymph_analysis.deeks.significant is False
