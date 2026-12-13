"""Tests for per-study diagnostic accuracy statistics."""

from __future__ import annotations

import math

import pytest

from clinical_dta.data import Study
from clinical_dta.studies import DEFAULT_CC, StudyResult, compute_studies, compute_study
from clinical_dta.stats import wilson_ci


HAND = Study("hand", 90, 10, 10, 90)


def test_default_cc_is_half():
    assert DEFAULT_CC == 0.5


def test_result_is_study_result():
    assert isinstance(compute_study(HAND), StudyResult)


def test_sensitivity():
    assert compute_study(HAND).sens == pytest.approx(0.9)


def test_specificity():
    assert compute_study(HAND).spec == pytest.approx(0.9)


def test_false_positive_rate():
    assert compute_study(HAND).fpr == pytest.approx(0.1)


def test_dor():
    # (90*90)/(10*10) = 81
    assert compute_study(HAND).dor == pytest.approx(81.0)


def test_positive_likelihood_ratio():
    assert compute_study(HAND).lr_pos == pytest.approx(9.0)


def test_negative_likelihood_ratio():
    assert compute_study(HAND).lr_neg == pytest.approx(1.0 / 9.0)


def test_logit_inputs():
    result = compute_study(HAND)
    assert result.y1 == pytest.approx(math.log(9.0))
    assert result.y2 == pytest.approx(math.log(9.0))


def test_within_study_variances():
    result = compute_study(HAND)
    assert result.v1 == pytest.approx(1.0 / 90.0 + 1.0 / 10.0)
    assert result.v2 == pytest.approx(1.0 / 90.0 + 1.0 / 10.0)


def test_effective_sample_size():
    # 4 * 100 * 100 / 200 = 200
    assert compute_study(HAND).ess == pytest.approx(200.0)


def test_wilson_ci_matches_helper():
    result = compute_study(HAND)
    assert (result.sens_lo, result.sens_hi) == pytest.approx(wilson_ci(90, 100))
    assert (result.spec_lo, result.spec_hi) == pytest.approx(wilson_ci(90, 100))


def test_sensitivity_ci_brackets_estimate():
    result = compute_study(HAND)
    assert result.sens_lo < result.sens < result.sens_hi


def test_dor_ci_brackets_estimate():
    result = compute_study(HAND)
    assert result.dor_lo < result.dor < result.dor_hi


def test_lr_pos_ci_brackets_estimate():
    result = compute_study(HAND)
    assert result.lr_pos_lo < result.lr_pos < result.lr_pos_hi


def test_lr_neg_ci_brackets_estimate():
    result = compute_study(HAND)
    assert result.lr_neg_lo < result.lr_neg < result.lr_neg_hi


def test_no_correction_flag():
    assert compute_study(HAND).correction_applied is False


def test_counts_preserved():
    result = compute_study(HAND)
    assert (result.tp, result.fp, result.fn, result.tn) == (90, 10, 10, 90)


# ---------------------------------------------------------------------------
# continuity correction
# ---------------------------------------------------------------------------
ZERO = Study("zero", 0, 5, 10, 20)


def test_zero_cell_correction_flag():
    assert compute_study(ZERO).correction_applied is True


def test_zero_cell_dor_uses_corrected_counts():
    # (0.5 * 20.5) / (5.5 * 10.5) = 10.25 / 57.75
    assert compute_study(ZERO).dor == pytest.approx(10.25 / 57.75)


def test_zero_cell_sensitivity_uses_raw_counts():
    assert compute_study(ZERO).sens == pytest.approx(0.0)


def test_zero_cell_logit_is_finite():
    result = compute_study(ZERO)
    assert math.isfinite(result.y1)
    assert math.isfinite(result.y2)


def test_zero_cell_custom_cc():
    a = compute_study(ZERO, cc=0.5)
    b = compute_study(ZERO, cc=1.0)
    assert b.dor != a.dor


def test_cc_does_not_touch_nonzero_studies():
    a = compute_study(HAND, cc=0.5)
    b = compute_study(HAND, cc=2.0)
    assert a == b


def test_negative_cc_rejected():
    with pytest.raises(ValueError):
        compute_study(HAND, cc=-0.1)


def test_infinite_cc_rejected():
    with pytest.raises(ValueError):
        compute_study(HAND, cc=math.inf)


def test_nan_cc_rejected():
    with pytest.raises(ValueError):
        compute_study(HAND, cc=math.nan)


# ---------------------------------------------------------------------------
# alpha / z scaling
# ---------------------------------------------------------------------------
def test_narrower_interval_at_lower_z():
    wide = compute_study(HAND, z=1.96)
    narrow = compute_study(HAND, z=1.0)
    assert (narrow.sens_hi - narrow.sens_lo) < (wide.sens_hi - wide.sens_lo)


def test_z_zero_gives_point_interval():
    result = compute_study(HAND, z=0.0)
    assert result.sens_lo == pytest.approx(result.sens)
    assert result.sens_hi == pytest.approx(result.sens)


# ---------------------------------------------------------------------------
# batch helper
# ---------------------------------------------------------------------------
def test_compute_studies_length():
    studies = [Study("A", 10, 2, 3, 20), Study("B", 12, 4, 5, 18)]
    assert len(compute_studies(studies)) == 2


def test_compute_studies_order_preserved():
    studies = [Study("A", 10, 2, 3, 20), Study("B", 12, 4, 5, 18), Study("C", 8, 1, 2, 25)]
    assert [r.studlab for r in compute_studies(studies)] == ["A", "B", "C"]


def test_compute_studies_empty():
    assert compute_studies([]) == []


def test_compute_studies_matches_single():
    studies = [Study("A", 10, 2, 3, 20), Study("B", 12, 4, 5, 18), Study("C", 8, 1, 2, 25)]
    batch = compute_studies(studies, cc=0.5, z=1.96)
    for study, result in zip(studies, batch):
        assert result == compute_study(study, cc=0.5, z=1.96)


# ---------------------------------------------------------------------------
# bundled datasets
# ---------------------------------------------------------------------------
def test_lymph_first_study_values(lymph):
    result = compute_study(lymph[0])
    assert result.sens == pytest.approx(86 / 102)
    assert result.spec == pytest.approx(111 / 125)


def test_lymph_no_correction(lymph):
    assert all(not r.correction_applied for r in compute_studies(lymph))


def test_zero_dataset_marks_corrected_rows(data_dir):
    from clinical_dta import load_studies

    studies = load_studies(data_dir / "zero_cells.csv")
    corrected = [r.studlab for r in compute_studies(studies) if r.correction_applied]
    assert "Z01" in corrected


def test_all_estimates_in_unit_interval(lymph):
    for result in compute_studies(lymph):
        assert 0.0 <= result.sens <= 1.0
        assert 0.0 <= result.spec <= 1.0
        assert 0.0 <= result.sens_lo <= result.sens_hi <= 1.0
        assert 0.0 <= result.spec_lo <= result.spec_hi <= 1.0


def test_all_dors_positive(lymph):
    for result in compute_studies(lymph):
        assert result.dor > 0.0
        assert result.dor_lo > 0.0


def test_lr_neg_less_than_one_for_accurate_test(lymph):
    for result in compute_studies(lymph):
        assert result.lr_neg < 1.0


def test_ess_never_exceeds_total(lymph):
    for study, result in zip(lymph, compute_studies(lymph)):
        assert result.ess <= study.total
