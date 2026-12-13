"""End-to-end analysis tests."""

from __future__ import annotations

import json
import math

import pytest

from clinical_dta import DataError, analyze, load_studies
from clinical_dta.analysis import Analysis, PooledEstimate
from clinical_dta.data import Study


@pytest.fixture(scope="module")
def studies(lymph):
    return lymph


# ---------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------
def test_returns_analysis(lymph_analysis):
    assert isinstance(lymph_analysis, Analysis)


def test_k(lymph_analysis):
    assert lymph_analysis.k == 14


def test_studies_stored(lymph_analysis):
    assert len(lymph_analysis.studies) == 14


def test_method_recorded(lymph_analysis):
    assert lymph_analysis.method == "ml"


def test_cc_recorded(lymph_analysis):
    assert lymph_analysis.cc == 0.5


def test_alpha_recorded(lymph_analysis):
    assert lymph_analysis.alpha == 0.05


def test_z_from_alpha(studies):
    analysis = analyze(studies, alpha=0.10)
    assert analysis.z == pytest.approx(1.6448536269514722, rel=1e-9)


def test_pooled_keys(lymph_analysis):
    assert set(lymph_analysis.pooled) == {
        "sensitivity",
        "specificity",
        "dor",
        "lr_pos",
        "lr_neg",
    }


def test_pooled_estimate_type(lymph_analysis):
    for value in lymph_analysis.pooled.values():
        assert isinstance(value, PooledEstimate)


def test_pooled_estimate_dict():
    est = PooledEstimate(0.5, 0.4, 0.6)
    assert est.as_dict() == {"estimate": 0.5, "lower": 0.4, "upper": 0.6}


def test_study_order_preserved(lymph_analysis, studies):
    assert [s.studlab for s in lymph_analysis.studies] == [s.studlab for s in studies]


# ---------------------------------------------------------------------------
# pooled estimates
# ---------------------------------------------------------------------------
def test_pooled_sensitivity_golden(lymph_analysis):
    assert lymph_analysis.pooled["sensitivity"].estimate == pytest.approx(0.8551214663477983, rel=1e-6)


def test_pooled_specificity_golden(lymph_analysis):
    assert lymph_analysis.pooled["specificity"].estimate == pytest.approx(0.8244398334652396, rel=1e-6)


def test_pooled_dor_golden(lymph_analysis):
    assert lymph_analysis.pooled["dor"].estimate == pytest.approx(27.717671911336378, rel=1e-6)


def test_pooled_lr_pos_golden(lymph_analysis):
    assert lymph_analysis.pooled["lr_pos"].estimate == pytest.approx(4.870817129115032, rel=1e-6)


def test_pooled_lr_neg_golden(lymph_analysis):
    assert lymph_analysis.pooled["lr_neg"].estimate == pytest.approx(0.17572966245851598, rel=1e-6)


@pytest.mark.parametrize("key", ["sensitivity", "specificity", "dor", "lr_pos", "lr_neg"])
def test_ci_ordering(lymph_analysis, key):
    est = lymph_analysis.pooled[key]
    assert est.lower < est.estimate < est.upper


def test_pooled_dor_equals_sens_spec_ratio(lymph_analysis):
    sens = lymph_analysis.pooled["sensitivity"].estimate
    spec = lymph_analysis.pooled["specificity"].estimate
    expected = (sens / (1.0 - sens)) * (spec / (1.0 - spec))
    assert lymph_analysis.pooled["dor"].estimate == pytest.approx(expected, rel=1e-9)


def test_pooled_lr_pos_equals_sens_over_one_minus_spec(lymph_analysis):
    sens = lymph_analysis.pooled["sensitivity"].estimate
    spec = lymph_analysis.pooled["specificity"].estimate
    assert lymph_analysis.pooled["lr_pos"].estimate == pytest.approx(sens / (1.0 - spec), rel=1e-9)


def test_pooled_lr_neg_equals_one_minus_sens_over_spec(lymph_analysis):
    sens = lymph_analysis.pooled["sensitivity"].estimate
    spec = lymph_analysis.pooled["specificity"].estimate
    assert lymph_analysis.pooled["lr_neg"].estimate == pytest.approx((1.0 - sens) / spec, rel=1e-9)


def test_lr_pos_upper_exceeds_lower(lymph_analysis):
    est = lymph_analysis.pooled["lr_pos"]
    assert est.upper > est.lower


# ---------------------------------------------------------------------------
# SROC
# ---------------------------------------------------------------------------
def test_auc_golden(lymph_analysis):
    assert lymph_analysis.auc == pytest.approx(0.9061148370650769, rel=1e-6)


def test_pauc_golden(lymph_analysis):
    assert lymph_analysis.pauc == pytest.approx(0.0683653357897938, rel=1e-6)


def test_pauc_standardised_golden(lymph_analysis):
    assert lymph_analysis.pauc_standardised == pytest.approx(0.6836533578979379, rel=1e-6)


def test_pauc_fpr_default(lymph_analysis):
    assert lymph_analysis.pauc_fpr == 0.1


def test_sroc_slope_property(lymph_analysis):
    assert lymph_analysis.sroc_slope == pytest.approx(-0.5683892974928155, rel=1e-6)


def test_sroc_intercept_property(lymph_analysis):
    assert lymph_analysis.sroc_intercept == pytest.approx(2.654488263737435, rel=1e-6)


def test_custom_pauc_fpr(studies):
    analysis = analyze(studies, pauc_fpr=0.2)
    assert analysis.pauc_fpr == 0.2


# ---------------------------------------------------------------------------
# heterogeneity
# ---------------------------------------------------------------------------
def test_tau2_positive(lymph_analysis):
    assert all(t > 0 for t in lymph_analysis.fit.tau2)


def test_rho_negative(lymph_analysis):
    # The classic lymph-node CT dataset exhibits the usual negative correlation.
    assert lymph_analysis.fit.rho < 0.0


def test_aic_less_than_bic(lymph_analysis):
    assert lymph_analysis.fit.aic < lymph_analysis.fit.bic


# ---------------------------------------------------------------------------
# dict / JSON export
# ---------------------------------------------------------------------------
def test_to_dict_keys(lymph_analysis):
    payload = lymph_analysis.to_dict()
    assert set(payload) >= {
        "n_studies",
        "method",
        "pooled",
        "heterogeneity",
        "model",
        "sroc",
        "deeks",
        "studies",
    }


def test_to_dict_n_studies(lymph_analysis):
    assert lymph_analysis.to_dict()["n_studies"] == 14


def test_to_dict_studies_length(lymph_analysis):
    assert len(lymph_analysis.to_dict()["studies"]) == 14


def test_to_dict_is_json_serialisable(lymph_analysis):
    text = json.dumps(lymph_analysis.to_dict(), allow_nan=False)
    assert json.loads(text)["n_studies"] == 14


def test_to_dict_study_fields(lymph_analysis):
    row = lymph_analysis.to_dict()["studies"][0]
    assert row["studlab"] == "Study01"
    assert row["tp"] == 86
    assert row["correction_applied"] is False


def test_to_dict_sroc_block(lymph_analysis):
    sroc = lymph_analysis.to_dict()["sroc"]
    assert sroc["auc"] == pytest.approx(lymph_analysis.auc)


def test_to_dict_deeks_block(lymph_analysis):
    deeks = lymph_analysis.to_dict()["deeks"]
    assert deeks["df"] == 12.0
    assert deeks["p"] == pytest.approx(lymph_analysis.deeks.p)


# ---------------------------------------------------------------------------
# options and validation
# ---------------------------------------------------------------------------
def test_reml_option(studies):
    analysis = analyze(studies, method="reml")
    assert analysis.method == "reml"


def test_ml_and_reml_differ(studies):
    ml = analyze(studies, method="ml")
    reml = analyze(studies, method="reml")
    assert ml.pooled["sensitivity"].estimate != pytest.approx(
        reml.pooled["sensitivity"].estimate
    )


def test_custom_cc(studies):
    analysis = analyze(studies, cc=1.0)
    assert analysis.cc == 1.0


def test_zero_dataset_corrected_flag(zero_analysis):
    assert any(s.correction_applied for s in zero_analysis.studies)


def test_zero_dataset_auc_sensible(zero_analysis):
    assert 0.5 < zero_analysis.auc <= 1.0


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1])
def test_alpha_validation(studies, alpha):
    with pytest.raises(ValueError, match="alpha"):
        analyze(studies, alpha=alpha)


@pytest.mark.parametrize("fpr", [0.0, -0.1, 1.1])
def test_pauc_fpr_validation(studies, fpr):
    with pytest.raises(ValueError, match="pauc_fpr"):
        analyze(studies, pauc_fpr=fpr)


def test_rejects_fewer_than_three():
    studies = [Study("A", 10, 2, 3, 20), Study("B", 12, 4, 5, 18)]
    with pytest.raises(ValueError, match="at least 3"):
        analyze(studies)


def test_data_error_is_value_error(studies):
    with pytest.raises(DataError):
        load_studies("/definitely/not/here.csv")


def test_alpha_changes_ci_width(studies):
    wide = analyze(studies, alpha=0.01)
    narrow = analyze(studies, alpha=0.20)
    width_wide = wide.pooled["sensitivity"].upper - wide.pooled["sensitivity"].lower
    width_narrow = narrow.pooled["sensitivity"].upper - narrow.pooled["sensitivity"].lower
    assert width_wide > width_narrow


def test_reproducible(studies):
    a = analyze(studies)
    b = analyze(studies)
    assert a.auc == b.auc
    assert a.fit == b.fit


def test_all_datasets_produce_valid_auc(data_dir):
    for path in sorted(data_dir.glob("*.csv")):
        analysis = analyze(load_studies(path))
        assert 0.0 < analysis.auc <= 1.0
