"""Human-readable reports, PRISMA-DTA methods text and JSON export."""

from __future__ import annotations

import json
from typing import Iterable

from .analysis import Analysis

__all__ = ["format_report", "prisma_paragraph", "to_json", "format_p_value"]


def format_p_value(p: float) -> str:
    if p != p:  # NaN
        return "NA"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def _ci(estimate: float, lower: float, upper: float, digits: int = 3) -> str:
    return f"{estimate:.{digits}f} ({lower:.{digits}f}-{upper:.{digits}f})"


def _table(rows: Iterable[tuple[str, ...]], widths: list[int]) -> list[str]:
    lines = []
    for row in rows:
        cells = []
        for value, width in zip(row, widths):
            if len(value) > width:
                value = value[: max(width - 1, 0)] + "\u2026"
            cells.append(value.ljust(width))
        lines.append("  ".join(cells).rstrip())
    return lines


def format_report(analysis: Analysis) -> str:
    out: list[str] = []
    out.append("Diagnostic Test Accuracy Bivariate Meta-Analysis")
    out.append("=" * 48)
    out.append(
        f"Studies: {analysis.k}    Model: {analysis.method.upper()}    "
        f"Continuity correction: {analysis.cc:g}    Alpha: {analysis.alpha:g}"
    )
    corrected = [s.studlab for s in analysis.studies if s.correction_applied]
    if corrected:
        out.append(f"Continuity correction applied to {len(corrected)} study/studies: {', '.join(corrected)}")
    out.append("")

    out.append("Per-study estimates")
    out.append("-" * 18)
    header = (
        "Study", "TP", "FP", "FN", "TN",
        "Sensitivity (95% CI)", "Specificity (95% CI)",
        "DOR (95% CI)", "LR+", "LR-",
    )
    widths = [22, 4, 4, 4, 4, 22, 22, 24, 8, 8]
    rows = [header]
    for s in analysis.studies:
        rows.append(
            (
                s.studlab,
                str(int(s.tp)),
                str(int(s.fp)),
                str(int(s.fn)),
                str(int(s.tn)),
                _ci(s.sens, s.sens_lo, s.sens_hi),
                _ci(s.spec, s.spec_lo, s.spec_hi),
                f"{s.dor:.2f} ({s.dor_lo:.2f}-{s.dor_hi:.2f})",
                f"{s.lr_pos:.2f}",
                f"{s.lr_neg:.2f}",
            )
        )
    out.extend(_table(rows, widths))
    out.append("")

    out.append("Pooled estimates (Reitsma bivariate random-effects model)")
    out.append("-" * 58)
    pooled_rows = [
        ("Sensitivity", _ci(analysis.pooled["sensitivity"].estimate,
                            analysis.pooled["sensitivity"].lower,
                            analysis.pooled["sensitivity"].upper)),
        ("Specificity", _ci(analysis.pooled["specificity"].estimate,
                            analysis.pooled["specificity"].lower,
                            analysis.pooled["specificity"].upper)),
        ("Diagnostic odds ratio", f"{analysis.pooled['dor'].estimate:.3f} "
                                  f"({analysis.pooled['dor'].lower:.3f}-"
                                  f"{analysis.pooled['dor'].upper:.3f})"),
        ("Positive likelihood ratio", f"{analysis.pooled['lr_pos'].estimate:.3f} "
                                      f"({analysis.pooled['lr_pos'].lower:.3f}-"
                                      f"{analysis.pooled['lr_pos'].upper:.3f})"),
        ("Negative likelihood ratio", f"{analysis.pooled['lr_neg'].estimate:.3f} "
                                      f"({analysis.pooled['lr_neg'].lower:.3f}-"
                                      f"{analysis.pooled['lr_neg'].upper:.3f})"),
    ]
    out.extend(_table(pooled_rows, [28, 30]))
    out.append("")

    fit = analysis.fit
    out.append("Heterogeneity")
    out.append("-" * 13)
    out.append(f"tau^2 (sensitivity) = {fit.tau2[0]:.4f}    I^2 = {fit.i2[0]:.3f}")
    out.append(f"tau^2 (specificity) = {fit.tau2[1]:.4f}    I^2 = {fit.i2[1]:.3f}")
    out.append(f"Between-study correlation rho = {fit.rho:.4f}")
    out.append(
        f"Log-likelihood = {fit.loglik:.4f}    AIC = {fit.aic:.4f}    BIC = {fit.bic:.4f}"
    )
    out.append("")

    out.append("Summary ROC")
    out.append("-" * 11)
    out.append(f"AUC = {analysis.auc:.4f}")
    out.append(
        f"Partial AUC (FPR <= {analysis.pauc_fpr:g}) = {analysis.pauc:.4f} "
        f"(standardised {analysis.pauc_standardised:.4f})"
    )
    out.append(f"SROC slope = {analysis.sroc_slope:.4f}    intercept = {analysis.sroc_intercept:.4f}")
    out.append("")

    deeks = analysis.deeks
    out.append("Deeks' funnel plot asymmetry test")
    out.append("-" * 34)
    out.append(
        f"Slope = {deeks.slope:.4f} (SE {deeks.se_slope:.4f})    "
        f"t = {deeks.t:.4f}    df = {deeks.df:g}    p = {format_p_value(deeks.p)}"
    )
    if deeks.significant:
        out.append("Result: evidence of funnel-plot asymmetry at the 5% level.")
    else:
        out.append("Result: no evidence of funnel-plot asymmetry at the 5% level.")
    out.append("")
    return "\n".join(out)


def prisma_paragraph(analysis: Analysis) -> str:
    """A copy-ready PRISMA-DTA methods/results paragraph."""
    fit = analysis.fit
    sens = analysis.pooled["sensitivity"]
    spec = analysis.pooled["specificity"]
    dor = analysis.pooled["dor"]
    lr_pos = analysis.pooled["lr_pos"]
    lr_neg = analysis.pooled["lr_neg"]
    deeks = analysis.deeks

    method_name = "maximum likelihood" if analysis.method == "ml" else "restricted maximum likelihood"
    corrected = sum(1 for s in analysis.studies if s.correction_applied)
    cc_text = ""
    if corrected:
        cc_text = (
            f" A continuity correction of {analysis.cc:g} was added to all four cells of "
            f"{corrected} stud{'y' if corrected == 1 else 'ies'} with a zero cell."
        )

    significance = (
        "indicated evidence of small-study effects"
        if deeks.significant
        else "did not indicate evidence of small-study effects"
    )

    return (
        f"We fitted a bivariate random-effects model (Reitsma et al., 2005) to the "
        f"logit-transformed sensitivity and specificity of {analysis.k} studies using "
        f"{method_name}, estimating study-level sampling variance and a between-study "
        f"variance-covariance matrix with tau^2 = {fit.tau2[0]:.4f} for logit(sensitivity), "
        f"tau^2 = {fit.tau2[1]:.4f} for logit(specificity), and correlation "
        f"rho = {fit.rho:.4f}.{cc_text} Pooled sensitivity was {sens.estimate:.3f} "
        f"(95% CI {sens.lower:.3f} to {sens.upper:.3f}) and pooled specificity was "
        f"{spec.estimate:.3f} (95% CI {spec.lower:.3f} to {spec.upper:.3f}). The summary "
        f"diagnostic odds ratio was {dor.estimate:.3f} (95% CI {dor.lower:.3f} to "
        f"{dor.upper:.3f}), with a positive likelihood ratio of {lr_pos.estimate:.3f} "
        f"(95% CI {lr_pos.lower:.3f} to {lr_pos.upper:.3f}) and a negative likelihood "
        f"ratio of {lr_neg.estimate:.3f} (95% CI {lr_neg.lower:.3f} to "
        f"{lr_neg.upper:.3f}). The summary ROC curve had an area under the curve of "
        f"{analysis.auc:.3f}; the partial AUC restricted to false-positive rates of "
        f"{analysis.pauc_fpr:g} or less was {analysis.pauc:.3f}. Deeks' funnel plot "
        f"asymmetry test (slope = {deeks.slope:.3f}, t = {deeks.t:.3f}, df = "
        f"{deeks.df:g}, p = {format_p_value(deeks.p)}) {significance}."
    )


def to_json(analysis: Analysis, indent: int = 2) -> str:
    payload = analysis.to_dict()
    payload["software"] = {
        "name": "clinical-dta",
        "version": "1.0.0",
        "model": "Reitsma bivariate random-effects",
    }
    payload["prisma_dta"] = prisma_paragraph(analysis)
    return json.dumps(payload, indent=indent, ensure_ascii=False, allow_nan=False)
