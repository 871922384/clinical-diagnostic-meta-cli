"""Emit Python estimates as ``key=value`` lines for ``tests/r_verify.R``.

This helper is intentionally tiny and has no third-party dependencies.  It is
invoked by the R verification script, which parses the output and compares the
Python fits against an independent base-R implementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_dta import analyze, load_studies  # noqa: E402


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: _py_estimates.py <csv> [ml|reml]", file=sys.stderr)
        return 2
    path = argv[0]
    method = argv[1] if len(argv) > 1 else "ml"

    analysis = analyze(load_studies(path), method=method)
    fit = analysis.fit
    pooled = analysis.pooled
    deeks = analysis.deeks

    values = {
        "n": analysis.k,
        "sens": pooled["sensitivity"].estimate,
        "sens_lo": pooled["sensitivity"].lower,
        "sens_hi": pooled["sensitivity"].upper,
        "spec": pooled["specificity"].estimate,
        "spec_lo": pooled["specificity"].lower,
        "spec_hi": pooled["specificity"].upper,
        "mu1": fit.mu[0],
        "mu2": fit.mu[1],
        "tau2_1": fit.tau2[0],
        "tau2_2": fit.tau2[1],
        "rho": fit.rho,
        "mean_v1": fit.mean_v[0],
        "mean_v2": fit.mean_v[1],
        "deeks_slope": deeks.slope,
        "deeks_se": deeks.se_slope,
        "deeks_t": deeks.t,
        "deeks_p": deeks.p,
    }
    for key, value in values.items():
        print(f"{key}={value:.17g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
