"""Deterministic, publication-grade SVG rendering.

Every numeric coordinate is snapped to six decimal places before it is
written, so a given analysis produces byte-identical SVG output on every
platform and Python version.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Iterable, Sequence

from .analysis import Analysis
from .sroc import confidence_region, prediction_region, sroc_curve

__all__ = ["SvgCanvas", "render_sroc", "render_forest", "nice_ticks", "snap"]

INK = "#1f2937"
MUTED = "#6b7280"
GRID = "#e5e7eb"
AXIS = "#9ca3af"
CURVE = "#1d4ed8"
CR_FILL = "#93c5fd"
PR_FILL = "#fca5a5"
POINT = "#b91c1c"
SENS = "#1d4ed8"
SPEC = "#047857"
POOLED = "#111827"
PANEL = "#f9fafb"


def snap(value: float) -> str:
    """Six-decimal coordinate snapping."""
    if not math.isfinite(value):
        raise ValueError("cannot render a non-finite coordinate")
    if abs(value) < 5e-7:
        value = 0.0
    return f"{value:.6f}"


def _label(value: float, digits: int = 2) -> str:
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _pct(value: float, digits: int = 1) -> str:
    return f"{100.0 * value:.{digits}f}%"


def nice_ticks(lo: float, hi: float, target: int = 6) -> list[float]:
    """Human-friendly tick positions covering ``[lo, hi]``."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo]
    span = hi - lo
    raw = span / max(target, 2)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    step = magnitude
    for multiple in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = multiple * magnitude
        if span / step <= target * 1.2:
            break
    start = math.ceil(lo / step - 1e-12) * step
    ticks: list[float] = []
    value = start
    while value <= hi + 1e-12 and len(ticks) < 100:
        ticks.append(round(value, 10))
        value += step
    return ticks


class SvgCanvas:
    """Tiny SVG writer with deterministic numeric formatting."""

    def __init__(self, width: float, height: float, title: str, desc: str = "") -> None:
        self.width = width
        self.height = height
        self._parts: list[str] = []
        self._parts.append(
            '<?xml version="1.0" encoding="UTF-8"?>'
        )
        self._parts.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{snap(width)}" '
            f'height="{snap(height)}" viewBox="0 0 {snap(width)} {snap(height)}" '
            f'role="img" aria-labelledby="t d">'
        )
        self._parts.append(f'<title id="t">{html.escape(title)}</title>')
        self._parts.append(f'<desc id="d">{html.escape(desc or title)}</desc>')
        self._parts.append(
            f'<rect x="0" y="0" width="{snap(width)}" height="{snap(height)}" fill="#ffffff"/>'
        )

    # -- primitives ---------------------------------------------------------
    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = INK,
        width: float = 1.0,
        dash: str | None = None,
        opacity: float | None = None,
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if opacity is not None:
            extra += f' stroke-opacity="{snap(opacity)}"'
        self._parts.append(
            f'<line x1="{snap(x1)}" y1="{snap(y1)}" x2="{snap(x2)}" y2="{snap(y2)}" '
            f'stroke="{stroke}" stroke-width="{snap(width)}"{extra}/>'
        )

    def rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        fill: str = "none",
        stroke: str = "none",
        stroke_width: float = 1.0,
        fill_opacity: float | None = None,
        dash: str | None = None,
        rx: float = 0.0,
    ) -> None:
        extra = ""
        if fill_opacity is not None:
            extra += f' fill-opacity="{snap(fill_opacity)}"'
        if dash:
            extra += f' stroke-dasharray="{dash}"'
        self._parts.append(
            f'<rect x="{snap(x)}" y="{snap(y)}" width="{snap(width)}" height="{snap(height)}" '
            f'rx="{snap(rx)}" fill="{fill}" stroke="{stroke}" stroke-width="{snap(stroke_width)}"{extra}/>'
        )

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str = POINT,
        stroke: str = "#ffffff",
        stroke_width: float = 1.0,
        fill_opacity: float | None = None,
    ) -> None:
        extra = f' fill-opacity="{snap(fill_opacity)}"' if fill_opacity is not None else ""
        self._parts.append(
            f'<circle cx="{snap(cx)}" cy="{snap(cy)}" r="{snap(r)}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{snap(stroke_width)}"{extra}/>'
        )

    def polyline(
        self,
        points: Iterable[tuple[float, float]],
        stroke: str = CURVE,
        width: float = 2.0,
        fill: str = "none",
        dash: str | None = None,
        opacity: float | None = None,
        close: bool = False,
    ) -> None:
        coords = " ".join(f"{snap(x)},{snap(y)}" for x, y in points)
        extra = ""
        if dash:
            extra += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            extra += f' fill-opacity="{snap(opacity)}"'
        tag = "polygon" if close else "polyline"
        self._parts.append(
            f'<{tag} points="{coords}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{snap(width)}"{extra}/>'
        )

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 12.0,
        fill: str = INK,
        anchor: str = "start",
        weight: str = "normal",
        family: str = "Helvetica, Arial, sans-serif",
        baseline: str | None = None,
        italic: bool = False,
    ) -> None:
        extra = ""
        if baseline:
            extra += f' dominant-baseline="{baseline}"'
        if italic:
            extra += ' font-style="italic"'
        self._parts.append(
            f'<text x="{snap(x)}" y="{snap(y)}" font-family="{family}" '
            f'font-size="{snap(size)}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{extra}>{html.escape(content)}</text>'
        )

    def rotate_text(
        self,
        x: float,
        y: float,
        angle: float,
        content: str,
        size: float = 12.0,
        fill: str = INK,
        anchor: str = "middle",
    ) -> None:
        self._parts.append(
            f'<text x="{snap(x)}" y="{snap(y)}" transform="rotate({snap(angle)} {snap(x)} {snap(y)})" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="{snap(size)}" '
            f'fill="{fill}" text-anchor="{anchor}">{html.escape(content)}</text>'
        )

    def to_string(self) -> str:
        return "\n".join(self._parts + ["</svg>", ""])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_string(), encoding="utf-8")


def _axis(
    canvas: SvgCanvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    xlabel: str,
    ylabel: str,
) -> None:
    """Draw a 0..1 unit square with ticks, grid and labels."""
    ticks = nice_ticks(0.0, 1.0, 6)
    for tick in ticks:
        px = x0 + (x1 - x0) * tick
        py = y1 - (y1 - y0) * tick
        canvas.line(px, y0, px, y1, stroke=GRID, width=1.0)
        canvas.line(x0, py, x1, py, stroke=GRID, width=1.0)
    canvas.rect(x0, y0, x1 - x0, y1 - y0, fill="none", stroke=AXIS, stroke_width=1.0)
    for tick in ticks:
        px = x0 + (x1 - x0) * tick
        py = y1 - (y1 - y0) * tick
        canvas.line(px, y1, px, y1 + 5.0, stroke=AXIS, width=1.0)
        canvas.line(x0 - 5.0, py, x0, py, stroke=AXIS, width=1.0)
        canvas.text(px, y1 + 19.0, _label(tick, 2), size=11.0, fill=MUTED, anchor="middle")
        canvas.text(x0 - 9.0, py + 3.5, _label(tick, 2), size=11.0, fill=MUTED, anchor="end")
    canvas.text((x0 + x1) / 2.0, y1 + 46.0, xlabel, size=13.0, fill=INK, anchor="middle")
    canvas.rotate_text(x0 - 52.0, (y0 + y1) / 2.0, -90.0, ylabel, size=13.0, fill=INK)


def render_sroc(analysis: Analysis, width: float = 760.0, height: float = 680.0) -> str:
    canvas = SvgCanvas(
        width,
        height,
        title="Summary ROC curve",
        desc=(
            f"SROC curve from a bivariate model of {analysis.k} studies with "
            f"95% confidence and prediction regions."
        ),
    )
    left, right, top, bottom = 96.0, 34.0, 96.0, 86.0
    x0, x1 = left, width - right
    y1, y0 = height - bottom, top

    def to_px(fpr: float, sens: float) -> tuple[float, float]:
        return (x0 + (x1 - x0) * fpr, y1 - (y1 - y0) * sens)

    canvas.text(left, 34.0, "Summary ROC curve", size=19.0, weight="bold")
    canvas.text(
        left,
        55.0,
        f"Reitsma bivariate model ({analysis.method.upper()}) - "
        f"{analysis.k} studies - AUC {analysis.auc:.3f}",
        size=12.5,
        fill=MUTED,
    )
    canvas.text(
        left,
        73.0,
        f"Pooled sensitivity {analysis.pooled['sensitivity'].estimate:.3f} "
        f"({analysis.pooled['sensitivity'].lower:.3f}-{analysis.pooled['sensitivity'].upper:.3f}); "
        f"specificity {analysis.pooled['specificity'].estimate:.3f} "
        f"({analysis.pooled['specificity'].lower:.3f}-{analysis.pooled['specificity'].upper:.3f})",
        size=12.0,
        fill=MUTED,
    )

    _axis(
        canvas,
        x0,
        y0,
        x1,
        y1,
        "False positive rate (1 - specificity)",
        "Sensitivity",
    )

    # Chance diagonal.
    canvas.line(*to_px(0.0, 0.0), *to_px(1.0, 1.0), stroke=AXIS, width=1.0, dash="4 4")

    # Prediction region first, then confidence region, so the CR sits on top.
    pr = prediction_region(analysis.fit)
    canvas.polyline(
        [to_px(f, s) for f, s in pr],
        stroke=PR_FILL,
        width=1.2,
        fill=PR_FILL,
        opacity=0.22,
        close=True,
    )
    cr = confidence_region(analysis.fit)
    canvas.polyline(
        [to_px(f, s) for f, s in cr],
        stroke=CR_FILL,
        width=1.2,
        fill=CR_FILL,
        opacity=0.35,
        close=True,
    )

    curve = sroc_curve(analysis.fit, n=241)
    canvas.polyline([to_px(f, s) for f, s in curve], stroke=CURVE, width=2.6)

    max_ess = max((s.ess for s in analysis.studies), default=1.0)
    for study in analysis.studies:
        px, py = to_px(study.fpr, study.sens)
        radius = 3.0 + 5.0 * math.sqrt(study.ess / max_ess) if max_ess > 0 else 3.0
        canvas.circle(px, py, radius, fill=POINT, stroke="#ffffff", stroke_width=1.2)

    # Legend.
    legend_x = x0 + 14.0
    legend_y = y1 - 104.0
    canvas.rect(legend_x, legend_y, 236.0, 92.0, fill="#ffffff", stroke=GRID, stroke_width=1.0, rx=4.0)
    entries = [
        (CURVE, "SROC curve", "none"),
        (CR_FILL, "95% confidence region", CR_FILL),
        (PR_FILL, "95% prediction region", PR_FILL),
        (POINT, "Study (area proportional to ESS)", "none"),
    ]
    for index, (color, label, fill) in enumerate(entries):
        cy = legend_y + 18.0 + 21.0 * index
        if label.startswith("Study"):
            canvas.circle(legend_x + 14.0, cy - 4.0, 4.0, fill=POINT, stroke="#ffffff", stroke_width=1.0)
        else:
            canvas.rect(
                legend_x + 6.0,
                cy - 10.0,
                16.0,
                11.0,
                fill=fill if fill != "none" else "none",
                stroke=color,
                stroke_width=1.6,
                fill_opacity=0.35 if fill != "none" else None,
            )
        canvas.text(legend_x + 30.0, cy, label, size=11.0, fill=INK)

    canvas.text(
        width - right,
        height - 16.0,
        f"partial AUC (FPR <= {analysis.pauc_fpr:g}) = {analysis.pauc:.3f}",
        size=11.0,
        fill=MUTED,
        anchor="end",
    )
    return canvas.to_string()


def render_forest(analysis: Analysis) -> str:
    studies = analysis.studies
    k = len(studies)
    row_h = 28.0
    top = 128.0
    width = 1000.0
    height = top + row_h * (k + 2) + 64.0

    canvas = SvgCanvas(
        width,
        height,
        title="Paired sensitivity and specificity forest plot",
        desc=f"Paired forest plot for {k} studies with pooled bivariate estimates.",
    )
    canvas.text(28.0, 34.0, "Paired sensitivity / specificity forest plot", size=19.0, weight="bold")
    canvas.text(
        28.0,
        55.0,
        f"Reitsma bivariate model ({analysis.method.upper()}) - {k} studies - "
        f"point estimates with 95% confidence intervals",
        size=12.0,
        fill=MUTED,
    )

    label_x = 24.0
    panel1_x = 250.0
    panel_w = 250.0
    value1_x = panel1_x + panel_w + 12.0
    panel2_x = value1_x + 128.0
    value2_x = panel2_x + panel_w + 12.0

    def panel_x(panel_left: float, value: float) -> float:
        return panel_left + panel_w * value

    # Header.
    header_y = top - 30.0
    canvas.text(label_x, header_y, "Study", size=12.0, weight="bold", fill=MUTED)
    canvas.text(panel1_x, header_y, "Sensitivity", size=12.0, weight="bold", fill=SENS)
    canvas.text(panel2_x, header_y, "Specificity", size=12.0, weight="bold", fill=SPEC)

    # Axes.
    for panel_left in (panel1_x, panel2_x):
        canvas.line(panel_left, top - 10.0, panel_left + panel_w, top - 10.0, stroke=AXIS, width=1.0)
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            px = panel_x(panel_left, tick)
            canvas.line(px, top - 16.0, px, top - 10.0, stroke=AXIS, width=1.0)
            canvas.text(px, top - 22.0, _label(tick, 2), size=10.0, fill=MUTED, anchor="middle")

    max_ess = max((s.ess for s in studies), default=1.0)

    def row_y(index: int) -> float:
        return top + row_h * index + 12.0

    for index, study in enumerate(studies):
        y = row_y(index)
        if index % 2 == 0:
            canvas.rect(16.0, y - 12.0, width - 32.0, row_h, fill=PANEL)
        canvas.text(label_x, y + 4.0, study.studlab, size=11.5, fill=INK)
        weight = math.sqrt(study.ess / max_ess) if max_ess > 0 else 0.0
        half = 2.0 + 4.0 * weight

        for panel_left, value, lo, hi, color, vx in (
            (panel1_x, study.sens, study.sens_lo, study.sens_hi, SENS, value1_x),
            (panel2_x, study.spec, study.spec_lo, study.spec_hi, SPEC, value2_x),
        ):
            canvas.line(panel_x(panel_left, lo), y, panel_x(panel_left, hi), y, stroke=color, width=1.3)
            for edge in (lo, hi):
                canvas.line(
                    panel_x(panel_left, edge), y - 4.0, panel_x(panel_left, edge), y + 4.0,
                    stroke=color, width=1.3,
                )
            canvas.rect(
                panel_x(panel_left, value) - half,
                y - half,
                2.0 * half,
                2.0 * half,
                fill=color,
                stroke="#ffffff",
                stroke_width=0.8,
            )
            canvas.text(vx, y + 4.0, f"{value:.2f} ({lo:.2f}-{hi:.2f})", size=10.5, fill=INK)

    pooled_y = row_y(k + 1)
    canvas.line(16.0, pooled_y - 16.0, width - 16.0, pooled_y - 16.0, stroke=AXIS, width=1.0)
    canvas.text(label_x, pooled_y + 4.0, "Pooled (bivariate)", size=11.5, weight="bold", fill=POOLED)

    for key, panel_left, color, vx in (
        ("sensitivity", panel1_x, SENS, value1_x),
        ("specificity", panel2_x, SPEC, value2_x),
    ):
        est = analysis.pooled[key]
        lo_px = panel_x(panel_left, est.lower)
        hi_px = panel_x(panel_left, est.upper)
        mid_px = panel_x(panel_left, est.estimate)
        canvas.polyline(
            [(lo_px, pooled_y), (mid_px, pooled_y - 8.0), (hi_px, pooled_y), (mid_px, pooled_y + 8.0)],
            stroke=POOLED,
            width=1.2,
            fill=POOLED,
            opacity=0.85,
            close=True,
        )
        canvas.text(
            vx,
            pooled_y + 4.0,
            f"{est.estimate:.2f} ({est.lower:.2f}-{est.upper:.2f})",
            size=10.5,
            weight="bold",
            fill=POOLED,
        )

    canvas.text(
        28.0,
        height - 24.0,
        "Squares are sized by the square root of each study's effective sample size; "
        "diamonds are pooled estimates.",
        size=10.5,
        fill=MUTED,
    )
    return canvas.to_string()


def write_svg(content: str, path: str | Path) -> None:
    Path(path).write_text(content, encoding="utf-8")
