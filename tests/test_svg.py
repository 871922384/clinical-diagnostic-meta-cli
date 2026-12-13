"""Tests for deterministic SVG rendering."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import pytest

from clinical_dta.svg import (
    SvgCanvas,
    nice_ticks,
    render_forest,
    render_sroc,
    snap,
    write_svg,
)

SVG_NS = "{http://www.w3.org/2000/svg}"


# ---------------------------------------------------------------------------
# snap
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value,expected",
    [
        (0.0, "0.000000"),
        (1.0, "1.000000"),
        (1.23456789, "1.234568"),
        (-2.5, "-2.500000"),
        (1e-9, "0.000000"),
        (123.4567894, "123.456789"),
    ],
)
def test_snap_format(value, expected):
    assert snap(value) == expected


def test_snap_rejects_nan():
    with pytest.raises(ValueError):
        snap(math.nan)


def test_snap_rejects_inf():
    with pytest.raises(ValueError):
        snap(math.inf)


# ---------------------------------------------------------------------------
# nice_ticks
# ---------------------------------------------------------------------------
def test_nice_ticks_cover_range():
    ticks = nice_ticks(0.0, 1.0, 5)
    assert ticks[0] >= 0.0
    assert ticks[-1] <= 1.0 + 1e-12
    assert len(ticks) >= 2


def test_nice_ticks_have_uniform_spacing():
    ticks = nice_ticks(0.0, 1.0, 6)
    diffs = [b - a for a, b in zip(ticks, ticks[1:])]
    assert all(abs(d - diffs[0]) < 1e-9 for d in diffs)


def test_nice_ticks_degenerate_range():
    assert nice_ticks(1.0, 1.0) == [1.0]


def test_nice_ticks_large_range():
    ticks = nice_ticks(0.0, 1000.0, 5)
    assert len(ticks) >= 3
    assert max(ticks) <= 1000.0


# ---------------------------------------------------------------------------
# canvas primitives
# ---------------------------------------------------------------------------
def test_canvas_header():
    canvas = SvgCanvas(100.0, 50.0, "T", "D")
    text = canvas.to_string()
    assert text.startswith("<?xml")
    assert 'width="100.000000"' in text
    assert 'height="50.000000"' in text
    assert "<title" in text
    assert "<desc" in text


def test_canvas_escapes_text():
    canvas = SvgCanvas(10.0, 10.0, "a & b", "x < y")
    text = canvas.to_string()
    assert "a &amp; b" in text
    assert "x &lt; y" in text


def test_canvas_line():
    canvas = SvgCanvas(10.0, 10.0, "T")
    canvas.line(0.0, 0.0, 1.0, 1.0)
    assert "<line" in canvas.to_string()


def test_canvas_circle():
    canvas = SvgCanvas(10.0, 10.0, "T")
    canvas.circle(5.0, 5.0, 2.0)
    assert "<circle" in canvas.to_string()


def test_canvas_rect_opacity_and_dash():
    canvas = SvgCanvas(10.0, 10.0, "T")
    canvas.rect(0.0, 0.0, 5.0, 5.0, fill="#fff", fill_opacity=0.5, dash="2 2")
    text = canvas.to_string()
    assert 'fill-opacity="0.500000"' in text
    assert 'stroke-dasharray="2 2"' in text


def test_canvas_polygon_close():
    canvas = SvgCanvas(10.0, 10.0, "T")
    canvas.polyline([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)], close=True)
    assert "<polygon" in canvas.to_string()


def test_canvas_rotate_text():
    canvas = SvgCanvas(10.0, 10.0, "T")
    canvas.rotate_text(5.0, 5.0, -90.0, "label")
    assert "rotate(-90" in canvas.to_string()


# ---------------------------------------------------------------------------
# SROC figure
# ---------------------------------------------------------------------------
def test_sroc_is_valid_xml(lymph_analysis):
    root = ET.fromstring(render_sroc(lymph_analysis))
    assert root.tag == f"{SVG_NS}svg"


def test_sroc_has_title(lymph_analysis):
    text = render_sroc(lymph_analysis)
    assert "Summary ROC curve" in text


def test_sroc_has_curve_polyline(lymph_analysis):
    root = ET.fromstring(render_sroc(lymph_analysis))
    polylines = root.findall(f".//{SVG_NS}polyline")
    assert len(polylines) >= 1


def test_sroc_has_two_regions(lymph_analysis):
    root = ET.fromstring(render_sroc(lymph_analysis))
    polygons = root.findall(f".//{SVG_NS}polygon")
    assert len(polygons) >= 2


def test_sroc_has_study_markers(lymph_analysis):
    root = ET.fromstring(render_sroc(lymph_analysis))
    circles = root.findall(f".//{SVG_NS}circle")
    assert len(circles) >= 14


def test_sroc_reports_auc(lymph_analysis):
    text = render_sroc(lymph_analysis)
    assert f"{lymph_analysis.auc:.3f}" in text


def test_sroc_deterministic(lymph_analysis):
    assert render_sroc(lymph_analysis) == render_sroc(lymph_analysis)


def test_sroc_no_non_finite_coordinates(lymph_analysis):
    text = render_sroc(lymph_analysis)
    assert "nan" not in text.lower()
    assert "inf" not in text.lower()


def test_sroc_respects_dimensions(lymph_analysis):
    text = render_sroc(lymph_analysis, width=500.0, height=400.0)
    assert 'width="500.000000"' in text
    assert 'height="400.000000"' in text


# ---------------------------------------------------------------------------
# forest figure
# ---------------------------------------------------------------------------
def test_forest_is_valid_xml(lymph_analysis):
    root = ET.fromstring(render_forest(lymph_analysis))
    assert root.tag == f"{SVG_NS}svg"


def test_forest_lists_every_study(lymph_analysis):
    text = render_forest(lymph_analysis)
    for study in lymph_analysis.studies:
        assert study.studlab in text


def test_forest_has_pooled_row(lymph_analysis):
    assert "Pooled (bivariate)" in render_forest(lymph_analysis)


def test_forest_has_diamonds(lymph_analysis):
    root = ET.fromstring(render_forest(lymph_analysis))
    polygons = root.findall(f".//{SVG_NS}polygon")
    assert len(polygons) >= 2


def test_forest_deterministic(lymph_analysis):
    assert render_forest(lymph_analysis) == render_forest(lymph_analysis)


def test_forest_height_scales_with_k(lymph_analysis):
    root = ET.fromstring(render_forest(lymph_analysis))
    height = float(root.get("height"))
    assert height > 100.0


def test_forest_sensitivity_and_specificity_headers(lymph_analysis):
    text = render_forest(lymph_analysis)
    assert "Sensitivity" in text
    assert "Specificity" in text


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------
def test_write_svg(tmp_path):
    path = tmp_path / "out.svg"
    write_svg("<svg/>", path)
    assert path.read_text(encoding="utf-8") == "<svg/>"


def test_canvas_save(tmp_path):
    path = tmp_path / "canvas.svg"
    SvgCanvas(4.0, 4.0, "T").save(path)
    assert path.exists()
