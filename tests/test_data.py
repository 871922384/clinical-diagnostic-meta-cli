"""Tests for parsing and validation of 2x2 study tables."""

from __future__ import annotations

import pytest

from clinical_dta.data import (
    REQUIRED_COLUMNS,
    DataError,
    Study,
    load_studies,
    parse_studies,
)

BASE_CSV = (
    "studlab,tp,fp,fn,tn\n"
    "A,10,2,3,20\n"
    "B,12,4,5,18\n"
    "C,8,1,2,25\n"
)


# ---------------------------------------------------------------------------
# Study dataclass
# ---------------------------------------------------------------------------
def test_study_derived_totals():
    study = Study("A", 10, 2, 3, 20)
    assert study.diseased == 13
    assert study.healthy == 22
    assert study.total == 35


def test_study_has_zero_cell_true():
    assert Study("A", 0, 2, 3, 20).has_zero_cell is True


def test_study_has_zero_cell_false():
    assert Study("A", 10, 2, 3, 20).has_zero_cell is False


def test_study_is_frozen():
    study = Study("A", 1, 1, 1, 1)
    with pytest.raises(AttributeError):
        study.tp = 5  # type: ignore[misc]


def test_required_columns_constant():
    assert REQUIRED_COLUMNS == ("studlab", "tp", "fp", "fn", "tn")


# ---------------------------------------------------------------------------
# happy path
# ---------------------------------------------------------------------------
def test_parse_basic():
    studies = parse_studies(BASE_CSV)
    assert len(studies) == 3
    assert studies[0] == Study("A", 10, 2, 3, 20)
    assert studies[2].studlab == "C"


def test_parse_returns_floats():
    studies = parse_studies(BASE_CSV)
    assert isinstance(studies[0].tp, float)


def test_parse_semicolon_delimiter():
    text = "studlab;tp;fp;fn;tn\nA;10;2;3;20\nB;1;2;3;4\nC;5;6;7;8\n"
    studies = parse_studies(text)
    assert studies[0].tp == 10


def test_parse_tab_delimiter():
    text = "studlab\ttp\tfp\tfn\ttn\nA\t10\t2\t3\t20\nB\t1\t2\t3\t4\nC\t5\t6\t7\t8\n"
    studies = parse_studies(text)
    assert studies[1].fp == 2


def test_parse_explicit_delimiter():
    text = "studlab|tp|fp|fn|tn\nA|10|2|3|20\nB|1|2|3|4\nC|5|6|7|8\n"
    studies = parse_studies(text, delimiter="|")
    assert studies[0].tn == 20


def test_parse_strips_bom_and_whitespace():
    text = "\ufeffstudlab,tp,fp,fn,tn\r\n A , 10 ,2,3,20\r\nB,1,2,3,4\nC,5,6,7,8\n"
    studies = parse_studies(text)
    assert studies[0].studlab == "A"
    assert studies[0].tp == 10


def test_parse_skips_blank_rows():
    text = BASE_CSV + "\n\n"
    assert len(parse_studies(text)) == 3


def test_parse_ignores_extra_columns():
    text = "studlab,tp,fp,fn,tn,country\nA,10,2,3,20,US\nB,1,2,3,4,UK\nC,5,6,7,8,DE\n"
    assert len(parse_studies(text)) == 3


def test_parse_min_studies_override():
    text = "studlab,tp,fp,fn,tn\nA,10,2,3,20\nB,1,2,3,4\n"
    assert len(parse_studies(text, min_studies=2)) == 2


def test_parse_accepts_numeric_strings_with_spaces():
    text = "studlab,tp,fp,fn,tn\nA, 10 , 2 , 3 , 20 \nB,1,2,3,4\nC,5,6,7,8\n"
    assert parse_studies(text)[0].tp == 10


# ---------------------------------------------------------------------------
# failure modes
# ---------------------------------------------------------------------------
def test_parse_missing_column():
    with pytest.raises(DataError, match="missing required column"):
        parse_studies("studlab,tp,fp,fn\nA,1,2,3\n")


def test_parse_missing_header():
    with pytest.raises(DataError, match="no header"):
        parse_studies("")


def test_parse_duplicate_label():
    text = "studlab,tp,fp,fn,tn\nA,1,2,3,4\nA,5,6,7,8\nB,1,2,3,4\n"
    with pytest.raises(DataError, match="duplicate study label"):
        parse_studies(text)


def test_parse_empty_label():
    text = "studlab,tp,fp,fn,tn\n,1,2,3,4\nB,1,2,3,4\nC,5,6,7,8\n"
    with pytest.raises(DataError, match="empty study label"):
        parse_studies(text)


@pytest.mark.parametrize(
    "row,message",
    [
        ("A,,2,3,4", "empty value"),
        ("A,abc,2,3,4", "non-numeric"),
        ("A,-1,2,3,4", "negative count"),
        ("A,1.5,2,3,4", "must be an integer"),
        ("A,1,2,3,nan", "non-finite"),
        ("A,1,2,3,inf", "non-finite"),
    ],
)
def test_parse_bad_count(row, message):
    text = f"studlab,tp,fp,fn,tn\n{row}\nB,1,2,3,4\nC,5,6,7,8\n"
    with pytest.raises(DataError, match=message):
        parse_studies(text)


def test_parse_no_diseased_participants():
    text = "studlab,tp,fp,fn,tn\nA,0,2,0,20\nB,1,2,3,4\nC,5,6,7,8\n"
    with pytest.raises(DataError, match="no diseased participants"):
        parse_studies(text)


def test_parse_no_healthy_participants():
    text = "studlab,tp,fp,fn,tn\nA,5,0,2,0\nB,1,2,3,4\nC,5,6,7,8\n"
    with pytest.raises(DataError, match="no non-diseased participants"):
        parse_studies(text)


def test_parse_too_few_studies():
    text = "studlab,tp,fp,fn,tn\nA,10,2,3,20\nB,1,2,3,4\n"
    with pytest.raises(DataError, match="at least 3 studies"):
        parse_studies(text)


def test_parse_zero_studies():
    with pytest.raises(DataError, match="at least 3 studies"):
        parse_studies("studlab,tp,fp,fn,tn\n")


# ---------------------------------------------------------------------------
# file loading
# ---------------------------------------------------------------------------
def test_load_studies_example(data_dir):
    studies = load_studies(data_dir / "lymph_node_ct.csv")
    assert len(studies) == 14


def test_load_studies_missing_file(tmp_path):
    with pytest.raises(DataError, match="cannot read"):
        load_studies(tmp_path / "nope.csv")


def test_load_studies_utf8_bom(tmp_path, data_dir):
    target = tmp_path / "bom.csv"
    target.write_text(
        "\ufeffstudlab,tp,fp,fn,tn\nA,1,2,3,4\nB,5,6,7,8\nC,9,10,11,12\n",
        encoding="utf-8",
    )
    studies = load_studies(target)
    assert studies[0].studlab == "A"


def test_load_studies_accepts_str_path(data_dir):
    studies = load_studies(str(data_dir / "small.csv"))
    assert len(studies) == 4


def test_all_bundled_datasets_parse(data_dir):
    for path in sorted(data_dir.glob("*.csv")):
        assert len(load_studies(path)) >= 3


def test_data_error_is_value_error():
    assert issubclass(DataError, ValueError)
