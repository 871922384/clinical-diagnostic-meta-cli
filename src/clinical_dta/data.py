"""Loading and validation of 2x2 diagnostic accuracy study tables."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

__all__ = ["Study", "load_studies", "parse_studies", "DataError", "REQUIRED_COLUMNS"]

REQUIRED_COLUMNS = ("studlab", "tp", "fp", "fn", "tn")


class DataError(ValueError):
    """Raised when the input table is malformed or unusable."""


@dataclass(frozen=True)
class Study:
    """One 2x2 table: true/false positives and negatives."""

    studlab: str
    tp: float
    fp: float
    fn: float
    tn: float

    @property
    def diseased(self) -> float:
        return self.tp + self.fn

    @property
    def healthy(self) -> float:
        return self.fp + self.tn

    @property
    def total(self) -> float:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def has_zero_cell(self) -> bool:
        return min(self.tp, self.fp, self.fn, self.tn) <= 0.0


def _parse_count(value: str, column: str, row: int) -> float:
    text = (value or "").strip()
    if text == "":
        raise DataError(f"row {row}: empty value in column '{column}'")
    try:
        number = float(text)
    except ValueError as exc:  # pragma: no cover - defensive
        raise DataError(f"row {row}: non-numeric value {text!r} in column '{column}'") from exc
    if not math.isfinite(number):
        raise DataError(f"row {row}: non-finite value in column '{column}'")
    if number < 0.0:
        raise DataError(f"row {row}: negative count in column '{column}'")
    if abs(number - round(number)) > 1e-9:
        raise DataError(f"row {row}: count in column '{column}' must be an integer")
    return float(round(number))


def _detect_delimiter(text: str) -> str:
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        return dialect.delimiter
    except csv.Error:
        return ","


def parse_studies(
    text: str,
    delimiter: str | None = None,
    min_studies: int = 3,
) -> list[Study]:
    """Parse a CSV/TSV string with columns ``studlab, tp, fp, fn, tn``."""
    text = text.lstrip("\ufeff")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if reader.fieldnames is None:
        raise DataError("input table has no header row")
    fieldnames = [name.strip().lstrip("\ufeff") for name in reader.fieldnames]
    reader.fieldnames = fieldnames
    missing = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
    if missing:
        raise DataError(
            "missing required column(s): " + ", ".join(missing)
            + "; expected " + ", ".join(REQUIRED_COLUMNS)
        )

    studies: list[Study] = []
    seen: dict[str, int] = {}
    for index, row in enumerate(reader, start=2):
        label = (row.get("studlab") or "").strip()
        if not label and all((row.get(name) or "").strip() == "" for name in REQUIRED_COLUMNS[1:]):
            continue  # blank line
        if not label:
            raise DataError(f"row {index}: empty study label")
        if label in seen:
            raise DataError(
                f"row {index}: duplicate study label {label!r} (first seen on row {seen[label]})"
            )
        seen[label] = index
        tp = _parse_count(row.get("tp", ""), "tp", index)
        fp = _parse_count(row.get("fp", ""), "fp", index)
        fn = _parse_count(row.get("fn", ""), "fn", index)
        tn = _parse_count(row.get("tn", ""), "tn", index)
        if tp + fn <= 0.0:
            raise DataError(f"row {index}: study {label!r} has no diseased participants (tp+fn=0)")
        if fp + tn <= 0.0:
            raise DataError(f"row {index}: study {label!r} has no non-diseased participants (fp+tn=0)")
        studies.append(Study(label, tp, fp, fn, tn))

    if len(studies) < min_studies:
        raise DataError(
            f"at least {min_studies} studies are required, found {len(studies)}"
        )
    return studies


def load_studies(path: str | Path, delimiter: str | None = None, min_studies: int = 3) -> list[Study]:
    """Load studies from a file on disk."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise DataError(f"cannot read {file_path}: {exc}") from exc
    return parse_studies(text, delimiter=delimiter, min_studies=min_studies)


def studies_to_rows(studies: Sequence[Study]) -> Iterable[dict[str, object]]:
    for study in studies:
        yield {
            "studlab": study.studlab,
            "tp": int(study.tp),
            "fp": int(study.fp),
            "fn": int(study.fn),
            "tn": int(study.tn),
        }
