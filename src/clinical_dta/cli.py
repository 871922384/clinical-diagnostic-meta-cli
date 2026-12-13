"""Command line interface for clinical-dta."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .analysis import analyze
from .data import DataError, load_studies
from .report import format_report, prisma_paragraph, to_json
from .svg import render_forest, render_sroc

__all__ = ["main", "build_parser"]

PROG = "clinical-dta"
DESCRIPTION = (
    "Diagnostic test accuracy bivariate meta-analysis: Reitsma random-effects "
    "model, SROC curve, Deeks' funnel plot asymmetry test, and deterministic "
    "publication-grade SVG figures."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description=DESCRIPTION)
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser(
        "analyze",
        help="fit the bivariate model to a 2x2 study table",
        description="Fit the bivariate model and report pooled accuracy, SROC and Deeks' test.",
    )
    run.add_argument("input", help="CSV/TSV file with columns studlab, tp, fp, fn, tn")
    run.add_argument("--method", choices=("ml", "reml"), default="ml",
                     help="estimator for the bivariate model (default: ml)")
    run.add_argument("--cc", type=float, default=0.5,
                     help="continuity correction added to all cells when any cell is zero (default: 0.5)")
    run.add_argument("--alpha", type=float, default=0.05,
                     help="two-sided significance level for confidence intervals (default: 0.05)")
    run.add_argument("--pauc-fpr", type=float, default=0.1,
                     help="upper false-positive rate for the partial AUC (default: 0.1)")
    run.add_argument("--delimiter", default=None,
                     help="field delimiter (default: auto-detect comma, semicolon or tab)")
    run.add_argument("--format", choices=("text", "json"), default="text",
                     help="stdout report format (default: text)")
    run.add_argument("--outdir", default=None,
                     help="write sroc.svg, forest.svg, prisma_dta.txt and results.json here")
    run.add_argument("--sroc", default=None, help="path for the SROC SVG")
    run.add_argument("--forest", default=None, help="path for the forest plot SVG")
    run.add_argument("--prisma", default=None, help="path for the PRISMA-DTA paragraph")
    run.add_argument("--json", dest="json_path", default=None, help="path for the JSON result")
    run.add_argument("--quiet", action="store_true", help="suppress file-path messages on stderr")
    return parser


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _run_analyze(args: argparse.Namespace) -> int:
    if args.cc < 0.0:
        raise DataError("--cc must be non-negative")
    if not (0.0 < args.alpha < 1.0):
        raise DataError("--alpha must lie strictly between 0 and 1")
    if not (0.0 < args.pauc_fpr <= 1.0):
        raise DataError("--pauc-fpr must lie in (0, 1]")

    studies = load_studies(args.input, delimiter=args.delimiter, min_studies=3)
    analysis = analyze(
        studies,
        method=args.method,
        cc=args.cc,
        alpha=args.alpha,
        pauc_fpr=args.pauc_fpr,
    )

    written: list[Path] = []
    outdir = Path(args.outdir) if args.outdir else None

    sroc_path = Path(args.sroc) if args.sroc else (outdir / "sroc.svg" if outdir else None)
    forest_path = Path(args.forest) if args.forest else (outdir / "forest.svg" if outdir else None)
    prisma_path = Path(args.prisma) if args.prisma else (outdir / "prisma_dta.txt" if outdir else None)
    json_path = Path(args.json_path) if args.json_path else (outdir / "results.json" if outdir else None)

    if sroc_path is not None:
        _write(sroc_path, render_sroc(analysis))
        written.append(sroc_path)
    if forest_path is not None:
        _write(forest_path, render_forest(analysis))
        written.append(forest_path)
    if prisma_path is not None:
        _write(prisma_path, prisma_paragraph(analysis) + "\n")
        written.append(prisma_path)
    if json_path is not None:
        _write(json_path, to_json(analysis) + "\n")
        written.append(json_path)

    if args.format == "json":
        sys.stdout.write(to_json(analysis) + "\n")
    else:
        sys.stdout.write(format_report(analysis))

    if written and not args.quiet:
        for path in written:
            print(f"wrote {path}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    try:
        if args.command == "analyze":
            return _run_analyze(args)
    except (DataError, ValueError) as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
