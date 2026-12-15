"""CLI: python -m benchmark_monitor [--catalog PATH] --artifacts DIR --scope NAME [...]."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

from benchmark_monitor.aggregate import aggregate
from benchmark_monitor.catalog import CatalogError, load_catalog
from benchmark_monitor.gate import evaluate
from benchmark_monitor.report import Report
from benchmark_monitor.sink import JsonSink, MarkdownSink
from benchmark_monitor.source import ArtifactSource, gated_observations


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0 (0 = all history)")
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="benchmark_monitor")
    ap.add_argument("--catalog", default=None, help="catalog YAML (default: the shipped default.yaml)")
    ap.add_argument("--artifacts", required=True, help="directory with *-report.csv files (searched recursively)")
    ap.add_argument("--scope", required=True)
    ap.add_argument("--as-of", type=date.fromisoformat, default=None, help="YYYY-MM-DD (default: today, UTC)")
    ap.add_argument(
        "--history-days", type=_non_negative_int, default=None,
        help="calendar days of history to read before --as-of (default: 3 x the largest catalog window; "
        "0 = all history). The gate then takes the last `window` points per series")
    ap.add_argument("--format", choices=("md", "json"), default="md")
    ap.add_argument("--out", default=None, help="output path (default: stdout)")
    args = ap.parse_args(argv)
    try:
        return _run(args)
    except (CatalogError, OSError, UnicodeDecodeError, csv.Error) as exc:  # reports are read lazily in _run
        print(f"error: {exc}", file=sys.stderr)
        return 2


def history_start(as_of: date, history_days: int | None, max_window: int) -> date:
    """First night to read. The gate's window counts points, not days, so a series with gaps needs a wider
    calendar span than ``max_window``: default 3x, 0 = unbounded. The gate trims to its last ``window`` points."""
    if history_days is None:
        history_days = max_window * 3
    if history_days <= 0:
        return date.min
    try:
        return as_of - timedelta(days=history_days)
    except OverflowError:  # a span reaching before year 1 is the same as all history
        return date.min


def _run(args: argparse.Namespace) -> int:
    catalog = load_catalog(args.catalog)
    if args.scope not in catalog.scopes:
        print(f"error: unknown scope {args.scope!r}; known: {sorted(catalog.scopes)}", file=sys.stderr)
        return 2
    if not Path(args.artifacts).is_dir():
        print(f"error: --artifacts {args.artifacts!r} is not a directory", file=sys.stderr)
        return 2
    as_of = args.as_of or datetime.now(timezone.utc).date()
    start = history_start(as_of, args.history_days, catalog.max_window())
    source = ArtifactSource(args.artifacts, catalog)
    observations, warnings = gated_observations(catalog, source.observations(catalog.scopes[args.scope], start, as_of))
    warnings = source.warnings + warnings
    by_key = defaultdict(list)
    for obs in observations:
        by_key[obs.key].append(obs)
    series = [aggregate(group) for group in by_key.values()]
    if not series:
        warnings.append(f"no observations for scope {args.scope!r} in {start}..{as_of}")
    report = Report(as_of=as_of, verdicts=tuple(evaluate(s, catalog.resolve(s.key), as_of) for s in series),
                    warnings=tuple(warnings))

    sink_cls = MarkdownSink if args.format == "md" else JsonSink
    sink_cls(args.out or sys.stdout).emit(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
