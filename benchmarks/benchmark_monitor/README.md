# benchmark_monitor

Nightly benchmark regression monitoring for Triton benchmark results. It reads measurements, aggregates them
into one point per night, gates each series against its own recent history, and suppresses repeat alerts.

## Install and run

```
pip install -e benchmarks/benchmark_monitor
python -m benchmark_monitor --artifacts DIR --scope nightly-b580-micro --as-of 2026-11-16 --format md
```

`DIR` is searched recursively for `*-report.csv` files (wide or long format). Other flags: `--catalog PATH`
(default: the shipped catalog), `--nights N` (nights to report, default 30; the pipeline also gates a few hidden
warm-up nights before them, `flip_days` + `max_gap_days` + `confirm_nights`, so the first reported night has its full
suppression look-back and a standing regression is not re-confirmed because the window starts there),
`--history-days N` (calendar days read before the first gated night, warm-up included; default 3 x the largest catalog window,
0 = all history; the gate's `window` counts points, so gaps need a wider span), `--format md|json`, `--out PATH`.
Exit code 2 means a bad argument or catalog.
Runtime dependency: `pyyaml`; Python 3.11 or newer.

## The catalog

`benchmark_monitor/catalog/default.yaml` says what is monitored and how strictly:

- `defaults`, `families` (benchmark-name globs), `benchmarks` (exact names) and `platforms` set the gate thresholds, resolved in
  that order. Within `families` the first match in declaration order wins.
- `metrics` declares every metric the monitor may see and whether higher is better. `gate: false` records a
  metric without gating it. `signed: true` marks a metric whose zero and negative values are real
  (`ns_per_arg`, a difference of two timings); for every other metric a value <= 0 is an absent placeholder and is dropped. An undeclared metric is skipped with one warning, never guessed.
- `scopes` choose the series to monitor (source, platform, tags, benchmark globs). `expected_nightly: false` marks a
  scope that is not expected every night (weekly, say). A source reached only through such scopes is "sparse": a
  gap between its runs is not read as a bad run, so its regressions are reported rather than held. One nightly
  scope on a source keeps the gap check for all of it. A scope with `source: artifact` reads both `micro` and
  `third_party` files, so it counts for both.

`catalog/schema.json` describes the file for editors. A site can add platforms, scopes and `importance` through overlays, but an
overlay cannot change thresholds.

## Sources

Anything that yields `Observation` objects for a scope and a date range can feed the monitor, for example a
database-backed source: implement the `Source` protocol in `benchmark_monitor.source`.

## Tests

```
python -m pytest benchmarks/benchmark_monitor/tests
```
