# benchmark_monitor

Nightly benchmark regression monitoring for Triton benchmark results. It reads measurements, aggregates them
into one point per night, gates each series against its own recent history, and suppresses repeat alerts.

## Install and run

```
pip install -e benchmarks/benchmark_monitor
python -m benchmark_monitor --artifacts DIR --catalog ci-catalog.yaml --scope ci-b580-micro --as-of 2026-11-16 --format md
```

`DIR` is searched recursively for `*-report.csv` files (wide or long format), for example the unzipped
`benchmark-reports-triton` artifact of a `triton-benchmarks.yml` run. A scope selects reports by `tags`, and the
shipped `nightly-b580-micro` scope selects `client`. The benchmark workflows tag their runs `ci` (scheduled),
`pr-<n>` or `test`, so for those artifacts use a catalog with a scope on the tag you want: copy
`benchmark_monitor/catalog/default.yaml` to `ci-catalog.yaml` and add this line under `scopes:`

```
  ci-b580-micro: {source: micro, platform: b580, tags: [ci], benchmarks: ["*"]}
```

Other flags: `--nights N` (nights of verdict history to evaluate and suppress over, 1 to 366, default 30; the report
itself covers only `--as-of`'s night. The pipeline also gates hidden warm-up nights before the span,
`max(flip_days, coverage_history)` + `max_gap_days` + `confirm_nights` calendar nights, so the first night of the
span has its full suppression look-back. For a sparse source that is `coverage_history` + `max_gap_days` +
`confirm_nights` data nights of the source if that reaches further back, as far as it has data), `--history-days N` (calendar days read before the first gated night, warm-up
included; default 3 x the largest catalog window, 0 = all history, negative is rejected; the gate's `window` counts
points, so gaps need a wider span), `--format md|json`, `--out PATH` and `--catalog PATH` (default: the shipped
catalog). A file that is not a known report format, lacks an identity column
(`benchmark` and `params` for wide, `benchmark`, `run_uuid` and `value_name` for long) or has rows with an unparsable timestamp is
skipped in whole or in part and listed under the report's warnings.

Exit codes: 0 whenever a report is written, regressions included (read the report, not the exit code, to find
regressions); 2 for a bad argument, catalog or unreadable report (`error: ...` on stderr).

Timestamps without a UTC offset are read as UTC. Both report writers stamp local `datetime.now()`, so a runner whose
clock is not UTC shifts which night its runs land in.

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
pip install -e "benchmarks/benchmark_monitor[test]"  # the test extra adds jsonschema for the schema/loader check
python -m pytest benchmarks/benchmark_monitor/tests
```
