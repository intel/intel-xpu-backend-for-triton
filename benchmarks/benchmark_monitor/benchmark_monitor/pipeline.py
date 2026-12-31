"""observations -> aggregate -> per-night gate -> suppression -> Report."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import astuple, replace
from datetime import date, datetime, timedelta

from benchmark_monitor.aggregate import aggregate
from benchmark_monitor.catalog import Catalog
from benchmark_monitor.gate import evaluate
from benchmark_monitor.model import Observation, Series, SeriesKey, Thresholds, Verdict
from benchmark_monitor.report import Report
from benchmark_monitor.source import Source, gated_observations
from benchmark_monitor.suppress import SuppressConfig, apply, identity


def history_start(as_of: date, history_days: int | None, max_window: int) -> date:
    """First night to read. The gate's window counts points, not days, so a series with gaps needs a wider
    calendar span than ``max_window``: default 3x, 0 = unbounded. The gate trims to its last ``window`` points."""
    if history_days is None:
        history_days = max_window * 3
    if history_days <= 0:
        return date.min
    try:
        return as_of - timedelta(days=history_days)
    except OverflowError:  # reaches before year 1: everything
        return date.min


Gate = Callable[[Series, Thresholds, date], Verdict]

ARTIFACT_KINDS = frozenset({"micro", "third_party"})  # the file kinds a scope with source "artifact" reads


def _series_sources(scope_source: str) -> frozenset[str]:
    """``SeriesKey.source`` values a scope can produce: the scope's source, or both file kinds for ``artifact``."""
    return ARTIFACT_KINDS if scope_source == "artifact" else frozenset({scope_source})


def sparse_sources(catalog: Catalog, scope_names: Iterable[str]) -> frozenset[str]:
    """Series sources reached only through scopes with ``expected_nightly: false``: their data gaps are not a bad run.

    Suppression works per ``SeriesKey.source``, so one nightly scope that can produce a source keeps the data-gap
    check for all of it. An ``artifact`` scope produces both ``micro`` and ``third_party`` series.
    """
    scopes = [catalog.scopes[name] for name in scope_names]
    nightly = frozenset().union(*(_series_sources(s.source) for s in scopes if s.expected_nightly))
    every = frozenset().union(*(_series_sources(s.source) for s in scopes))
    return every - nightly


def warmup_nights(cfg: SuppressConfig) -> int:
    """Hidden calendar nights gated before the first requested night, so that replaying suppression over them gives
    that night its full look-back: flip-flop window (or the partial-run baseline, if longer), a data gap, and the
    confirmation streak. Sparse sources need more, counted in data nights: see ``sparse_warmup_nights``."""
    return max(cfg.flip_days, cfg.coverage_history) + cfg.max_gap_days + cfg.confirm_nights


def sparse_warmup_nights(cfg: SuppressConfig) -> int:
    """Data nights of a sparse source to replay before the first requested night. The partial-run baseline
    (``coverage_history``), the streak (``confirm_nights``) and the episode bridging (``max_gap_days``) count data
    nights of the source, which for a weekly source are 7 calendar nights apart."""
    return cfg.coverage_history + cfg.max_gap_days + cfg.confirm_nights


def _data_nights(grouped: dict[SeriesKey, list[Observation]], sources: frozenset[str], before: date) -> list[date]:
    """Sorted nights before *before* on which a series of one of *sources* has a point."""
    return sorted({
        p.night
        for k, obs in grouped.items() if k.source in sources for p in aggregate(obs).points if p.night < before
    })


def _read(catalog: Catalog, source: Source, names: list[str], start: date,
          as_of: date) -> tuple[dict[SeriesKey, list[Observation]], list[str]]:
    """Observations of the scopes *names* in *start*..*as_of* per series, and the warnings of this read."""
    grouped: dict[SeriesKey, list[Observation]] = defaultdict(list)
    warnings: dict[str, None] = {}  # ordered set
    taken: Counter[tuple[SeriesKey, str, datetime, float]] = Counter()
    for name in names:
        raw = list(source.observations(catalog.scopes[name], start, as_of))
        if not raw:
            warnings[f"scope {name}: no observations in {start}..{as_of}"] = None
        kept, skipped = gated_observations(catalog, raw)
        warnings.update(dict.fromkeys(skipped))
        local: Counter[tuple[SeriesKey, str, datetime, float]] = Counter()
        for obs in kept:
            row = (obs.key, obs.run_id, obs.observed_at, obs.value)
            local[row] += 1
            if local[row] > taken[
                    row]:  # a row another scope already returned counts once; repeats in one scope all count
                taken[row] += 1
                grouped[obs.key].append(obs)
    return grouped, list(warnings)


def run(catalog: Catalog, source: Source, scope_names: Iterable[str], as_of: date, nights: int,
        suppress_cfg: SuppressConfig | None = None, gate: Gate | None = None,
        history_days: int | None = None) -> Report:
    """Gate and suppress up to *as_of* (inclusive) over *nights* nights; the report is *as_of*'s night only.

    *nights* is the span of verdict history evaluated and suppressed over, ending on *as_of*. Hidden warm-up
    nights before it are gated too and replayed through suppression (see ``warmup_nights``), so the first night of
    the span has its full look-back and a standing regression is not "new" or "confirmed" again just because the
    span starts there. For a sparse source (see ``sparse_sources``) the warm-up reaches back
    ``sparse_warmup_nights(cfg)`` data nights of that source before the span, as far as the source has them, so
    the result does not depend on *nights*. The source is read from ``history_days`` calendar days before the
    first gated night (default 3 x ``catalog.max_window()``, see ``history_start``), so that night has a baseline
    even when some nights have no run; the gate takes the last ``window`` points.
    Observations selected by several scopes are merged: a row returned by more than one scope counts once
    (rows are compared by series key, run id, time and value, as a multiset, so the scope order does not matter).
    ``gate`` defaults to ``benchmark_monitor.gate.evaluate``; tests may inject a fake.
    """
    if nights < 1:
        raise ValueError(f"nights must be at least 1, got {nights}")
    gate = gate or evaluate
    names = list(dict.fromkeys(scope_names))  # a repeated scope is read once
    cfg = suppress_cfg or SuppressConfig()
    cfg = replace(cfg, sparse_sources=cfg.sparse_sources | sparse_sources(catalog, names))
    warm = warmup_nights(cfg)
    # The suppression look-back goes flip_days back from the first gated night: that must stay after year 1.
    room = as_of.toordinal() - (nights - 1) - 1 - max(cfg.flip_days, 1)
    if warm > room:
        raise ValueError(f"nights={nights} reaches before year 1 from {as_of}")
    first = as_of - timedelta(days=nights - 1)  # the first night of the span

    def read(hidden: int) -> tuple[dict[SeriesKey, list[Observation]], list[str]]:
        start = history_start(first - timedelta(days=hidden), history_days, catalog.max_window())
        return _read(catalog, source, names, start, as_of)

    grouped, warnings = read(warm)
    if cfg.sparse_sources:
        # Widen the warm-up until enough data nights of the sparse sources precede the span; stop when a wider
        # read finds no more of them (the source has no older data) or the history reaches year 1.
        need, seen = sparse_warmup_nights(cfg), -1
        while True:
            found = _data_nights(grouped, cfg.sparse_sources, first)
            if len(found) >= need:
                wide = min((first - found[-need]).days, room)
            elif len(found) == seen:
                break
            else:
                seen, wide = len(found), min(max(2 * warm, warm + 1), room)
            if wide <= warm:
                break
            warm = wide
            grouped, warnings = read(warm)
            if len(found) >= need:
                break
    days = [as_of - timedelta(days=i) for i in range(nights - 1 + warm, -1, -1)]
    history: dict[date, list[Verdict]] = {d: [] for d in days}
    for key, obs in sorted(grouped.items(), key=lambda kv: astuple(kv[0])):
        series, thresholds = aggregate(obs), catalog.resolve(key)
        for d in days:
            history[d].append(gate(series, thresholds, d))
    if cfg.family_of is identity:  # a custom family_of wins over the catalog's
        cfg = replace(cfg, family_of=catalog.family_of)
    result = apply(history, cfg, as_of)
    result = replace(result, storm_nights=frozenset(d for d in result.storm_nights if d >= first))  # not the warm-up
    from_source = tuple(dict.fromkeys(getattr(source, "warnings", ())))  # e.g. skipped files, from the source layer
    return Report(as_of=as_of, verdicts=tuple(history[as_of]), suppression=result,
                  warnings=from_source + tuple(w for w in warnings if w not in from_source) + result.warnings)
