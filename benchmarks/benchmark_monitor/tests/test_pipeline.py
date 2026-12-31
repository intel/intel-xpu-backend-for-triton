"""Tests for pipeline.run with a fake source and a fake gate."""
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from benchmark_monitor import Observation, SeriesKey, Status, Verdict, load_catalog
from benchmark_monitor.pipeline import run, sparse_sources, warmup_nights
from benchmark_monitor.suppress import SuppressConfig

AS_OF = date(2026, 11, 10)


class FakeSource:

    def __init__(self, benchmarks, flagged_from=7):
        self.benchmarks, self.flagged_from, self.calls = benchmarks, flagged_from, []

    def observations(self, scope, start, end):
        self.calls.append((scope.name, start, end))
        for b in self.benchmarks:
            key = SeriesKey(scope.source, scope.platform, "client", b, "triton", "tflops", "{}")
            for i in range((end - start).days + 1):
                day = start + timedelta(days=i)
                low = day.day >= self.flagged_from
                yield Observation(key, f"r{i}", datetime(day.year, day.month, day.day, 3, tzinfo=timezone.utc),
                                  5.0 if low else 10.0)


def fake_gate(series, thresholds, night):
    """Regression whenever the night's value is below 8; stands in for gate.evaluate."""
    val = {p.night: p.value for p in series.points}.get(night)
    status = Status.MISSING if val is None else Status.REGRESSION if val < 8 else Status.OK
    return Verdict(series.key, night, status, 50.0 if status is Status.REGRESSION else 0.0, -5.0, 10.0, 0.1, 5,
                   thresholds)


def test_run_builds_history_applies_suppression_and_uses_catalog_families():
    cat = load_catalog()
    src = FakeSource(["flash-attn-a", "batched-flash-attn-b"])
    rep = run(cat, src, ["nightly-b580-micro"], AS_OF, 6, gate=fake_gate)
    first = AS_OF - timedelta(days=5 + warmup_nights(SuppressConfig()))  # 6 requested nights + the hidden warm-up
    assert src.calls == [("nightly-b580-micro", first - timedelta(days=3 * cat.max_window()), AS_OF)]
    assert rep.as_of == AS_OF and len(rep.verdicts) == 2
    assert all(v.status is Status.REGRESSION for v in rep.verdicts)
    assert rep.suppression.new == () and len(rep.suppression.sustained) == 2  # flagged since night 7
    assert len(rep.suppression.confirmed) == 0  # confirmed back on the 8th


def test_storm_uses_catalog_family_and_custom_cfg():
    cat = load_catalog()
    src = FakeSource([f"flash-attn-{i}" for i in range(3)], flagged_from=10)
    rep = run(cat, src, ["nightly-b580-micro"], AS_OF, 6, SuppressConfig(storm_threshold=3), gate=fake_gate)
    assert [(d.family, d.count) for d in rep.suppression.storms] == [("flash-attn", 3)]


def test_no_observations_warns():
    rep = run(load_catalog(), FakeSource([]), ["nightly-b580-micro"], AS_OF, 3, gate=fake_gate)
    assert not rep.verdicts and any("no observations" in w for w in rep.warnings)


class StepSource:
    """Flat 10.0 with +-0.1 jitter, dropping to 7.0 from ``step`` on."""

    def __init__(self, step):
        self.step = step

    def observations(self, scope, start, end):
        key = SeriesKey(scope.source, scope.platform, "client", "softmax", "triton", "tflops", "{}")
        for i in range((end - start).days + 1):
            day = start + timedelta(days=i)
            value = 7.0 if day >= self.step else 10.0 + 0.1 * (-1)**i
            yield Observation(key, f"r{i}", datetime(day.year, day.month, day.day, 3, tzinfo=timezone.utc), value)


def test_real_gate_new_then_confirmed():
    cat, src = load_catalog(), StepSource(AS_OF)
    first = run(cat, src, ["nightly-b580-micro"], AS_OF, 15)
    assert [v.status for v in first.verdicts] == [Status.REGRESSION]
    assert len(first.suppression.new) == 1 and not first.suppression.confirmed
    second = run(cat, src, ["nightly-b580-micro"], AS_OF + timedelta(days=1), 15)
    assert not second.suppression.new and len(second.suppression.confirmed) == 1


def test_nights_must_be_positive_and_bounded():
    with pytest.raises(ValueError, match="at least 1"):
        run(load_catalog(), FakeSource([]), ["nightly-b580-micro"], AS_OF, 0, gate=fake_gate)
    with pytest.raises(ValueError, match="before year 1"):
        run(load_catalog(), FakeSource([]), ["nightly-b580-micro"], AS_OF, 99999999, gate=fake_gate)


def test_baseline_history_is_fetched_before_the_evaluated_nights():
    rep = run(load_catalog(), StepSource(AS_OF), ["nightly-b580-micro"], AS_OF, 1)
    assert [v.status for v in rep.verdicts] == [Status.REGRESSION] and rep.verdicts[0].n_history == 20


def test_undeclared_metric_is_skipped_with_one_warning():

    class Odd(StepSource):

        def observations(self, scope, start, end):
            for o in super().observations(scope, start, end):
                yield o
                yield Observation(replace(o.key, metric="furlongs"), o.run_id, o.observed_at, o.value)

    rep = run(load_catalog(), Odd(AS_OF), ["nightly-b580-micro"], AS_OF, 3)
    assert len(rep.verdicts) == 1 and sum("furlongs" in w for w in rep.warnings) == 1


def test_overlapping_scopes_do_not_double_count():
    cat = load_catalog()
    seen = []

    def counting_gate(series, thresholds, night):
        if night == AS_OF:
            seen.append(sum(p.n_raw for p in series.points if p.night == night))
        return fake_gate(series, thresholds, night)

    other = replace(cat.scopes["nightly-b580-micro"], name="other")
    cat = replace(cat, scopes={**cat.scopes, "other": other})
    run(cat, FakeSource(["gemm"]), ["nightly-b580-micro", "other"], AS_OF, 1, gate=counting_gate)
    assert seen == [1]  # the same observation, selected by both scopes, counts once


def test_repeated_scope_name_is_read_once():
    src = FakeSource(["gemm"])
    run(load_catalog(), src, ["nightly-b580-micro", "nightly-b580-micro"], AS_OF, 1, gate=fake_gate)
    assert [c[0] for c in src.calls] == ["nightly-b580-micro"]


def test_rows_of_one_run_in_one_scope_are_all_kept_and_averaged():
    got = []

    def value_gate(series, thresholds, night):
        if night == AS_OF:
            got.append({p.night: p.value for p in series.points}[night])
        return fake_gate(series, thresholds, night)

    class Rows:

        def observations(self, _scope, _start, _end):
            key = SeriesKey("micro", "b580", "client", "gemm", "triton", "tflops", "{}")
            moment = datetime(2026, 11, 10, 3, tzinfo=timezone.utc)
            yield from [Observation(key, "A", moment, 10.0), Observation(key, "A", moment, 20.0)]

    run(load_catalog(), Rows(), ["nightly-b580-micro"], AS_OF, 1, gate=value_gate)
    assert got == [15.0]  # the mean of the run's rows, not the first row


def test_distinct_runs_of_one_series_are_kept_across_scopes():
    seen = []

    def counting_gate(series, thresholds, night):
        if night == AS_OF:
            seen.append(sum(p.n_raw for p in series.points if p.night == night))
        return fake_gate(series, thresholds, night)

    class Two:

        def observations(self, scope, _start, _end):
            key = SeriesKey("micro", "b580", "client", "gemm", "triton", "tflops", "{}")
            moment = datetime(2026, 11, 10, 3, tzinfo=timezone.utc)
            # scope a returns runs A and B; scope b only A
            yield from [
                Observation(key, r, moment, v)
                for r, v in (("A", 10.0), ("B", 4.0))
                if scope.name == "nightly-b580-micro" or r == "A"
            ]

    cat = load_catalog()
    other = replace(cat.scopes["nightly-b580-micro"], name="other")
    cat = replace(cat, scopes={**cat.scopes, "other": other})
    run(cat, Two(), ["nightly-b580-micro", "other"], AS_OF, 1, gate=counting_gate)
    assert seen == [2]  # A (shared) + B, not A + A + B


@pytest.mark.parametrize("nights", [1, 2, 3])
def test_a_standing_regression_is_confirmed_once_whatever_the_window(nights):
    """Hidden warm-up nights give suppression its look-back, so a short --nights neither re-confirms a standing
    regression every night with a moving "since" date nor reports it as new again."""
    cat, step = load_catalog(), AS_OF - timedelta(days=4)  # flagged 5 nights ago: long confirmed
    for night in (AS_OF, AS_OF + timedelta(days=1)):
        rep = run(cat, StepSource(step), ["nightly-b580-micro"], night, nights, gate=fake_gate)
        assert not rep.suppression.new and not rep.suppression.confirmed and len(rep.suppression.sustained) == 1
        assert not rep.warnings


def test_confirmation_is_reported_on_the_night_it_happens_even_with_one_requested_night():
    cat = load_catalog()
    on_step = run(cat, FakeSource(["gemm"], flagged_from=10), ["nightly-b580-micro"], AS_OF, 1, gate=fake_gate)
    assert len(on_step.suppression.new) == 1
    nxt = run(cat, FakeSource(["gemm"], flagged_from=10), ["nightly-b580-micro"], AS_OF + timedelta(days=1), 1,
              gate=fake_gate)
    assert [(c.streak, c.first_night) for c in nxt.suppression.confirmed] == [(2, AS_OF)]


def test_warmup_covers_a_weekend_gap_near_the_window_edge():
    """No runs on the 3 nights before the regression's second night (a long weekend), the regression started 2
    nights before the window: without warm-up the series would look new again (or never confirm)."""
    cat = load_catalog()

    class Gappy:

        def observations(self, scope, start, end):
            key = SeriesKey(scope.source, scope.platform, "client", "gemm", "triton", "tflops", "{}")
            for i in range((end - start).days + 1):
                day = start + timedelta(days=i)
                if AS_OF - timedelta(days=4) <= day < AS_OF:  # a gap before tonight
                    continue
                low = day >= AS_OF - timedelta(days=6)
                yield Observation(key, f"r{i}", datetime(day.year, day.month, day.day, 3, tzinfo=timezone.utc),
                                  5.0 if low else 10.0)

    rep = run(cat, Gappy(), ["nightly-b580-micro"], AS_OF, 1, gate=fake_gate)
    assert not rep.suppression.new and not rep.suppression.confirmed
    assert len(rep.suppression.sustained) == 1 or rep.suppression.held  # a standing flag, not a fresh one


def test_warmup_nights_come_from_the_effective_config():
    assert warmup_nights(SuppressConfig()) == 28 + 3 + 2
    assert warmup_nights(SuppressConfig(flip_days=7, coverage_history=5, max_gap_days=1, confirm_nights=3)) == 11
    assert warmup_nights(SuppressConfig(flip_days=1, coverage_history=10)) == 10 + 3 + 2  # the baseline is longer


def test_report_covers_only_the_as_of_night():
    rep = run(load_catalog(), FakeSource(["gemm"]), ["nightly-b580-micro"], AS_OF, 2, gate=fake_gate)
    assert rep.as_of == AS_OF and {v.night for v in rep.verdicts} == {AS_OF}


@pytest.mark.parametrize("flagged_from, expected", [(9, frozenset({date(2026, 11, 9)})), (10, frozenset({AS_OF}))])
def test_storm_nights_list_only_nights_inside_the_requested_window(flagged_from, expected):
    """--nights 3 on the 10th: window is Nov 8..10; the storm of Oct 9 or 10 is warm-up, not part of the output."""
    src = FakeSource([f"flash-attn-{i}" for i in range(3)], flagged_from=flagged_from)
    rep = run(load_catalog(), src, ["nightly-b580-micro"], AS_OF, 3, SuppressConfig(storm_threshold=3), gate=fake_gate)
    assert rep.suppression.storm_nights == expected


def test_a_custom_family_of_wins_over_the_catalog_family():
    src = FakeSource(["flash-attn-1", "gemm", "softmax"], flagged_from=10)  # three catalog families
    cfg = SuppressConfig(storm_threshold=3, family_of=lambda _b: "everything")
    rep = run(load_catalog(), src, ["nightly-b580-micro"], AS_OF, 1, cfg, gate=fake_gate)
    assert [(d.family, d.count) for d in rep.suppression.storms] == [("everything", 3)]


def test_rows_of_one_run_with_different_values_in_two_scopes_are_both_kept():
    seen = []

    def counting_gate(series, thresholds, night):
        if night == AS_OF:
            seen.append(sum(p.n_raw for p in series.points if p.night == night))
        return fake_gate(series, thresholds, night)

    class Values:  # same key, run and time; the second scope reports another value

        def observations(self, scope, _start, _end):
            key = SeriesKey("micro", "b580", "client", "gemm", "triton", "tflops", "{}")
            yield Observation(key, "A", datetime(2026, 11, 10, 3, tzinfo=timezone.utc),
                              10.0 if scope.name == "nightly-b580-micro" else 20.0)

    cat = load_catalog()
    cat = replace(cat, scopes={**cat.scopes, "other": replace(cat.scopes["nightly-b580-micro"], name="other")})
    run(cat, Values(), ["nightly-b580-micro", "other"], AS_OF, 1, gate=counting_gate)
    assert seen == [2]


def test_scope_order_does_not_change_which_rows_count():
    seen = []

    def counting_gate(series, thresholds, night):
        if night == AS_OF:
            seen.append(sum(p.n_raw for p in series.points if p.night == night))
        return fake_gate(series, thresholds, night)

    class Rows:  # one run, two rows with the same key and time; the narrower scope returns only one

        def observations(self, scope, _start, _end):
            key = SeriesKey("micro", "b580", "client", "gemm", "triton", "tflops", "{}")
            moment = datetime(2026, 11, 10, 3, tzinfo=timezone.utc)
            rows = [Observation(key, "A", moment, 10.0), Observation(key, "A", moment, 20.0)]
            yield from rows[:1] if scope.name == "narrow" else rows

    cat = load_catalog()
    base = cat.scopes["nightly-b580-micro"]
    cat = replace(cat, scopes={**cat.scopes, "narrow": replace(base, name="narrow")})
    for order in (["narrow", "nightly-b580-micro"], ["nightly-b580-micro", "narrow"]):
        run(cat, Rows(), order, AS_OF, 1, gate=counting_gate)
    assert seen == [2, 2]


class WeeklySource:
    """One run every 7 days ending on *end*; the value drops on *end* itself."""

    def observations(self, scope, start, end):
        key = SeriesKey(scope.source, scope.platform, "client", "gemm", "triton", "tflops", "{}")
        day = end
        while day >= start:
            yield Observation(key, f"r{day}", datetime(day.year, day.month, day.day, 3, tzinfo=timezone.utc),
                              5.0 if day == end else 10.0)
            day -= timedelta(days=7)


WEEKLY = "version: 1\nscopes: {weekly-micro: {source: micro, platform: b580, tags: [client], expected_nightly: false}}\n"


def test_scope_not_expected_nightly_is_not_held_for_its_gaps():
    weekly = run(load_catalog(overlays=[WEEKLY]), WeeklySource(), ["weekly-micro"], AS_OF, 15, gate=fake_gate)
    assert [v.key.benchmark for v in weekly.suppression.new] == ["gemm"] and not weekly.suppression.held
    nightly = run(load_catalog(), WeeklySource(), ["nightly-b580-micro"], AS_OF, 15, gate=fake_gate)
    assert not nightly.suppression.new and nightly.suppression.held == {"micro": 1}  # a 7-day gap is suspect


def test_one_nightly_scope_keeps_the_gap_check_for_its_source():
    cat = load_catalog(overlays=[WEEKLY])
    assert sparse_sources(cat, ["weekly-micro"]) == {"micro"}
    assert sparse_sources(cat, ["weekly-micro", "nightly-b580-micro"]) == frozenset()


ARTIFACT = ("version: 1\nscopes:\n"
            "  weekly-artifact: {source: artifact, platform: b580, tags: [client], expected_nightly: false}\n"
            "  nightly-artifact: {source: artifact, platform: b580, tags: [client], expected_nightly: true}\n")


def test_weekly_artifact_scope_is_sparse_for_both_file_kinds():
    cat = load_catalog(overlays=[ARTIFACT])
    assert sparse_sources(cat, ["weekly-artifact"]) == {"micro", "third_party"}
    assert sparse_sources(cat, ["weekly-artifact", "nightly-artifact"]) == frozenset()


def test_nightly_artifact_scope_keeps_micro_dense_next_to_a_weekly_micro_scope():
    cat = load_catalog(overlays=[WEEKLY, ARTIFACT])
    assert sparse_sources(cat, ["nightly-artifact", "weekly-micro"]) == frozenset()
    assert sparse_sources(cat, ["weekly-micro"]) == {"micro"}


def test_weekly_artifact_scope_regressions_are_reported_not_held():
    cat = load_catalog(overlays=[ARTIFACT])

    class WeeklyMicro(WeeklySource):  # an artifact scope's series carry the file kind as their source

        def observations(self, scope, start, end):
            for o in super().observations(scope, start, end):
                yield Observation(replace(o.key, source="micro"), o.run_id, o.observed_at, o.value)

    rep = run(cat, WeeklyMicro(), ["weekly-artifact"], AS_OF, 15, gate=fake_gate)
    assert [v.key.benchmark for v in rep.suppression.new] == ["gemm"] and not rep.suppression.held
    assert not rep.suppression.suspect


class ShrinkingWeekly:
    """A weekly run every 7 days ending on *end*. Runs 0..4 weeks back carry one case ("c0"), older runs ten
    cases; "c0" drops on *end* itself."""

    def observations(self, scope, start, end):
        week = 0
        while (day := end - timedelta(days=7 * week)) >= start:
            for i in range(1 if week <= 4 else 10):
                key = SeriesKey(scope.source, scope.platform, "client", f"c{i}", "triton", "tflops", "{}")
                low = week == 0 and i == 0
                yield Observation(key, f"r{week}", datetime(day.year, day.month, day.day, 3, tzinfo=timezone.utc),
                                  5.0 if low else 10.0)
            week += 1


@pytest.mark.parametrize("nights", [1, 2, 8, 30])
def test_sparse_source_warmup_is_counted_in_data_nights_so_nights_does_not_change_the_result(nights):
    """Run size fell from 10 cases to 1 four runs ago: tonight's lone flag is a partial run whatever --nights is
    (33 calendar nights of warm-up would see only ~5 weekly runs and read the small runs as the baseline)."""
    rep = run(load_catalog(overlays=[WEEKLY]), ShrinkingWeekly(), ["weekly-micro"], AS_OF, nights, gate=fake_gate)
    assert not rep.suppression.new and rep.suppression.held == {"micro": 1}


def test_sparse_warmup_stops_when_the_source_has_no_older_data():

    class Short(ShrinkingWeekly):  # only 3 weekly runs exist: fewer than the baseline wants, no endless reads

        def observations(self, scope, start, end):
            yield from (o for o in super().observations(scope, max(start, end - timedelta(days=14)), end))

    rep = run(load_catalog(overlays=[WEEKLY]), Short(), ["weekly-micro"], AS_OF, 1, gate=fake_gate)
    assert [v.key.benchmark for v in rep.suppression.new] == ["c0"]
