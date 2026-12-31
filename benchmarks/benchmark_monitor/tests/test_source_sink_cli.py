import csv
import io
import json
import socket
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from benchmark_monitor import SeriesKey, Status, Thresholds, Verdict, load_catalog
from benchmark_monitor.__main__ import MAX_NIGHTS, main
from benchmark_monitor.pipeline import history_start
from benchmark_monitor.report import Report
from benchmark_monitor.sink import JsonSink, MarkdownSink, _by_case
from benchmark_monitor.source import ArtifactSource, CsvReportSource

HOST = {"gpu_device": "Intel(R) Arc(TM) B580 Graphics", "torch_version": "2.9", "agama_version": ""}
D1, D2 = date(2026, 11, 1), date(2026, 11, 20)


def write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path


def wide(**kw):
    return {
        "run_uuid": "r1", "datetime": "2026-11-10T03:00:00", "benchmark": "softmax", "compiler": "triton", "tflops":
        "5.0", "hbm_gbs": "100", "params": '{"N": 1, "M": 2}', "tag": "client", **HOST, **kw
    }


def long(**kw):
    return {
        "run_uuid": "r2", "ts": "2026-11-10T03:00:00", "benchmark_group": "vllm", "benchmark": "moe", "compiler":
        "triton", "value_name": "tflops", "value": "7.5", "params": '{"b": 1}', "tag": "ci", **HOST, **kw
    }


@pytest.fixture(name="cat")
def _cat():
    return load_catalog()


def scope(cat, name):
    return cat.scopes[name]


def test_wide_melts_metrics_and_attrs(tmp_path, cat):
    p = write(tmp_path / "a-report.csv", [wide()])
    obs = list(CsvReportSource([p], cat).observations(scope(cat, "nightly-b580-micro"), D1, D2))
    assert {o.key.metric: o.value for o in obs} == {"tflops": 5.0, "gbps": 100.0}
    k = obs[0].key
    assert (k.source, k.platform, k.tag, k.params) == ("micro", "b580", "client", '{"M":2,"N":1}')
    assert obs[0].attrs == {"gpu_device": HOST["gpu_device"], "torch_version": "2.9"}
    assert obs[0].observed_at == datetime(2026, 11, 10, 3)


def test_long_format_and_group_filter(tmp_path, cat):
    p = write(tmp_path / "b-report.csv", [long(), long(benchmark_group="other")])
    sc = scope(cat, "nightly-b580-vllm")
    assert len(list(CsvReportSource([p], cat).observations(sc, D1, D2))) == 2
    narrow = type(sc)(name="n", source="third_party", platform="b580", tags=("ci", ), groups=("vllm", ))
    obs = list(CsvReportSource([p], cat).observations(narrow, D1, D2))
    assert [o.key.benchmark for o in obs] == ["moe"] and obs[0].key.source == "third_party"


def test_skips_and_filters(tmp_path, cat):
    rows = [
        wide(tflops="0", hbm_gbs=""),  # no positive value
        wide(datetime=""),
        wide(datetime="0000-00-00 00:00:00"),
        wide(datetime="2026-12-30T00:00:00"),  # outside window
        wide(tag="pr-1"),  # tag
        wide(gpu_device="Intel Max 1550"),  # platform
        wide(hbm_gbs="nan"),  # keeps tflops only
    ]
    p = write(tmp_path / "c-report.csv", rows)
    obs = list(CsvReportSource([p], cat).observations(scope(cat, "nightly-b580-micro"), D1, D2))
    assert [o.key.metric for o in obs] == ["tflops"]


def test_source_kind_mismatch_and_artifact_scope(tmp_path, cat):
    p = write(tmp_path / "d-report.csv", [long()])
    assert not list(CsvReportSource([p], cat).observations(scope(cat, "nightly-b580-micro"), D1, D2))
    art = type(scope(cat, "nightly-b580-vllm"))(name="a", source="artifact", platform="b580", tags=("ci", ))
    assert len(list(CsvReportSource([p], cat).observations(art, D1, D2))) == 1


def test_artifact_source_recurses(tmp_path, cat):
    write(tmp_path / "x" / "y" / "m-report.csv", [wide()])
    write(tmp_path / "z" / "ignored.csv", [wide()])
    obs = list(ArtifactSource(tmp_path, cat).observations(scope(cat, "nightly-b580-micro"), D1, D2))
    assert len(obs) == 2


def _report():
    key = SeriesKey("micro", "b580", "client", "softmax", "triton", "tflops", "{}")
    th = Thresholds(5.0, 3.0, 8, 20, 15.0, 0.05, True)
    return Report(date(2026, 11, 16), (Verdict(key, D1, Status.REGRESSION, 12.34, -4.5, 10.0, 0.2, 9,
                                               th), Verdict(key, D1, Status.OK, None, None, None, None, 9, th)),
                  warnings=("careful", ))


def test_sinks(tmp_path):
    out = io.StringIO()
    MarkdownSink(out).emit(_report())
    text = out.getvalue()
    assert text.index("softmax") < text.index("## Counts")
    assert "| 12.3 | -4.50 | 10 | 9 |" in text and "- regression: 1" in text and "- ok: 1" in text and "careful" in text
    path = tmp_path / "r.json"
    JsonSink(path).emit(_report())
    data = json.loads(path.read_text())
    assert data["as_of"] == "2026-11-16" and data["counts"] == {"regression": 1, "ok": 1}
    assert data["verdicts"][0]["status"] == "regression"


def test_cli_end_to_end_with_real_gate(tmp_path):
    for day in range(1, 13):  # 11 flat nights, then a 20% drop on the 12th
        value = "8.0" if day == 12 else "10.0"
        write(tmp_path / "art" / f"n{day}-report.csv",
              [wide(run_uuid=f"r{day}", datetime=f"2026-11-{day:02d}T03:00:00", tflops=value, hbm_gbs="")])
    out = tmp_path / "out.json"
    argv = [
        "--catalog",
        str(Path(__file__).parent.parent / "benchmark_monitor/catalog/default.yaml"), "--artifacts",
        str(tmp_path / "art"), "--scope", "nightly-b580-micro", "--as-of", "2026-11-12", "--format", "json", "--out",
        str(out)
    ]
    assert main(argv) == 0
    data = json.loads(out.read_text())
    assert data["as_of"] == "2026-11-12" and data["counts"] == {"regression": 1}
    assert data["verdicts"][0]["key"]["benchmark"] == "softmax" and data["verdicts"][0]["n_history"] == 11


def test_cli_unreadable_report_is_an_error_not_a_traceback(tmp_path, capsys):
    (tmp_path / "a-report.csv").write_bytes(b"benchmark,params,tflops\n\xff\xfe,{},1\n")  # not UTF-8
    assert main(["--artifacts", str(tmp_path), "--scope", "nightly-b580-micro"]) == 2
    (tmp_path / "a-report.csv").write_text("benchmark,params,tflops\n" + "x" * 200_000 +
                                           ",{},1\n")  # csv.Error: field limit
    assert main(["--artifacts", str(tmp_path), "--scope", "nightly-b580-micro"]) == 2
    assert capsys.readouterr().err.count("error:") == 2


def test_cli_errors_exit_2(tmp_path, capsys):
    base = ["--artifacts", str(tmp_path), "--scope", "nightly-b580-micro"]
    assert main(base + ["--catalog", str(tmp_path / "missing.yaml")]) == 2  # unreadable catalog
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 1\nbogus: 1\n")
    assert main(base + ["--catalog", str(bad)]) == 2  # invalid catalog
    assert main(["--artifacts", str(tmp_path / "nope"), "--scope", "nightly-b580-micro"]) == 2  # not a directory
    err = capsys.readouterr().err
    assert err.count("error:") == 3 and "error: --artifacts" in err and "not a directory" in err


def test_cli_default_catalog_and_undeclared_metric_warning(tmp_path, capsys):
    write(tmp_path / "art" / "v-report.csv", [long(value_name="furlongs", tag="ci"), long(value_name="cpu_mhz")])
    argv = ["--artifacts", str(tmp_path / "art"), "--scope", "nightly-b580-vllm", "--as-of", "2026-11-12"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert out.count("furlongs") == 1 and "cpu_mhz" not in out  # one warning; declared-ungated is silent


def test_artifact_scope_keeps_long_and_wide_series_apart(tmp_path, cat):
    write(tmp_path / "w-report.csv", [wide()])
    write(tmp_path / "l-report.csv", [long(benchmark="softmax", value_name="tflops")])
    art = type(scope(cat, "nightly-b580-vllm"))(name="a", source="artifact", platform="b580", tags=("ci", "client"))
    obs = list(ArtifactSource(tmp_path, cat).observations(art, D1, D2))
    assert {o.key.source for o in obs} == {"micro", "third_party"}
    assert len({o.key for o in obs if o.key.metric == "tflops"}) == 2


def test_non_finite_values_are_dropped(tmp_path, cat):
    p = write(tmp_path / "f-report.csv", [wide(tflops="inf", hbm_gbs="1e999"), wide(tflops="5", hbm_gbs="-inf")])
    obs = list(CsvReportSource([p], cat).observations(scope(cat, "nightly-b580-micro"), D1, D2))
    assert [(o.key.metric, o.value) for o in obs] == [("tflops", 5.0)]


def test_cli_unknown_scope(tmp_path, capsys):
    assert main([
        "--catalog",
        str(Path(__file__).parent.parent / "benchmark_monitor/catalog/default.yaml"), "--artifacts",
        str(tmp_path), "--scope", "nope"
    ]) == 2
    assert "error: unknown scope" in capsys.readouterr().err


def test_import_without_network():
    code = ("import socket\n"
            "def boom(*a, **k): raise RuntimeError('network')\n"
            "socket.socket = boom\n"
            "import benchmark_monitor, benchmark_monitor.source, benchmark_monitor.sink, benchmark_monitor.__main__\n")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parent.parent)


def test_socket_blocked_in_process(tmp_path, cat, monkeypatch):

    def boom(*_a, **_k):
        raise RuntimeError("network")

    monkeypatch.setattr(socket, "socket", boom)
    p = write(tmp_path / "e-report.csv", [wide()])
    assert list(CsvReportSource([p], cat).observations(scope(cat, "nightly-b580-micro"), D1, D2))


def _suppression_report(n_new=12):
    from benchmark_monitor.suppress import Confirmed, StormDigest, SuppressionResult  # pylint: disable=import-outside-toplevel
    th = Thresholds(5.0, 3.0, 8, 20, 15.0, 0.05, True)

    def reg(i):
        key = SeriesKey("micro", "b580", "client", f"gemm-{i}", "triton", "tflops", "{}")
        return Verdict(key, D1, Status.REGRESSION, 10.0 + i, -5.0, 10.0, 0.1, 9, th)

    new = tuple(reg(i) for i in range(n_new))
    sup = SuppressionResult(new=new, confirmed=(Confirmed(new[0].key, new[0], 2, D1), ), sustained=(reg(40), ),
                            muted=(reg(41), ), storms=(StormDigest("flash-attn", 11, 9.5, 20.0), ),
                            storm_nights=frozenset({D1}), suspect={"micro": "partial run"})
    return Report(date(2026, 11, 16), new, sup, ("careful", ))


def test_sinks_render_suppression_sections_short():
    out = io.StringIO()
    MarkdownSink(out).emit(_suppression_report())
    text = out.getvalue()
    for title in ("## New (12)", "## Confirmed (1)", "## Sustained (1)", "## Muted (flip-flop) (1)", "## Storms (1)",
                  "## Warnings"):
        assert title in text
    assert "- ... and 2 more" in text and "flash-attn: 11 new" in text and "2 nights since 2026-11-01" in text


def test_json_sink_serialises_suppression(tmp_path):
    path = tmp_path / "s.json"
    JsonSink(path).emit(_suppression_report(2))
    data = json.loads(path.read_text())
    assert data["suppression"]["storm_nights"] == ["2026-11-01"] and len(data["suppression"]["new"]) == 2
    assert data["suppression"]["confirmed"][0]["streak"] == 2


def test_cli_rejects_nights_below_one(tmp_path, capsys):
    assert main(["--artifacts", str(tmp_path), "--scope", "nightly-b580-micro", "--nights", "0"]) == 2
    assert "--nights must be at least 1, got 0" in capsys.readouterr().err


def _metric_report():
    from benchmark_monitor.suppress import Confirmed, SuppressionResult  # pylint: disable=import-outside-toplevel
    th = Thresholds(5.0, 3.0, 8, 20, 15.0, 0.05, True)

    def reg(bench, metric, drop, params="{}"):
        key = SeriesKey("micro", "b580", "client", bench, "triton", metric, params)
        return Verdict(key, D1, Status.REGRESSION, drop, -5.0, 10.0, 0.1, 9, th)

    new = (reg("b-attn", "gbps", 9.0), reg("a-gemm", "tflops", 12.0), reg("b-attn", "tflops", 9.1),
           reg("a-gemm", "gbps", 12.0), reg("c-add", "gbps", 9.1, '{"n":1}'), reg("c-add", "gbps", 9.1, '{"n":0}'))
    sup = SuppressionResult(new=new, confirmed=tuple(Confirmed(v.key, v, 2, D1) for v in new[:3]), sustained=(),
                            muted=(), storms=(), storm_nights=frozenset(), suspect={})
    return Report(date(2026, 11, 16), new, sup, ())


def test_sink_lists_each_case_once_with_all_its_metrics():
    out = io.StringIO()
    MarkdownSink(out).emit(_metric_report())
    text = out.getvalue()
    assert "4 regressing cases tonight (6 series); 4 new." in text
    assert "## New (4, 6 series)" in text
    assert "- a-gemm / b580 / triton `{}`: gbps -12.0%, tflops -12.0%" in text  # tie on drop: metric name order
    assert "- b-attn / b580 / triton `{}`: tflops -9.1%, gbps -9.0%" in text
    assert text.count("a-gemm / b580 / triton") == 2  # New and Confirmed only
    assert "## Confirmed (2, 3 series)" in text
    assert "b-attn / b580 / triton `{}`: gbps -9.0% (2 nights since 2026-11-01), tflops -9.1% (2 nights since 2026-11-01)" in text


def test_case_order_is_deterministic():
    vs = list(_metric_report().suppression.new)
    first = [label for label, _ in _by_case(vs)]
    assert first == [label for label, _ in _by_case(reversed(vs))]
    # drop desc, then benchmark, then params
    assert first == [
        "a-gemm / b580 / triton `{}`", "b-attn / b580 / triton `{}`", "c-add / b580 / triton `{\"n\":0}`",
        "c-add / b580 / triton `{\"n\":1}`"
    ]


def test_by_case_lists_the_worst_case_first_and_the_worst_metric_first():

    def v(bench, metric, drop):
        key = SeriesKey("micro", "b580", "client", bench, "triton", metric, "{}")
        return Verdict(key, D1, Status.REGRESSION, drop, -5.0, 10.0, 0.1, 9, _th())

    # by name "a" < "b" and "gbps" < "tflops": only the drop puts "b" and "tflops" first
    got = _by_case([v("a", "gbps", 5.0), v("a", "tflops", 20.0), v("b", "gbps", 30.0), v("c", "gbps", 10.0)])
    assert [label.split(" / ")[0] for label, _ in got] == ["b", "a", "c"]
    assert [m.key.metric for m in got[1][1]] == ["tflops", "gbps"]


def test_markdown_table_identifies_series_and_escapes_cells():
    key = SeriesKey("third_party", "b580", "ci|x", "moe", "triton-td", "tflops", '{"label":"a|b`c\nd"}')
    th = Thresholds(5.0, 3.0, 8, 20, 15.0, 0.05, True)
    rep = Report(date(2026, 11, 16), (Verdict(key, D1, Status.REGRESSION, 12.34, -4.5, 10.0, 0.2, 9, th), ))
    text = MarkdownSink(io.StringIO()).render(rep)
    header, _, row = [ln for ln in text.splitlines() if ln.startswith("|")]
    assert "compiler" in header and "source" in header and "tag" in header
    assert "triton-td" in row and "third_party" in row
    cells = row.replace("\\|", "\0").split("|")[1:-1]
    assert len(cells) == header.count("|") - 1  # escaped pipe did not add a column
    assert "`" not in row and "\n" not in row and "a\\|b" in row


def test_history_start_default_is_three_windows_and_configurable():
    assert history_start(date(2026, 11, 30), None, 20) == date(2026, 10, 1)
    assert history_start(date(2026, 11, 30), 5, 20) == date(2026, 11, 25)
    assert history_start(date(2026, 11, 30), 0, 20) == date.min


def test_cli_gappy_series_keeps_enough_points_for_the_window(tmp_path):
    # One run every 3rd night: the last 20 *calendar* days hold only ~6 points (< min_history 8).
    base = date(2026, 11, 1)
    offsets = list(range(0, 33, 3)) + [33]  # 11 flat runs, then a 20% drop
    for off in offsets:
        night = base + timedelta(days=off)
        write(
            tmp_path / "art" / f"n{off}-report.csv",
            [wide(run_uuid=f"r{off}", datetime=f"{night}T03:00:00", tflops="8.0" if off == 33 else "10.0", hbm_gbs="")])
    out = tmp_path / "out.json"
    argv = [
        "--artifacts",
        str(tmp_path / "art"), "--scope", "nightly-b580-micro", "--as-of",
        str(base + timedelta(days=33)), "--format", "json", "--out",
        str(out)
    ]
    assert main(argv) == 0
    data = json.loads(out.read_text())
    assert data["counts"] == {"regression": 1} and data["verdicts"][0]["n_history"] == 11


def _signed_report(higher_is_better):
    from benchmark_monitor.suppress import SuppressionResult  # pylint: disable=import-outside-toplevel
    th = Thresholds(5.0, 3.0, 8, 20, 15.0, 0.05, higher_is_better)
    metric = "tflops" if higher_is_better else "time_us"
    key = SeriesKey("micro", "b580", "client", "gemm", "triton", metric, "{}")
    v = Verdict(key, D1, Status.REGRESSION, 9.1 if higher_is_better else 20.0, -5.0, 10.0, 0.1, 9, th)
    return Report(date(2026, 11, 16), (v, ), SuppressionResult(new=(v, ), sustained=(v, ), muted=(v, )))


def test_sink_prints_actual_direction_of_change():
    out = io.StringIO()
    MarkdownSink(out).emit(_signed_report(True))
    assert out.getvalue().count("tflops -9.1%") == 3  # a fall of a higher-is-better metric
    out = io.StringIO()
    MarkdownSink(out).emit(_signed_report(False))
    assert out.getvalue().count("time_us +20.0%") == 3  # a rise of a lower-is-better metric: worse
    assert "time_us -20.0%" not in out.getvalue()


def _families_report():
    from benchmark_monitor.suppress import ConfirmedFamily, SuppressionResult  # pylint: disable=import-outside-toplevel

    keys = tuple(
        SeriesKey("micro", "b580", "client", f"flash-attn-{i}", "triton", m, "{}")
        for i in range(5)
        for m in ("tflops", "gbps"))
    fam = ConfirmedFamily("micro", "flash-attn", D2, D1, keys)
    return Report(date(2026, 11, 20), (), SuppressionResult(confirmed_families=(fam, )))


def test_confirmed_families_in_markdown_and_json(tmp_path):
    out = io.StringIO()
    MarkdownSink(out).emit(_families_report())
    text = out.getvalue()
    assert "## Confirmed families (1)" in text
    assert "flash-attn (micro): storm night 2026-11-01, confirmed 2026-11-20, 5 cases" in text  # 10 series, 5 cases
    assert "flash-attn-0 / b580 / triton" in text and "flash-attn-3" not in text and "... and 2 more" in text
    path = tmp_path / "f.json"
    JsonSink(path).emit(_families_report())
    fam = json.loads(path.read_text())["suppression"]["confirmed_families"][0]
    assert (fam["family"], fam["source"], fam["night"], fam["n_cases"]) == ("flash-attn", "micro", "2026-11-20", 5)
    assert len(fam["top_cases"]) == 3


def test_no_families_section_without_the_field():
    out = io.StringIO()
    MarkdownSink(out).emit(_metric_report())  # a result without confirmed_families
    assert "Confirmed families" not in out.getvalue()


def test_storm_scenario_renders_one_confirmed_family(tmp_path):
    """A 12-case family storm on night S, still regressing on S+1, through the real suppress.apply."""
    from benchmark_monitor.suppress import SuppressConfig, apply  # pylint: disable=import-outside-toplevel
    th = Thresholds(5.0, 3.0, 5, 20, 15.0, 0.05, True)
    storm, tonight = date(2026, 11, 9), date(2026, 11, 10)

    def verdicts(day, status):
        out = [
            Verdict(SeriesKey("micro", "b580", "client", "gemm", "triton", "tflops", f'{{"case":"g{j:02d}"}}'), day,
                    status, 10.0, -4.0, 10.0, 0.1, 20, th) for j in range(12)
        ]
        return out + [
            Verdict(SeriesKey("micro", "b580", "client", "filler", "triton", "tflops", f'{{"case":"ok{j}"}}'), day,
                    Status.OK, 0.0, 0.0, 10.0, 0.1, 20, th) for j in range(100)
        ]

    hist = {storm: verdicts(storm, Status.REGRESSION), tonight: verdicts(tonight, Status.REGRESSION)}
    sup = apply(hist, SuppressConfig(), tonight)
    assert len(sup.confirmed_families) == 1 and not sup.confirmed
    report = Report(tonight, tuple(hist[tonight]), sup)
    out = io.StringIO()
    MarkdownSink(out).emit(report)
    text = out.getvalue()
    assert "## Confirmed families (1)" in text
    assert "gemm (micro): storm night 2026-11-09, confirmed 2026-11-10, 12 cases" in text
    path = tmp_path / "s.json"
    JsonSink(path).emit(report)
    fams = json.loads(path.read_text())["suppression"]["confirmed_families"]
    assert len(fams) == 1 and (fams[0]["family"], fams[0]["n_cases"]) == ("gemm", 12)


def _same_shape_report(*keys):
    from benchmark_monitor.suppress import SuppressionResult  # pylint: disable=import-outside-toplevel
    th = Thresholds(5.0, 3.0, 8, 20, 15.0, 0.05, True)
    new = tuple(Verdict(k, D1, Status.REGRESSION, 12.0, -5.0, 10.0, 0.1, 9, th) for k in keys)
    return Report(date(2026, 11, 16), new, SuppressionResult(new=new))


def test_labels_tell_compilers_of_one_shape_apart():
    keys = [SeriesKey("third_party", "b580", "client", "gemm", c, "tflops", '{"m":1}') for c in ("triton", "onednn")]
    text = MarkdownSink(io.StringIO()).render(_same_shape_report(*keys))
    assert "- gemm / b580 / triton `{\"m\":1}`: tflops -12.0%" in text
    assert "- gemm / b580 / onednn `{\"m\":1}`: tflops -12.0%" in text
    assert "## New (2)" in text and "[third_party, client]" not in text  # no source/tag noise without a clash


def test_labels_add_source_and_tag_only_when_they_clash():
    keys = [
        SeriesKey("micro", "b580", "client", "gemm", "triton", "tflops", "{}"),
        SeriesKey("third_party", "b580", "ci", "gemm", "triton", "tflops", "{}"),
    ]
    text = MarkdownSink(io.StringIO()).render(_same_shape_report(*keys))
    assert "- gemm / b580 / triton `{}` [micro, client]: tflops -12.0%" in text
    assert "- gemm / b580 / triton `{}` [third_party, ci]: tflops -12.0%" in text


def test_json_confirmed_families_keep_series_keys(tmp_path):
    path = tmp_path / "k.json"
    JsonSink(path).emit(_families_report())
    fam = json.loads(path.read_text())["suppression"]["confirmed_families"][0]
    assert len(fam["keys"]) == 10 and fam["n_cases"] == 5  # per series, plus the grouped summary
    assert fam["keys"][0]["benchmark"] == "flash-attn-0" and fam["keys"][0]["metric"] == "tflops"


def test_signed_metric_keeps_zero_and_negative_values(tmp_path, cat):
    rows = [
        long(value_name="ns_per_arg", value="-10.5"),
        long(value_name="ns_per_arg", value="0"),
        long(value_name="ns_per_arg", value="nan"),  # absent
        long(value_name="ns_per_arg", value=""),  # absent
        long(value_name="ns_per_arg", value="-inf"),  # non-finite
        long(value_name="time_us", value="0"),  # placeholder for an unsigned metric
        long(value_name="time_us", value="-3"),
    ]
    p = write(tmp_path / "s-report.csv", rows)
    obs = list(CsvReportSource([p], cat).observations(scope(cat, "nightly-b580-vllm"), D1, D2))
    assert [(o.key.metric, o.value) for o in obs] == [("ns_per_arg", -10.5), ("ns_per_arg", 0.0)]


def test_cli_flags_negative_ns_per_arg_regression(tmp_path):
    for day in range(1, 13):  # -10 ns for 11 nights, then -8: a lower-is-better metric got worse
        value = "-8.0" if day == 12 else "-10.0"
        write(tmp_path / "art" / f"n{day}-report.csv",
              [long(run_uuid=f"r{day}", ts=f"2026-11-{day:02d}T03:00:00", value_name="ns_per_arg", value=value)])
    out = tmp_path / "out.json"
    argv = [
        "--artifacts",
        str(tmp_path / "art"), "--scope", "nightly-b580-vllm", "--as-of", "2026-11-12", "--format", "json", "--out",
        str(out)
    ]
    assert main(argv) == 0
    data = json.loads(out.read_text())
    assert data["counts"] == {"regression": 1}
    assert data["verdicts"][0]["key"]["metric"] == "ns_per_arg" and data["verdicts"][0]["n_history"] == 11


def _th(higher=True):
    return Thresholds(5.0, 3.0, 8, 20, 15.0, 0.05, higher)


def test_labels_in_bullets_are_escaped():
    """Artifact text must not break a bullet across lines, close its code span or start a heading."""
    from benchmark_monitor.suppress import Confirmed, SuppressionResult  # pylint: disable=import-outside-toplevel
    key = SeriesKey("micro", "b580", "client", "gemm\n# x", "triton\n## y", "tflops", '{"a": "`\nb"}')
    v = Verdict(key, D1, Status.REGRESSION, 9.0, -5.0, 10.0, 0.1, 9, _th())
    sup = SuppressionResult(new=(v, ), confirmed=(Confirmed(key, v, 2, D1), ), sustained=(v, ))
    text = MarkdownSink(io.StringIO()).render(Report(date(2026, 11, 16), (v, ), sup, ("scope `a\n# w", )))
    assert "gemm # x / b580 / triton ## y `{\"a\": \"' b\"}`: tflops -9.0%" in text
    assert text.count("gemm # x") == 3  # New, Confirmed, Sustained: one line each
    assert not [line for line in text.splitlines() if line.startswith(("# x", "## y", "# w"))]
    assert "- scope 'a # w" in text


def test_confirmed_rows_show_the_change():
    text = MarkdownSink(io.StringIO()).render(_signed_report(False))
    assert "time_us +20.0% (2 nights since" not in text  # no confirmed rows in this report
    from benchmark_monitor.suppress import Confirmed, SuppressionResult  # pylint: disable=import-outside-toplevel
    rep = _signed_report(False)
    v = rep.verdicts[0]
    sup = SuppressionResult(confirmed=(Confirmed(v.key, v, 2, D1), ))
    text = MarkdownSink(io.StringIO()).render(Report(rep.as_of, rep.verdicts, sup))
    assert "- gemm / b580 / triton `{}`: time_us +20.0% (2 nights since 2026-11-01)" in text


def test_json_sink_writes_non_finite_numbers_as_null(tmp_path):
    from benchmark_monitor.suppress import SuppressionResult  # pylint: disable=import-outside-toplevel
    key = SeriesKey("micro", "b580", "client", "gemm", "triton", "tflops", "{}")
    v = Verdict(key, D1, Status.REGRESSION, float("inf"), float("nan"), float("-inf"), 0.1, 9, _th())
    path = tmp_path / "n.json"
    JsonSink(path).emit(Report(date(2026, 11, 16), (v, ), SuppressionResult(new=(v, ))))
    text = path.read_text()
    assert "NaN" not in text and "Infinity" not in text
    row = json.loads(text, parse_constant=pytest.fail)["verdicts"][0]  # strict: parse_constant fires on nan/inf
    assert row["drop_pct"] is None and row["z"] is None and row["baseline_median"] is None


def test_cli_rejects_huge_nights_and_clamps_huge_history(tmp_path, capsys):
    base = ["--artifacts", str(tmp_path), "--scope", "nightly-b580-micro"]
    assert main(base + ["--nights", "99999999"]) == 2
    assert capsys.readouterr().err.startswith("error:")
    assert main(base + ["--nights", "99999999"]) == 2  # no int overflow either
    assert main(base + ["--history-days", "99999999999"]) == 0  # beyond year 1 reads everything, no traceback


def test_header_counts_storm_flags_and_pluralises():
    from benchmark_monitor.suppress import StormDigest, SuppressionResult  # pylint: disable=import-outside-toplevel
    key = SeriesKey("micro", "b580", "client", "gemm", "triton", "tflops", "{}")
    v = Verdict(key, D1, Status.REGRESSION, 19.0, -5.0, 10.0, 0.1, 9, _th())
    sup = SuppressionResult(storms=(StormDigest("flash-attn", 12, 19.0, 30.0), ))
    text = MarkdownSink(io.StringIO()).render(Report(date(2026, 11, 16), (v, ), sup))
    assert "1 regressing case tonight (1 series); 0 new, 12 new series folded into storms." in text
    assert "flash-attn: 12 new, median 19.0% worse, worst 30.0% worse" in text  # no sign: a family mixes directions
    sourced = SuppressionResult(storms=(StormDigest("gemm", 10, 8.0, 9.0, "micro"), ))
    assert "gemm (micro): 10 new" in MarkdownSink(io.StringIO()).render(Report(date(2026, 11, 16), (v, ), sourced))
    plain = MarkdownSink(io.StringIO()).render(Report(date(2026, 11, 16), (v, ), SuppressionResult(new=(v, ))))
    assert "1 regressing case tonight (1 series); 1 new." in plain and "storms" not in plain


def test_confirmed_family_top_cases_are_the_worst_first():
    rep = _families_report()
    drops = {0: 5.0, 1: 7.0, 2: 30.0, 3: 6.0, 4: 20.0}  # flash-attn-2 is the worst case, then -4, -1
    verdicts = tuple(
        Verdict(k, D2, Status.REGRESSION, drops[int(k.benchmark[-1])], -5.0, 10.0, 0.1, 9, _th())
        for k in rep.suppression.confirmed_families[0].keys)
    rep = Report(rep.as_of, verdicts, rep.suppression)
    text = MarkdownSink(io.StringIO()).render(rep)
    top = next(line for line in text.splitlines() if "flash-attn (micro)" in line)
    assert top.index("flash-attn-2") < top.index("flash-attn-4") < top.index(
        "flash-attn-1") and "flash-attn-0" not in top
    path = io.StringIO()
    JsonSink(path).emit(rep)
    assert [
        c.split(" / ")[0] for c in json.loads(path.getvalue())["suppression"]["confirmed_families"][0]["top_cases"]
    ] == ["flash-attn-2", "flash-attn-4", "flash-attn-1"]


def test_suspect_sources_and_held_warnings_reach_the_markdown():
    from benchmark_monitor.pipeline import run  # pylint: disable=import-outside-toplevel
    from datetime import timezone  # pylint: disable=import-outside-toplevel
    from benchmark_monitor import Observation  # pylint: disable=import-outside-toplevel

    class Gappy:  # runs five nights ago, then tonight with a drop: a 5-day data gap

        def observations(self, sc, _start, end):
            key = SeriesKey(sc.source, sc.platform, "client", "gemm", "triton", "tflops", "{}")
            for i in range(30):
                day = end - timedelta(days=5 + i)
                yield Observation(key, f"r{i}", datetime(day.year, day.month, day.day, 3, tzinfo=timezone.utc), 10.0)
            yield Observation(key, "now", datetime(end.year, end.month, end.day, 3, tzinfo=timezone.utc), 5.0)

    rep = run(load_catalog(), Gappy(), ["nightly-b580-micro"], date(2026, 11, 20), 1)
    text = MarkdownSink(io.StringIO()).render(rep)
    assert "## Suspect sources (1)" in text and "- micro: previous data night is 5 days back" in text
    assert "micro: 1 new flag(s) held back, previous data night is 5 days back" in text  # result.warnings
    assert "0 new" in text


def test_history_start_clamps_overflow_and_cli_rejects_negative_days(tmp_path, capsys):
    assert history_start(date(2026, 11, 30), 10**6, 20) == date.min
    assert history_start(date(2026, 11, 30), 10**12, 20) == date.min
    assert history_start(date(1, 1, 1), None, 20) == date.min
    # warm-up nights before 0001-01-01 do not exist: a clean error, not a traceback
    assert main(["--artifacts", str(tmp_path), "--scope", "nightly-b580-micro", "--as-of", "0001-01-01"]) == 2
    assert capsys.readouterr().err.startswith("error:")
    with pytest.raises(SystemExit) as exc:
        main(["--artifacts", str(tmp_path), "--scope", "nightly-b580-micro", "--history-days", "-1"])
    assert exc.value.code == 2 and "error:" in capsys.readouterr().err


def test_bom_does_not_hide_the_identity_columns(tmp_path, cat):
    for name, row in (("w", wide), ("l", long)):
        rows = [row(params='{"N": 1}'), row(params='{"N": 2}')]
        cols = ["params", "run_uuid"] + [c for c in rows[0] if c not in ("params", "run_uuid")]
        p = tmp_path / f"{name}-report.csv"
        with p.open("w", newline="", encoding="utf-8-sig") as f:  # a spreadsheet re-save: BOM first
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    sc = scope(cat, "nightly-b580-micro")
    obs = list(CsvReportSource([tmp_path / "w-report.csv"], cat).observations(sc, D1, D2))
    assert {o.key.params for o in obs} == {'{"N":1}', '{"N":2}'} and {o.run_id for o in obs} == {"r1"}
    obs = list(CsvReportSource([tmp_path / "l-report.csv"], cat).observations(scope(cat, "nightly-b580-vllm"), D1, D2))
    assert {o.run_id for o in obs} == {"r2"}


def test_file_without_identity_column_is_skipped_with_a_warning(tmp_path, cat):
    sc, vllm = scope(cat, "nightly-b580-micro"), scope(cat, "nightly-b580-vllm")
    cases = [
        (wide(), "params", sc),
        (wide(), "benchmark", sc),
        (long(), "run_uuid", vllm),
        (long(), "value_name", vllm),  # also breaks the format detection: reported as unknown
        (long(), "benchmark", vllm),
    ]
    for i, (row, drop, scp) in enumerate(cases):
        p = write(tmp_path / f"{i}-report.csv", [{k: v for k, v in row.items() if k != drop}])
        src = CsvReportSource([p], cat)
        assert not list(src.observations(scp, D1, D2))
        assert len(src.warnings) == 1 and p.name in src.warnings[0]
        if drop != "value_name":
            assert drop in src.warnings[0]


def test_unknown_format_and_bad_timestamps_warn(tmp_path, cat):
    unknown = write(tmp_path / "u-report.csv", [{"benchmark": "softmax", "speed": "1"}])
    bad = write(tmp_path / "t-report.csv", [
        wide(datetime="yesterday"),
        wide(datetime="1999-01-01"),
        wide(datetime=""),
        wide(datetime="0000-00-00 00:00:00"),
        wide()
    ])
    src = CsvReportSource([unknown, bad], cat)
    obs = list(src.observations(scope(cat, "nightly-b580-micro"), D1, D2))
    assert len(obs) == 2  # only the good row, tflops and gbps
    assert len(src.warnings) == 2
    assert "unknown report format" in src.warnings[0] and "u-report.csv" in src.warnings[0]
    assert "2 row(s) with an unparsable timestamp" in src.warnings[1]


def test_cli_surfaces_source_warnings(tmp_path, capsys):
    write(tmp_path / "u-report.csv", [{"benchmark": "softmax", "speed": "1"}])
    assert main(["--artifacts", str(tmp_path), "--scope", "nightly-b580-micro", "--as-of", "2026-11-12"]) == 0
    assert "unknown report format" in capsys.readouterr().out


def test_benchmark_glob_and_run_id_are_applied(tmp_path, cat):
    p = write(tmp_path / "g-report.csv",
              [wide(benchmark="softmax", run_uuid="a"),
               wide(benchmark="gemm", run_uuid="b")])
    only = type(scope(cat, "nightly-b580-micro"))(name="s", source="micro", platform="b580", tags=("client", ),
                                                  benchmarks=("soft*", ))
    obs = list(CsvReportSource([p], cat).observations(only, D1, D2))
    assert {o.key.benchmark for o in obs} == {"softmax"}
    assert {o.run_id for o in obs} == {"a"}
    p = write(tmp_path / "h-report.csv", [long(run_uuid="x")])
    obs = list(CsvReportSource([p], cat).observations(scope(cat, "nightly-b580-vllm"), D1, D2))
    assert [o.run_id for o in obs] == ["x"]


def test_cli_nights_has_an_upper_bound(tmp_path, capsys):
    base = ["--artifacts", str(tmp_path), "--scope", "nightly-b580-micro", "--as-of", "2026-11-20"]
    assert main(base + ["--nights", str(MAX_NIGHTS + 1)]) == 2
    assert f"--nights must be at most {MAX_NIGHTS}, got {MAX_NIGHTS + 1}" in capsys.readouterr().err
    assert main(base + ["--nights", str(MAX_NIGHTS)]) == 0


@pytest.mark.parametrize("as_of", ["0001-02-03", "0001-02-02", "0001-03-02"])
def test_cli_near_year_one_is_an_error_or_a_report_never_a_traceback(tmp_path, capsys, as_of):
    code = main(["--artifacts", str(tmp_path), "--scope", "nightly-b580-micro", "--nights", "1", "--as-of", as_of])
    assert code in (0, 2)
    assert code == 0 or capsys.readouterr().err.startswith("error:")
