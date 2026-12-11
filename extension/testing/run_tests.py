#!/usr/bin/env python3
"""Run the repository's test suites on the official core + triton-intel.

  python extension/testing/run_tests.py [--suites core,gluon,...] [--skip-list default] [--reports DIR]
                                        [--lit-dir DIR] [-- <more scripts/test-triton.sh options>]

The suites are the repository's own CI suites (scripts/test-triton.sh), run the way its CI runs them, against the
`triton` and `triton-intel` installed in the current environment instead of the in-tree build. Only the test
helpers the fork adds to core's own modules are supplied (pytest_plugin), so the test files run unchanged. Two
suites are the extension's own:

  extension   extension/tests: behaviour of the out-of-tree package that the repository's suites do not exercise
  lit         the backend's lit tests, with the lit-test drivers of an extension build configured with
              TRITON_INTEL_BUILD_TOOLS=ON (--lit-dir: that build's lit/ directory)

Any other suite name is passed to scripts/test-triton.sh as --<suite> (core, gluon, interpreter, tutorial,
triton-kernels, proton, instrumentation, inductor, ...). Exit status: non-zero if any suite failed.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
EXTENSION = HERE.parent
REPO = EXTENSION.parent
PLUGIN_ENV = {"PYTEST_PLUGINS": "pytest_plugin", "TRITON_INTEL_FORK_TEST_HELPERS": "1"}


def _env() -> dict[str, str]:
    env = dict(os.environ, **PLUGIN_ENV)
    env["PYTHONPATH"] = os.pathsep.join([str(HERE)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return env


def _check_stack() -> None:
    """The suites must test the installed core + triton-intel, not an in-tree build of this repository."""
    probe = ("import importlib.metadata as m, triton, triton_intel; "
             "core = next((d for d in m.distributions(name='triton')), None) or m.distribution('triton-windows'); "
             "print(core.metadata['Name'], core.version, m.version('triton-intel'), triton.__file__, sep='\\n')")
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                       cwd=pathlib.Path(sys.executable).parent)
    if r.returncode:
        raise SystemExit(f"triton + triton-intel are not importable in this environment:\n{r.stderr}")
    core, core_version, intel_version, module = r.stdout.splitlines()
    print(f"stack: {core} {core_version}, triton-intel {intel_version} ({module})", flush=True)


def _run(name: str, cmd: list[str], cwd: pathlib.Path, reports: pathlib.Path) -> int:
    t0 = time.time()
    log = reports / f"{name}.log"
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + f"\n# cwd {cwd}\n")
        f.flush()
        rc = subprocess.call(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=_env())
    print(f"{name:20s} rc={rc} {time.time() - t0:7.0f}s  {log}", flush=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--suites", default="core,extension")
    ap.add_argument("--skip-list", default="default", help="scripts/skiplist/<name> (the platform's skip lists)")
    ap.add_argument("--reports", type=pathlib.Path, default=pathlib.Path("test-reports"))
    ap.add_argument("--lit-dir", type=pathlib.Path,
                    help="an extension build's lit/ directory (TRITON_INTEL_BUILD_TOOLS=ON)")
    ap.add_argument("rest", nargs="*", help="more scripts/test-triton.sh options (after --)")
    a = ap.parse_args()
    _check_stack()
    reports = a.reports.resolve()
    reports.mkdir(parents=True, exist_ok=True)
    failed = []
    for suite in a.suites.split(","):
        if suite == "extension":
            cmd = [
                sys.executable, "-m", "pytest", "-vv", "-p", "no:cacheprovider", "--device", "xpu",
                f"--junitxml={reports / 'extension.xml'}",
                str(EXTENSION / "tests")
            ]
            rc = _run(suite, cmd, EXTENSION / "tests", reports)
        elif suite == "lit":
            if not a.lit_dir:
                raise SystemExit("lit: pass --lit-dir (an extension build configured with TRITON_INTEL_BUILD_TOOLS=ON)")
            rc = _run(suite,
                      [sys.executable, "-m", "lit", "-v", f"--xunit-xml-output={reports / 'lit.xml'}",
                       str(a.lit_dir)], a.lit_dir, reports)
        else:
            skip = REPO / "scripts" / "skiplist" / a.skip_list
            if not skip.is_dir():
                raise SystemExit(f"no skip-list directory {skip}")
            cmd = [
                "bash",
                str(REPO / "scripts" / "test-triton.sh"), f"--{suite}", "--skip-pip-install", "--skip-pytorch-install",
                "--reports-dir",
                str(reports / suite), "--skip-list",
                str(skip), *a.rest
            ]
            rc = _run(suite, cmd, REPO, reports)
        if rc:
            failed.append(suite)
    print("failed suites: " + (", ".join(failed) if failed else "none"), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
