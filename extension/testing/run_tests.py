#!/usr/bin/env python3
"""Run the repository's test suites on the official core + triton-intel.

  python extension/testing/run_tests.py [--suites core,gluon,...] [--skip-list default] [--reports DIR]
                                        [--lit-dir DIR] [-- <more scripts/test-triton.sh options>]

The suites are the repository's own CI suites (scripts/test-triton.sh), run the way its CI runs them, against the
`triton` and `triton-intel` installed in the environment of the Python that runs this script (first on PATH for
the suites; test-triton.sh's --venv only if it is that environment). Only the test helpers the fork adds to core's
own modules are supplied (pytest_plugin), so the test files run unchanged. Two suites are the extension's own:

  extension   extension/tests: behaviour of the out-of-tree package that the repository's suites do not exercise
  lit         the backend's lit tests, with the lit-test drivers of an extension build configured with
              TRITON_INTEL_BUILD_TOOLS=ON (--lit-dir: that build's lit/ directory)

Any other suite name is passed to scripts/test-triton.sh as --<suite> (core, gluon, interpreter, tutorial,
triton-kernels, proton, instrumentation, inductor, ...). Exit status: non-zero if any suite failed.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
EXTENSION = HERE.parent
REPO = EXTENSION.parent
PLUGIN_ENV = {"PYTEST_PLUGINS": "pytest_plugin", "TRITON_INTEL_FORK_TEST_HELPERS": "1"}


def _prepend(path: str, rest: str | None) -> str:
    return os.pathsep.join([path, rest] if rest else [path])


def _env() -> dict[str, str]:
    env = dict(os.environ, **PLUGIN_ENV)
    env["PYTHONPATH"] = _prepend(str(HERE), env.get("PYTHONPATH"))
    # scripts/test-triton.sh runs `python` from PATH: make it the interpreter _check_stack() checked
    env["PATH"] = _prepend(os.path.dirname(os.path.abspath(sys.executable)), env.get("PATH"))
    # scripts/test-triton.sh installs spirv-dis in ~/.local/bin; expose it for the standalone extension suite too
    local_bin = pathlib.Path.home() / ".local" / "bin"
    if local_bin.is_dir() and str(local_bin) not in env["PATH"].split(os.pathsep):
        env["PATH"] = os.pathsep.join([env["PATH"], str(local_bin)])
    return env


def _check_stack() -> None:
    """The suites must test the installed core + triton-intel, not an in-tree build of this repository."""
    probe = ("import importlib.metadata as m, json, triton, triton_intel; "
             "core = next((d for d in m.distributions(name='triton')), None) or m.distribution('triton-windows'); "
             "print(json.dumps([core.metadata['Name'], core.version, m.version('triton-intel'), triton.__file__, "
             "triton_intel.IN_TREE_BACKEND, triton_intel.NATIVE_ERROR]))")
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                       cwd=pathlib.Path(sys.executable).parent)
    if r.returncode:
        raise SystemExit(f"triton + triton-intel are not importable in this environment:\n{r.stderr}")
    core, core_version, intel_version, module, in_tree, native_error = json.loads(r.stdout)
    if in_tree:
        raise SystemExit(f"refusing to run against an in-tree backend ({in_tree}); install an unmodified core wheel")
    if native_error:
        raise SystemExit(f"triton-intel native backend is disabled: {native_error}")
    print(f"stack: {core} {core_version}, triton-intel {intel_version} ({module})", flush=True)


def _run(name: str, cmd: list[str], cwd: pathlib.Path, reports: pathlib.Path) -> int:
    t0 = time.time()
    log = reports / f"{name}.log"
    with open(log, "w", encoding="utf-8") as f:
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
    ap.add_argument("--lit-dir", type=lambda p: pathlib.Path(p).resolve(),
                    help="an extension build's lit/ directory (TRITON_INTEL_BUILD_TOOLS=ON)")
    ap.add_argument("rest", nargs="*", help="more scripts/test-triton.sh options (after --)")
    a = ap.parse_args()
    suites = a.suites.split(",")
    skip = REPO / "scripts" / "skiplist" / a.skip_list
    if set(suites) - {"extension", "lit"} and not skip.is_dir():
        raise SystemExit(f"no skip-list directory {skip}")
    if "lit" in suites and not (a.lit_dir and (a.lit_dir / "lit.site.cfg.py").is_file()):
        raise SystemExit("lit: pass --lit-dir, the lit/ directory of an extension build configured with "
                         "TRITON_INTEL_BUILD_TOOLS=ON")
    venv = REPO / ".venv"
    if "--venv" in a.rest and pathlib.Path(sys.prefix).resolve() != venv.resolve():
        raise SystemExit(f"--venv makes scripts/test-triton.sh activate {venv}, not this interpreter's environment "
                         f"({sys.prefix}): run this script with that environment's python instead")
    _check_stack()
    reports = a.reports.resolve()
    reports.mkdir(parents=True, exist_ok=True)
    failed = []
    for suite in suites:
        if suite == "extension":
            cmd = [
                sys.executable, "-m", "pytest", "-vv", "-p", "no:cacheprovider",
                f"--junitxml={reports / 'extension.xml'}",
                str(EXTENSION / "tests")
            ]
            rc = _run(suite, cmd, EXTENSION / "tests", reports)
        elif suite == "lit":
            rc = _run(suite, [
                sys.executable, "-c", "import sys; from lit.main import main; sys.exit(main())", "-v",
                f"--xunit-xml-output={reports / 'lit.xml'}",
                str(a.lit_dir)
            ], a.lit_dir, reports)
        else:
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
