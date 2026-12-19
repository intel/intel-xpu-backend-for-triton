#!/usr/bin/env python3
"""What the extension takes from the repository around it, derived from the repository each time.

Nothing here lists the fork's files: a fork change (a new lit test, a new test helper, a new profiler source, an
upstream merge) reaches the extension without an edit in extension/.

* pin: the upstream commit the repository's core files are at, its last upstream merge. The extension is built
  against, and runs with, upstream's core at that commit. TRITON_INTEL_CORE_COMMIT overrides it (a checkout
  without that history).
* core-private: the core files the core wheel does not ship, from that commit (private headers the backend
  includes, Proton's headers for the separately built profiler).
* lit-tree: the backend's lit tests, linked into one tree: the lit files the fork adds under core's test/, and the
  core lit files they run on (`%S/../x.mlir`).
* proton-sources / proton-headers: the XPU profiler in core's Proton tree (Xpu* files and the Xpupti directory).
* test-helpers: the top-level definitions the fork adds to or changes in core's triton._internal_testing.
* check: what must hold for a build to be right; prints problems, exits 1 if any.

usage: sources.py pin | core-private OUT | lit-tree OUT | proton-sources | proton-headers OUT |
                  test-helpers | check
"""
from __future__ import annotations

import argparse
import ast
import os
import pathlib
import posixpath
import re
import subprocess
import sys

EXTENSION = pathlib.Path(__file__).resolve().parents[1]
REPO = EXTENSION.parent
UPSTREAM = "https://github.com/triton-lang/triton.git"

PRIVATE_FILES = ["lib/Conversion/TritonGPUToLLVM/ReduceScanCommon.h", "lib/Target/LLVMIR/LLVMPasses.h"]
PRIVATE_DIRS = [
    "third_party/proton/csrc/include", "third_party/proton/common/include",
    "third_party/proton/Dialect/include/Dialect/Proton/IR"
]
TEST_HELPERS_FILE = "python/triton/_internal_testing.py"
LIT_SUFFIXES = (".mlir", ".ll", ".py", ".cfg")
LIT_INPUT = re.compile(r"%S/(\S+)")
XPU_PROTON = re.compile(r"^third_party/proton/csrc/(include|lib)/.*(/Xpu[^/]*|/Xpupti/[^/]+)$")


def git(*args: str, binary: bool = False, check: bool = True):
    # UTF-8 whatever the locale: the repository's files are, and Windows' default code page cannot decode them
    text = {} if binary else {"encoding": "utf-8", "errors": "replace"}
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, **text)
    if check and r.returncode != 0:
        stderr = r.stderr.decode(errors="replace") if binary else r.stderr
        raise SystemExit(f"git {' '.join(args)}: {stderr}".strip())
    return r.stdout if r.returncode == 0 else None


def pin() -> str:
    """The newest upstream commit merged into HEAD: the commit named by the newest reachable `Merge commit '<sha>'`
    whose tree has no third_party/intel (every commit of this repository has one, no upstream commit does, so a
    merge of one of this repository's own commits by its hash is not mistaken for an upstream merge)."""
    if commit := os.environ.get("TRITON_INTEL_CORE_COMMIT"):
        return commit
    for subject in (git("log", "--format=%s", "--grep=^Merge commit '", "HEAD") or "").splitlines():
        m = re.match(r"Merge commit '([0-9a-f]{40})'", subject)
        if m and git("cat-file", "-e", f"{m.group(1)}:third_party/intel", check=False) is None:
            return m.group(1)
    raise SystemExit("triton_intel: no upstream merge in this checkout's history; use a full clone or set "
                     "TRITON_INTEL_CORE_COMMIT to the repository's upstream base")


def ensure(commit: str) -> None:
    if git("cat-file", "-e", f"{commit}^{{commit}}", check=False) is not None:
        return
    git("fetch", "--depth=1", "--no-tags", UPSTREAM, commit)


def _write_if_changed(path: pathlib.Path, data: bytes) -> None:
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def core_private(out: pathlib.Path) -> tuple[str, int]:
    commit = pin()
    ensure(commit)
    names = list(PRIVATE_FILES)
    for d in PRIVATE_DIRS:
        names += git("ls-tree", "-r", "--name-only", commit, d).split()
    for rel in names:
        _write_if_changed(out / rel, git("show", f"{commit}:{rel}", binary=True))
    # DeviceType.h is generated when Proton is built; the core wheel has no plugin backends, so the backend-tag
    # placeholder is empty there (third_party/proton/CMakeLists.txt).
    tmpl = out / "third_party/proton/common/include/DeviceType.in"
    if tmpl.exists():
        text = "".join(line for line in tmpl.read_text(encoding="utf-8").splitlines(True)
                       if "@BACKEND_DEVICE_TAGS@" not in line)
        _write_if_changed(tmpl.parent / "DeviceType.h", text.encode())
    return commit, len(names)


def lit_tests() -> list[tuple[str, str]]:
    """(repository path, path in the lit tree): the lit files the fork adds under core's test/, and the files below
    test/ they name relative to their own directory (`%S/...`, e.g. a core test an Intel test runs another pass on),
    by their path below test/."""
    commit = pin()
    ensure(commit)
    added = git("diff", "--name-only", "--diff-filter=A", commit, "HEAD", "--", "test/").split()
    tests = {f for f in added if f.endswith(LIT_SUFFIXES) and not f.startswith("test/lib/")}
    for f in list(tests):
        for ref in LIT_INPUT.findall((REPO / f).read_text(encoding="utf-8", errors="replace")):
            path = posixpath.normpath(posixpath.join(posixpath.dirname(f), ref))
            if path.startswith("test/") and (REPO / path).is_file():
                tests.add(path)
    return [(f, f[len("test/"):]) for f in sorted(tests)]


def lit_tree(out: pathlib.Path) -> int:
    wanted = dict((dst, src) for src, dst in lit_tests())
    if out.exists():
        for link in [p for p in out.rglob("*") if p.is_symlink()]:
            if link.relative_to(out).as_posix() not in wanted:
                link.unlink()
    for dst, src in wanted.items():
        d = out / dst
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.is_symlink() or d.exists():
            d.unlink()
        d.symlink_to(REPO / src)
    return len(wanted)


def proton_sources() -> list[str]:
    return [f for f in git("ls-files", "third_party/proton/csrc").split() if XPU_PROTON.match(f)]


def proton_headers(out: pathlib.Path) -> int:
    """The XPU profiler's headers, alone, under their include paths: the rest of the repository's Proton headers
    carry the fork's changes, and the separate profiler compiles against core's (core-private)."""
    n = 0
    for f in proton_sources():
        if f.endswith(".h"):
            d = out / f[len("third_party/proton/csrc/include/"):]
            d.parent.mkdir(parents=True, exist_ok=True)
            if d.is_symlink() or d.exists():
                d.unlink()
            d.symlink_to(REPO / f)
            n += 1
    return n


def _definitions(text: str) -> dict[str, str]:
    """Top-level function and class definitions: name -> source (with decorators)."""
    tree = ast.parse(text)
    lines = text.splitlines(True)
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            out[node.name] = "".join(lines[start:node.end_lineno])
        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            # module-level state the helpers use (e.g. a counter), keyed by its text
            src = "".join(lines[node.lineno - 1:node.end_lineno])
            out[src] = src
    return out


def test_helpers() -> dict[str, tuple[str, str]]:
    """{core module: (fork file, source)}: every top-level definition of core's triton._internal_testing that the
    fork adds or changes, in the fork's order."""
    commit = pin()
    ensure(commit)
    fork = _definitions((REPO / TEST_HELPERS_FILE).read_text(encoding="utf-8"))
    base = _definitions(git("show", f"{commit}:{TEST_HELPERS_FILE}"))
    blocks = [src for name, src in fork.items() if base.get(name) != src]
    return {"triton._internal_testing": (TEST_HELPERS_FILE, "\n\n".join(blocks))}


def check() -> list[str]:
    commit = pin()
    ensure(commit)
    problems = []
    if git("show", f"{commit}:cmake/llvm-info.json") != (REPO / "cmake/llvm-info.json").read_text(encoding="utf-8"):
        problems.append(f"cmake/llvm-info.json differs from upstream {commit[:12]}'s: the extension would compile "
                        "against another LLVM than the core it runs with")
    if (REPO / "third_party/intel/backend/_C_intel.py").exists():
        problems.append("third_party/intel/backend/_C_intel.py: the extension installs its own file of that name")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "what",
        choices=["pin", "core-private", "lit-tree", "proton-sources", "proton-headers", "test-helpers", "check"])
    ap.add_argument("out", nargs="?", type=pathlib.Path)
    a = ap.parse_args()
    if a.what in ("core-private", "lit-tree", "proton-headers") and a.out is None:
        ap.error(f"{a.what} needs an output directory")
    if a.what == "pin":
        print(pin())
    elif a.what == "core-private":
        commit, count = core_private(a.out)
        print(f"core-private from {commit[:12]}: {count} files")
    elif a.what == "lit-tree":
        print(f"{lit_tree(a.out)} lit test paths linked into {a.out}")
    elif a.what == "proton-sources":
        print(";".join((REPO / f).as_posix() for f in proton_sources() if f.endswith(".cpp")))
    elif a.what == "proton-headers":
        print(f"{proton_headers(a.out)} XPU profiler headers linked into {a.out}")
    elif a.what == "test-helpers":
        for module, (src, text) in test_helpers().items():
            print(f"# {module} from {src}\n{text}")
    elif a.what == "check":
        problems = check()
        for p in problems:
            print(p)
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
