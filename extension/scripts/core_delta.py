#!/usr/bin/env python3
"""The fork's changes to upstream's files (its "core delta"), and what each one means for the extension.

The extension runs on upstream's core at the repository's upstream base, so every change this repository makes to
an upstream file is either something the extension does not need, something it supplies itself, or a gap. Each
changed upstream file is classified in core-delta.json (by path pattern for tests and CI, by file otherwise, with a
key of the reviewed change), and `--check` fails when the fork changes an upstream file in a way nobody has
classified yet, e.g. a new default in a core module that the extension would silently not have. This is the gate
for what cannot reach the extension by a merge: run it in CI on every change to main.

The key of a change hashes only the lines the fork adds and removes (`git diff -U0`), so an upstream merge that
changes other parts of a file leaves it alone; only a change of the fork's own lines, or of the upstream lines it
replaces, asks for a review.

Usage: core_delta.py --check        fail on unclassified or changed deltas
       core_delta.py --summary      counts per kind
       core_delta.py --rehash F...  record the current change of reviewed files F after re-classifying them
       core_delta.py --classify KIND NOTE F...   classify files F (new entries)
       core_delta.py --prune        drop entries for files the fork no longer changes

Upstream files are those the base commit has (`git diff <base> --diff-filter=CDMRTUXB`), so files the fork adds are
not part of the delta.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import pathlib
import sys

import sources

EXTENSION = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = EXTENSION / "core-delta.json"


def changed(commit: str) -> dict[str, tuple[str, int, int]]:
    """{upstream file: (key of the change, lines added, lines removed)} for the working tree against `commit`."""
    names = sources.git("diff", commit, "--diff-filter=CDMRTUXB", "--name-only").split()
    stats = {}
    for line in sources.git("diff", commit, "--diff-filter=CDMRTUXB", "--numstat").splitlines():
        a, r, f = line.split("\t")
        stats[f] = (int(a) if a != "-" else 0, int(r) if r != "-" else 0)
    out = {}
    for f in names:
        # fixed options: the key must not depend on the clone or the user's git configuration
        diff = sources.git("diff", "-U0", "--no-color", "--no-ext-diff", "--no-textconv", "--diff-algorithm=myers",
                           commit, "--", f)
        lines = [ln for ln in diff.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
        out[f] = (hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16], *stats.get(f, (0, 0)))
    return out


def classify(manifest: dict, f: str) -> tuple[str, dict | None]:
    entry = manifest["files"].get(f)
    if entry:
        return entry["kind"], entry
    for pattern, kind in manifest["patterns"].items():
        if fnmatch.fnmatch(f, pattern):
            return kind, None
    return "", None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--rehash", nargs="+", metavar="FILE")
    ap.add_argument("--classify", nargs="+", metavar="ARG")
    ap.add_argument("--prune", action="store_true")
    a = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    commit = sources.pin()
    sources.ensure(commit)
    delta = changed(commit)
    if a.rehash or a.classify or a.prune:
        if a.classify:
            kind, note, files = a.classify[0], a.classify[1], a.classify[2:]
            if kind not in manifest["kinds"]:
                raise SystemExit(f"unknown kind {kind}: {sorted(manifest['kinds'])}")
            for f in files:
                manifest["files"][f] = {"kind": kind, "tracking": "", "note": note}
            a.rehash = files
        for f in a.rehash or []:
            if f not in manifest["files"]:
                raise SystemExit(f"{f}: classify it in core-delta.json first")
            manifest["files"][f]["diff"] = delta[f][0] if f in delta else None
        if a.prune:
            for f in [f for f in manifest["files"] if f not in delta]:
                del manifest["files"][f]
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
        return 0
    problems, kinds = [], {}
    for f, (h, add, rem) in sorted(delta.items()):
        kind, entry = classify(manifest, f)
        if not kind:
            problems.append(f"{f}: the fork changes this upstream file (+{add}/-{rem}) and it is not classified")
            continue
        if entry is not None and entry.get("diff") != h:
            problems.append(f"{f}: the fork's change differs from the reviewed one ({entry.get('diff')} -> {h}): "
                            f"re-classify it (now: {kind}) and --rehash it")
        k = kinds.setdefault(kind, [0, 0, 0])
        k[0] += 1
        k[1] += add
        k[2] += rem
    gone = sorted(f for f in manifest["files"] if f not in delta)
    if a.summary or not a.check:
        width = max(len(k) for k in manifest["kinds"])
        print(f"upstream files the fork changes, against {commit[:12]}: {len(delta)}")
        for kind in manifest["kinds"]:
            n, add, rem = kinds.get(kind, [0, 0, 0])
            print(f"  {kind:{width}s} {n:4d} files  +{add}/-{rem}   {manifest['kinds'][kind]}")
    if gone:
        print(f"classified but no longer changed (--prune drops them): {gone}", file=sys.stderr)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1 if a.check else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
