#!/usr/bin/env python3
"""The fork's changes to upstream's files (its "core delta"), and what each one means for the extension.

Every changed upstream file is classified in core-delta.json (by path pattern for tests and CI, or in a
grouped entry keyed by a hash of the fork's changed lines). `--check` fails when the fork changes an
upstream file in a way nobody has classified yet: run it in CI on every change to main.

Usage: core_delta.py --check               fail on unclassified or changed deltas
       core_delta.py --summary             counts per kind
       core_delta.py --rehash F...         update the recorded diff hash for reviewed files F
       core_delta.py --classify KIND NOTE F...  classify files F into a group
       core_delta.py --prune               drop entries for files the fork no longer changes
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import pathlib
import sys

import sources

MANIFEST = pathlib.Path(__file__).resolve().parents[1] / "core-delta.json"


def changed(commit: str) -> dict[str, tuple[str, int, int]]:
    """{upstream file: (diff hash, lines added, lines removed)} for the working tree against `commit`."""
    names = sources.git("diff", commit, "--diff-filter=CDMRTUXB", "--name-only").split()
    stats = {}
    for line in sources.git("diff", commit, "--diff-filter=CDMRTUXB", "--numstat").splitlines():
        a, r, f = line.split("\t")
        stats[f] = (int(a) if a != "-" else 0, int(r) if r != "-" else 0)
    out = {}
    for f in names:
        diff = sources.git("diff", "-U0", "--no-color", "--no-ext-diff", "--no-textconv", "--diff-algorithm=myers",
                           commit, "--", f)
        lines = [ln for ln in diff.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
        out[f] = (hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16], *stats.get(f, (0, 0)))
    return out


def index(manifest: dict) -> dict[str, tuple[dict, str]]:
    """{file: (group, recorded hash)} across all groups."""
    out = {}
    for group in manifest["groups"]:
        for f, h in group["files"].items():
            out[f] = (group, h)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--rehash", nargs="+", metavar="FILE")
    ap.add_argument("--classify", nargs="+", metavar="ARG")
    ap.add_argument("--prune", action="store_true")
    a = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    commit = sources.pin()
    sources.ensure(commit)
    delta = changed(commit)
    by_file = index(manifest)

    if a.rehash or a.classify or a.prune:
        if a.classify:
            kind, note, files = a.classify[0], a.classify[1], a.classify[2:]
            if kind not in manifest["kinds"]:
                raise SystemExit(f"unknown kind {kind}: {sorted(manifest['kinds'])}")
            for f in files:
                if f in by_file:
                    del by_file[f][0]["files"][f]
            group = next((g for g in manifest["groups"] if g["kind"] == kind and g["note"] == note), None)
            if group is None:
                group = {"kind": kind, "note": note, "files": {}}
                manifest["groups"].append(group)
            for f in files:
                group["files"][f] = delta[f][0] if f in delta else None
            manifest["groups"] = [g for g in manifest["groups"] if g["files"]]
        for f in a.rehash or []:
            if f not in by_file:
                raise SystemExit(f"{f}: classify it in core-delta.json first")
            by_file[f][0]["files"][f] = delta[f][0] if f in delta else None
        if a.prune:
            for g in manifest["groups"]:
                for f in [f for f in g["files"] if f not in delta]:
                    del g["files"][f]
            manifest["groups"] = [g for g in manifest["groups"] if g["files"]]
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return 0

    problems, kinds = [], {}
    for f, (h, add, rem) in sorted(delta.items()):
        if f in by_file:
            group, recorded = by_file[f]
            kind = group["kind"]
            if recorded != h:
                problems.append(f"{f}: the fork's change differs from the reviewed one ({recorded} -> {h}): "
                                f"re-classify it (now: {kind}) and --rehash it")
        else:
            kind = next((k for pat, k in manifest["patterns"].items() if fnmatch.fnmatch(f, pat)), "")
            if not kind:
                problems.append(f"{f}: the fork changes this upstream file (+{add}/-{rem}) and it is not classified")
                continue
        k = kinds.setdefault(kind, [0, 0, 0])
        k[0] += 1
        k[1] += add
        k[2] += rem

    gone = sorted(f for f in by_file if f not in delta)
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
