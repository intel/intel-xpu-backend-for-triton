#!/usr/bin/env python3
"""Check how an extension module's symbols relate to its core library's.

Usage: check_symbols.py <extension.so> <libtriton.so> [report.txt]

Linking the extension against libtriton (first on the link line) resolves every core, LLVM and MLIR
symbol libtriton exports to libtriton. What remains defined in both falls in three classes:

* vague-linkage objects (inline variables, template statics, vtables, typeinfo; nm type V/v/u): every
  library that instantiates a template has its copy, as any upstream plugin does. MLIR's implicit TypeIDs
  are among them; they are unified by name through FallbackTypeIDResolver::registerImplicitTypeID,
  which therefore must resolve to libtriton (checked). Function-local singletons (e.g. MLIR side-effect
  resources) are per library and listed in the report.
* strong data (B/D/G/R/S): a second copy of real state. Not allowed, except nanobind's exception
  typeinfo/vtables (each module carries its own nanobind; exceptions match by type name).
* functions: duplicated code is harmless and only reported.

libtriton's exports are versioned (`name@@TRITON`), the extension's are not: names are compared without the version.
"""
import collections
import pathlib
import subprocess
import sys

VAGUE = set("Vvu")
STRONG = set("BbDdGgRrSs")
ALLOWED_STRONG_PREFIX = ("typeinfo for nanobind::", "typeinfo name for nanobind::", "vtable for nanobind::")
MUST_RESOLVE_TO_CORE = ("mlir::detail::FallbackTypeIDResolver::registerImplicitTypeID(llvm::StringRef)", )


def table(lib):
    out = subprocess.run(["nm", "-D", "--defined-only", lib], capture_output=True, text=True, check=True).stdout
    syms = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            syms[parts[-1].split("@", 1)[0]] = parts[-2]  # name@@VERSION or name@VERSION
    return syms


def demangle(names):
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, check=True).stdout
    return dict(zip(names, out.splitlines()))


def main():
    ext, core = table(sys.argv[1]), table(sys.argv[2])
    both = sorted(set(ext) & set(core))
    dem = demangle(sorted(ext))
    errors, kinds, singletons = [], collections.Counter(), []
    for s in both:
        t, d = ext[s], dem[s]
        if t in STRONG:
            kinds["strong data"] += 1
            if not d.startswith(ALLOWED_STRONG_PREFIX):
                errors.append(f"strong data symbol defined in both: {d}")
        elif t in VAGUE:
            kinds["vague-linkage data"] += 1
            if d.endswith("::instance") and "guard variable" not in d:
                singletons.append(d)
        else:
            kinds["functions"] += 1
    defined_names = set(dem.values())
    for f in MUST_RESOLVE_TO_CORE:
        if f in defined_names:
            errors.append(f"must resolve to libtriton but is defined in the extension: {f}")
    lines = [f"defined in the extension: {len(ext)}; also in libtriton: {len(both)}"]
    lines += [f"  {k}: {n}" for k, n in sorted(kinds.items())]
    lines += ["per-library singletons (function-local statics):"] + [f"  {d}" for d in singletons]
    lines += [f"ERROR {e}" for e in errors]
    report = "\n".join(lines) + "\n"
    print("check_symbols: " + report, end="")
    if len(sys.argv) > 3:
        pathlib.Path(sys.argv[3]).write_text(report)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
