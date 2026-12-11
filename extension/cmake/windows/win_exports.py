#!/usr/bin/env python3
"""Compute the symbols libtriton must export for this extension on Windows (a .def for the core build).

A DLL exports only what it lists (at most 65 535 names), so a Windows core that an extension links
against must export the extension's needs. This lists every symbol the extension's objects and the
static libraries linked into it (the SPIR-V translator) reference and do not define, that libtriton's
link contains (from the core link's /MAP) or that LLVM/MLIR's static libraries define (the core relink
links all of them, so naming them in the .def pulls them into libtriton). Nothing of LLVM/MLIR is linked
into the extension itself: every global lives once, in libtriton.

usage: win_exports.py --objects <rsp> --static <lib>... --map <libtriton.map> --llvm <LLVM root>
                      --out-def <file> --out-rsp <file>
  --objects  file listing the extension's object files, one per line
  --static   static libraries linked into the extension (their undefined symbols count too)
  --map      the core's link map, from a link without a .def (/MAP /OPT:NOREF)
  --out-rsp  the LLVM/MLIR libraries the core relink must link (a linker response file)
"""
import argparse
import collections
import glob
import os
import re
import subprocess

TOOLS = None  # --tools

# Not exported: the C/C++ runtime and system import libraries, the nanobind runtime (the extension
# carries its own), Python's import library.
NOT_EXPORTED_SRC = re.compile(
    r"^(msvcrt|msvcprt|vcruntime|ucrt|libucrt|libcpmt|libcmt|libvcruntime|kernel32|"
    r"oldnames|nanobind-static|python3\d*|dlfcn|<.*>)", re.I)


def llvm_nm(llvm, paths, flag):
    out = set()
    for i in range(0, len(paths), 200):
        r = subprocess.run([
            os.path.join(TOOLS or os.path.join(llvm, "bin"), "llvm-nm.exe"), flag, "--format=just-symbols",
            *paths[i:i + 200]
        ], capture_output=True, text=True, check=True)
        out.update(l.strip() for l in r.stdout.splitlines() if l.strip() and not l.endswith(":"))
    return out


def map_publics(path):
    """Every public symbol of the core link: name -> (lib:object, is_function)."""
    syms, inside = {}, False
    for line in open(path, errors="replace"):
        if "Publics by Value" in line:
            inside = True
            continue
        if inside:
            if line.startswith(" entry point") or "Static symbols" in line:
                break
            parts = line.split()
            # "<section:offset> <symbol> <rva+base> [f] [i] <lib:object>"; f marks a function
            if len(parts) >= 4 and ":" in parts[0]:
                syms[parts[1]] = (parts[-1], "f" in parts[3:-1])
    return syms


def static_index(llvm, libs):
    """symbol -> first library member defining it, in link order."""
    first = {}
    for lib in libs:
        r = subprocess.run([
            os.path.join(TOOLS or os.path.join(llvm, "bin"), "llvm-nm.exe"), "--defined-only", "--format=just-symbols",
            lib
        ], capture_output=True, text=True, check=True)
        member = None
        for line in r.stdout.splitlines():
            if line.endswith((".obj:", ".o:")):
                member = f"{os.path.basename(lib)[:-4]}:{line[:-1]}"
                continue
            sym = line.strip()
            if sym and member:
                first.setdefault(sym, member)
    return first


def demangle(llvm, names):
    r = subprocess.run([os.path.join(TOOLS or os.path.join(llvm, "bin"), "llvm-undname.exe")],
                       input="\n".join(names) + "\n", capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    return {lines[i].strip(): lines[i + 1].strip() for i in range(0, len(lines) - 1, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", required=True)
    ap.add_argument("--static", nargs="*", default=[])
    ap.add_argument("--map", required=True)
    ap.add_argument("--llvm", required=True)
    # llvm-nm and llvm-undname: the LLVM root's own when it has them (a full LLVM build), else any LLVM bin dir
    ap.add_argument("--tools", default=None)
    ap.add_argument("--out-def", required=True)
    ap.add_argument("--out-rsp", required=True)
    a = ap.parse_args()
    global TOOLS
    TOOLS = a.tools

    objs = [l.strip() for l in open(a.objects) if l.strip()]
    undefined = llvm_nm(a.llvm, objs + a.static, "--undefined-only")
    defined_here = llvm_nm(a.llvm, objs + a.static, "--defined-only")
    publics = map_publics(a.map)
    llvm_libs = sorted(l for l in glob.glob(os.path.join(a.llvm, "lib", "MLIR*.lib")) +
                       glob.glob(os.path.join(a.llvm, "lib", "LLVM*.lib"))
                       if not os.path.basename(l).startswith(("LLVM-C", "MLIR-C")))
    for sym, member in static_index(a.llvm, llvm_libs).items():
        publics.setdefault(sym, (member, None))

    std_cache = {}

    def is_std(name):
        if name not in std_cache:
            std_cache[name] = "__cdecl std::" in demangle(a.llvm, [name]).get(name, "")
        return std_cache[name]

    need, skipped, data_without_import = [], collections.Counter(), []
    for s in sorted(undefined - defined_here):
        base = s[len("__imp_"):] if s.startswith("__imp_") else s  # __imp_X: declared dllimport
        if base not in publics:
            continue
        src, is_function = publics[base]
        if is_function is None:
            is_function = not re.search(r"@@[0-9]", base) if base.startswith("?") else True
        if NOT_EXPORTED_SRC.match(src):
            skipped[src.split(":")[0]] += 1
        elif base.startswith(("?__global_delete", "?__empty_global_delete")):
            skipped["compiler-generated"] += 1
        elif base.startswith("??_E"):
            # a vector deleting destructor only aliases the scalar one unless code uses delete[]
            skipped["vector deleting destructor"] += 1
            scalar = "??_G" + base[4:]
            if scalar in publics and publics[scalar][1] is not False \
                    and not NOT_EXPORTED_SRC.match(publics[scalar][0]) and not is_std(scalar):
                need.append(scalar)
        elif base.startswith("??_G") and is_std(base):
            skipped["std deleting destructor"] += 1
        elif not is_function and base == s:
            # data referenced without dllimport cannot be imported: extend win_overrides.py
            skipped["data without dllimport"] += 1
            data_without_import.append((base, src))
        else:
            need.append(base if is_function else f"{base} DATA")
    need = sorted(set(need))
    with open(a.out_def, "w") as f:
        f.write("EXPORTS\n" + "".join(f"  {s}\n" for s in need))
    with open(a.out_rsp, "w") as f:
        f.write("\n".join(f'"{l}"' for l in llvm_libs) + "\n")
    print(f"win_exports: {len(objs)} objects, {len(undefined)} undefined; core publics {len(publics)}; "
          f"exported {len(need)}; not exported {dict(skipped)}")
    for base, src in data_without_import:
        print(f"  WARNING data referenced without dllimport: {base} ({src})")
    if len(need) > 65535:
        raise SystemExit(f"{len(need)} exports exceed the DLL limit of 65535")


if __name__ == "__main__":
    main()
