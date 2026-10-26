"""Building the backend's launcher modules (driver.c, arch_parser.c, ...).

Core's `triton.runtime.build._build` compiles with a plain C compiler; the Intel launchers need the SYCL compiler
(or MSVC on Windows) and their flags.
"""
from __future__ import annotations

import functools
import locale
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from triton import knobs

_IS_WINDOWS = sys.platform == "win32"
SUBPROCESS_DECODE_ARGS = (locale.getpreferredencoding(), ) if _IS_WINDOWS else ()


def is_xpu():
    import torch
    return torch.xpu.is_available()


def _cc_cmd(cc, src, out, include_dirs, library_dirs, libraries):
    if "cl.EXE" in cc or "clang-cl" in cc or "icx-cl" in cc:
        cc_cmd = [cc, "/Zc:__cplusplus", "/std:c++20", src, "/nologo", "/O2", "/LD", "/wd4996", "/MD", "/EHsc"]
        cc_cmd += [f"/I{dir}" for dir in include_dirs]
        cc_cmd += [f"/Fo{os.path.join(os.path.dirname(out), 'main.obj')}"]
        cc_cmd += ["/link"]
        cc_cmd += [f"/OUT:{out}"]
        cc_cmd += [f"/IMPLIB:{os.path.join(os.path.dirname(out), 'main.lib')}"]
        cc_cmd += [f"/PDB:{os.path.join(os.path.dirname(out), 'main.pdb')}"]
        cc_cmd += [f"/LIBPATH:{dir}" for dir in library_dirs]
        cc_cmd += [f'{lib}.lib' for lib in libraries]
    else:
        cc_cmd = [cc, src, "-O3", "-shared", "-Wno-psabi"]
        if os.name != "nt":
            cc_cmd += ["-fPIC"]
        else:
            cc_cmd += ["-Wno-deprecated-declarations"]
        cc_cmd += [_library_flag(lib) for lib in libraries]
        cc_cmd += [f"-L{dir}" for dir in library_dirs]
        cc_cmd += [f"-I{dir}" for dir in include_dirs]
        cc_cmd += ["-o", out]

    return cc_cmd


@functools.lru_cache()
def _find_compiler(language: str) -> str:
    if language == "c":
        cc = os.environ.get("CC")
        if cc is not None:
            return cc
        clang = shutil.which("clang")
        gcc = shutil.which("gcc")
        cl = shutil.which("cl") if os.name == "nt" else None
        cc = cl or gcc or clang
        if cc is not None:
            return cc
        raise RuntimeError(
            "Failed to find C compiler. Please specify via CC environment variable or set triton.knobs.build.impl.")

    assert language == "c++"
    cxx = os.environ.get("CXX")
    if cxx is not None:
        return cxx

    clangxx = shutil.which("clang++")
    gxx = shutil.which("g++")
    cxx = gxx if gxx is not None else clangxx
    if cxx is not None:
        return cxx

    raise RuntimeError(
        "Failed to find C++ compiler. Please specify via CXX environment variable or set triton.knobs.build.impl.")


def _language_from_filename(source_name: str) -> str:
    ext = Path(source_name).suffix
    if ext == ".c":
        return "c"
    if ext in {".cc", ".cpp", ".cxx"}:
        return "c++"
    print(source_name)
    raise ValueError(f"Unrecognized file extension: {source_name}")


def _build(name: str, src: str, srcdir: str, library_dirs: list[str], include_dirs: list[str], libraries: list[str],
           ccflags: list[str], language: str = "c") -> str:
    if impl := knobs.build.impl:
        return impl(name, src, srcdir, library_dirs, include_dirs, libraries, ccflags)
    suffix = sysconfig.get_config_var('EXT_SUFFIX')
    so = os.path.join(srcdir, f'{name}{suffix}')
    cc = _find_compiler(language)
    scheme = sysconfig.get_default_scheme()
    # 'posix_local' is a custom scheme on Debian. However, starting Python 3.10, the default install
    # path changes to include 'local'. This change is required to use triton with system-wide python.
    if scheme == 'posix_local':
        scheme = 'posix_prefix'
    py_include_dir = sysconfig.get_paths(scheme=scheme)["include"]
    custom_backend_dirs = knobs.build.backend_dirs
    include_dirs = include_dirs + [srcdir, py_include_dir, *custom_backend_dirs]

    if is_xpu():
        csycl = shutil.which(knobs.intel.sycl_compiler) if knobs.intel.sycl_compiler else None
        if csycl is None:
            icpx = shutil.which("icpx")
            dpclang = shutil.which("dpclang++")
            csycl = icpx or dpclang
        cxx = shutil.which(os.environ.get("CXX", "shutil-dummy-value"))
        if cxx is None:
            clangpp = shutil.which("clang++")
            gxx = shutil.which("g++")
            cl = shutil.which("cl")
            cxx = csycl or cl if os.name == "nt" else csycl or clangpp or gxx
            if cxx is None:
                raise RuntimeError("Failed to find C++ compiler. Please specify via CXX environment variable.")
        cc = cxx

        if cxx is csycl:
            ccflags += ["-fsycl", "-fno-sycl-id-queries-fit-in-int"]
        else:
            if os.name != "nt":
                ccflags += ["--std=c++20"]
            if os.environ.get("TRITON_SUPPRESS_GCC_HOST_CODE_DEPRECATION_WARNINGS", "1") == "1":
                ccflags += ["-Wno-deprecated-declarations"]
            if os.environ.get("TRITON_SUPPRESS_SYCL_DISABLE_FSYCL_SYCLHPP_WARNING", "1") == "1":
                ccflags += ["-DSYCL_DISABLE_FSYCL_SYCLHPP_WARNING"]
        if os.name == "nt":
            library_dirs = library_dirs + [
                os.path.abspath(os.path.join(sysconfig.get_paths(scheme=scheme)["stdlib"], "..", "libs"))
            ]
    else:
        cc_cmd = [cc]

    # for -Wno-psabi, see https://gcc.gnu.org/bugzilla/show_bug.cgi?id=111047
    cc_cmd = _cc_cmd(cc, src, so, include_dirs, library_dirs, libraries)
    if language == "c++":
        cc_cmd.insert(3, "-std=c++20")
    cc_cmd += ccflags

    if os.getenv("VERBOSE"):
        print(" ".join(cc_cmd))

    try:
        subprocess.run(cc_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        output = e.stdout.decode(*SUBPROCESS_DECODE_ARGS)
        raise RuntimeError(output)
    return so


def _library_flag(lib: str) -> str:
    # Match .so files with optional version numbers (e.g., .so, .so.1, .so.513.50.1)
    if re.search(r'\.so(\.\d+)*$', lib) or lib.endswith(".a"):
        return f"-l:{lib}"
    return f"-l{lib}"
