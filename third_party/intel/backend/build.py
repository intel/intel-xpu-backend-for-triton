"""Builds the backend's SYCL C++ helper modules (driver.c, arch_parser.c, ...).

Core's `triton.runtime.build._build` builds C with the host C compiler, so these are built here: with the SYCL
compiler if there is one, otherwise with a host C++ compiler (MSVC on Windows) against the SYCL `find_sycl` found.
"""
from collections.abc import Sequence
import os
import shutil
import subprocess
import sysconfig

from triton import knobs


def _find_cxx(use_sycl_compiler: bool) -> tuple[str, bool]:
    """The C++ compiler to build with, and whether it is the SYCL compiler."""
    csycl = knobs.intel.sycl_compiler and shutil.which(knobs.intel.sycl_compiler)
    csycl = csycl or shutil.which("icpx") or shutil.which("dpclang++")
    if not use_sycl_compiler:
        # The caller asked for the host C++ compiler: a SYCL compiler adds its own SYCL to the build.
        csycl = None
    cxx = os.environ.get("CXX")
    cxx = cxx and shutil.which(cxx)
    if not cxx:
        if os.name == "nt":
            cxx = csycl or shutil.which("cl")
        else:
            cxx = csycl or shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            raise RuntimeError("Failed to find C++ compiler. Please specify via CXX environment variable.")
    return cxx, csycl is not None and os.path.normcase(cxx) == os.path.normcase(csycl)


def _is_msvc(cxx: str) -> bool:
    return os.path.splitext(os.path.basename(cxx))[0].lower() in ("cl", "clang-cl", "icx-cl")


def _build(name: str, src: str, srcdir: str, library_dirs: list[str], include_dirs: list[str], libraries: list[str],
           ccflags: list[str], use_sycl_compiler: bool = True, ldflags: Sequence[str] = ()) -> str:
    if impl := knobs.build.impl:
        return impl(name, src, srcdir, library_dirs, include_dirs, libraries)
    cxx, is_sycl = _find_cxx(use_sycl_compiler)
    so = os.path.join(srcdir, f"{name}{sysconfig.get_config_var('EXT_SUFFIX')}")
    scheme = sysconfig.get_default_scheme()
    # Debian's custom scheme, see `triton.runtime.build._build`.
    if scheme == "posix_local":
        scheme = "posix_prefix"
    paths = sysconfig.get_paths(scheme=scheme)
    include_dirs = [*include_dirs, srcdir, paths["include"], *knobs.build.backend_dirs]
    if os.name == "nt":
        library_dirs = [*library_dirs, os.path.abspath(os.path.join(paths["stdlib"], "..", "libs"))]

    msvc = _is_msvc(cxx)
    link = []
    if msvc:
        out = os.path.join(srcdir, "main")
        cmd = [cxx, "/Zc:__cplusplus", "/std:c++20", src, "/nologo", "/O2", "/LD", "/wd4996", "/MD", "/EHsc"]
        cmd += [f"/I{dir}" for dir in include_dirs]
        cmd += [f"/Fo{out}.obj"]
        # Everything after `/link` goes to the linker, so it comes last, after the compiler flags.
        link = ["/link", f"/OUT:{so}", f"/IMPLIB:{out}.lib", f"/PDB:{out}.pdb"]
        link += [f"/LIBPATH:{dir}" for dir in library_dirs]
        link += [f"{lib}.lib" for lib in libraries]
        link += ldflags
    else:
        # for -Wno-psabi, see https://gcc.gnu.org/bugzilla/show_bug.cgi?id=111047
        cmd = [cxx, src, "-O3", "-shared", "-Wno-psabi"]
        cmd += ["-Wno-deprecated-declarations"] if os.name == "nt" else ["-fPIC"]
        cmd += [f"-l{lib}" for lib in libraries]
        cmd += [f"-L{dir}" for dir in library_dirs]
        cmd += [f"-I{dir}" for dir in include_dirs]
        cmd += ["-o", so, *ldflags]
    cmd += ccflags
    if is_sycl:
        cmd += ["-fsycl", "-fno-sycl-id-queries-fit-in-int"]
    else:
        if os.name != "nt":
            cmd += ["--std=c++20"]
        # MSVC has `/wd4996` instead.
        if not msvc and os.environ.get("TRITON_SUPPRESS_GCC_HOST_CODE_DEPRECATION_WARNINGS", "1") == "1":
            cmd += ["-Wno-deprecated-declarations"]
        if os.environ.get("TRITON_SUPPRESS_SYCL_DISABLE_FSYCL_SYCLHPP_WARNING", "1") == "1":
            cmd += ["-DSYCL_DISABLE_FSYCL_SYCLHPP_WARNING"]
    cmd += link

    if os.getenv("VERBOSE"):
        print(" ".join(cmd))
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(e.stdout)
    return so
