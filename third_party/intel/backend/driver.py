import importlib.metadata
import os
import json
import re
import sys
import hashlib
import shutil
import ctypes
import subprocess
import sysconfig
import tempfile
import threading
import warnings
from pathlib import Path
from types import SimpleNamespace
from functools import cached_property, lru_cache

from triton import knobs
from triton._C.libtriton import getenv_bool
import triton
from triton.runtime import _allocation
from triton.runtime.build import platform_key, _load_module_from_path
from .build import _build
from triton.runtime.cache import get_cache_manager
from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase, TensorDescABI, decompose_descriptor
from triton.backends.driver import expand_signature, get_kernel_argument_layout, wrap_handle_tensordesc_impl
from . import native
from .errors import IntelGPUError
from .sycl_runtime import (_has_sycl_headers, _holds_runtime_file, _links_runtime, _loaded_sycl_runtime, _runtime_in,
                           _soname, _sycl_header_version, _torch_sycl_runtime)

# A hard-coded cache version that can be updated when we know that the cached file is invalid and
# there are no other ways to detect that the runtime environment has changed. For example, a shared
# library has been updated as a result of updated dependencies.
# See https://github.com/intel/intel-xpu-backend-for-triton/issues/3095.
__CACHE_VERSION = "1"

PyKernelArg = None
ARG_CONSTEXPR = None
ARG_KERNEL = None
ARG_TUPLE = None


def _find_sycl_from_icpx(include_dir: list[str]) -> tuple[list[str], list[str]]:
    """The SYCL of the `icpx` on `PATH`: only the compiler knows where its runtime and headers are."""
    include_dir = include_dir.copy()
    icpx_path = shutil.which("icpx")
    if not icpx_path:
        return include_dir, []
    compiler_root = os.path.abspath(f"{icpx_path}/../..")
    include_dir += [os.path.join(compiler_root, "include"), os.path.join(compiler_root, "include", "sycl")]
    return include_dir, [os.path.join(compiler_root, "lib")]


def _find_sycl_from_oneapi_root(include_dir: list[str], warn: bool = True) -> tuple[list[str], list[str]]:
    """The SYCL of the compiler under `ONEAPI_ROOT`, if the variable names an install that has one.

    `warn`: whether half an install there is worth a warning, as it is when SYCL would be taken from it.
    """
    include_dir = include_dir.copy()
    oneapi_root = os.getenv("ONEAPI_ROOT")
    if not oneapi_root:
        return include_dir, []
    # Any oneAPI component's `setvars.sh` sets `ONEAPI_ROOT`, so it does not mean a compiler is
    # installed here (a VTune-only install has no `compiler` directory at all). Check that both
    # paths exist before returning them.
    # See https://github.com/intel/intel-xpu-backend-for-triton/issues/7977.
    compiler_root = os.path.join(oneapi_root, "compiler", "latest")
    sycl_dir = os.path.join(compiler_root, "lib")
    if os.path.isfile(os.path.join(compiler_root, "include", "sycl", "sycl.hpp")) and os.path.isdir(sycl_dir):
        include_dir += [os.path.join(compiler_root, "include"), os.path.join(compiler_root, "include", "sycl")]
        return include_dir, [sycl_dir]
    if warn and os.path.isdir(compiler_root):
        # A compiler directory with only half of SYCL in it is not something a normal install
        # leaves behind, and the SYCL found below may be a different version than the one
        # meant to be used, so do not skip it silently.
        warnings.warn(
            f"{compiler_root} does not provide SYCL (need include/sycl/sycl.hpp and lib); "
            "ignoring ONEAPI_ROOT and looking for SYCL elsewhere.",
            # Point at the caller of `find_sycl_icpx` or `find_sycl`, not into the driver.
            stacklevel=3,
        )
    return include_dir, []


def _find_sycl_from_wheel(include_dir: list[str]) -> tuple[list[str], list[str]]:
    """The SYCL of the `intel-sycl-rt` wheel, which PyTorch's XPU wheels depend on."""
    include_dir = include_dir.copy()
    try:
        sycl_rt = importlib.metadata.metadata("intel-sycl-rt")
    except importlib.metadata.PackageNotFoundError:
        return include_dir, []

    if sycl_rt.get("version", "0.0.0").startswith("2024"):
        return include_dir, []

    sycl_dirs = []
    # files() is None for a dist-info without a RECORD: such an install offers nothing to find.
    for f in importlib.metadata.files("intel-sycl-rt") or []:
        # sycl/sycl.hpp and sycl/CL/sycl.hpp results in both folders
        # being add: include and include/sycl.
        if "sycl.hpp" in f.name:
            include_dir += [str(f.locate().parent.parent.resolve())]
        # Only the library itself: the wheel also ships `libsycl.so.N-gdb.py` and its `__pycache__`.
        if re.fullmatch(r"libsycl\.so(\.\d+)*|sycl\.lib", f.name):
            sycl_dir = f.locate().parent.resolve()
            if os.name == "nt":
                # for sycl8.dll loading on Windows, see `_add_wheel_dll_directory`
                dll_path = sycl_dir.parent.joinpath("bin")
                if str(dll_path) not in sycl_dirs:
                    sycl_dirs.append(str(dll_path))
            if str(sycl_dir) not in sycl_dirs:
                sycl_dirs.append(str(sycl_dir))

    return include_dir, sycl_dirs


def _add_wheel_dll_directory(sycl_dirs: list[str]):
    """Lets the helpers load `syclN.dll` from the `bin` of the wheel they are built against: it is not on `PATH`."""
    if os.name == "nt":
        for sycl_dir in sycl_dirs:
            if os.path.basename(sycl_dir) == "bin":
                os.add_dll_directory(sycl_dir)


def find_sycl_icpx(include_dir: list[str]) -> tuple[list[str], list[str]]:
    """The first SYCL found among `icpx` on `PATH`, `ONEAPI_ROOT` and the `intel-sycl-rt` wheel."""
    for finder in (_find_sycl_from_icpx, _find_sycl_from_oneapi_root):
        found_include_dir, sycl_dirs = finder(include_dir)
        if sycl_dirs:
            return found_include_dir, sycl_dirs
    found_include_dir, sycl_dirs = _find_sycl_from_wheel(include_dir)
    _add_wheel_dll_directory(sycl_dirs)
    return found_include_dir, sycl_dirs


def find_sycl_dpclang(include_dir: list[str]) -> tuple[list[str], list[str]]:
    include_dir = include_dir.copy()

    if not shutil.which("pkg-config"):
        return include_dir, []

    dpclang = shutil.which(knobs.intel.sycl_compiler if knobs.intel.sycl_compiler else "dpclang++")
    if dpclang is None:
        return include_dir, []
    cmd = [dpclang, "-E", "-dM", "-"]

    major = None
    try:
        result = subprocess.run(cmd, input="", capture_output=True, text=True, check=True)
        for line in result.stdout.splitlines():
            if "__dpcpp_major__" in line:
                # The line looks like: "#define __dpcpp_major__ 7"
                parts = line.split()
                if len(parts) >= 3:
                    major = int(parts[-1])
                    break
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return include_dir, []

    if major is None:
        return include_dir, []

    package_name = f"sycl-dpcpp-{major}"
    sycl_dirs = []
    try:
        cflags_I_res = subprocess.run(
            ["pkg-config", "--cflags-only-I", package_name],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip().split()
        include_dir += [flag[2:] for flag in cflags_I_res if flag.startswith("-I") and len(flag) > 2]

        libs_L_res = subprocess.run(
            ["pkg-config", "--libs-only-L", package_name],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip().split()
        sycl_dirs = [flag[2:] for flag in libs_L_res if flag.startswith("-L") and len(flag) > 2]
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    return include_dir, sycl_dirs


_WHEEL = "the intel-sycl-rt wheel"


def find_sycl(include_dir: list[str]) -> tuple[list[str], list[str], bool]:
    """
    Looks for the sycl library in known places.

    Arguments:
      include_dir: list of include directories to pass to compiler.

    Returns:
      enriched include_dir, libsycl.so location, and whether a SYCL compiler may build against it.

    Raises:
      AssertionError: if library was not found.
    """

    # Every SYCL installation found, in the order they were preferred in before PyTorch's runtime
    # was taken into account: what it is, its include and library directories, and whether it is a
    # SYCL compiler's own, which that compiler may then build against.
    candidates: list[tuple[str, list[str], list[str], bool]] = []

    def add_candidate(what: str, found: tuple[list[str], list[str]], is_compiler: bool):
        found_include_dir, sycl_dirs = found
        if sycl_dirs:
            candidates.append((what, found_include_dir, sycl_dirs, is_compiler))

    csycl = knobs.intel.sycl_compiler
    if not csycl or csycl == "icpx":
        add_candidate("icpx", _find_sycl_from_icpx(include_dir), True)
        # Half an install under `ONEAPI_ROOT` is worth a warning only without `icpx`, which comes first.
        add_candidate("ONEAPI_ROOT", _find_sycl_from_oneapi_root(include_dir, warn=not candidates), False)
        add_candidate(_WHEEL, _find_sycl_from_wheel(include_dir), False)
    if not candidates and (not csycl or csycl.startswith("dpclang")):
        add_candidate(csycl or "dpclang++", find_sycl_dpclang(include_dir), True)
    if not candidates:
        raise AssertionError("sycl headers not found, please install `icpx` compiler, "
                             "or provide `ONEAPI_ROOT` environment "
                             "or install `intel-sycl-rt>=2025.0.0` wheel"
                             "or instal `dpclang` compiler (experimental)")

    # The helpers are handed PyTorch's `sycl::queue`, so they must use the SYCL runtime PyTorch
    # links: another one, with another ABI, crashes on the first call on the queue. Build against an
    # installation whose `libsycl.so` has that soname: the one whose copy the process loaded, as only
    # its headers describe the runtime the helpers run on. `XPUDriver` imports PyTorch, which loads
    # it, before it builds a helper. If no copy is loaded (e.g. in the SPIR-V probe worker, which
    # does not import PyTorch) or the loaded one is in no installation with headers, take the oldest
    # headers of the soname: a runtime runs code built against older headers of its soname, never
    # newer ones, so these are the likeliest to fit whichever copy runs the helpers.
    # A SYCL compiler adds its own SYCL to the build, so it may only build against its own.
    # See https://github.com/intel/intel-xpu-backend-for-triton/issues/8200.
    chosen = candidates[0]
    runtime = _torch_sycl_runtime()
    if runtime is not None:
        matching = [
            candidate for candidate in candidates
            if _links_runtime(candidate[2], runtime) and _has_sycl_headers(candidate[1])
        ]
        if matching:
            loaded = _loaded_sycl_runtime(runtime)
            holding = [
                candidate for candidate in matching if loaded and _holds_runtime_file(candidate[2], runtime, loaded)
            ]
            chosen = holding[0] if holding else min(
                matching, key=lambda candidate:
                (_sycl_header_version(candidate[1]) is None, _sycl_header_version(candidate[1]) or 0))
            if csycl and candidates[0][3] and not chosen[3]:
                warnings.warn(
                    f"TRITON_INTEL_SYCL_COMPILER={csycl} is not used: Triton builds its helpers against {chosen[0]}, "
                    f"the SYCL that fits the runtime PyTorch links ({runtime}), and a SYCL compiler builds only "
                    "against its own SYCL, so the host C++ compiler builds them.",
                    stacklevel=2,
                )
        else:
            found = ", ".join(f"{what}: {sycl_dirs[0]} links {_runtime_in(sycl_dirs) or 'no libsycl.so'}" +
                              ("" if _has_sycl_headers(found_include_dir) else " and has no headers")
                              for what, found_include_dir, sycl_dirs, _ in candidates)
            warnings.warn(
                f"PyTorch links the SYCL runtime {runtime}, but no SYCL installation found provides it ({found}). "
                f"Triton builds its helpers against {chosen[0]}, which crashes if the two runtimes' ABIs differ.",
                stacklevel=2,
            )
    what, include_dir, sycl_dirs, is_compiler = chosen
    if what == _WHEEL:
        _add_wheel_dll_directory(sycl_dirs)
    return include_dir, sycl_dirs, is_compiler


class CompilationHelper:
    _library_dir: list[str]
    _include_dir: list[str]
    libraries: list[str]

    def __init__(self):
        self._library_dir = None
        self._include_dir = None
        self._libsycl_dir = None
        self._use_sycl_compiler = None
        self.libraries = ['sycl', 'ze_loader']

    @property
    def inject_pytorch_dep(self):
        return os.environ.get("INJECT_PYTORCH", "False") == "True"

    @cached_property
    def _compute_compilation_options_lazy(self):
        ze_root = os.getenv("LEVEL_ZERO_V1_SDK_PATH")
        if ze_root is None:
            ze_root = os.getenv("ZE_PATH", default="/usr/local")
        include_dir = [os.path.join(ze_root, "include")]

        library_dir = []
        include_dir, self._libsycl_dir, self._use_sycl_compiler = find_sycl(include_dir)
        if self._libsycl_dir:
            library_dir += self._libsycl_dir
        if os.name == "nt":
            library_dir += [os.path.join(ze_root, "lib")]

        dirname = os.path.dirname(os.path.realpath(__file__))
        include_dir += [os.path.join(dirname, "include")]
        library_dir += [os.path.join(dirname, "lib")]

        if self.inject_pytorch_dep:
            import torch

            torch_path = torch.utils.cmake_prefix_path
            include_dir += [
                os.path.join(torch_path, "../../include"),
                os.path.join(torch_path, "../../include/torch/csrc/api/include"),
            ]
            library_dir += [os.path.join(torch_path, "../../lib")]
            self.libraries += ['torch']

        self._library_dir = library_dir
        self._include_dir = include_dir

    @cached_property
    def library_dir(self) -> list[str]:
        self._compute_compilation_options_lazy
        return self._library_dir

    @cached_property
    def include_dir(self) -> list[str]:
        self._compute_compilation_options_lazy
        return self._include_dir

    @cached_property
    def libsycl_dir(self) -> list[str]:
        self._compute_compilation_options_lazy
        return self._libsycl_dir

    @cached_property
    def use_sycl_compiler(self) -> bool:
        self._compute_compilation_options_lazy
        return self._use_sycl_compiler


COMPILATION_HELPER = CompilationHelper()


class ArchParser:

    def __init__(self, cache_path: str):
        self.shared_library = ctypes.CDLL(cache_path)
        self.shared_library.parse_device_arch.restype = ctypes.c_char_p
        self.shared_library.parse_device_arch.argtypes = (ctypes.c_uint64, )

    def __getattribute__(self, name):
        if name == "parse_device_arch":
            shared_library = super().__getattribute__("shared_library")
            attr = getattr(shared_library, name)

            def wrapper(*args, **kwargs):
                return attr(*args, **kwargs).decode("utf-8")

            return wrapper

        return super().__getattribute__(name)

    if os.name != 'nt':

        def __del__(self):
            if hasattr(self, "shared_library"):
                handle = self.shared_library._handle
                self.shared_library.dlclose.argtypes = (ctypes.c_void_p, )
                self.shared_library.dlclose(handle)
    else:

        def __del__(self):
            if hasattr(self, "shared_library"):
                handle = self.shared_library._handle
                ctypes.windll.kernel32.FreeLibrary.argtypes = (ctypes.c_uint64, )
                ctypes.windll.kernel32.FreeLibrary(handle)


# The compile metadata of the kernels whose launcher was created on this thread and whose binary is not loaded yet, by
# kernel name. Core's CompiledKernel._init_handles creates the launcher from the metadata, then calls
# load_binary(name, kernel, shared, device), which lacks the build flags, the binary kind and the GRF mode the loader
# needs (see SpirvUtils.load_binary). A launcher made without a load (core raised in between, or retried a failed load
# hook on a loaded kernel) leaves its record until the next launcher of that name replaces it.
class _LauncherMetadata(threading.local):

    def __init__(self):
        self.pending = {}


_launcher_metadata = _LauncherMetadata()


def _load_binary_args(args):
    """Return the loader's (name, kernel, shared, build_flags, is_spv, device, max_grf_mode). Core's four-argument call
    is completed from the metadata this thread's launcher recorded; other forms pass through."""
    pending = _launcher_metadata.pending
    if len(args) != 4:
        pending.pop(args[0] if args else None, None)
        return args
    name, kernel, shared, device = args
    metadata = pending.pop(name, None)
    if metadata is None:
        raise RuntimeError(f"load_binary('{name}'): no compile metadata recorded on this thread; create the kernel's "
                           "launcher (driver.active.launcher_cls) first")
    max_grf_mode = getattr(metadata, "max_grf_mode", None)
    # `make_zebin` records its own GRF retry there; cache entries from before it have the result in `build_flags`.
    build_flags = getattr(metadata, "zebin_build_flags", metadata.build_flags)
    return name, kernel, shared, build_flags, not metadata.generate_native_code, device, max_grf_mode


class SpirvUtils:

    def __init__(self, cache_path: str):
        self.shared_library = ctypes.PyDLL(cache_path)
        methods = ("init_devices", "load_binary", "wait_on_sycl_queue", "sycl_queue_memset", "launch",
                   "build_signature_metadata", "get_build_flags")
        for method in methods:
            getattr(self.shared_library, method).restype = ctypes.py_object
            getattr(self.shared_library, method).argtypes = (ctypes.py_object, )
        self.shared_library.get_device_properties.restype = ctypes.py_object
        self.shared_library.get_device_properties.argtypes = (ctypes.c_int, )

        self.shared_library.build_signature_metadata.restype = ctypes.py_object
        self.shared_library.build_signature_metadata.argtypes = (ctypes.py_object, )

        self.shared_library.init_PyKernelArgType.restype = ctypes.py_object
        self.shared_library.init_PyKernelArgType.argtypes = tuple()

        self.shared_library.set_intel_gpu_error_class.restype = ctypes.py_object
        self.shared_library.set_intel_gpu_error_class.argtypes = (ctypes.py_object, )
        self.shared_library.set_intel_gpu_error_class(IntelGPUError)

    def __getattribute__(self, name):
        if name in ("get_device_properties", "init_devices", "wait_on_sycl_queue", "sycl_queue_memset",
                    "build_signature_metadata", "init_PyKernelArgType", "get_build_flags"):
            shared_library = super().__getattribute__("shared_library")
            return getattr(shared_library, name)

        return super().__getattribute__(name)

    def launch(self, *args):
        # the same reason as for `load_binary`
        return self.shared_library.launch(args)

    def load_binary(self, *args):
        # Core passes 4 arguments; `_load_binary_args` completes them into the 7-tuple `driver.c` expects
        # from the compile metadata recorded by `XPULauncher`.
        # PTSS-overflow detection happens at the C level (driver.c
        # tryRaisePTSSOutOfResources): when zeModuleCreate fails and the
        # IGC build log carries a PTSS marker, OutOfResources is raised
        # directly so triton.runtime.autotuner can skip the offending tile.
        # No per-launch overhead on the success path.
        args = _load_binary_args(args)
        try:
            return self.shared_library.load_binary(args)
        except Exception as e:
            from triton.runtime.errors import OutOfResources
            if isinstance(e, OutOfResources):
                raise
            if str(e).startswith("ZE_"):
                raise IntelGPUError("Error during Intel load_binary: " + str(e)) from e
            else:
                raise e

    # Deliberately no `__del__`: `spirv_utils` must never be unloaded.
    #
    # `driver.c` defines the statically allocated `PyKernelArgType`, and instances of it
    # are cached for the lifetime of every compiled kernel (`XPULauncher.arg_annotations`).
    # Unloading the module frees the storage of that type object while those instances are
    # still reachable, so the next cyclic-GC pass dereferences a dangling `ob_type` and the
    # interpreter dies with `Fatal Python error: Segmentation fault`
    # (`tupletraverse` -> `visit_decref` -> `_PyObject_IS_GC` -> `Py_TYPE`).
    # See https://github.com/intel/intel-xpu-backend-for-triton/issues/7682 and
    # https://github.com/python/cpython/issues/114538.
    #
    # The type is not the only thing here that outlives an unload, so do not "fix" this by
    # moving `PyKernelArgType` into Python and restoring the unload: `load_binary` returns
    # a module capsule whose destructor (`freeModule`) and whose name string
    # live in this module, and every `XPULauncher` holds callables from it. Unloading is safe
    # only once nothing reachable from Python can reference this module's code or storage.
    #
    # Windows is why this unload existed (#3090: a mapped `.pyd` cannot be deleted), so do not
    # restore it for that reason either. Nothing here needs it any more: `runtime/cache.py`
    # tolerates the `PermissionError` from `os.replace` on `nt`, and the `fresh_triton_cache`
    # fixtures defer cache deletion past process exit (#7312).
    #
    # `ArchParser` and `ExtensionUtils` keep their unload because they are out of scope here,
    # not because they are proven safe. `ArchParser.__getattribute__` returns a closure over
    # the raw ctypes function that does not keep its owner alive, so a caller outliving the
    # parser would call into an unloaded library.


class ExtensionUtils:
    """Lightweight utility for checking device extensions without full driver initialization."""

    def __init__(self, cache_path: str):
        self.shared_library = ctypes.PyDLL(cache_path)
        self.shared_library.check_extension.restype = ctypes.py_object
        self.shared_library.check_extension.argtypes = (ctypes.c_int, ctypes.c_char_p)
        self.shared_library.get_device_id.restype = ctypes.py_object
        self.shared_library.get_device_id.argtypes = (ctypes.c_int, )
        self.shared_library.get_max_clock_frequency.restype = ctypes.py_object
        self.shared_library.get_max_clock_frequency.argtypes = (ctypes.c_int, )

    def check_extension(self, device_id: int, extension: bytes) -> bool:
        return self.shared_library.check_extension(device_id, extension)

    def get_max_clock_frequency(self, device_id: int) -> int | None:
        return self.shared_library.get_max_clock_frequency(device_id)

    def get_device_id(self, device_idx: int) -> int:
        return self.shared_library.get_device_id(device_idx)

    if os.name != 'nt':

        def __del__(self):
            if hasattr(self, "shared_library"):
                handle = self.shared_library._handle
                self.shared_library.dlclose.argtypes = (ctypes.c_void_p, )
                self.shared_library.dlclose(handle)
    else:

        def __del__(self):
            if hasattr(self, "shared_library"):
                handle = self.shared_library._handle
                ctypes.windll.kernel32.FreeLibrary.argtypes = (ctypes.c_uint64, )
                ctypes.windll.kernel32.FreeLibrary(handle)


class SpirvProbeUtils:
    """Ground-truth probe for whether a SPIR-V capability is accepted by the driver's own JIT."""

    def __init__(self, cache_path: str):
        self.shared_library = ctypes.PyDLL(cache_path)
        self.shared_library.probe_spirv_module.restype = ctypes.py_object
        self.shared_library.probe_spirv_module.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t)

    def probe_spirv_module(self, device_id: int, spirv: bytes) -> bool | None:
        return self.shared_library.probe_spirv_module(device_id, spirv, len(spirv))

    if os.name != 'nt':

        def __del__(self):
            if hasattr(self, "shared_library"):
                handle = self.shared_library._handle
                self.shared_library.dlclose.argtypes = (ctypes.c_void_p, )
                self.shared_library.dlclose(handle)
    else:

        def __del__(self):
            if hasattr(self, "shared_library"):
                handle = self.shared_library._handle
                ctypes.windll.kernel32.FreeLibrary.argtypes = (ctypes.c_uint64, )
                ctypes.windll.kernel32.FreeLibrary(handle)


_VERSION_PATTERN = re.compile(r'(\d+)\.(\d+)\.(\d+)(?:\+(\d+))?')


def is_lts(ver) -> bool:
    if not ver:
        return True
    m = _VERSION_PATTERN.match(ver)
    if not m:
        return True
    return tuple(int(x) if x is not None else 0 for x in m.groups()) < (1, 6, 35096, 9)


def has_spirv_2d_block_io(ver: str | None) -> bool:
    """
    Whether the SPIR-V 2D block I/O builtins can be used with this driver (#8858).

    IGC before 2.38 (compute-runtime 26.27.39122) only has a fixed table of `intel_sub_group_2d_block_*` builtins, so
    other shapes fail to build; 2.38 added a generic resolver. `ver` is the driver version
    (`1.<minor>.<build>[+<patch>]`) or the `ocloc` version (`26.18.38308.1`); either way the compute-runtime build
    number is the third field. A missing or unparsable version keeps the SPIR-V default.
    """
    if not ver:
        return True
    m = _VERSION_PATTERN.match(ver)
    if not m:
        return True
    return int(m.group(3)) >= 39122


def has_bf16_fpext(ver: str | None) -> bool:
    """
    Whether bf16 -> f32 can be a plain `fpext` instead of the `__spirv_ConvertBF16ToFINTEL` builtin.

    IGC before 2.43 drops an abs applied to such an `fpext` (`fabs`, the frem divisor, libdevice `isnan`).
    2.43 (compute-runtime 40627) is the first build verified to get it right. `ver` is read as in
    `has_spirv_2d_block_io`, but a missing or unparsable version keeps the builtin.
    """
    if not ver:
        return False
    m = _VERSION_PATTERN.match(ver)
    if not m:
        return False
    return int(m.group(3)) >= 40627


@lru_cache
def get_ocloc_version() -> str | None:
    """The version of the `ocloc` on PATH, e.g. `26.18.38308.1`, or None if it can't be determined."""
    try:
        proc = subprocess.run(['ocloc', '--version'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r'\d+\.\d+\.\d+(?:\.\d+)?', proc.stdout)
    return m.group(0) if m else None


@lru_cache
def get_hasher_common(eventless_submit: bool = True):
    hasher = hashlib.sha256((__CACHE_VERSION + platform_key()).encode("utf-8"))
    # Include libsycl_dir in the hash to prevent cache collisions across
    # environments with different oneAPI versions (e.g. 2025.3 vs 2026.0).
    # The compiled .so has libsycl_dir baked in as RPATH; without this,
    # two envs with identical extension_utils.c but different oneAPI stacks
    # share the same cache entry and load an incompatible .so.
    if COMPILATION_HELPER.libsycl_dir:
        hasher.update(str(COMPILATION_HELPER.libsycl_dir).encode("utf-8"))
        # The directory stays when the runtime in it is upgraded in place (`pip install -U`), but the
        # helper is linked against one soname, so it must be rebuilt then.
        for sycl_dir in COMPILATION_HELPER.libsycl_dir:
            hasher.update(str(_soname(os.path.join(sycl_dir, "libsycl.so"))).encode("utf-8"))
        # Releases of one SYCL major share a soname, and a runtime only runs code built against its
        # own headers or older ones. So a helper must also be rebuilt when the headers change under
        # the same directory and soname, e.g. when `intel-sycl-rt` is replaced by an older release.
        hasher.update(str(_sycl_header_version(COMPILATION_HELPER.include_dir)).encode("utf-8"))
    if eventless_submit:
        hasher.update("eventless_submit=True".encode("utf-8"))
    return hasher


def compile_module_from_src(src: str, name: str, eventless_submit: bool = True):
    hasher = get_hasher_common(eventless_submit).copy()
    hasher.update(src.encode("utf-8"))
    # `spirv_utils` is compiled with `-DTRITON_INTEL_INJECT_PYTORCH=1` when
    # `INJECT_PYTORCH=True` (see below), which wraps kernel launches in a
    # `RECORD_FUNCTION` scope. That flag is not part of `src`, so without it in the key
    # an uninstrumented .so cached by an earlier run (e.g. the unit tests, which never
    # set `INJECT_PYTORCH`) is reused and the profiler scope silently disappears.
    if name == "spirv_utils" and COMPILATION_HELPER.inject_pytorch_dep:
        hasher.update("inject_pytorch=True".encode("utf-8"))
    key = hasher.hexdigest()
    cache = get_cache_manager(key)
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    cache_path = cache.get_file(f"{name}{suffix}")
    if cache_path is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "main.cpp")
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(src)
            extra_compiler_args = []
            if COMPILATION_HELPER.libsycl_dir:
                if os.name == "nt":
                    extra_compiler_args += ["/LIBPATH:" + dir for dir in COMPILATION_HELPER.libsycl_dir]
                else:
                    extra_compiler_args += ["-Wl,-rpath," + dir for dir in COMPILATION_HELPER.libsycl_dir]

            if COMPILATION_HELPER.inject_pytorch_dep and name == "spirv_utils":
                if os.name == "nt":
                    extra_compiler_args += ["/DTRITON_INTEL_INJECT_PYTORCH=1", "/std:c++20"]
                else:
                    extra_compiler_args += ["-DTRITON_INTEL_INJECT_PYTORCH=1", "-std=c++20"]

            if name == "spirv_utils" and eventless_submit:
                if os.name == "nt":
                    extra_compiler_args += ["/DENABLE_EXPERIMENTAL_EVENTLESS_SUBMIT"]
                else:
                    extra_compiler_args += ["-DENABLE_EXPERIMENTAL_EVENTLESS_SUBMIT"]

            try:
                so = _build(name, src_path, tmpdir, COMPILATION_HELPER.library_dir, COMPILATION_HELPER.include_dir,
                            COMPILATION_HELPER.libraries, ccflags=extra_compiler_args,
                            use_sycl_compiler=COMPILATION_HELPER.use_sycl_compiler)
            except RuntimeError as error:
                if COMPILATION_HELPER.use_sycl_compiler or not str(error).startswith("Failed to find C++ compiler"):
                    raise
                # Otherwise the error does not say why the SYCL compiler that is installed was not used.
                raise RuntimeError(
                    f"{error} A SYCL compiler such as icpx is not used for Triton's SYCL helpers: they are built "
                    f"against the SYCL in {os.pathsep.join(COMPILATION_HELPER.libsycl_dir)}, which is not that "
                    "compiler's own (Triton picks the SYCL that fits the runtime PyTorch links), so they need a "
                    "host C++ compiler such as g++ or clang++.") from error
            with open(so, "rb") as f:
                cache_path = cache.put(f.read(), f"{name}{suffix}", binary=True)

    if os.name == "nt":
        # The modules import syclN.dll; `find_sycl` adds its directory only for the intel-sycl-rt wheel, torch loads it.
        import torch  # noqa: F401
    if name == 'arch_utils':
        return ArchParser(cache_path)
    if name == 'spirv_utils':
        return SpirvUtils(cache_path)
    if name == 'extension_utils_impl':
        return ExtensionUtils(cache_path)
    if name == 'spirv_probes_impl':
        return SpirvProbeUtils(cache_path)
    if name == 'proton_utils':
        return cache_path

    return _load_module_from_path(name, cache_path)


# ------------------------
# Utils
# ------------------------

PEAK_DRAM_GBPS = {
    "Intel(R) Data Center GPU Max 1100": 1228.8,
    "Intel(R) Data Center GPU Max 1550": 3276.8,
    "Intel(R) Arc(TM) B580 Graphics": 456.0,
    "Intel(R) Arc(TM) B570 Graphics": 380.0,
    "Intel(R) Arc(TM) Pro B50 Graphics": 224.0,
    "Intel(R) Arc(TM) Pro B60 Graphics": 456.0,
    "Intel(R) Arc(TM) Pro B65 Graphics": 608.0,
    "Intel(R) Arc(TM) Pro B70 Graphics": 608.0,
}


@lru_cache
def _load_offline_target():
    with open(knobs.intel.target_json) as f:
        offline = json.load(f)
    props = offline["device_properties"]
    if "sub_group_sizes" in props:
        props["sub_group_sizes"] = tuple(props["sub_group_sizes"])
    return offline


class XPUUtils(object):
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(XPUUtils, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        dirname = os.path.dirname(os.path.realpath(__file__))
        # we save `spirv_utils` module so that the destructor is not called prematurely, which will unload the dll
        # and can cause `Fatal Python error: Segmentation fault`
        mod = compile_module_from_src(src=Path(os.path.join(dirname, "driver.c")).read_text(encoding="utf-8"),
                                      name="spirv_utils", eventless_submit=self._use_eventless_submit())
        global PyKernelArg
        global ARG_CONSTEXPR
        global ARG_KERNEL
        global ARG_TUPLE
        PyKernelArg = mod.init_PyKernelArgType()  # mod.PyKernelArg
        ARG_CONSTEXPR = 0
        ARG_KERNEL = 1
        ARG_TUPLE = 2
        # ARG_CONSTEXPR = mod.ARG_CONSTEXPR
        # ARG_KERNEL = mod.ARG_KERNEL
        # ARG_TUPLE = mod.ARG_TUPLE
        self.load_binary = mod.load_binary
        self._device_properties = mod.get_device_properties
        self._dram = {}
        self.device_count = mod.init_devices(self.get_sycl_queue())
        self.wait_on_sycl_queue = mod.wait_on_sycl_queue
        self.sycl_queue_memset = mod.sycl_queue_memset
        self.get_build_flags = mod.get_build_flags
        self.unload_module = lambda module: None
        self.launch = mod.launch
        self.build_signature_metadata = mod.build_signature_metadata
        self._initialized = True

    def get_sycl_queue(self):
        import torch
        return torch.xpu.current_stream().sycl_queue

    def _use_eventless_submit(self):
        import torch
        properties = torch.xpu.get_device_capability(torch.xpu.current_device())
        # Event-less submission only saves time on the Level Zero v2 adapter, whose platform name ends in "V2". On v1
        # (PVC's default) it does not, and PTI's default collection mode then reports zero kernel times or hangs.
        return not is_lts(properties.get('driver_version')) and properties.get('platform_name', '').endswith(' V2')

    def wait(self):
        self.wait_on_sycl_queue(self.get_sycl_queue())

    def memset(self, ptr, value, count):
        """Wrapper for SYCL queue memset"""
        return self.sycl_queue_memset((self.get_sycl_queue(), ptr, value, count))

    def get_bandwidth(self, device):
        import torch
        return PEAK_DRAM_GBPS.get(torch.xpu.get_device_name(device))

    def get_device_properties(self, device):
        # Core's `triton.testing.get_dram_gbps` computes mem_clock_rate * mem_bus_width * 2 / 1e6 / 8, while Level Zero
        # reports the memory data rate as the clock (0 if the driver doesn't know it) and NEO the address width as the
        # bus width. For the devices `get_bandwidth` knows, report values that give its bandwidth through that formula.
        props = self._device_properties(device)
        if device not in self._dram:
            gbps, clock = self.get_bandwidth(device), props["mem_clock_rate"] or 1_000_000
            self._dram[device] = {"mem_clock_rate": clock, "mem_bus_width": round(gbps * 4e6 / clock)} if gbps else {}
        props.update(self._dram[device])
        return props


# ------------------------
# Launcher
# ------------------------


def ty_to_cpp(ty):
    if ty[0] == '*':
        return "void*"
    return {
        "i1": "int8_t",
        "i8": "int8_t",
        "i16": "int16_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "u1": "uint8_t",
        "u8": "uint8_t",
        "u16": "uint16_t",
        "u32": "uint32_t",
        "u64": "uint64_t",
        # Pass 16-bit floating-point scalars as raw bit patterns.
        "fp16": "uint16_t",
        "bf16": "uint16_t",
        "fp32": "float",
        "f32": "float",
        "fp64": "double",
    }[ty]


def annotate_arguments(signature):
    """
    This recreates the signature with annotations as C objects which can then
    be used to efficiently flatten tuples, and remove constexpr in the launcher.
    """
    annotated_arguments = []
    for sig in signature:
        if isinstance(sig, tuple):
            annotated_arguments.append((PyKernelArg(nested_tuple=annotate_arguments(sig), type=ARG_TUPLE)))
        elif sig != "constexpr":
            annotated_arguments.append(PyKernelArg(nested_tuple=None, type=ARG_KERNEL))
        else:
            annotated_arguments.append(PyKernelArg(nested_tuple=None, type=ARG_CONSTEXPR))
    return annotated_arguments


def _make_intel_tensordesc_arg(arg, _meta, _base_args):
    # Intel does not use TMA descriptors, so _meta (tensordesc metadata) and
    # _base_args (launcher base arguments) are unused.  We simply decompose the
    # TensorDescriptor into base pointer, shape, strides, and flags.
    return decompose_descriptor(arg)


def wrap_handle_tensordesc(launcher, signature, tensordesc_meta):
    return wrap_handle_tensordesc_impl(launcher, signature, tensordesc_meta, _make_intel_tensordesc_arg)


def serialize_args(args, constants, signature, dir_path, build_flags):
    import torch
    import numbers
    os.makedirs(dir_path, exist_ok=True)

    def serialize_kernel_metadata(arg, args_dict):
        args_dict['num_warps'] = arg.num_warps
        args_dict['threads_per_warp'] = arg.threads_per_warp
        args_dict['shared_memory'] = arg.shared
        args_dict['kernel_name'] = arg.name
        is_native_binary = bool(getattr(arg, "generate_native_code", False))
        binary_ext = "zebin" if is_native_binary else "spv"
        args_dict['binary_name'] = f"{arg.name}.{binary_ext}"
        args_dict['is_native_binary'] = is_native_binary
        args_dict['build_flags'] = build_flags

    cnt = 0
    args_dict = {"gridX": int(args[cnt]), "gridY": int(args[cnt + 1]), "gridZ": int(args[cnt + 2])}
    # 3: stream
    # 4: function
    # 5: packed kernel metadata
    assert type(args[cnt + 5]).__name__ == "KernelMetadata"
    serialize_kernel_metadata(args[cnt + 5], args_dict)
    # 6: launch_metadata
    # 7: launch_enter_hook
    # 8: launch_exit_hook
    args_dict['argument_list'] = []
    counts = {"tensors": 0, "scalars": 0, "karg_cnt": 0}
    cnt += 9
    for arg in args[cnt:]:
        sig_name = list(signature.keys())[counts['karg_cnt']]
        if isinstance(arg, torch.Tensor):
            cpu_tensor = arg.cpu()
            tensor_path = os.path.join(dir_path, f"tensor_{counts['tensors']}.pt")
            with open(tensor_path, 'wb') as f:
                torch.save(cpu_tensor, f)
            new_arg = {
                "name": f"tensor_{counts['tensors']}", "type": "tensor", "dtype": str(arg.dtype), "ctype":
                signature[sig_name]
            }
            args_dict['argument_list'].append(new_arg)
            counts['tensors'] += 1
        if isinstance(arg, numbers.Number):
            if (counts['karg_cnt'], ) not in constants.keys():
                new_arg = {
                    "name": f"scalarArg_{counts['scalars']}", "type": "scalar", "value": arg, "ctype":
                    signature[sig_name]
                }
                args_dict['argument_list'].append(new_arg)
            counts['scalars'] += 1
        counts['karg_cnt'] += 1

    # Dump argument info as a JSON file
    json_path = os.path.join(dir_path, 'args_data.json')
    with open(json_path, 'w') as json_file:
        import json
        json.dump(args_dict, json_file, indent=4)


def kernel_cache_dir(kernel_hash: str) -> str:
    cache = get_cache_manager(kernel_hash)
    cache_dir = getattr(cache, "cache_dir", None)
    if cache_dir is None:
        # Upstream RemoteCacheManager has no public local cache_dir; fall back to its backing FileCacheManager.
        cache_dir = getattr(getattr(cache, "_file_cache_manager", None), "cache_dir", None)
    if not cache_dir:
        raise RuntimeError(
            f"{type(cache).__name__} does not provide a local cache directory for dumping kernel {kernel_hash}")
    return cache_dir


_MISSING = object()
_MAX_FACTS_CACHE = 4096  # bounds `by_facts`, which raw descriptor shapes would otherwise grow without limit


class _HostDescriptorVariants:
    """Host-side tensor descriptors on a core that does not key them.

    Core compiles a host `TensorDescriptor` argument for its dtype and block shape only, so its kernel assumes
    nothing about the descriptor's shape, padding or TF32 rounding and gets no 2D block I/O. On the first launch with
    new descriptor facts this compiles a variant with the backend's descriptor key (the key the fork's core passes)
    and launches it through the variant's own launcher. A variant that fails to compile or load is not retried, core's
    kernel runs instead. Consumers that load core's binary themselves get core's kernel; `warmup()` does not
    precompile variants, and variant compiles bypass `knobs.runtime.jit_cache_hook` and `jit_post_compile_hook`.
    """

    def __init__(self, src, metadata, paths):
        from triton.compiler import make_backend
        self.src, self.metadata, self.paths = src, metadata, paths
        self._backend = make_backend(metadata.target)
        self.by_facts = {}  # (shape, padding, round) per descriptor -> variant, None if it failed
        self.by_key = {}  # backend key per descriptor -> variant, None if it failed
        self.lock = threading.RLock()
        self._last = threading.local()  # thread-local last launched variant for `launched_kernel`

    @staticmethod
    def find(src):
        """`(arg_path, attr_path)` pairs for unkeyed host descriptor arguments: [] in tree (the fork's core keys
        them), when every descriptor is already keyed, for non-Triton/variant sources, under TRITON_KERNEL_OVERRIDE,
        or with TRITON_INTEL_HOST_DESC_VARIANTS=0. Matches core's `specialize.cc`, which keys host descriptors
        regardless of `do_not_specialize`."""
        fn = getattr(src, "fn", None)
        if native.in_libtriton or fn is None or getattr(src, "ext", None) != "ttir":
            return []
        # `_intel_desc_variant` prevents recursion if `parse_attr` ever yields no `tt.shape.*`.
        if getattr(src, "_intel_desc_variant", False) or knobs.compilation.override:
            return []
        if not getenv_bool("TRITON_INTEL_HOST_DESC_VARIANTS", True):
            return []
        arg_names = getattr(fn, "arg_names", ())
        name_to_fn_idx = {n: idx for idx, n in enumerate(arg_names)}
        paths = []

        def visit(ty, arg_path, attr_path):
            if isinstance(ty, tuple):
                for j, t in enumerate(ty):
                    visit(t, arg_path + (j, ), attr_path + (j, ))
            elif isinstance(ty, str) and ty.startswith("tensordesc"):
                rank = ty.count(",") + 1
                paths.append((arg_path, attr_path, rank))

        for sig_idx, (name, ty) in enumerate(src.signature.items()):
            fn_idx = name_to_fn_idx.get(name, sig_idx)
            visit(ty, (sig_idx, ), (fn_idx, ))
        attrs = getattr(src, "attrs", None) or {}
        # Match RewriteTensorDescriptorToPointer: a descriptor is keyed only when every dimension has
        # `tt.shape.<d>.divisibility` (e.g. Inductor passes `[["tt.divisibility", 16]]` without shape keys).
        out = []
        for arg_p, attr_p, rank in paths:
            attr_names = {a[0] for a in (attrs.get(attr_p) or ())}
            if not all(f"tt.shape.{d}.divisibility" in attr_names for d in range(rank)):
                out.append((arg_p, attr_p))
        return out

    def select(self, args):
        descs, facts = [], []
        for arg_path, _ in self.paths:
            d = args[arg_path[0]]
            for j in arg_path[1:]:
                d = d[j]
            descs.append(d)
            # Must mirror every field read by `XPUBackend.get_tensordesc_specialization`, except
            # block_shape, which is part of the tensordesc type in `src.signature`.
            facts += (tuple(d.shape), getattr(d, "padding", None), bool(getattr(d, "round_f32_to_tf32", False)))
        facts = tuple(facts)
        variant = self.by_facts.get(facts, _MISSING)
        if variant is _MISSING:
            key = tuple(self._backend.get_tensordesc_specialization(d) for d in descs)
            variant = self.by_key.get(key, _MISSING)
            if variant is _MISSING:
                with self.lock:
                    variant = self.by_key.get(key, _MISSING)
                    if variant is _MISSING:
                        variant = self.by_key[key] = self._compile(key)
                    if len(self.by_facts) < _MAX_FACTS_CACHE:
                        self.by_facts[facts] = variant
            elif len(self.by_facts) < _MAX_FACTS_CACHE:
                with self.lock:
                    if len(self.by_facts) < _MAX_FACTS_CACHE:
                        self.by_facts[facts] = variant
        self._last.variant = variant
        return variant

    def _compile(self, key):
        from triton.compiler import compile as triton_compile
        from .compiler import XPUOptions
        attrs = dict(self.src.attrs or {})
        for (_, attr_path), k in zip(self.paths, key):
            attrs[attr_path] = self._backend.parse_attr(k)
        src = type(self.src)(self.src.fn, self.src.signature, self.src.constants, attrs)
        src._intel_desc_variant = True
        # Reconstruct compile options from metadata (JSON turned tuples into lists;
        # warp_size/num_warps reflect the post-annotation values recorded by the compiler).
        options = {
            k: tuple(v) if isinstance(v, list) else v
            for k, v in self.metadata._asdict().items()
            if k in XPUOptions.__dataclass_fields__
        }
        try:
            variant = triton_compile(src, target=self.metadata.target, options=options)
            variant.run  # noqa: B018 - loads the binary now, so that a load failure falls back here too
        except Exception as e:  # noqa: BLE001 - whatever fails, core's kernel is already loaded and runs instead
            warnings.warn(f"triton_intel: {self.metadata.name}: no host descriptor variant for {key} "
                          f"({type(e).__name__}: {e}), running the generic kernel")
            return None
        return variant


def launched_kernel(kernel):
    """The kernel the last launch of `kernel` ran on this thread: its host descriptor variant if any, else `kernel`."""
    variants = getattr(getattr(kernel, "_run", None), "host_desc_variants", None)
    last = getattr(variants._last, "variant", None) if variants is not None else None
    return kernel if last is None else last


class XPULauncher(object):

    def __init__(self, src, metadata):
        constants = src.constants if hasattr(src, "constants") else dict()
        arg_idx = lambda x: (src.fn.arg_names.index(x), ) if isinstance(x, str) else x
        constants = {arg_idx(idx): value for idx, value in constants.items()}
        signature = {idx: value for idx, value in src.signature.items()}
        utils = triton.runtime.driver.active.utils
        expanded_signature = expand_signature(signature.values(), TensorDescABI.DECOMPOSED)
        self.arg_annotations = annotate_arguments(expanded_signature)
        self.kernel_signature = utils.build_signature_metadata(
            ([ty for _, ty in get_kernel_argument_layout(signature.values(), TensorDescABI.DECOMPOSED)], ))
        self.launch = wrap_handle_tensordesc(utils.launch, signature, tensordesc_meta=[])

        # Serialize KernelArguments for TritonKernelRunner
        self.serialize_kernel_args = knobs.intel.enable_dump_kernel_args
        self.cache_dir = self.dump_dir = None
        if self.serialize_kernel_args:
            self.cache_dir = kernel_cache_dir(metadata.hash)
            self.dump_dir = self._resolve_dump_dir(self.cache_dir)
        self.print_dump_kernel_args_info = knobs.intel.print_dump_kernel_args_info
        self.constants = constants
        self.signature = signature
        self.dump_launch_params = os.environ.get("TRITON_DUMP_LAUNCH_PARAMS") == "1"
        self.global_scratch_size = metadata.global_scratch_size
        self.global_scratch_align = metadata.global_scratch_align
        self.profile_scratch_size = metadata.profile_scratch_size
        self.profile_scratch_align = metadata.profile_scratch_align
        self.needs_scratch = self.global_scratch_size > 0 or self.profile_scratch_size > 0
        self._benchmark_state = triton.runtime.driver.active._benchmark_state
        paths = _HostDescriptorVariants.find(src)
        self.host_desc_variants = _HostDescriptorVariants(src, metadata, paths) if paths else None
        # Last, so that a launcher whose construction fails leaves no record.
        _launcher_metadata.pending[metadata.name] = metadata

    def _resolve_dump_dir(self, cache_dir):
        dump_dir_root = knobs.intel.dump_kernel_args_dir
        if not dump_dir_root:
            return cache_dir
        cache_dir_name = os.path.basename(os.path.normpath(cache_dir))
        return os.path.join(dump_dir_root, cache_dir_name)

    def _dump_launch_params(self, args, constants, signature):
        # inspired by `def _dump_launch_params(args, kwargs, launcher, kernel_name, grid):` from
        # torch/_inductor/runtime/triton_heuristics.py
        grid = args[:3]
        new_args = args[9:]
        call_args = []
        call_kwargs = {}
        for arg in new_args:
            if hasattr(arg, "shape"):
                call_args.append(f"T{list(arg.shape)}")
            else:
                call_args.append(str(arg))

        # handle kwargs
        signature = list(signature.keys())
        for idx, value in constants.items():
            # In general this is not the case, but it is sufficient for llama 3.1 kernels
            assert len(idx) == 1
            call_kwargs[signature[idx[0]]] = value
        call_kwargs["num_warps"] = args[5].num_warps
        call_kwargs["num_stages"] = args[5].num_stages

        # adjust args
        constants = [(idx[0], value) for idx, value in constants.items()]
        constants = sorted(constants, reverse=True)
        for idx, _ in constants:
            # it have been added as kwargs
            call_args.pop(idx)

        args_str = [*call_args]
        args_str.extend(f"{k}={v}" for k, v in call_kwargs.items())
        args_str = ", ".join(args_str)
        abs_path = os.path.abspath(sys.argv[0])
        file_path = f"{abs_path}.launch_params_triton_{os.getpid()}"
        print(f"file with launch params: {file_path}")
        with open(file_path, "a") as f:
            entry = {args[5].name: {"launch_args": args_str, "grid": list(grid)}}
            f.write(json.dumps(entry) + "\n")

    def __call__(self, gridX, gridY, gridZ, stream, function, kernel_metadata, launch_metadata, launch_enter_hook,
                 launch_exit_hook, *args):
        if self.host_desc_variants is not None:
            variant = self.host_desc_variants.select(args)
            if variant is not None:
                if launch_metadata is not None:
                    launch_metadata = variant.launch_metadata((gridX, gridY, gridZ), stream, *args)
                return variant.run(gridX, gridY, gridZ, stream, variant.function, variant.packed_metadata,
                                   launch_metadata, launch_enter_hook, launch_exit_hook, *args)
        launched_grf_modes = self._benchmark_state.launched_grf_modes
        if launched_grf_modes is not None:
            launched_grf_modes.append(_grf_mode_of(kernel_metadata.grf_mode, _build_flags_of(function)))
        global_scratch = None
        profile_scratch = None
        # Most kernels need no scratch memory; skip the allocator setup on the launch hot path for them.
        if self.needs_scratch:
            active_driver = triton.runtime.driver.active

            def allocate_scratch(size, align, allocator):
                if size > 0:
                    grid_size = gridX * gridY * gridZ
                    alloc_fn = allocator.get()
                    return alloc_fn(grid_size * size, align, stream)
                return None

            def allocate_default_profile_scratch(size, align):
                if size > 0:
                    grid_size = gridX * gridY * gridZ
                    return active_driver.allocate_default_profile_scratch(grid_size * size, align, stream)
                return None

            global_scratch = allocate_scratch(self.global_scratch_size, self.global_scratch_align,
                                              _allocation._allocator)
            if _allocation.has_profile_allocator():
                profile_scratch = allocate_scratch(self.profile_scratch_size, self.profile_scratch_align,
                                                   _allocation._profile_allocator)
            else:
                profile_scratch = allocate_default_profile_scratch(self.profile_scratch_size,
                                                                   self.profile_scratch_align)

        if self.serialize_kernel_args:
            if self.print_dump_kernel_args_info:
                print(
                    f"Triton kernel dump info: kernel_name={kernel_metadata.name}, cache_dir={self.cache_dir}, dump_dir={self.dump_dir}"
                )
            serialize_args((gridX, gridY, gridZ, stream, function, kernel_metadata, launch_metadata, launch_enter_hook,
                            launch_exit_hook, *args), self.constants, self.signature, self.dump_dir,
                           _build_flags_of(function))

        if self.dump_launch_params:
            # This function does not cover all cases, for example when the arguments are tuple,
            # but it is sufficient for llama 3.1 kernels
            self._dump_launch_params((gridX, gridY, gridZ, stream, function, kernel_metadata, launch_metadata,
                                      launch_enter_hook, launch_exit_hook, *args), self.constants, self.signature)

        self.launch(gridX, gridY, gridZ, stream, function, kernel_metadata, launch_metadata, launch_enter_hook,
                    launch_exit_hook, global_scratch, profile_scratch, self.arg_annotations, self.kernel_signature,
                    args)


@lru_cache
def _zero_fill_kernel():
    """L2 flush kernel that can be compiled in any GRF mode."""
    import triton.language as tl

    @triton.jit
    def _zero_fill(ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        tl.store(ptr + offs, tl.zeros([BLOCK], dtype=ptr.dtype.element_ty), mask=offs < n)

    return _zero_fill


def _build_flags_of(function):
    """Flags of the build `load_binary` kept for a loaded kernel: a spilling kernel may have been rebuilt with more
    GRFs, at compile time (zebin) or at load time (SPIR-V)."""
    return triton.runtime.driver.active.utils.get_build_flags(function)


def _grf_mode_of(grf_mode, build_flags):
    """GRF mode a kernel runs in, as a `grf_mode` launch option."""
    if grf_mode == "auto":
        return "default"  # IGC picks the mode, which is not visible here
    if grf_mode != "default":
        return grf_mode  # explicit: 128, 160, 192, 256 or 512
    # The mode of a `default` kernel can still be raised by the large-GRF retry, which sets a build flag.
    match = re.search(r"-cl-intel-(\d+)-GRF-per-thread", build_flags)
    return match.group(1) if match else "default"


def _has_launch_hooks():
    """Whether a launch hook is registered."""
    hooks = knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook
    return any(hook.calls for hook in hooks)


class _BenchmarkState(threading.local):
    """State of the autotune benchmarker, one copy per thread so that concurrent benchmarks do not share it."""
    # GRF mode of the L2 flush kernel.
    flush_grf_mode = "default"
    # GRF modes of the kernels launched while the benchmark waits to learn the mode of its kernel, else None.
    launched_grf_modes = None


class XPUDriver(DriverBase):

    def __init__(self):
        self.launcher_cls = XPULauncher
        self._benchmark_state = _BenchmarkState()
        try:
            from torch._C import _xpu_getCurrentRawStream, _xpu_getDevice
            self.get_current_device = _xpu_getDevice
            self.get_current_stream = _xpu_getCurrentRawStream
        except ImportError:
            import torch
            self.get_current_device = torch.xpu.current_device
            self.get_current_stream = lambda idx: torch.xpu.current_stream(idx).sycl_queue
        if knobs.intel.target_json:  # No device to ask: the recorded one is device 0, and there is no stream.
            self.get_current_device = lambda: 0
            self.get_current_stream = lambda idx: 0
        super().__init__()

    def __getattr__(self, name):
        # Lazily initialize utils to avoid unnecessary XPU runtime invocations.
        # See https://github.com/intel/intel-xpu-backend-for-triton/issues/624
        if name == "utils":
            # Compiling for the recorded device needs nothing but its properties, and no XPU runtime. The cache keys
            # match the GPU's only with TRITON_XPU_GEN_NATIVE_CODE=1: otherwise `parse_options` probes the SPIR-V
            # JIT through Level Zero, which fails without a GPU, and the `allow_*` options differ.
            self.utils = (SimpleNamespace(
                get_device_properties=lambda device: _load_offline_target()["device_properties"])
                          if knobs.intel.target_json else XPUUtils())
            return self.utils
        else:
            raise AttributeError

    @lru_cache
    def _construct_target(self, device):
        if knobs.intel.target_json:
            offline = _load_offline_target()
            return GPUTarget("xpu", offline["arch"], warp_size=offline["warp_size"])

        import torch
        from .extension_utils import query_device_facts

        # Copy: torch returns a shared dict, which Inductor also builds its targets from.
        dev_property = dict(torch.xpu.get_device_capability(device))

        def update_device_arch(dev_property):
            if not (arch := knobs.intel.device_arch):
                dirname = os.path.dirname(os.path.realpath(__file__))
                parser = compile_module_from_src(
                    src=Path(os.path.join(dirname, "arch_parser.c")).read_text(encoding="utf-8"), name="arch_utils")
                arch = parser.parse_device_arch(dev_property["architecture"])
            dev_property["arch"] = arch

        # The same query as `XPUBackend.parse_target` runs for targets built elsewhere (Inductor, AOT), so both
        # get the same facts; queried keys win over torch's.
        dev_property.update(query_device_facts(dev_property.get("device_id")))
        dev_property["__intel_already_queried_extensions__"] = True
        update_device_arch(dev_property)

        return GPUTarget("xpu", dev_property, warp_size=32)

    def get_current_target(self):
        device = self.get_current_device()
        return self._construct_target(device)

    def build_proton_help_lib(self):
        dirname = os.path.dirname(os.path.realpath(__file__))
        return compile_module_from_src(src=Path(dirname).joinpath("proton_utils.cpp").read_text(encoding="utf-8"),
                                       name="proton_utils")

    def prepare_proton_session(self):
        """What the XPU profiler needs from Python when a session starts: the SYCL queue and the path of its helper
        library. proton/profile.py passes them to libproton.start() in tree, and the out-of-tree library
        (third_party/proton/.../XpuptiRegistration.cpp) asks for them when it creates the profiler. If
        TRITON_XPUPTI_LIB_PATH isn't set, it also points it at the intel-pti package.
        Out of tree it runs under Proton's session lock, so it must not call Proton, and a start can hang while another
        thread is in a Proton scope or op. Fixing that needs Proton to call registered factories outside the lock."""
        try:
            for f in importlib.metadata.files("intel-pti") or ():
                if "libpti_view.so" in f.name:
                    os.environ.setdefault("TRITON_XPUPTI_LIB_PATH", str(Path(f.locate()).parent.resolve()))
                    break
        except importlib.metadata.PackageNotFoundError:
            pass
        return self.utils.get_sycl_queue(), str(self.build_proton_help_lib())

    def get_active_torch_device(self):
        import torch
        return torch.device("xpu", self.get_current_device())

    def get_device_interface(self):
        import torch
        return torch.xpu

    def allocate_default_profile_scratch(self, size: int, alignment: int, stream):
        import torch
        device = self.get_active_torch_device()
        if not stream:
            with torch.xpu.stream(torch.xpu.current_stream(device)):
                return torch.zeros(size, dtype=torch.int8, device=device)
        launch_stream = torch.xpu.get_stream_from_external(stream, device=device)
        with torch.xpu.stream(launch_stream):
            scratch = torch.zeros(size, dtype=torch.int8, device=device)
        scratch.record_stream(launch_stream)
        return scratch

    @staticmethod
    def is_active():
        if native.error:  # the backend's C++ module could not be loaded (native.py)
            return False
        if knobs.intel.target_json:
            return True
        try:
            import torch
            return torch.xpu.is_available()
        except ImportError:
            return False

    def map_python_to_cpp_type(self, ty: str) -> str:
        return ty_to_cpp(ty)

    def get_benchmarker(self):
        return self._grf_matched_do_bench

    def _grf_matched_do_bench(self, fn, *args, **kwargs):
        """Flush L2 in the GRF mode of the first timed kernel, so its runs pay no GRF-mode switch (#8465)."""
        from triton.testing import do_bench

        state = self._benchmark_state
        saved = state.flush_grf_mode, state.launched_grf_modes  # a benchmark can run inside another one
        state.launched_grf_modes = []
        try:
            return do_bench(fn, *args, **kwargs)
        finally:
            state.flush_grf_mode, state.launched_grf_modes = saved

    def get_empty_cache_for_benchmark(self):
        import torch

        state = self._benchmark_state
        if state.launched_grf_modes is not None:
            # `do_bench` gets here once, after its first run of the kernel and before it estimates the run time.
            launched, state.launched_grf_modes = state.launched_grf_modes, None
            state.flush_grf_mode = launched[0] if launched else "default"

        # We maintain a buffer of 256 MB that we clear
        # before each kernel call to make sure that the L2 cache
        # doesn't contain any input data before the run
        cache_size = 256 * 1024 * 1024
        cache = torch.empty(int(cache_size // 4), dtype=torch.int, device='xpu')
        if state.flush_grf_mode != "default":
            # Compile the flush kernel now, so that its compile time does not end up in that estimate.
            self.clear_cache(cache)
        return cache

    def clear_cache(self, cache):
        grf_mode = self._benchmark_state.flush_grf_mode
        if grf_mode == "default" or _has_launch_hooks():
            # A launch hook (for example the profiler) would treat the flush kernel as a kernel of the user.
            cache.zero_()
        else:
            block = 1024
            _zero_fill_kernel()[(triton.cdiv(cache.numel(), block), )](cache, cache.numel(), BLOCK=block,
                                                                       grf_mode=grf_mode)
