# The installed Triton core this extension builds against and must run with.
#
# Inputs: TRITON_ROOT (the `triton` package directory); found through Python when empty.
# Outputs: TRITON_INCLUDE_DIR, TRITON_LIBTRITON (the library to link), TRITON_CORE_VERSION,
#          TRITON_CORE_PY_LIMITED_API (the core wheel's Py_LIMITED_API if it is abi3, else 0),
#          TRITON_CORE_FINGERPRINT (sha256 of libtriton), TRITON_CORE_IDENTITY (its build identity, which the
#          import-time check compares, see python/triton_intel/_fingerprint.py).

if(NOT TRITON_ROOT)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import os, triton; print(os.path.dirname(triton.__file__))"
    OUTPUT_VARIABLE TRITON_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
endif()
set(TRITON_INCLUDE_DIR "${TRITON_ROOT}/include")
if(NOT EXISTS "${TRITON_INCLUDE_DIR}/triton/Dialect/Triton/IR/Dialect.h")
  message(FATAL_ERROR "triton_intel: ${TRITON_ROOT} has no C++ headers; core must be a wheel built with them "
                      "(upstream ships include/ since triton-lang/triton#10847)")
endif()

if(WIN32)
  # A DLL is linked against its import library. Core's wheel does not ship one, so it comes from the
  # core build (TRITON_INTEL_CORE_IMPORT_LIB) unless the wheel has it.
  set(TRITON_INTEL_CORE_IMPORT_LIB "" CACHE FILEPATH "Windows: libtriton's import library (from the core build)")
  file(GLOB _libtriton "${TRITON_ROOT}/_C/libtriton*.pyd")
  file(GLOB _libtriton_implib "${TRITON_ROOT}/_C/libtriton*.lib")
  if(TRITON_INTEL_CORE_IMPORT_LIB)
    set(_libtriton_implib "${TRITON_INTEL_CORE_IMPORT_LIB}")
  endif()
  set(TRITON_LIBTRITON "${_libtriton_implib}")
else()
  file(GLOB _libtriton "${TRITON_ROOT}/_C/libtriton*.so")
  set(TRITON_LIBTRITON "${_libtriton}")
endif()
if(NOT TRITON_LIBTRITON)
  message(FATAL_ERROR "triton_intel: no libtriton to link against in ${TRITON_ROOT}/_C")
endif()
list(GET _libtriton 0 TRITON_LIBTRITON_RUNTIME)

# The core's distribution (`triton`, or `triton-windows`): its version, and when its wheel is abi3
# (TRITON_STABLE_ABI) the Py_LIMITED_API of its nanobind, from the wheel's cp3XX floor (TritonIntelModule.cmake).
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c [=[
import importlib.metadata as m, re
for name in ("triton", "triton-windows"):
    try:
        dist = m.distribution(name)
    except m.PackageNotFoundError:
        continue
    tag = re.search(r"^Tag: (?:cp3(\d+))?\S*-abi3-", dist.read_text("WHEEL") or "", re.M)
    print(dist.version, f"0x03{int(tag.group(1) or 12):02X}0000" if tag else 0, sep=";")
    break
]=]
  OUTPUT_VARIABLE _core_dist OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(TRITON_CORE_PY_LIMITED_API 0)
if(_core_dist)
  list(GET _core_dist 0 TRITON_CORE_VERSION)
  list(GET _core_dist 1 TRITON_CORE_PY_LIMITED_API)
else()
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import triton; print(triton.__version__)"
    OUTPUT_VARIABLE TRITON_CORE_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
file(SHA256 "${TRITON_LIBTRITON_RUNTIME}" TRITON_CORE_FINGERPRINT)
# the identity the import-time check compares (the linker's build ID; hashing libtriton costs ~1 s per import)
execute_process(
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/triton_intel/_fingerprint.py" "${TRITON_LIBTRITON_RUNTIME}"
  OUTPUT_VARIABLE TRITON_CORE_IDENTITY OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(TRITON_CORE_PY_LIMITED_API)
  message(STATUS "triton_intel: core ${TRITON_CORE_VERSION} at ${TRITON_ROOT}, abi3 (Py_LIMITED_API=${TRITON_CORE_PY_LIMITED_API})")
else()
  message(STATUS "triton_intel: core ${TRITON_CORE_VERSION} at ${TRITON_ROOT}, not abi3")
endif()
message(STATUS "triton_intel: libtriton ${TRITON_LIBTRITON_RUNTIME} (sha256 ${TRITON_CORE_FINGERPRINT}, ${TRITON_CORE_IDENTITY})")

# Core API changes the backend's sources may follow ahead of the core they are built against (e.g. a core
# older than the repository's upstream base, as triton-windows): detected in the installed core's headers.
function(_triton_intel_core_feature macro header needle)
  file(READ "${TRITON_INCLUDE_DIR}/${header}" _text)
  string(FIND "${_text}" "${needle}" _pos)
  if(_pos GREATER -1)
    add_compile_definitions(${macro}=1)
    set(_state 1)
  else()
    add_compile_definitions(${macro}=0)
    set(_state 0)
  endif()
  message(STATUS "triton_intel: ${macro}=${_state}")
endfunction()
_triton_intel_core_feature(TRITON_INTEL_CORE_HAS_ASSERT_TRAP
  "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h" "virtual void assertTrap(")
