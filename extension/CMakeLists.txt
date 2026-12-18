cmake_minimum_required(VERSION 3.24)
if(POLICY CMP0116)
  cmake_policy(SET CMP0116 OLD)  # as core: tablegen depfiles relative to the build tree
endif()
project(triton_intel C CXX)

# MLIR keys the TypeID of a type without an explicit one (op traits, patterns, ...) by the compiler's spelling of
# its name (llvm::getTypeName), and GCC and Clang spell some differently (`OpTrait::ZeroRegions<Empty>` vs
# `OpTrait::ZeroRegions<mlir::TypeID::get<...>()::Empty>`). An extension built by another compiler family than
# libtriton then has other TypeIDs for the same traits than core, and its passes fail (measured with GCC against
# the clang-built core wheel: "unexpected op in rewrite" for a dot with a bf16 accumulator).
if(UNIX AND NOT APPLE AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  message(FATAL_ERROR "triton_intel: build with clang, as core's wheels are (CC=clang CXX=clang++); "
          "${CMAKE_CXX_COMPILER_ID} spells MLIR's implicit TypeIDs differently from the clang-built libtriton, "
          "which breaks the backend's passes at run time")
endif()

# triton-intel: the Intel XPU backend of this repository, built out of tree against an installed, unmodified
# Triton core. The backend's sources are used where they are, unchanged: the C++ is compiled from
# third_party/intel (with its own CMake files) and the XPU profiler from core's Proton tree, the Python files are
# installed from third_party/intel/backend, third_party/intel/language and the Gluon `intel` module. Core's headers
# and libtriton come from the installed `triton` package, LLVM/MLIR from the LLVM build core was built with,
# the core headers the wheel does not ship from the pinned upstream commit (scripts/sources.py). Compile flags
# follow core's CMakeLists.txt with TRITON_EXT_ENABLED=ON.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_INCLUDE_CURRENT_DIR ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(TRITON_INTEL_BUILD_PROTON "Build the XPU Proton profiler library" ON)
option(TRITON_INTEL_BUILD_TOOLS "Build the lit-test drivers (tools/), not part of the wheel" OFF)
set(TRITON_ROOT "" CACHE PATH "Installed triton package directory (contains include/ and _C/)")
set(LLVM_ROOT "" CACHE PATH "The LLVM/MLIR build core was built with")
get_filename_component(TRITON_INTEL_FORK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(INTEL_SOURCE_DIR ${TRITON_INTEL_FORK_ROOT}/third_party/intel)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module OPTIONAL_COMPONENTS Development.SABIModule)
include(TritonIntelCore)   # TRITON_ROOT, libtriton, the core-version contract
include(TritonIntelLLVM)   # LLVM_ROOT, MLIR's CMake functions

# The supported core: the repository's upstream base. Its headers that the wheel does not ship are taken from
# that commit; the checks are what must hold for the build to be right (scripts/sources.py).
set(_sources ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/sources.py)
execute_process(COMMAND ${_sources} pin OUTPUT_VARIABLE TRITON_INTEL_CORE_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE
                COMMAND_ERROR_IS_FATAL ANY)
set(TRITON_INTEL_CORE_PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/core-private)
execute_process(COMMAND ${_sources} core-private ${TRITON_INTEL_CORE_PRIVATE} OUTPUT_VARIABLE _private
                OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
message(STATUS "triton_intel: core ${TRITON_INTEL_CORE_COMMIT}; ${_private}")
if(EXISTS "${TRITON_INTEL_FORK_ROOT}/.git")
  execute_process(COMMAND ${_sources} check OUTPUT_VARIABLE _problems OUTPUT_STRIP_TRAILING_WHITESPACE
                  RESULT_VARIABLE _check_rc)
  if(_check_rc)
    message(FATAL_ERROR "triton_intel: ${_problems}")
  endif()
endif()

# Build types, as core (CMakeLists.txt of triton-lang/triton).
if(NOT MSVC)
  set(CMAKE_C_FLAGS_TRITONRELBUILDWITHASSERTS "-O2 -g")
  set(CMAKE_CXX_FLAGS_TRITONRELBUILDWITHASSERTS "-O2 -g")
  set(CMAKE_C_FLAGS_TRITONBUILDWITHO1 "-O1")
  set(CMAKE_CXX_FLAGS_TRITONBUILDWITHO1 "-O1")
else()
  set(CMAKE_C_FLAGS_TRITONRELBUILDWITHASSERTS "/Zi /RTC1 /bigobj /Zc:preprocessor /permissive-")
  set(CMAKE_CXX_FLAGS_TRITONRELBUILDWITHASSERTS "/Zi /RTC1 /bigobj /Zc:preprocessor /permissive-")
  set(CMAKE_EXE_LINKER_FLAGS_TRITONRELBUILDWITHASSERTS "/debug:fastlink /INCREMENTAL")
  set(CMAKE_MODULE_LINKER_FLAGS_TRITONRELBUILDWITHASSERTS "/debug:fastlink /INCREMENTAL")
  set(CMAKE_SHARED_LINKER_FLAGS_TRITONRELBUILDWITHASSERTS "/debug:fastlink /INCREMENTAL")
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release")
endif()
message(STATUS "triton_intel: build type ${CMAKE_BUILD_TYPE} (must match core's)")

if(NOT MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -D__STDC_FORMAT_MACROS -fPIC")
  set(TRITON_DISABLE_EH_RTTI_FLAGS "$<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions;-fno-rtti>")
  # core is built with TRITON_EXT_ENABLED=ON (default visibility), so is the extension
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DTRITON_EXT_ENABLED=1 -Werror -Wno-covered-switch-default")
  # as core: MLIR's attribute-dictionary builders are deprecated during the properties migration
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-error=deprecated-declarations")
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -D__STDC_FORMAT_MACROS /wd4244 /wd4624 /wd4715 /wd4530")
endif()

if(WIN32)
  include(TritonIntelWindows)  # defines, dllimport header overrides; see docs/windows.md
  if(MSVC AND TRITON_INTEL_BUILD_TOOLS)
    # Keep Release optimization without /DNDEBUG so LLVM statistics and -debug-only work in lit.
    string(REPLACE "/DNDEBUG" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
    string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
  endif()
endif()

# core's helpers for backend libraries (CMakeLists.txt of triton-lang/triton)
function(add_triton_object name)
  cmake_parse_arguments(ARG "" "" "DEPENDS;LINK_LIBS" ${ARGN})
  add_library(${name} OBJECT)
  target_sources(${name} PRIVATE ${ARG_UNPARSED_ARGUMENTS} INTERFACE $<TARGET_OBJECTS:${name}>)
  if(ARG_DEPENDS)
    add_dependencies(${name} ${ARG_DEPENDS})
  endif()
  if(ARG_LINK_LIBS)
    target_link_libraries(${name} PUBLIC ${ARG_LINK_LIBS})
  endif()
endfunction()
set_property(GLOBAL PROPERTY TRITON_LIBS "")
function(add_triton_library name)
  set_property(GLOBAL APPEND PROPERTY TRITON_LIBS ${name})
  add_triton_object(${name} ${ARGN})
  target_compile_options(${name} PRIVATE ${TRITON_DISABLE_EH_RTTI_FLAGS})
endfunction()
set_property(GLOBAL PROPERTY TRITON_PLUGINS "")
function(add_triton_plugin name)
  set_property(GLOBAL APPEND PROPERTY TRITON_PLUGINS ${name})
  add_triton_object(${name} ${ARGN})
endfunction()

# The backend's sources include each other as "intel/..." (relative to third_party/), a few as
# "third_party/intel/...". Only the backend's own directory is made reachable under those names (and the installed
# core's headers as "include/triton/..."): the repository's core files carry the fork's changes, while the
# extension compiles against the installed core's headers.
include(TritonIntelSourceTree)
triton_intel_source_tree(${CMAKE_CURRENT_BINARY_DIR}/fork-src)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/fork-src)       # "intel/...", "third_party/intel/..."
include_directories(${CMAKE_CURRENT_BINARY_DIR})                # tablegen'd "intel/..."
include_directories(${TRITON_INTEL_CORE_PRIVATE})              # core headers the wheel lacks
include_directories(${TRITON_INCLUDE_DIR})                      # core: triton/...
include_directories(${TRITON_INCLUDE_DIR}/python/src)           # core's ir.h, passes.h (triton_xpu.cc)
include_directories(SYSTEM ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})

# The backend, as its CMakeLists.txt builds it in tree (minus the tools and lit support libraries, which
# link core statically there).
include_directories(${INTEL_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/intel/include)
include_directories(${INTEL_SOURCE_DIR}/lib)
list(APPEND CMAKE_MODULE_PATH "${INTEL_SOURCE_DIR}/cmake")
add_subdirectory(${INTEL_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/intel/include)
add_subdirectory(${INTEL_SOURCE_DIR}/lib ${CMAKE_CURRENT_BINARY_DIR}/intel/lib)
# OOT-WORKAROUND: carry the fork's core Signedness analysis (#8610), which upstream's core lacks
file(COPY ${TRITON_INTEL_FORK_ROOT}/include/triton/Analysis/Signedness.h
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/signedness-include/triton/Analysis)
target_include_directories(TritonIntelAnalysis PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/signedness-include)
target_include_directories(TritonIntelGPUTransforms PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/signedness-include)
target_sources(TritonIntelAnalysis PRIVATE ${TRITON_INTEL_FORK_ROOT}/lib/Analysis/Signedness.cpp)

# nanobind looks for FindPython's names; alias them to FindPython3's, as core's CMakeLists.txt does. Against an abi3
# core the module links the stable ABI's library (python3.lib on Windows, where nanobind links Python::Module).
set(TRITON_INTEL_PY_MODULE Python3::Module)
if(TRITON_CORE_PY_LIMITED_API AND TARGET Python3::SABIModule)
  set(TRITON_INTEL_PY_MODULE Python3::SABIModule)
endif()
if(NOT TARGET Python::Interpreter)
  add_executable(Python::Interpreter ALIAS Python3::Interpreter)
endif()
if(NOT TARGET Python::Module)
  add_library(Python::Module ALIAS ${TRITON_INTEL_PY_MODULE})
  set(Python_EXECUTABLE "${Python3_EXECUTABLE}")
  set(Python_INCLUDE_DIRS "${Python3_INCLUDE_DIRS}")
  set(Python_SOABI "${Python3_SOABI}")
  set(Python_VERSION "${Python3_VERSION}")
  set(Python_INTERPRETER_ID "${Python3_INTERPRETER_ID}")
endif()
find_package(nanobind CONFIG REQUIRED HINTS "${Python3_SITELIB}")
# _C_intel links all TRITON_LIBS directly; TritonGENToLLVMIRTranslation is an MLIR translation library (not in
# TRITON_LIBS) and DEPENDS ensures all backend TableGen headers exist before triton_xpu.cc compiles.
get_property(_intel_libs GLOBAL PROPERTY TRITON_LIBS)
add_triton_plugin(TritonXPU ${INTEL_SOURCE_DIR}/triton_xpu.cc
                  DEPENDS ${_intel_libs}
                  LINK_LIBS TritonGENToLLVMIRTranslation)

include(TritonIntelModule)  # _C_intel: the Python module
if(TRITON_INTEL_BUILD_PROTON)
  add_subdirectory(proton)
endif()
if(TRITON_INTEL_BUILD_TOOLS)
  add_subdirectory(tools)
endif()
include(TritonIntelCoreTargets)  # last: needs every target the backend defines
if(WIN32)
  triton_intel_windows_finalize()  # LLVM/MLIR only from libtriton; the export-set target
endif()

# The package: this directory's own files (python/triton_intel) and the repository's backend files, unchanged,
# next to the modules built above. The backend is the subpackage core's entry point names (triton_intel.backend).
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/triton_intel/ DESTINATION triton_intel COMPONENT triton_intel
        PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY ${INTEL_SOURCE_DIR}/backend/ DESTINATION triton_intel/backend COMPONENT triton_intel
        PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY ${INTEL_SOURCE_DIR}/language/intel/ DESTINATION triton_intel/language/intel COMPONENT triton_intel
        PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY ${TRITON_INTEL_FORK_ROOT}/python/triton/experimental/gluon/language/intel/
        DESTINATION triton_intel/gluon COMPONENT triton_intel PATTERN "__pycache__" EXCLUDE)
