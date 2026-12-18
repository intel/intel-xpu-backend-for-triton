# LLVM/MLIR: the build core was compiled against: the repository's cmake/llvm-info.json, which is the
# supported core's (scripts/sources.py check checks that the fork did not change it). Its headers and tablegen
# are needed to build the backend; its static libraries only supply what libtriton does not contain (the final
# link resolves everything else against libtriton).

if(NOT LLVM_ROOT)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/fetch_llvm.py
            --info ${TRITON_INTEL_FORK_ROOT}/cmake/llvm-info.json
    OUTPUT_VARIABLE LLVM_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
endif()
set(LLVM_LIBRARY_DIR "${LLVM_ROOT}/lib")
set(MLIR_DIR "${LLVM_LIBRARY_DIR}/cmake/mlir")
find_package(MLIR REQUIRED CONFIG PATHS ${MLIR_DIR} NO_DEFAULT_PATH)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(TableGen)  # required by AddMLIR
include(AddLLVM)
include(AddMLIR)
message(STATUS "triton_intel: LLVM ${LLVM_PACKAGE_VERSION} at ${LLVM_ROOT}")
