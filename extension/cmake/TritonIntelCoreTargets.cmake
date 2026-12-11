# Core's in-tree targets that the backend's CMake files (third_party/intel, unchanged) name: tablegen targets in
# DEPENDS and core libraries in LINK_LIBS. Out of tree they do not exist: their generated headers ship
# in the core wheel and their code is in libtriton, which _C_intel links. Each one becomes an empty
# INTERFACE target. A name that is neither core's nor real (a typo, a missing LLVM component) also
# becomes empty here, and then fails _C_intel's link (-Wl,--no-undefined), so nothing is hidden.

execute_process(
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/referenced_targets.py ${INTEL_SOURCE_DIR}
  OUTPUT_VARIABLE _intel_refs OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(_intel_stubs "")
foreach(_t IN LISTS _intel_refs)
  if(NOT TARGET ${_t})
    add_library(${_t} INTERFACE)
    list(APPEND _intel_stubs ${_t})
  endif()
endforeach()
message(STATUS "triton_intel: in-tree core targets provided by libtriton: ${_intel_stubs}")
