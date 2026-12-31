# libproton_xpu: the repository's XPU profiler, built as a library that registers itself with the libproton of
# the installed core (runtime registration of profiler backends). The XPU sources are compiled where they are in
# core's Proton tree, with PROTON_XPU_EXTERNAL (the EXTERNAL device slot; XpuptiRegistration.cpp registers the
# profiler). They compile against core's Proton headers at the supported commit (core-private: the wheel does not
# ship them), the XPU headers alone (the repository's other Proton headers carry the fork's changes) and the PTI
# headers the backend vendors (third_party/intel/backend/proton/include). PTI itself is loaded at run time.

set(_core_proton ${TRITON_INTEL_CORE_PRIVATE}/third_party/proton)
set(_xpu_include ${CMAKE_CURRENT_BINARY_DIR}/xpu-include)
execute_process(COMMAND ${_sources} proton-headers ${_xpu_include} OUTPUT_QUIET COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND ${_sources} proton-sources OUTPUT_VARIABLE _xpu_sources OUTPUT_STRIP_TRAILING_WHITESPACE
                COMMAND_ERROR_IS_FATAL ANY)
add_library(proton_xpu SHARED ${_xpu_sources})
target_compile_definitions(proton_xpu PRIVATE PROTON_XPU_EXTERNAL)
set_target_properties(proton_xpu PROPERTIES PREFIX "lib" OUTPUT_NAME "proton_xpu" CXX_EXTENSIONS ON
                                            CXX_VISIBILITY_PRESET default)
# Python.h first: proton has its own Context/Python.h, reachable through the per-subdirectory paths.
target_include_directories(proton_xpu BEFORE PRIVATE ${Python3_INCLUDE_DIRS})
target_include_directories(proton_xpu PRIVATE
  ${_xpu_include}
  ${_core_proton}/csrc/include
  ${_core_proton}/common/include
  ${INTEL_SOURCE_DIR}/backend/proton/include)
foreach(_d Runtime Profiler Driver Backend Context Data Session Utility)
  target_include_directories(proton_xpu PRIVATE ${_core_proton}/csrc/include/${_d})
endforeach()
target_compile_options(proton_xpu PRIVATE $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-unused-variable -Wno-deprecated-declarations>)
string(REPLACE "-Werror" "" _flags "${CMAKE_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS "${_flags}")

if(WIN32)
  file(GLOB _libproton "${TRITON_ROOT}/_C/libproton*.lib")
  file(GLOB _libproton_pyd "${TRITON_ROOT}/_C/libproton*.pyd")
else()
  file(GLOB _libproton "${TRITON_ROOT}/_C/libproton*.so")
  target_link_options(proton_xpu PRIVATE -Wl,-rpath,$ORIGIN/../triton/_C)
endif()
if(NOT _libproton AND _libproton_pyd)
  message(FATAL_ERROR "triton_intel: core ships libproton.pyd without a Windows import library (.lib); "
                      "build with -DTRITON_INTEL_BUILD_PROTON=OFF until core exports libproton")
elseif(NOT _libproton)
  message(FATAL_ERROR "triton_intel: core has no libproton (built without TRITON_BUILD_PROTON); "
                      "configure with -DTRITON_INTEL_BUILD_PROTON=OFF")
endif()
target_link_libraries(proton_xpu PRIVATE nanobind-static ${_libproton} ${CMAKE_DL_LIBS})
install(TARGETS proton_xpu LIBRARY DESTINATION triton_intel COMPONENT triton_intel
                           RUNTIME DESTINATION triton_intel COMPONENT triton_intel)
