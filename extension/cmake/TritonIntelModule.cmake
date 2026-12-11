# _C_intel: the backend's Python module (what the fork builds into libtriton as its `intel` submodule).
#
# Its own objects plus libtriton: every LLVM/MLIR/Triton symbol libtriton exports resolves there,
# because libtriton comes first on the link line. LLVM/MLIR archives are linked after it only for
# what libtriton does not contain (e.g. MLIR's SPIR-V dialect); cmake/check_symbols.py then checks
# what is still defined in both (no second copy of strong state; TypeIDs registered through libtriton).

nanobind_build_library(nanobind-static)
target_link_libraries(nanobind-static PRIVATE Python3::Module)
# An abi3 core builds its nanobind with Py_LIMITED_API, and a nanobind of another ABI keeps its own type registry:
# libtriton's ir.context would not convert to the backend's mlir::MLIRContext.
if(TRITON_CORE_PY_LIMITED_API)
  target_compile_definitions(nanobind-static PUBLIC Py_LIMITED_API=${TRITON_CORE_PY_LIMITED_API})
endif()
target_link_libraries(TritonXPU PRIVATE nanobind-static)  # triton_xpu.cc binds the backend's passes

get_property(_intel_libs GLOBAL PROPERTY TRITON_LIBS)
get_property(_intel_plugins GLOBAL PROPERTY TRITON_PLUGINS)

# the module's own source as an object library, so that the Windows export-set computation can read
# its object before the module links
add_library(TritonIntelPyModule OBJECT ${CMAKE_CURRENT_SOURCE_DIR}/src/module.cc)
target_include_directories(TritonIntelPyModule PRIVATE ${TRITON_INCLUDE_DIR}/python/src)
target_link_libraries(TritonIntelPyModule PRIVATE nanobind-static Python3::Module)
add_library(_C_intel MODULE $<TARGET_OBJECTS:TritonIntelPyModule>)
set_target_properties(_C_intel PROPERTIES PREFIX "" OUTPUT_NAME "_C_intel" LINKER_LANGUAGE CXX)
if(WIN32)
  set_target_properties(_C_intel PROPERTIES SUFFIX ".pyd")
else()
  set_target_properties(_C_intel PROPERTIES SUFFIX ".${Python3_SOABI}${CMAKE_SHARED_MODULE_SUFFIX}")
endif()
target_include_directories(_C_intel PRIVATE ${TRITON_INCLUDE_DIR}/python/src)

file(GLOB _llvm_archives "${LLVM_LIBRARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}*${CMAKE_STATIC_LIBRARY_SUFFIX}")
if(NOT MSVC)
  target_link_options(_C_intel PRIVATE -Wl,-rpath,$ORIGIN/../triton/_C)
  target_link_libraries(_C_intel PRIVATE
    ${TRITON_LIBTRITON}
    ${_intel_plugins} ${_intel_libs}
    nanobind-static
    -Wl,--start-group ${_llvm_archives} -Wl,--end-group
    Python3::Module)
else()
  # LLVM/MLIR and core come from libtriton's exports (TritonIntelWindows.cmake); the backend's objects,
  # the SPIR-V translator and nanobind are linked in.
  # nanobind first: libtriton exports its own nanobind's exception classes, and this module's nanobind
  # must resolve to its own definitions
  target_link_libraries(_C_intel PRIVATE nanobind-static ${TRITON_LIBTRITON} ${_intel_plugins} ${_intel_libs}
                        Python3::Module ntdll ole32 uuid advapi32 shell32 ws2_32 psapi delayimp)
  target_link_options(_C_intel PRIVATE /MAP)
endif()

if(NOT WIN32)
  add_custom_command(TARGET _C_intel POST_BUILD
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_symbols.py
            $<TARGET_FILE:_C_intel> ${TRITON_LIBTRITON_RUNTIME} ${CMAKE_CURRENT_BINARY_DIR}/symbol-report.txt
    COMMENT "Checking _C_intel's symbols against libtriton's")
endif()

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_pin.py.in ${CMAKE_CURRENT_BINARY_DIR}/_core_pin.py @ONLY)
install(TARGETS _C_intel LIBRARY DESTINATION triton_intel COMPONENT triton_intel
                        RUNTIME DESTINATION triton_intel COMPONENT triton_intel)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/_core_pin.py DESTINATION triton_intel COMPONENT triton_intel)
