# The backend's lit-test drivers (TRITON_INTEL_BUILD_TOOLS=ON; not in the wheel): the repository's triton-opt,
# triton-llvm-opt and triton-translate, on core + this package. They link like _C_intel: libtriton first,
# then the backend, then the LLVM/MLIR archives for what libtriton does not contain.
if(WIN32)
  message(FATAL_ERROR "triton_intel: the lit tools are built on Linux only")
endif()

add_subdirectory(${INTEL_SOURCE_DIR}/test/lib ${CMAKE_BINARY_DIR}/intel/test/lib)  # TritonIntelTestAnalysis

get_property(_intel_libs GLOBAL PROPERTY TRITON_LIBS)
file(GLOB _llvm_archives "${LLVM_LIBRARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}*${CMAKE_STATIC_LIBRARY_SUFFIX}")
# libtriton is a Python extension module: it leaves the Python C API to the interpreter. An executable
# that links it must supply libpython (the build image's Pythons are static, hence a path to one).
set(TRITON_INTEL_TOOLS_LIBPYTHON "" CACHE FILEPATH "libpython shared library the lit tools link")
if(NOT TRITON_INTEL_TOOLS_LIBPYTHON)
  message(FATAL_ERROR "triton_intel: set TRITON_INTEL_TOOLS_LIBPYTHON for the lit tools")
endif()

function(triton_intel_tool name)
  cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
  add_executable(${name} ${ARG_SOURCES})
  target_compile_options(${name} PRIVATE ${TRITON_DISABLE_EH_RTTI_FLAGS})
  target_link_options(${name} PRIVATE -Wl,-rpath,${TRITON_ROOT}/_C)
  target_link_libraries(${name} PRIVATE ${ARG_LIBS} ${TRITON_LIBTRITON} ${_intel_libs}
                        -Wl,--start-group ${_llvm_archives} -Wl,--end-group ${TRITON_INTEL_TOOLS_LIBPYTHON}
                        pthread dl z)
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endfunction()

triton_intel_tool(triton-intel-opt SOURCES triton-intel-opt/triton-intel-opt.cpp LIBS TritonIntelTestAnalysis)
# libtriton always contains the dialect, but its wheel omits the TableGen headers.
set(_proton_ir proton/Dialect/include/Dialect/Proton/IR)
set(_proton_src ${TRITON_INTEL_CORE_PRIVATE}/third_party/${_proton_ir})
set(_proton_gen ${CMAKE_CURRENT_BINARY_DIR}/${_proton_ir})
file(MAKE_DIRECTORY ${_proton_gen})
function(_proton_tablegen _out _td)
  add_custom_command(OUTPUT ${_proton_gen}/${_out}
                     COMMAND ${MLIR_TABLEGEN_EXE} ${ARGN} -I ${TRITON_INTEL_CORE_PRIVATE}/third_party
                             "-I$<JOIN:${MLIR_INCLUDE_DIRS},;-I>" ${_proton_src}/${_td} -o ${_proton_gen}/${_out}
                     DEPENDS ${_proton_src}/ProtonOps.td ${_proton_src}/ProtonDialect.td
                             ${_proton_src}/ProtonAttrDefs.td
                     COMMAND_EXPAND_LISTS VERBATIM)
  target_sources(triton-intel-opt PRIVATE ${_proton_gen}/${_out})
endfunction()
_proton_tablegen(Dialect.h.inc ProtonOps.td -gen-dialect-decls -dialect=proton)
_proton_tablegen(Ops.h.inc ProtonOps.td -gen-op-decls)
_proton_tablegen(OpsEnums.h.inc ProtonAttrDefs.td -gen-enum-decls)
target_include_directories(triton-intel-opt PRIVATE ${TRITON_INTEL_CORE_PRIVATE}/third_party ${CMAKE_CURRENT_BINARY_DIR})
triton_intel_tool(triton-intel-llvm-opt SOURCES ${TRITON_INTEL_FORK_ROOT}/bin/triton-llvm-opt.cpp)
triton_intel_tool(triton-intel-translate SOURCES ${INTEL_SOURCE_DIR}/bin/triton-translate.cpp
                  LIBS TritonGENToLLVMIRTranslation)

# lit: the repository's Intel lit tests, linked into one tree (scripts/sources.py lit-tree), run with these tools in
# place of the in-tree ones
set(TRITON_INTEL_LIT_TOOLS_DIR ${CMAKE_BINARY_DIR}/bin)
set(TRITON_INTEL_LIT_DIR ${CMAKE_BINARY_DIR}/lit)
execute_process(COMMAND ${_sources} lit-tree ${TRITON_INTEL_LIT_DIR} OUTPUT_VARIABLE _lit
                OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
message(STATUS "triton_intel: ${_lit}")
configure_file(${CMAKE_SOURCE_DIR}/testing/lit/lit.cfg.py ${TRITON_INTEL_LIT_DIR}/lit.cfg.py COPYONLY)
configure_file(${CMAKE_SOURCE_DIR}/testing/lit/lit.site.cfg.py.in ${TRITON_INTEL_LIT_DIR}/lit.site.cfg.py @ONLY)
