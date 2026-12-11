# Windows: _C_intel is a DLL that imports LLVM, MLIR and core from libtriton. A Windows core built for
# extensions (windows-core/, docs/windows.md) has MLIR's fallback TypeIDs and exports the set this extension
# needs, computed from its objects by the `triton_intel_win_exports` target (cmake/windows/win_exports.py).

# as the core: MLIR TypeIDs by name, so that type identity survives the DLL boundary.
# OFF only to measure what happens without them (validation, against a core built without them).
option(TRITON_INTEL_WIN_FALLBACK_TYPEIDS "Windows: MLIR fallback TypeIDs, as the core built for extensions" ON)
add_compile_definitions(TRITON_EXT_ENABLED=1)
if(TRITON_INTEL_WIN_FALLBACK_TYPEIDS)
  add_compile_definitions(MLIR_USE_FALLBACK_TYPE_IDS=1)
else()
  message(WARNING "triton_intel: MLIR fallback TypeIDs OFF (validation build)")
endif()
# the language flags the fork's Windows build uses for its sources (proton's Driver/GPU need
# /Zc:preprocessor; large objects need /bigobj)
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/bigobj> $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
                    $<$<COMPILE_LANGUAGE:CXX>:/permissive->)

# Private LLVM/MLIR headers whose addresses are shared with libtriton get __declspec(dllimport).
# OFF only to measure what happens without them (validation); a working build needs them.
option(TRITON_INTEL_WIN_DLLIMPORT_OVERRIDES "Windows: dllimport for LLVM/MLIR data shared with libtriton" ON)
set(TRITON_INTEL_WIN_DLLIMPORT_SKIP "" CACHE STRING "Windows, validation only: override headers to leave out")
if(TRITON_INTEL_WIN_DLLIMPORT_OVERRIDES)
  set(TRITON_INTEL_WIN_OVERRIDE ${CMAKE_BINARY_DIR}/win-override)
  set(_skip)
  foreach(h IN LISTS TRITON_INTEL_WIN_DLLIMPORT_SKIP)
    list(APPEND _skip --skip ${h})
  endforeach()
  execute_process(
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/windows/win_overrides.py
            ${LLVM_ROOT}/include ${TRITON_INTEL_WIN_OVERRIDE} ${_skip}
    OUTPUT_VARIABLE _ovr OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  message(STATUS "triton_intel: Windows dllimport overrides:\n${_ovr}")
  include_directories(BEFORE ${TRITON_INTEL_WIN_OVERRIDE})
else()
  message(WARNING "triton_intel: Windows dllimport overrides OFF (validation build)")
endif()

set(TRITON_INTEL_CORE_LINK_MAP "" CACHE FILEPATH "Windows: the core link's /MAP, from a link without a .def")
# llvm-nm/llvm-undname for the export set; a prebuilt LLVM without tools can borrow another LLVM's
set(TRITON_INTEL_LLVM_TOOLS_DIR "${LLVM_ROOT}/bin" CACHE PATH "Windows: directory with llvm-nm.exe and llvm-undname.exe")

# Every LLVM/MLIR library comes from libtriton: drop them from the link interface of every target the
# build defines (the backend's, MLIR-style libraries, the fetched SPIR-V translator), including inside
# $<LINK_ONLY:...>. The translator itself, which libtriton does not contain, stays static.
function(_triton_intel_strip_llvm target)
  foreach(prop INTERFACE_LINK_LIBRARIES LINK_LIBRARIES)
    get_target_property(_libs ${target} ${prop})
    if(_libs)
      set(_keep "")
      foreach(_l IN LISTS _libs)
        string(REGEX REPLACE "^\\$<LINK_ONLY:(.*)>$" "\\1" _name "${_l}")
        if(_name MATCHES "^(LLVM|MLIR)" AND NOT _name STREQUAL "LLVMSPIRVLib")
          continue()
        endif()
        list(APPEND _keep "${_l}")
      endforeach()
      set_property(TARGET ${target} PROPERTY ${prop} "${_keep}")
    endif()
  endforeach()
endfunction()

function(_triton_intel_all_targets dir out)
  get_property(_t DIRECTORY ${dir} PROPERTY BUILDSYSTEM_TARGETS)
  get_property(_subs DIRECTORY ${dir} PROPERTY SUBDIRECTORIES)
  foreach(_s IN LISTS _subs)
    _triton_intel_all_targets(${_s} _st)
    list(APPEND _t ${_st})
  endforeach()
  set(${out} ${_t} PARENT_SCOPE)
endfunction()

function(triton_intel_windows_finalize)
  get_property(_libs GLOBAL PROPERTY TRITON_LIBS)
  get_property(_plugins GLOBAL PROPERTY TRITON_PLUGINS)
  _triton_intel_all_targets(${CMAKE_SOURCE_DIR} _every)
  foreach(_t IN LISTS _every)
    get_target_property(_type ${_t} TYPE)
    if(NOT _type STREQUAL "UTILITY" AND NOT _type STREQUAL "INTERFACE_LIBRARY")
      _triton_intel_strip_llvm(${_t})
    endif()
  endforeach()
  # Everything _C_intel links besides libtriton and system/Python libraries: every static or object
  # library the build defines (the backend's, MLIR-style ones such as TritonGENToLLVMIRTranslation, the
  # fetched SPIR-V translator, nanobind) and the module's own object.
  set(_objects "")
  set(_deps "")
  foreach(_t IN LISTS _every)
    get_target_property(_type ${_t} TYPE)
    get_target_property(_imported ${_t} IMPORTED)
    if(_imported)
      continue()
    endif()
    if(_type STREQUAL "OBJECT_LIBRARY")
      list(APPEND _objects "$<TARGET_OBJECTS:${_t}>")
      list(APPEND _deps ${_t})
    elseif(_type STREQUAL "STATIC_LIBRARY")
      list(APPEND _objects "$<TARGET_FILE:${_t}>")
      list(APPEND _deps ${_t})
    endif()
  endforeach()
  file(GENERATE OUTPUT ${CMAKE_BINARY_DIR}/win_exports_objects.txt CONTENT "$<JOIN:${_objects},\n>\n")
  if(TRITON_INTEL_CORE_LINK_MAP)
    add_custom_command(
      OUTPUT ${CMAKE_BINARY_DIR}/triton_win_exports.def ${CMAKE_BINARY_DIR}/llvm_libs.rsp
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/cmake/windows/win_exports.py
              --objects ${CMAKE_BINARY_DIR}/win_exports_objects.txt
              --map ${TRITON_INTEL_CORE_LINK_MAP} --llvm ${LLVM_ROOT} --tools ${TRITON_INTEL_LLVM_TOOLS_DIR}
              --out-def ${CMAKE_BINARY_DIR}/triton_win_exports.def --out-rsp ${CMAKE_BINARY_DIR}/llvm_libs.rsp
      DEPENDS ${_deps} ${CMAKE_SOURCE_DIR}/cmake/windows/win_exports.py
      COMMENT "Computing the symbols libtriton must export for triton_intel")
    add_custom_target(triton_intel_win_exports DEPENDS ${CMAKE_BINARY_DIR}/triton_win_exports.def)
  endif()
endfunction()
