# The backend's sources, reachable under the include paths they use in the repository, without the rest of the
# repository: they include each other as "intel/..." (relative to third_party/), a few as "third_party/intel/..."
# (relative to the repository root), and one core header as "include/triton/...".
#
# triton_intel_source_tree(<dir>) makes <dir>/intel and <dir>/third_party/intel links to the backend's directory,
# and <dir>/include/triton a link to the installed core's headers. Linking the repository's third_party/ or
# include/ itself would also expose its proton/, amd/ and nvidia/ trees and its core headers, which carry the
# fork's changes; the extension compiles against the installed core's headers instead.

function(_triton_intel_link target link)
  if(IS_SYMLINK ${link})
    file(READ_SYMLINK ${link} _current)
    if("${_current}" STREQUAL "${target}")
      return()
    endif()
    file(REMOVE ${link})  # e.g. another core's headers from an earlier configure
  endif()
  get_filename_component(_parent ${link} DIRECTORY)
  file(MAKE_DIRECTORY ${_parent})
  file(CREATE_LINK ${target} ${link} SYMBOLIC RESULT _rc)
  if(_rc)
    message(FATAL_ERROR "triton_intel: cannot link ${link} -> ${target}: ${_rc}")
  endif()
endfunction()

function(triton_intel_source_tree dir)
  _triton_intel_link(${INTEL_SOURCE_DIR} ${dir}/intel)
  _triton_intel_link(${INTEL_SOURCE_DIR} ${dir}/third_party/intel)
  _triton_intel_link(${TRITON_INCLUDE_DIR}/triton ${dir}/include/triton)
  message(STATUS "triton_intel: backend sources from ${INTEL_SOURCE_DIR}")
endfunction()
