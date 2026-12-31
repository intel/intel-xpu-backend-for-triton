# Core's in-tree targets that the backend's CMake files (third_party/intel, unchanged) name in
# DEPENDS and LINK_LIBS. Out of tree their generated headers ship in the core wheel and their code
# is in libtriton, which _C_intel links, so each becomes an empty INTERFACE target. Any unknown
# target name (e.g. a typo or a missing LLVM component) is NOT stubbed here and fails CMake configure.

foreach(_t IN ITEMS
  # Core TableGen targets (headers shipped in the core wheel)
  LLVMIRIncGen
  TritonTableGen
  TritonGPUTableGen
  TritonGPUAttrDefsIncGen
  TritonGPUOpInterfacesIncGen
  TritonGPUTypeInterfacesIncGen
  # Core libraries (symbols provided by libtriton)
  TritonIR
  TritonAnalysis
  TritonGPUIR
  TritonGPUTransforms
  TritonInstrumentToLLVM
  TritonLLVMIR
)
  if(NOT TARGET ${_t})
    add_library(${_t} INTERFACE)
  endif()
endforeach()
