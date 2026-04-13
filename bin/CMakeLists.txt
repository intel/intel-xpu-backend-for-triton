get_property(triton_libs GLOBAL PROPERTY TRITON_LIBS)

# triton-distributed: the CLI tools (triton-opt/-reduce/-lsp/...) are optional.
# The Triton-distributed parent build adds this directory unconditionally, and with
# TRITON_ENABLE_AMD/TRITON_ENABLE_PROTON OFF the tools' AMD/Proton test libraries
# do not exist. Gate the whole directory on TRITON_BUILD_TOOLS (default ON).
if(NOT DEFINED TRITON_BUILD_TOOLS OR TRITON_BUILD_TOOLS)

add_library(TritonToolRegistration OBJECT RegisterTritonDialects.cpp)
target_compile_options(TritonToolRegistration PRIVATE ${TRITON_DISABLE_EH_RTTI_FLAGS})
target_link_libraries(TritonToolRegistration PRIVATE ${triton_libs})

add_executable(triton-opt triton-opt.cpp)
target_sources(triton-opt PRIVATE $<TARGET_OBJECTS:TritonToolRegistration>)

target_compile_options(triton-opt PRIVATE ${TRITON_DISABLE_EH_RTTI_FLAGS})
target_link_libraries(triton-opt PRIVATE
  ${triton_libs}
  # tests
  TritonTestAnalysis
  TritonTestDialect
  TritonAMDGPUTestAnalysis
  TritonIntelTestAnalysis
  TritonTestProton
  # MLIR core
  MLIROptLib
  MLIRPass
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRTransforms
)

mlir_check_all_link_libraries(triton-opt)

add_executable(triton-reduce triton-reduce.cpp)
target_sources(triton-reduce PRIVATE $<TARGET_OBJECTS:TritonToolRegistration>)
mlir_check_all_link_libraries(triton-reduce)
target_compile_options(triton-reduce PRIVATE ${TRITON_DISABLE_EH_RTTI_FLAGS})

target_link_libraries(triton-reduce PRIVATE
  ${triton_libs}
  # tests
  TritonTestAnalysis
  TritonTestDialect
  TritonAMDGPUTestAnalysis
  TritonIntelTestAnalysis
  TritonTestProton
  # MLIR core
  MLIRReduceLib
  MLIRPass
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRTransforms
)

mlir_check_all_link_libraries(triton-reduce)

add_executable(triton-lsp triton-lsp.cpp)
target_sources(triton-lsp PRIVATE $<TARGET_OBJECTS:TritonToolRegistration>)

target_compile_options(triton-lsp PRIVATE ${TRITON_DISABLE_EH_RTTI_FLAGS})
target_link_libraries(triton-lsp PRIVATE
  ${triton_libs}
  # tests
  TritonTestAnalysis
  TritonTestDialect
  TritonAMDGPUTestAnalysis
  TritonIntelTestAnalysis
  TritonTestProton
  # MLIR core
  MLIRLspServerLib
  MLIRPass
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRTransforms
)

mlir_check_all_link_libraries(triton-lsp)


add_executable(triton-llvm-opt triton-llvm-opt.cpp)
add_dependencies(triton-llvm-opt intrinsics_gen)
target_compile_options(triton-llvm-opt PRIVATE ${TRITON_DISABLE_EH_RTTI_FLAGS})
target_link_libraries(triton-llvm-opt PRIVATE
  TritonLLVMIR

  LLVMAnalysis
  LLVMCore
  LLVMSupport
  LLVMOption
  LLVMCodeGen
  TritonIntelLLVMIR
  TritonIntelGPUIR
)
export_executable_symbols_for_plugins(triton-llvm-opt)


add_executable(triton-tensor-layout triton-tensor-layout.cpp)
target_sources(triton-tensor-layout PRIVATE $<TARGET_OBJECTS:TritonToolRegistration>)
target_compile_options(triton-tensor-layout PRIVATE ${TRITON_DISABLE_EH_RTTI_FLAGS})
target_link_libraries(triton-tensor-layout PRIVATE
  ${triton_libs}
  TritonTestAnalysis
  TritonTestDialect
  TritonTestProton
  TritonAMDGPUTestAnalysis
  TritonIntelTestAnalysis
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRTransforms
)
endif() # TRITON_BUILD_TOOLS
