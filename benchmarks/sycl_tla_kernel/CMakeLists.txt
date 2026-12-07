# from https://github.com/pytorch/pytorch/blob/b7e207ca9f046ddd716076965a0cce403ba99052/cmake/Modules/FindSYCLToolkit.cmake#L44
function(parse_sycl_compiler_version version_number)
  # Execute the SYCL compiler with the --version flag to match the version string.
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} --version OUTPUT_VARIABLE SYCL_VERSION_STRING)
  string(REGEX REPLACE "Intel\\(R\\) (.*) Compiler ([0-9]+\\.[0-9]+\\.[0-9]+) (.*)" "\\2"
               SYCL_VERSION_STRING_MATCH ${SYCL_VERSION_STRING})
  string(REPLACE "." ";" SYCL_VERSION_LIST ${SYCL_VERSION_STRING_MATCH})
  # Split the version number list into major, minor, and patch components.
  list(GET SYCL_VERSION_LIST 0 VERSION_MAJOR)
  list(GET SYCL_VERSION_LIST 1 VERSION_MINOR)
  list(GET SYCL_VERSION_LIST 2 VERSION_PATCH)
  # Calculate the version number in the format XXXXYYZZ, using the formula (major * 10000 + minor * 100 + patch).
  math(EXPR VERSION_NUMBER_MATCH "${VERSION_MAJOR} * 10000 + ${VERSION_MINOR} * 100 + ${VERSION_PATCH}")
  set(${version_number} "${VERSION_NUMBER_MATCH}" PARENT_SCOPE)
endfunction()

parse_sycl_compiler_version(SYCL_COMPILER_VERSION)

# BMG-G31 needs both a new enough compiler and an `ocloc` that knows the device. The `ocloc` is the one from
# the installed driver stack (e.g. an older LTS driver), not the one shipped with the compiler, so check it.
set(SYCL_TLA_ENABLE_BMG_G31 OFF)
if (SYCL_COMPILER_VERSION GREATER_EQUAL 20251010)
  find_program(OCLOC_EXECUTABLE ocloc)
  if (OCLOC_EXECUTABLE)
    execute_process(COMMAND ${OCLOC_EXECUTABLE} compile --help
      OUTPUT_VARIABLE OCLOC_HELP ERROR_QUIET RESULT_VARIABLE OCLOC_HELP_RESULT)
    if (OCLOC_HELP MATCHES "bmg-g31")
      set(SYCL_TLA_ENABLE_BMG_G31 ON)
    endif()
  endif()
  if (NOT SYCL_TLA_ENABLE_BMG_G31)
    message(WARNING "ocloc does not support bmg-g31, building sycl_tla_kernel without it")
  endif()
endif()

set(SYCL_GPU_TARGETS "intel_gpu_pvc,intel_gpu_bmg_g21")

if (SYCL_TLA_ENABLE_BMG_G31)
  string(APPEND SYCL_GPU_TARGETS ",intel_gpu_bmg_g31")
endif()

set(SPIRV_EXTENSIONS "+SPV_INTEL_split_barrier")

if (SYCL_COMPILER_VERSION GREATER_EQUAL 20250200)
  string(APPEND SPIRV_EXTENSIONS ",+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate")
endif()

set(SYCL_TLA_KERNEL_FLAGS ${SYCL_TLA_KERNEL_FLAGS}
  -fsycl
  -fsycl-device-code-split=per_kernel
  -fsycl-targets=${SYCL_GPU_TARGETS}
  "SHELL:-Xspirv-translator=intel_gpu_pvc --spirv-ext=${SPIRV_EXTENSIONS}"
  "SHELL:-Xspirv-translator=intel_gpu_bmg_g21 --spirv-ext=${SPIRV_EXTENSIONS}"
)

if (SYCL_TLA_ENABLE_BMG_G31)
  list(APPEND SYCL_TLA_KERNEL_FLAGS
    "SHELL:-Xspirv-translator=intel_gpu_bmg_g31 --spirv-ext=${SPIRV_EXTENSIONS}")
endif()

list(APPEND SYCL_TLA_KERNEL_FLAGS
  -Xs "-options \"-igc_opts 'VISAOptions=-perfmodel,VectorAliasBBThreshold=1000,ExtraOCLOptions=-cl-intel-256-GRF-per-thread'\" -options -ze-opt-large-register-file"
)

# Path to the configuration tool
set(CONFIG_TOOL ${CMAKE_CURRENT_SOURCE_DIR}/config-tool.py)

# Input and output files
set(GEMM_CONFIG_INPUT ${CMAKE_CURRENT_SOURCE_DIR}/gemm/input_gemm.in)
set(GEMM_CONFIG_OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemm_table.hpp)
set(GEMM_CONFIG_NAME "gemm_config")

# Use a custom command to generate a C++ header with the configuration table
# from the SYCL-TLA benchmark configuration.
add_custom_command(
    OUTPUT ${GEMM_CONFIG_OUTPUT}
    COMMAND ${CMAKE_COMMAND} -E echo "Generating GEMM config header..."
    COMMAND ${Python3_EXECUTABLE} ${CONFIG_TOOL} ${GEMM_CONFIG_INPUT} -o ${GEMM_CONFIG_OUTPUT} --name ${GEMM_CONFIG_NAME}
    DEPENDS ${GEMM_CONFIG_INPUT} ${CONFIG_TOOL}
    COMMENT "Generate GEMM configuration"
    VERBATIM
)

# Split-K GEMM configuration (reuses config-tool.py with --dims mnk)
set(GEMM_SPLITK_CONFIG_INPUT ${CMAKE_CURRENT_SOURCE_DIR}/gemm_splitk/input_gemm_splitk.in)
set(GEMM_SPLITK_CONFIG_OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemm_splitk_table.hpp)
set(GEMM_SPLITK_CONFIG_NAME "gemm_splitk_config")

add_custom_command(
    OUTPUT ${GEMM_SPLITK_CONFIG_OUTPUT}
    COMMAND ${CMAKE_COMMAND} -E echo "Generating Split-K GEMM config header..."
    COMMAND ${Python3_EXECUTABLE} ${CONFIG_TOOL} ${GEMM_SPLITK_CONFIG_INPUT} -o ${GEMM_SPLITK_CONFIG_OUTPUT} --name ${GEMM_SPLITK_CONFIG_NAME} --dims mnk
    DEPENDS ${GEMM_SPLITK_CONFIG_INPUT} ${CONFIG_TOOL}
    COMMENT "Generate Split-K GEMM configuration"
    VERBATIM
)

# Stream-K GEMM configuration. It shares the split-K runner but has its own shape
# table, so that a split-K tuning entry never silently retargets stream-K.
set(GEMM_STREAMK_CONFIG_INPUT ${CMAKE_CURRENT_SOURCE_DIR}/gemm_splitk/input_gemm_streamk.in)
set(GEMM_STREAMK_CONFIG_OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemm_streamk_table.hpp)
set(GEMM_STREAMK_CONFIG_NAME "gemm_streamk_config")

add_custom_command(
    OUTPUT ${GEMM_STREAMK_CONFIG_OUTPUT}
    COMMAND ${CMAKE_COMMAND} -E echo "Generating Stream-K GEMM config header..."
    COMMAND ${Python3_EXECUTABLE} ${CONFIG_TOOL} ${GEMM_STREAMK_CONFIG_INPUT} -o ${GEMM_STREAMK_CONFIG_OUTPUT} --name ${GEMM_STREAMK_CONFIG_NAME} --dims mnk
    DEPENDS ${GEMM_STREAMK_CONFIG_INPUT} ${CONFIG_TOOL}
    COMMENT "Generate Stream-K GEMM configuration"
    VERBATIM
)

# Create a target that other targets can depend on
add_custom_target(generate_gemm_config DEPENDS ${GEMM_CONFIG_OUTPUT} ${GEMM_SPLITK_CONFIG_OUTPUT} ${GEMM_STREAMK_CONFIG_OUTPUT})

Python3_add_library(sycl_tla_kernel MODULE WITH_SOABI python_main.cpp)

target_compile_options(sycl_tla_kernel PRIVATE "-fsycl" "-fsycl-targets=${SYCL_GPU_TARGETS}")
target_compile_options(sycl_tla_kernel PRIVATE "-DCUTLASS_ENABLE_SYCL")
target_compile_options(sycl_tla_kernel PRIVATE "-DSYCL_INTEL_TARGET")
target_compile_definitions(sycl_tla_kernel PRIVATE GEMM_CONFIG_HEADER=\"${GEMM_CONFIG_OUTPUT}\")
target_compile_definitions(sycl_tla_kernel PRIVATE GEMM_CONFIG_NAME=\"${GEMM_CONFIG_NAME}\")
target_compile_definitions(sycl_tla_kernel PRIVATE GEMM_SPLITK_CONFIG_HEADER=\"${GEMM_SPLITK_CONFIG_OUTPUT}\")
target_compile_definitions(sycl_tla_kernel PRIVATE GEMM_STREAMK_CONFIG_HEADER=\"${GEMM_STREAMK_CONFIG_OUTPUT}\")

target_link_options(sycl_tla_kernel PRIVATE ${SYCL_TLA_KERNEL_FLAGS})
target_link_libraries(sycl_tla_kernel PUBLIC ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})

target_include_directories(sycl_tla_kernel PUBLIC "${SyclTlaLibrary_INCLUDE_DIR}" "${SyclTlaLibrary_INCLUDE_TOOL_DIR}" "${SyclTlaLibrary_INCLUDE_APPLICATION_DIR}" "${SyclTlaLibrary_INCLUDE_BENCHMARK_DIR}")

add_dependencies(sycl_tla_kernel generate_gemm_config)

add_subdirectory(gemm)
add_subdirectory(gemm_splitk)
add_subdirectory(attention)

install(TARGETS sycl_tla_kernel LIBRARY DESTINATION .)
