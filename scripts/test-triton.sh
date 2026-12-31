#!/usr/bin/env bash

set -euo pipefail

HELP="\
Example usage: ./test-triton.sh [TEST]... [OPTION]...

TEST:
    --unit            default
    --core            default
    --tutorial        default
    --microbench      default
    --triton-kernels  default
    --minicore        part of core
    --intel           part of core
    --language        part of core
    --matmul          part of core
    --scaled-dot      part of core
    --runtime         part of core
    --debug           part of core
    --warnings        part of core
    --tools           part of core
    --regression      part of core
    --gluon
    --interpreter
    --proton
    --benchmarks
    --softmax
    --gemm
    --flash-attention
    --tutorial06-run-mode MODE   FA run mode: all, skip, fa_only, fp8_only, skip_fp8
    --flex-attention
    --instrumentation
    --inductor
    --vllm
    --vllm-spec-decode
    --vllm-mrv2
    --vllm-moe
    --vllm-triton-attn
    --vllm-gdn-attn
    --vllm-mamba
    --vllm-quant
    --vllm-linear-attn
    --vllm-deepgemm
    --vllm-kda
    --vllm-inductor
    --vllm-tdesc
    --vllm-lora
    --vllm-batch-invariant
    --vllm-model-ops
    --install-vllm
    --sglang
    --sglang-attention
    --sglang-quant
    --sglang-moe
    --sglang-mamba
    --sglang-gdn
    --sglang-kda
    --sglang-spec
    --sglang-memory
    --sglang-diffusion
    --sglang-e2e
    --install-sglang
    --install-sgl-kernel-xpu
    --liger
    --install-liger

OPTION:
    --unskip
    --venv
    --skip-pip-install
    --skip-pytorch-install
    --reports
    --reports-dir DIR
    --warning-reports
    --ignore-errors
    --run-all
    --asan            run host-only unit + LIT tests under AddressSanitizer/LeakSanitizer;
                      requires a build produced with TRITON_BUILD_WITH_ASAN=1
    --skip-list SKIPLIST
    --extra-skip-list-suffixes SEMICOLON-SEPARATED LIST OF SUFFIXES
    --select-from-file SELECTFILE
"

err() {
    echo "$@"
    exit 1
}

export PIP_DISABLE_PIP_VERSION_CHECK=1

# Select which tests to run.
TEST_DEFAULT=true
TEST_UNIT=false
TEST_CORE=false
TEST_MINICORE=false
TEST_INTEL=false
TEST_LANGUAGE=false
TEST_MATMUL=false
TEST_SCALED_DOT=false
TEST_RUNTIME=false
TEST_DEBUG=false
TEST_WARNINGS=false
TEST_TOOLS=false
TEST_REGRESSION=false
TEST_GLUON=false
TEST_INTERPRETER=false
TEST_PROTON=false
TEST_TUTORIAL=false
TUTORIAL06_RUN_MODE=all
TEST_MICRO_BENCHMARKS=false
TEST_BENCHMARKS=false
TEST_BENCHMARK_SOFTMAX=false
TEST_BENCHMARK_GEMM=false
TEST_BENCHMARK_FLASH_ATTENTION=false
TEST_BENCHMARK_FLEX_ATTENTION=false
TEST_INSTRUMENTATION=false
TEST_INDUCTOR=false
TEST_SGLANG=false
TEST_SGLANG_ATTENTION=false
TEST_SGLANG_QUANT=false
TEST_SGLANG_MOE=false
TEST_SGLANG_MAMBA=false
TEST_SGLANG_GDN=false
TEST_SGLANG_KDA=false
TEST_SGLANG_SPEC=false
TEST_SGLANG_MEMORY=false
TEST_SGLANG_DIFFUSION=false
TEST_SGLANG_E2E=false
INSTALL_SGLANG=false
INSTALL_SGL_KERNEL_XPU=false
TEST_LIGER=false
INSTALL_LIGER=false
TEST_VLLM=false
TEST_VLLM_SPEC_DECODE=false
TEST_VLLM_MRV2=false
TEST_VLLM_MOE=false
TEST_VLLM_TRITON_ATTN=false
TEST_VLLM_GDN_ATTN=false
TEST_VLLM_MAMBA=false
TEST_VLLM_QUANT=false
TEST_VLLM_LINEAR_ATTN=false
TEST_VLLM_DEEPGEMM=false
TEST_VLLM_KDA=false
TEST_VLLM_INDUCTOR=false
TEST_VLLM_TDESC=false
TEST_VLLM_LORA=false
TEST_VLLM_BATCH_INVARIANT=false
TEST_VLLM_MODEL_OPS=false
INSTALL_VLLM=false
TEST_TRITON_KERNELS=false
VENV=false
TRITON_TEST_REPORTS=false
TRITON_TEST_WARNING_REPORTS=false
TRITON_TEST_IGNORE_ERRORS=false
TRITON_TEST_RUN_ALL=false
SKIP_PIP=false
SKIP_PYTORCH=false
TEST_UNSKIP=false
TEST_ASAN=false

while (( $# != 0 )); do
  case "$1" in
    --unskip)
      TEST_UNSKIP=true
      shift
      ;;
    --unit)
      TEST_UNIT=true
      TEST_DEFAULT=false
      shift
      ;;
    --core)
      TEST_CORE=true
      TEST_DEFAULT=false
      shift
      ;;
    --minicore)
      TEST_MINICORE=true
      TEST_DEFAULT=false
      shift
      ;;
    --intel)
      TEST_INTEL=true
      TEST_DEFAULT=false
      shift
      ;;
    --language)
      TEST_LANGUAGE=true
      TEST_DEFAULT=false
      shift
      ;;
    --matmul)
      TEST_MATMUL=true
      TEST_DEFAULT=false
      shift
      ;;
    --scaled-dot)
      TEST_SCALED_DOT=true
      TEST_DEFAULT=false
      shift
      ;;
    --runtime)
      TEST_RUNTIME=true
      TEST_DEFAULT=false
      shift
      ;;
    --debug)
      TEST_DEBUG=true
      TEST_DEFAULT=false
      shift
      ;;
    --warnings)
      TEST_WARNINGS=true
      TEST_DEFAULT=false
      shift
      ;;
    --tools)
      TEST_TOOLS=true
      TEST_DEFAULT=false
      shift
      ;;
    --regression)
      TEST_REGRESSION=true
      TEST_DEFAULT=false
      shift
      ;;
    --gluon)
      TEST_GLUON=true
      TEST_DEFAULT=false
      shift
      ;;
    --interpreter)
      TEST_INTERPRETER=true
      TEST_DEFAULT=false
      shift
      ;;
    --proton)
      TEST_PROTON=true
      TEST_DEFAULT=false
      shift
      ;;
    --tutorial)
      TEST_TUTORIAL=true
      TEST_DEFAULT=false
      shift
      ;;
    --tutorial06-run-mode)
      TEST_TUTORIAL=true
      if [ "$#" -lt 2 ] || [ -z "${2-}" ]; then
        err "--tutorial06-run-mode requires an argument: one of all, skip, fa_only, fp8_only, skip_fp8."
      fi
      case "$2" in
        all|skip|fa_only|fp8_only|skip_fp8) ;;
        *) err "Invalid value for --tutorial06-run-mode: '$2'. Expected one of: all, skip, fa_only, fp8_only, skip_fp8." ;;
      esac
      TUTORIAL06_RUN_MODE="$2"
      TEST_DEFAULT=false
      shift 2
      ;;
    --microbench)
      TEST_MICRO_BENCHMARKS=true
      TEST_DEFAULT=false
      shift
      ;;
    --benchmarks)
      TEST_BENCHMARKS=true
      TEST_DEFAULT=false
      shift
      ;;
    --softmax)
      TEST_BENCHMARK_SOFTMAX=true
      TEST_DEFAULT=false
      shift
      ;;
    --gemm)
      TEST_BENCHMARK_GEMM=true
      TEST_DEFAULT=false
      shift
      ;;
    --flash-attention)
      TEST_BENCHMARK_FLASH_ATTENTION=true
      TEST_DEFAULT=false
      shift
      ;;
    --flex-attention)
      TEST_BENCHMARK_FLEX_ATTENTION=true
      TEST_DEFAULT=false
      shift
      ;;
    --instrumentation)
      TEST_INSTRUMENTATION=true
      TEST_DEFAULT=false
      shift
      ;;
    --inductor)
      TEST_INDUCTOR=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang)
      TEST_SGLANG=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang-attention)
      TEST_SGLANG_ATTENTION=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang-quant)
      TEST_SGLANG_QUANT=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang-moe)
      TEST_SGLANG_MOE=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang-mamba)
      TEST_SGLANG_MAMBA=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang-gdn)
      TEST_SGLANG_GDN=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang-kda)
      TEST_SGLANG_KDA=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang-spec)
      TEST_SGLANG_SPEC=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang-memory)
      TEST_SGLANG_MEMORY=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang-diffusion)
      TEST_SGLANG_DIFFUSION=true
      TEST_DEFAULT=false
      shift
      ;;
    --sglang-e2e)
      TEST_SGLANG_E2E=true
      TEST_DEFAULT=false
      shift
      ;;
    --install-sglang)
      INSTALL_SGLANG=true
      TEST_DEFAULT=false
      shift
      ;;
    --install-sgl-kernel-xpu)
      INSTALL_SGL_KERNEL_XPU=true
      TEST_DEFAULT=false
      shift
      ;;
    --liger)
      TEST_LIGER=true
      TEST_DEFAULT=false
      shift
      ;;
    --install-liger)
      INSTALL_LIGER=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm)
      TEST_VLLM=true
      TEST_DEFAULT=false
      shift
      ;;
    --install-vllm)
      INSTALL_VLLM=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-spec-decode)
      TEST_VLLM_SPEC_DECODE=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-mrv2)
      TEST_VLLM_MRV2=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-moe)
      TEST_VLLM_MOE=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-triton-attn)
      TEST_VLLM_TRITON_ATTN=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-gdn-attn)
      TEST_VLLM_GDN_ATTN=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-mamba)
      TEST_VLLM_MAMBA=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-quant)
      TEST_VLLM_QUANT=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-linear-attn)
      TEST_VLLM_LINEAR_ATTN=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-deepgemm)
      TEST_VLLM_DEEPGEMM=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-kda)
      TEST_VLLM_KDA=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-inductor)
      TEST_VLLM_INDUCTOR=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-tdesc)
      TEST_VLLM_TDESC=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-lora)
      TEST_VLLM_LORA=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-batch-invariant)
      TEST_VLLM_BATCH_INVARIANT=true
      TEST_DEFAULT=false
      shift
      ;;
    --vllm-model-ops)
      TEST_VLLM_MODEL_OPS=true
      TEST_DEFAULT=false
      shift
      ;;
    --triton-kernels)
      TEST_TRITON_KERNELS=true
      TEST_DEFAULT=false
      shift
      ;;
    --venv)
      VENV=true
      shift
      ;;
    --skip-pip-install)
      SKIP_PIP=true
      shift
      ;;
    --skip-pytorch-install)
      SKIP_PYTORCH=true
      shift
      ;;
    --reports)
      TRITON_TEST_REPORTS=true
      shift
      ;;
    --reports-dir)
      TRITON_TEST_REPORTS=true
      # Must be absolute
      TRITON_TEST_REPORTS_DIR="$(mkdir -p "$2" && cd "$2" && pwd)"
      shift 2
      ;;
    --warning-reports)
      TRITON_TEST_WARNING_REPORTS=true
      shift
      ;;
    --ignore-errors)
      TRITON_TEST_IGNORE_ERRORS=true
      shift
      ;;
    --run-all)
      TRITON_TEST_RUN_ALL=true
      shift
      ;;
    --asan)
      TEST_ASAN=true
      shift
      ;;
    --skip-list)
      # Must be absolute
      TRITON_TEST_SKIPLIST_DIR="$(mkdir -p "$2" && cd "$2" && pwd)"
      shift 2
      ;;
    --extra-skip-list-suffixes)
      TRITON_EXTRA_SKIPLIST_SUFFIXES="$2"
      shift 2
      ;;
    --select-from-file)
      # Must be absolute
      TRITON_TEST_SELECTFILE="$(realpath "$2")"
      shift 2
      ;;
    --help)
      echo "$HELP"
      exit 0
      ;;
    *)
      err "Unknown argument: $1."
      ;;
  esac
done

if [ "$TEST_DEFAULT" = true ]; then
  TEST_UNIT=true
  TEST_CORE=true
  TEST_TUTORIAL=true
  TEST_MICRO_BENCHMARKS=true
  TEST_TRITON_KERNELS=true
fi

if [ "$VENV" = true ]; then
  if [[ $OSTYPE = msys || $OSTYPE = cygwin ]]; then
    source .venv/Scripts/activate
  else
    source .venv/bin/activate
  fi
fi

TRITON_PROJ="$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && cd .. && pwd )"
SCRIPTS_DIR="$TRITON_PROJ/scripts"
source "$SCRIPTS_DIR/pytest-utils.sh"
# Provides the `pip` wrapper (pip or `uv pip`).
source "$SCRIPTS_DIR/pip-utils.sh"

# AddressSanitizer / LeakSanitizer mode. ASan does not work with binaries that
# run code on the GPU, so this is restricted to the host-side test surface:
# the C++ unittests and the LIT tests, both of which exercise triton-opt without
# touching the device. Requires a build produced with TRITON_BUILD_WITH_ASAN=1.
# See https://github.com/intel/intel-xpu-backend-for-triton/issues/5029
if [ "$TEST_ASAN" = true ]; then
  # Restrict to the host-only unit-test suite (CXX unittests + LIT).
  TEST_DEFAULT=false
  TEST_UNIT=true
  TEST_CORE=false
  TEST_TUTORIAL=false
  TEST_MICRO_BENCHMARKS=false
  TEST_TRITON_KERNELS=false
  # No Python/GPU tests run under ASan, so skip the pip/pytorch install steps.
  SKIP_PIP=true
  SKIP_PYTORCH=true

  # Fail early with a clear message if the build is not ASan-instrumented.
  # Note: the script runs under `set -o pipefail`, so avoid `... | grep -q`
  # patterns -- grep closes the pipe on first match and the upstream command
  # dies with SIGPIPE (141), which pipefail would report as failure. Capture
  # the output first, then match.
  ASAN_TRITON_OPT=$(ls -1 "$TRITON_PROJ"/build/cmake*/bin/triton-opt 2>/dev/null || true)
  ASAN_TRITON_OPT=${ASAN_TRITON_OPT%%$'\n'*}
  if [ -z "$ASAN_TRITON_OPT" ]; then
    err "****** ERROR: triton-opt not found. Build Triton first (with TRITON_BUILD_WITH_ASAN=1). ******"
  fi
  ASAN_SYMS=$(nm "$ASAN_TRITON_OPT" 2>/dev/null | grep -c '__asan_init' || true)
  if [ "$ASAN_SYMS" -eq 0 ]; then
    err "****** ERROR: $ASAN_TRITON_OPT is not ASan-instrumented. Rebuild with TRITON_BUILD_WITH_ASAN=1. ******"
  fi

  # LeakSanitizer runs at exit; suppress known-benign LLVM/MLIR global leaks so
  # real leaks stand out. detect_leaks defaults to on for Linux ASan; set it
  # explicitly for clarity.
  #
  # allow_user_poisoning=0 is required: the prebuilt LLVM we link against is not
  # ASan-instrumented, but its allocators emit __asan_poison_memory_region calls
  # that resolve against our runtime, poisoning buffers that instrumented Triton
  # code (e.g. MLIR SmallVector move-assignment in Dialect::addType) then writes
  # to -- a false use-after-poison that aborts every MLIR tool at static init.
  # Disabling user poisoning makes those manual poison calls no-ops; it does NOT
  # weaken leak detection or ASan redzone checks for heap overflow/use-after-free.
  # Prepend any pre-existing options so our harness-critical settings come LAST:
  # ASan/LSan use a last-wins parser, so listing ours last keeps them in force
  # regardless of what the environment already set. The ${VAR:+$VAR:} form emits
  # the trailing ':' only when VAR is non-empty, avoiding a stray leading ':'.
  export ASAN_OPTIONS="${ASAN_OPTIONS:+$ASAN_OPTIONS:}detect_leaks=1:allow_user_poisoning=0"
  export LSAN_OPTIONS="${LSAN_OPTIONS:+$LSAN_OPTIONS:}suppressions=$SCRIPTS_DIR/asan/lsan.supp:print_suppressions=0"
fi

if [ "$TRITON_TEST_REPORTS" == true ]; then
    capture_runtime_env
fi

install_deps() {
  if [ "$SKIP_PIP" = true ]; then
    echo "**** Skipping installation of pip dependencies ****"
  else
    echo "**** Installing pip dependencies ****"
    pip install -r "$SCRIPTS_DIR/requirements-test.txt"

    if [ "$TRITON_TEST_WARNING_REPORTS" == true ]; then
      pip install git+https://github.com/kwasd/pytest-capturewarnings-ng@c7c4c74fb8342c3df9d2d7693cf0a426c7736ecd
    fi
  fi

  if [ "$SKIP_PYTORCH" = true ]; then
    echo "**** Skipping installation of pytorch ****"
  else
    echo "**** Installing pytorch ****"
    $SCRIPTS_DIR/install-pytorch.sh $([ $VENV = true ] && echo "--venv")
  fi
}

run_unit_tests() {
  echo "***************************************************"
  echo "******      Running Triton CXX unittests     ******"
  echo "***************************************************"
  cd $TRITON_PROJ/build/cmake* || err "****** ERROR: Build Triton first ******"
  ctest .

  echo "***************************************************"
  echo "******       Running Triton LIT tests        ******"
  echo "***************************************************"
  cd $TRITON_PROJ/build/cmake*/test
  lit -v . || handle_test_error
}

run_pytest_command() {
  if [[ -n "$TRITON_TEST_SELECTFILE" ]]; then
    if pytest "$@" --collect-only > /dev/null 2>&1; then
      pytest "$@"
    fi
  else
    pytest "$@"
  fi
}

run_intel_tests() {
  echo "***************************************************"
  echo "******   Running Triton Intel tests     ******"
  echo "***************************************************"

  cd $TRITON_PROJ/python/test/unit

  TRITON_DISABLE_LINE_INFO=1 TRITON_TEST_SUITE=intel \
    run_pytest_command -vvv -n ${PYTEST_MAX_PROCESSES:-8} --device xpu intel/

  cd $TRITON_PROJ/third_party/intel/python/test
  TRITON_DISABLE_LINE_INFO=1 TRITON_TEST_SUITE=third_party \
    run_pytest_command --device xpu .
}

run_language_test() {
  local suite_name="$1"
  shift
  local extra_args=("$@")
  echo "***************************************************"
  echo "******     Running Triton ${suite_name} tests     ******"
  echo "***************************************************"
  cd $TRITON_PROJ/python/test/unit
  TRITON_DISABLE_LINE_INFO=1 TRITON_TEST_SUITE="$suite_name" \
    run_pytest_command -vvv -n ${PYTEST_MAX_PROCESSES:-8} --device xpu "language/test_${suite_name}.py" "${extra_args[@]}"
}

# run test_line_info.py separately with TRITON_DISABLE_LINE_INFO=0
run_line_info_tests() {
  echo "***************************************************"
  echo "******     Running Triton line_info tests     ******"
  echo "***************************************************"
  cd $TRITON_PROJ/python/test/unit
  ensure_spirv_dis

  TRITON_DISABLE_LINE_INFO=0 TRITON_TEST_SUITE=line_info \
    run_pytest_command -k "not test_line_info_interpreter" --verbose --device xpu language/test_line_info.py
}

run_language_tests() {
  echo "***************************************************"
  echo "******     Running Triton Language tests     ******"
  echo "***************************************************"
  cd $TRITON_PROJ/python/test/unit

  TRITON_DISABLE_LINE_INFO=1 TRITON_TEST_SUITE=language \
    run_pytest_command -vvv -n ${PYTEST_MAX_PROCESSES:-8} --device xpu language/ \
    --ignore=language/test_line_info.py --ignore=language/test_matmul.py --ignore=language/test_subprocess.py --ignore=language/test_warp_specialization.py \
    -k "not test_mxfp and not test_scaled_dot"

  run_language_test subprocess
  run_line_info_tests
}

run_matmul_tests() {
  run_language_test matmul -k "not test_mxfp or test_mxfp8_mxfp4_matmul"
}

run_scaled_dot_tests() {
  echo "***************************************************"
  echo "******     Running Triton scaled_dot tests     ******"
  echo "***************************************************"
  cd $TRITON_PROJ/python/test/unit

  TRITON_DISABLE_LINE_INFO=1 TRITON_TEST_SUITE=scaled_dot \
    run_pytest_command -vvv -n ${PYTEST_MAX_PROCESSES:-8} --device xpu language/test_core.py \
    -k "test_scaled_dot"
}

run_runtime_tests() {
  echo "***************************************************"
  echo "******   Running Triton Runtime tests     ******"
  echo "***************************************************"

  cd $TRITON_PROJ/python/test/unit

  # run runtime tests serially to avoid race condition with cache handling.
  TRITON_DISABLE_LINE_INFO=1 TRITON_TEST_SUITE=runtime \
    run_pytest_command -k "not test_within_2gb" --verbose --device xpu runtime/ --ignore=runtime/test_cublas.py
}

run_debug_tests() {
  echo "***************************************************"
  echo "******   Running Triton Debug tests     ******"
  echo "***************************************************"

  cd $TRITON_PROJ/python/test/unit

  TRITON_TEST_SUITE=debug \
    run_pytest_command --verbose -n ${PYTEST_MAX_PROCESSES:-8} test_debug.py test_debuginfo.py test_debug_dump.py --device xpu
}

run_warnings_tests() {
  echo "***************************************************"
  echo "******   Running Triton Warnings tests     ******"
  echo "***************************************************"
  cd $TRITON_PROJ/python/test/unit

  TRITON_TEST_SUITE=warnings \
    run_pytest_command --verbose -n ${PYTEST_MAX_PROCESSES:-8} test_perf_warning.py --device xpu
}

run_tools_tests() {
  echo "***************************************************"
  echo "******    Running Triton Tools tests      ******"
  echo "***************************************************"
  cd $TRITON_PROJ/python/test/unit
  ensure_spirv_dis

  TRITON_DISABLE_LINE_INFO=1 TRITON_TEST_SUITE=tools \
    run_pytest_command -n ${PYTEST_MAX_PROCESSES:-8} -k "not test_disam_cubin" --verbose --device xpu tools
}

run_regression_tests() {
  echo "***************************************************"
  echo "******   Running Triton Regression tests     ******"
  echo "***************************************************"
  cd $TRITON_PROJ/python/test/regression

  TRITON_DISABLE_LINE_INFO=1 TRITON_TEST_SUITE=regression \
    run_pytest_command -vvv -n ${PYTEST_MAX_PROCESSES:-8} -s --device xpu . --ignore=test_performance.py
}

run_minicore_tests() {
  echo "***************************************************"
  echo "******    Running Triton mini core tests     ******"
  echo "***************************************************"
  run_intel_tests
  run_runtime_tests
  run_warnings_tests
  run_tools_tests
  run_regression_tests
}

run_core_tests() {
  echo "***************************************************"
  echo "******      Running Triton Core tests        ******"
  echo "***************************************************"
  run_minicore_tests
  run_language_tests
  run_matmul_tests
  run_scaled_dot_tests
  run_debug_tests
}

run_gluon_tests() {
  echo "***************************************************"
  echo "******         Running Gluon tests          ******"
  echo "***************************************************"
  cd $TRITON_PROJ/python/test/gluon

  TRITON_TEST_SUITE=gluon \
    run_pytest_command -vvv -n ${PYTEST_MAX_PROCESSES:-8} --device xpu .
}

run_interpreter_tests() {
  echo "***************************************************"
  echo "******   Running Triton Interpreter tests    ******"
  echo "***************************************************"
  cd $TRITON_PROJ/python/test/unit

  TRITON_INTERPRET=1 TRITON_TEST_SUITE=interpreter \
    run_pytest_command -vvv -n "$(( $(available_cpu_count) * 60 / 100 ))" -m interpreter \
    language/test_core.py language/test_standard.py \
    language/test_random.py language/test_line_info.py --device cpu
}

run_proton_tests() {
  echo "***************************************************"
  echo "******      Running Triton Proton tests     ******"
  echo "***************************************************"
  cd $TRITON_PROJ/third_party/proton/test

  # The faulthandler watchdog works while the hung thread holds the GIL, which pytest-timeout's thread method cannot handle.
  # FIXME: Remove the faulthandler options once CI has PTI 1.3 (expected in oneAPI 2026.3, #9007)
  TRITON_TEST_SUITE=proton \
    run_pytest_command -vvv test_api.py test_cmd.py test_instrumentation.py test_lib.py test_profile.py test_viewer.py --device xpu -s \
    -o faulthandler_timeout=600 -o faulthandler_exit_on_timeout=true
}

run_tutorial_tests() {
  echo "***************************************************"
  echo "**** Running Triton Tutorial tests           ******"
  echo "***************************************************"
  pip install matplotlib 'pandas<3.0' tabulate -q

  cd $TRITON_PROJ/python/test/tutorials

  # For FA-specific runs, place the report in a subdirectory so each CI
  # matrix job's tutorials.xml has a unique path within the upload artifact.
  local saved_reports_dir="$TRITON_TEST_REPORTS_DIR"
  if [[ "$TUTORIAL06_RUN_MODE" != "all" && "$TUTORIAL06_RUN_MODE" != "skip" ]]; then
    TRITON_TEST_REPORTS_DIR="$TRITON_TEST_REPORTS_DIR/test-report-tutorials-${TUTORIAL06_RUN_MODE//_/-}"
  fi

  # For reading them via os.environ for benchmark CSV redirection.
  export TRITON_TEST_REPORTS
  export TRITON_TEST_REPORTS_DIR

  # Run tutorials serially (no -n flag): tutorials execute heavy GPU kernels with
  # autotuning, sys.argv manipulation, and global allocator changes that are not
  # safe to parallelize with pytest-xdist.
  TRITON_DISABLE_LINE_INFO=1 TRITON_TEST_SUITE=tutorials \
    run_pytest_command -vvv -s --device xpu test_tutorials.py --tutorial06-mode "$TUTORIAL06_RUN_MODE"

  # Restore the original reports directory.
  TRITON_TEST_REPORTS_DIR="$saved_reports_dir"
}

run_microbench_tests() {
  echo "****************************************************"
  echo "*****   Running Triton Micro Benchmark tests   *****"
  echo "****************************************************"
  cd $TRITON_PROJ/benchmarks
  pip install --no-build-isolation .
  python $TRITON_PROJ/benchmarks/micro_benchmarks/run_benchmarks.py
}

run_benchmark_softmax() {
  echo "****************************************************"
  echo "*****             Running Softmax              *****"
  echo "****************************************************"
  cd $TRITON_PROJ/benchmarks
  pip install --no-build-isolation .
  python $TRITON_PROJ/benchmarks/triton_kernels_benchmark/fused_softmax.py
}

run_benchmark_gemm() {
  echo "****************************************************"
  echo "*****              Running GEMM                *****"
  echo "****************************************************"
  cd $TRITON_PROJ/benchmarks
  pip install .

  echo "Default path:"
  python $TRITON_PROJ/benchmarks/triton_kernels_benchmark/gemm_benchmark.py

  echo "GEMM with tensor of pointer:"
  python $TRITON_PROJ/benchmarks/triton_kernels_benchmark/gemm_tensor_of_ptr_benchmark.py

  echo "GEMM with tensor descriptor:"
  python $TRITON_PROJ/benchmarks/triton_kernels_benchmark/gemm_benchmark.py
}

run_benchmark_flash_attention() {
  echo "****************************************************"
  echo "*****          Running FlashAttention          *****"
  echo "****************************************************"
  cd $TRITON_PROJ/benchmarks
  pip install .

  echo "Forward:"
  python $TRITON_PROJ/benchmarks/triton_kernels_benchmark/flash_attention_benchmark.py

  echo "Backward:"
  FA_KERNEL_MODE="bwd" \
    python $TRITON_PROJ/benchmarks/triton_kernels_benchmark/flash_attention_benchmark.py
}

run_benchmark_flex_attention() {
  echo "****************************************************"
  echo "*****          Running FlexAttention           *****"
  echo "****************************************************"
  cd $TRITON_PROJ/benchmarks
  pip install .

  echo "FlexAttention - causal mask:"
  python $TRITON_PROJ/benchmarks/triton_kernels_benchmark/flex_attention_benchmark_causal_mask.py
}

run_benchmarks() {
  cd $TRITON_PROJ/benchmarks
  pip install .
  for file in $TRITON_PROJ/benchmarks/triton_kernels_benchmark/*.py; do
    benchmark=$(basename -- "$file" .py)
    if [[ $benchmark = @("__init__"|"benchmark_shapes_parser"|"benchmark_testing"|"benchmark_utils"|"build_report") ]]; then
      continue
    fi
    echo
    echo "****** Running ${benchmark} ******"
    echo
    python $file
  done
}

run_instrumentation_tests() {
  INSTRUMENTATION_LIB_DIR=$(ls -1d $TRITON_PROJ/build/*lib*/triton/instrumentation) || err "Could not find $TRITON_PROJ/build/*lib*/triton/instrumentation, build Triton first"
  INSTRUMENTATION_LIB_NAME=$(ls -1 $INSTRUMENTATION_LIB_DIR/*GPUInstrumentationTestLib* | head -n1)

  cd $TRITON_PROJ/python/test/unit

  # FIXME: `-n 1` is not required, but a workaround for pytest-skip, which does report a false positive skip list item not matching to any test.
  TRITON_TEST_SUITE=instrumentation \
    TRITON_ALWAYS_COMPILE=1 TRITON_DISABLE_LINE_INFO=0 LLVM_PASS_PLUGIN_PATH=${INSTRUMENTATION_LIB_NAME} \
    run_pytest_command -vvv -n 1 --device xpu instrumentation/test_gpuhello.py
}

run_inductor_tests() {
  test -d pytorch || (
    git clone https://github.com/pytorch/pytorch
    rev=$(cat .github/pins/pytorch.txt)
    cd pytorch
    git checkout $rev
  )

  pip install pyyaml 'pandas<3.0' scipy 'numpy==1.26.4' psutil pyre_extensions torchrec

  # TODO: Find the fastest Hugging Face model
  ZE_AFFINITY_MASK=0 python pytorch/benchmarks/dynamo/huggingface.py --accuracy --float32 -dxpu -n10 --no-skip --dashboard --inference --freezing --total-partitions 1 --partition-id 0 --only AlbertForMaskedLM --backend=inductor --timeout=4800 --output=$(pwd -P)/inductor_log.csv

  cat inductor_log.csv
  grep AlbertForMaskedLM inductor_log.csv | grep -q ,pass,
}

run_test_deps_install() {
  pip install pytest pytest-cov pytest-xdist
}

run_vllm_test_deps_install() {
  run_test_deps_install
  pip install \
    accelerate \
    blake3 \
    cachetools \
    cbor2 \
    openai_harmony \
    pybase64 \
    pytest-asyncio \
    "sentence-transformers>=5.2.0" \
    tblib
}

enter_vllm_test_env() {
  local vllm_dir="$TRITON_PROJ/vllm"
  if [ ! -d "$vllm_dir" ]; then
    echo "ERROR: $vllm_dir not found. Run './scripts/test-triton.sh --install-vllm' or './scripts/vllm/install-vllm.sh' first." >&2
    exit 1
  fi

  run_vllm_test_deps_install
  cd "$vllm_dir"
}

run_sglang_install() {
  echo "************************************************"
  echo "******    Installing SGLang               ******"
  echo "************************************************"

  "$SCRIPTS_DIR/sglang/install-sglang.sh"
}

run_sgl_kernel_xpu_install() {
  echo "************************************************"
  echo "******    Installing sgl-kernel-xpu       ******"
  echo "************************************************"

  "$SCRIPTS_DIR/sglang/install-sgl-kernel-xpu.sh"
}

enter_sglang_test_env() {
  run_sglang_install
  run_test_deps_install
  cd "$TRITON_PROJ/sglang"
}

# Kernel/test mapping: scripts/sglang/README.md, issue #7655.
# No -n: with -n 4 the attention tests crash an xdist worker with a GPU page fault
# on a single-GPU runner.

run_sglang_tests() {
  echo "***************************************************"
  echo "******    Running SGLang Triton tests        ******"
  echo "***************************************************"

  run_sglang_attention_tests
  run_sglang_quant_tests
  run_sglang_moe_tests
  run_sglang_mamba_tests
  run_sglang_gdn_tests
  run_sglang_kda_tests
  run_sglang_spec_tests
  run_sglang_memory_tests
  run_sglang_diffusion_tests
  run_sglang_e2e_tests
}

run_sglang_attention_tests() {
  echo "********************************************************"
  echo "******  Running SGLang attention tests           *******"
  echo "********************************************************"

  enter_sglang_test_env
  # KV index build, decode/extend/prefill attention.
  # unittests/dense/test_triton.py drives the same kernels through RadixAttention
  # against HF-style torch references, and is the only thing here that covers
  # get_num_kv_splits_triton. sglang-test-fix.patch makes it device-agnostic.
  # test_fp4_indexer.py is left out: it imports sgl_kernel, which is not installed.
  # test_compute_position.py is added by sglang-test-fix.patch: no SGLang test
  # checks compute_position_kernel.
  # TestTritonMLAXPUPagedDecode is added by sglang-xpu-mla-decode-attention.patch.
  # test_xpu_triton_page_size.py is added by sglang-xpu-extend-attention-paged.patch:
  # the default page size that lets the paged kernel run.
  TRITON_TEST_SUITE=sglang_attention \
    run_pytest_command -vvv \
      test/registered/attention/test_create_kvindices.py \
      test/registered/attention/test_triton_attention_kernels.py \
      test/registered/attention/unittests/dense/test_triton.py \
      test/registered/attention/unittests/mla/test_triton.py::TestTritonMLAXPUPagedDecode \
      test/registered/kernels/ops/attention/test_compute_position.py \
      test/registered/unit/server_args/test_xpu_triton_page_size.py
}

run_sglang_quant_tests() {
  echo "********************************************************"
  echo "******  Running SGLang quantization tests        *******"
  echo "********************************************************"

  enter_sglang_test_env
  # FP8 quant, scaled GEMM, AWQ dequant.
  # test_int8_kernel.py and test_block_int8.py are left out: they import
  # srt.layers.activation, which needs sgl_kernel on XPU.
  TRITON_TEST_SUITE=sglang_quant \
    run_pytest_command -vvv \
      test/registered/kernels/ops/quantization/test_fp8_kernel.py \
      test/registered/kernels/ops/gemm/test_triton_scaled_mm.py \
      test/registered/kernels/ops/quantization/test_awq_dequant.py
}

run_sglang_moe_tests() {
  echo "********************************************************"
  echo "******  Running SGLang MoE tests                 *******"
  echo "********************************************************"

  enter_sglang_test_env
  # Fused MoE + LoRA. sglang-test-fix.patch guards the optional sgl_kernel
  # imports on the Triton MoE path and adds native fallbacks, which is what
  # lets test_fused_moe.py import and run here.
  # test/manual/test_triton_moe_wna16.py is still left out.
  TRITON_TEST_SUITE=sglang_moe \
    run_pytest_command -vvv \
      test/registered/moe/test_fused_moe.py \
      test/registered/kernels/ops/lora/test_fused_moe_lora_kernel.py
}

run_sglang_mamba_tests() {
  echo "********************************************************"
  echo "******  Running SGLang Mamba tests               *******"
  echo "********************************************************"

  enter_sglang_test_env
  # causal_conv1d (shared with GDN/KDA), Mamba2 SSM and SSD scans.
  TRITON_TEST_SUITE=sglang_mamba \
    run_pytest_command -vvv \
      test/registered/layers/mamba/test_causal_conv1d.py \
      test/registered/layers/mamba/test_mamba_ssm.py \
      test/registered/layers/mamba/test_mamba_ssm_ssd.py
}

run_sglang_gdn_tests() {
  echo "********************************************************"
  echo "******  Running SGLang GDN tests                 *******"
  echo "********************************************************"

  enter_sglang_test_env
  # Gated delta rule (fla kernels, with XPU overrides upstream), plus the other
  # Triton kernels of the Qwen3.5 hybrid layers: the GDN projection splits and
  # gated RMSNorm, and the QK norm and sigmoid output gate of the attention
  # layers. sglang-test-fix.patch makes them device-agnostic.
  # test/manual/layers/test_fused_sigmoid_mul.py is not registered upstream, but
  # it is the only test of the 3D strided gate qwen3_5.py passes; it already
  # uses get_device().
  TRITON_TEST_SUITE=sglang_gdn \
    run_pytest_command -vvv \
      test/registered/attention/test_chunk_gated_delta_rule.py \
      test/registered/attention/test_gdn_fused_split_head_ratios.py \
      test/registered/attention/test_gdn_prefill_layout.py \
      test/registered/kernels/ops/attention/test_gdn_mis_output.py \
      test/registered/kernels/ops/elementwise/test_sigmoid_gate_mul.py \
      test/manual/layers/test_fused_sigmoid_mul.py \
      test/registered/kernels/ops/layernorm/test_fused_qk_gemma_rmsnorm_gate.py
}

run_sglang_kda_tests() {
  echo "********************************************************"
  echo "******  Running SGLang KDA tests                 *******"
  echo "********************************************************"

  enter_sglang_test_env
  # Kimi delta attention.
  TRITON_TEST_SUITE=sglang_kda \
    run_pytest_command -vvv \
      test/registered/attention/test_kda_kernels.py
}

run_sglang_spec_tests() {
  echo "********************************************************"
  echo "******  Running SGLang speculative decoding tests ******"
  echo "********************************************************"

  enter_sglang_test_env
  # DSpark Triton vs torch parity.
  TRITON_TEST_SUITE=sglang_spec \
    run_pytest_command -vvv \
      test/registered/spec/dspark/test_dspark_kernel_parity.py
}

run_sglang_memory_tests() {
  echo "********************************************************"
  echo "******  Running SGLang memory tests              *******"
  echo "********************************************************"

  enter_sglang_test_env
  # Paged KV allocator kernels (alloc_extend_kernel, alloc_decode_kernel) against
  # a scalar oracle. sglang-test-fix.patch makes the test device-agnostic, and
  # adds test_write_req_to_token_pool.py: no SGLang test checks that kernel.
  TRITON_TEST_SUITE=sglang_memory \
    run_pytest_command -vvv \
      test/registered/kernels/ops/memory/test_paged_allocator.py \
      test/registered/kernels/ops/memory/test_write_req_to_token_pool.py
}

run_sglang_diffusion_tests() {
  echo "********************************************************"
  echo "******  Running SGLang diffusion tests           *******"
  echo "********************************************************"

  enter_sglang_test_env
  # Wan causal-VAE cache kernels (Wan2.2 VAE encode/decode).
  # Only these tests of test_layout.py: the rest of the file covers CUDA-only kernels.
  # Wan DiT RoPE: test_rotary_embedding.py is added by sglang-test-fix.patch, as
  # no SGLang test checks _rotary_embedding_kernel.
  TRITON_TEST_SUITE=sglang_diffusion \
    run_pytest_command -vvv \
      test/registered/kernels/ops/diffusion/test_layout.py::test_cat_pad_channels_last_3d_bitwise \
      test/registered/kernels/ops/diffusion/test_layout.py::test_dup_up3d_add_bitwise \
      test/registered/kernels/ops/diffusion/test_rotary_embedding.py
}

run_sglang_e2e_tests() {
  echo "********************************************************"
  echo "******  Running SGLang end-to-end tests          *******"
  echo "********************************************************"

  enter_sglang_test_env
  # The only suite that runs a real forward pass, so the only one that reaches
  # compute_position_kernel and write_req_to_token_pool_triton through the
  # serving path; their values are checked in the attention and memory suites.
  # Launches a server and downloads weights, unlike the kernel suites.
  TRITON_TEST_SUITE=sglang_e2e \
    run_pytest_command -vvv \
      test/registered/xpu/test_xpu_basic.py
}

run_liger_install() {
  echo "************************************************"
  echo "******    Installing Liger-Kernel         ******"
  echo "************************************************"

  if ! [ -d "./Liger-Kernel" ]; then
    git clone https://github.com/linkedin/Liger-Kernel
    cd Liger-Kernel
    git checkout "$(<../benchmarks/third_party/liger/liger-pin.txt)"
    echo "Liger-Kernels commit: '$(git rev-parse HEAD)'"
    # liger-fix.patch is anchored to the commit in liger-pin.txt; regenerate it when the pin changes
    git apply ../benchmarks/third_party/liger/liger-fix.patch --allow-empty
    cd ..
  fi

  if ! pip list | grep "liger_kernel" ; then
    # Liger requires transformers<5.0
    # https://github.com/linkedin/Liger-Kernel/issues/978
    # pillow: without it the multimodal tests (llava, mllama, paligemma, gemma3) fail or are skipped
    pip install 'compressed-tensors<0.15' 'transformers<5.0' 'pandas<3.0' datasets pillow -e Liger-Kernel
  fi
}


run_liger_tests() {
  echo "************************************************"
  echo "******    Running Liger-Kernel tests      ******"
  echo "************************************************"

  run_liger_install
  run_test_deps_install
  # Needed for --skip-from-file with scripts/skiplist/*/liger.txt
  pip install 'pytest-skip>=0.3.0'
  TRITON_TEST_SUITE=liger \
    run_pytest_command -vvv Liger-Kernel/test/
}

run_vllm_install() {
  echo "************************************************"
  echo "******    Installing vLLM                 ******"
  echo "************************************************"
  echo "vllm pin: $(<"$TRITON_PROJ/scripts/vllm/vllm-pin.txt")"

  "$SCRIPTS_DIR/vllm/install-vllm.sh" $([ "$VENV" = true ] && echo "--venv")
}


# TODO: vLLM test functions do not use -n (pytest-xdist parallelism) yet.
# The existing --vllm suite (moe + attention) ran without -n before this change,
# and first-time kernel compilation on XPU can cause xdist worker timeouts.
# Add -n ${PYTEST_MAX_PROCESSES:-8} once skip lists are populated and stable.

run_vllm_tests() {
  echo "************************************************"
  echo "******    Running vLLM Triton tests       ******"
  echo "************************************************"

  run_vllm_spec_decode_tests
  run_vllm_mrv2_tests
  run_vllm_moe_tests
  run_vllm_triton_attn_tests
  run_vllm_gdn_attn_tests
  run_vllm_mamba_tests
  run_vllm_quant_tests
  run_vllm_linear_attn_tests
  run_vllm_deepgemm_tests
  run_vllm_kda_tests
  run_vllm_inductor_tests
  run_vllm_tdesc_tests
  run_vllm_lora_tests
  run_vllm_batch_invariant_tests
  run_vllm_model_ops_tests
}


run_vllm_spec_decode_tests() {
  echo "********************************************************"
  echo "******  Running vLLM Spec Decode tests           *******"
  echo "********************************************************"

  enter_vllm_test_env
  # Include test_max_len.py fully (small file, extra tests won't hurt) to keep
  # everything in a single pytest command and avoid overwriting the junit report.
  TRITON_TEST_SUITE=vllm_spec_decode \
    run_pytest_command -vvv \
      tests/v1/spec_decode/test_mtp.py \
      tests/v1/spec_decode/test_max_len.py \
      tests/v1/spec_decode/test_speculators_eagle3.py \
      tests/v1/spec_decode/test_synthetic_rejection_sampler_utils.py \
      tests/v1/spec_decode/test_rejection_sampler_utils.py \
      tests/v1/worker/test_gpu_rejection_sampler_i64.py \
      tests/v1/worker/test_gpu_rejection_sampler_chunking.py \
      tests/v1/spec_decode/test_acceptance_estimator.py \
      tests/v1/spec_decode/test_dflash_prepare_inputs.py
}


run_vllm_mrv2_tests() {
  echo "********************************************************"
  echo "******  Running vLLM MRv2 tests                  *******"
  echo "********************************************************"

  enter_vllm_test_env
  # test_hybrid_chunked_prefill.py is end-to-end (loads a model) and is the only
  # test reaching the MRv2 rope/mrope position and spec-decode bookkeeping kernels.
  # It runs its engine in-process and leaves device memory allocated, so keep it last.
  TRITON_TEST_SUITE=vllm_mrv2 \
    run_pytest_command -vvv \
      tests/v1/worker/test_gpu_model_runner.py \
      tests/v1/worker/test_gpu_input_batch_v2.py \
      tests/v1/worker/test_gpu_model_runner_v2_eplb.py \
      tests/v1/sample/test_logprobs.py \
      tests/v1/worker/test_gpu_gumbel_sample.py \
      tests/v1/worker/test_gpu_logits_processors.py \
      tests/v1/worker/test_gpu_bad_words.py \
      tests/v1/worker/test_gpu_batch_shard.py \
      tests/v1/worker/test_gpu_trace_replay.py \
      tests/v1/worker/test_gpu_thinking_budget.py \
      tests/v1/worker/test_kv_block_zeroer.py \
      tests/v1/worker/test_prompt_embeds_state.py \
      tests/v1/test_outputs.py \
      tests/models/language/pooling/test_classification.py::test_bert_model_runner_v2 \
      tests/entrypoints/openai/chat_completion/test_logprob_token_ids.py \
      tests/watermarking/test_watermarking.py \
      tests/v1/kv_connector/unit/test_nixl_connector.py \
      tests/v1/e2e/test_hybrid_chunked_prefill.py
}


run_vllm_moe_tests() {
  echo "********************************************************"
  echo "******  Running vLLM MOE tests                   *******"
  echo "********************************************************"

  enter_vllm_test_env
  # MOE Triton kernels: moe_mmk, expert_triton_kernel, batched_triton_kernel,
  # write_zeros_to_output, count_expert_num_tokens, fused_moe_kernel,
  # fused_moe_kernel_gpta_awq, _silu_mul_fp8_quant_deep_gemm, apply_expert_map,
  # _fwd_kernel_ep_scatter_1, _fwd_kernel_ep_scatter_2, _fwd_kernel_ep_gather
  TRITON_TEST_SUITE=vllm_moe \
    run_pytest_command -vvv \
      tests/kernels/moe/test_batched_moe.py \
      tests/kernels/moe/test_count_expert_num_tokens.py \
      tests/kernels/moe/test_moe.py \
      tests/kernels/moe/test_triton_moe_no_act_mul.py \
      tests/kernels/moe/test_triton_moe_ptpc_fp8.py \
      tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py \
      tests/kernels/moe/test_batched_deepgemm.py \
      tests/kernels/moe/test_gpt_oss_triton_kernels.py \
      tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py \
      tests/kernels/moe/test_block_int8.py \
      tests/kernels/moe/test_block_fp8.py \
      tests/kernels/moe/test_moe_layer.py \
      tests/kernels/moe/test_zero_expert_moe.py \
      tests/kernels/moe/test_gemma4router.py \
      tests/kernels/moe/test_routing.py
}


run_vllm_triton_attn_tests() {
  echo "********************************************************"
  echo "******  Running vLLM Triton Attention tests      *******"
  echo "********************************************************"

  enter_vllm_test_env
  # Triton attention kernels: merge_attn_states_kernel, _fwd_kernel_stage1,
  # _fwd_grouped_kernel_stage1, _fwd_kernel_stage2, kernel_unified_attention_2d,
  # kernel_unified_attention_3d, reduce_segments, reshape_and_cache_kernel_flash,
  # plus the DeepSeek-V4 sparse MLA / compressor / KV cache, DCP and DiffKV kernels.
  TRITON_TEST_SUITE=vllm_triton_attn \
    run_pytest_command -vvv \
      tests/v1/attention/test_mla_backends.py \
      tests/v1/attention/test_attention_backends.py \
      tests/kernels/attention/test_merge_attn_states.py \
      tests/kernels/attention/test_triton_decode_attention.py \
      tests/kernels/attention/test_triton_unified_attention.py \
      tests/kernels/attention/test_triton_prefill_attention.py \
      tests/kernels/attention/test_pack_unpack_triton.py \
      tests/kernels/attention/test_flashmla_sparse.py \
      tests/kernels/attention/test_xpu_mla_sparse.py \
      tests/kernels/test_compressor_kv_cache.py \
      tests/kernels/test_fused_inv_rope_fp8_quant.py \
      tests/v1/attention/test_deepseek_v4_swa_visible.py \
      tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py \
      tests/v1/attention/test_dcp_a2a_pack_mask.py \
      tests/v1/attention/test_indexer_dcp_localize.py \
      tests/distributed/test_dcp_a2a.py::TestPackedA2AKernels \
      tests/kernels/attention/test_triton_unified_attention_diffkv.py
}


run_vllm_gdn_attn_tests() {
  echo "********************************************************"
  echo "******  Running vLLM GDN Attention tests         *******"
  echo "********************************************************"

  enter_vllm_test_env
  # GDN (Gated Delta Net) attention kernels used by Qwen3-Next:
  # chunk_gated_delta_rule_fwd_kernel, chunk_fwd_kernel_o,
  # chunk_scaled_dot_kkt_fwd_kernel, chunk_local_cumsum_*_kernel,
  # fused_recurrent_gated_delta_rule_fwd_kernel, l2norm_fwd_kernel*,
  # layer_norm_fwd_kernel, solve_tril_16x16_kernel, merge_*_inverse_kernel,
  # recompute_w_u_fwd_kernel
  TRITON_TEST_SUITE=vllm_gdn_attn \
    run_pytest_command -vvv \
      tests/v1/attention/test_gdn_metadata_builder.py \
      tests/kernels/fla/test_fused_sigmoid_gating_delta_rule.py \
      tests/kernels/fla/test_fused_recurrent_packed_decode.py \
      tests/kernels/fla/test_fla_layernorm_guard.py
}


run_vllm_mamba_tests() {
  echo "********************************************************"
  echo "******  Running vLLM Mamba tests                 *******"
  echo "********************************************************"

  enter_vllm_test_env
  # Mamba kernels: _causal_conv1d_fwd_kernel, _causal_conv1d_update_kernel,
  # fused_gdn_gating_kernel, _selective_scan_update_kernel, softplus,
  # bmm_chunk_fwd_kernel, chunk_scan_fwd_kernel, chunk_cumsum_fwd_kernel,
  # _chunk_state_fwd_kernel, chunk_state_varlen_kernel, state_passing_fwd_kernel
  TRITON_TEST_SUITE=vllm_mamba \
    run_pytest_command -vvv \
      tests/kernels/mamba/test_causal_conv1d.py \
      tests/kernels/mamba/test_mamba_ssm.py \
      tests/kernels/mamba/test_mamba_ssm_ssd.py \
      tests/kernels/mamba/test_mamba_mixer2.py \
      tests/kernels/mamba/test_ssu_dispatch.py \
      tests/kernels/mamba/test_replayssm_standard_decode_mamba2.py \
      tests/v1/worker/test_mamba_utils.py \
      tests/v1/worker/test_mamba_hybrid_model_state.py
}


run_vllm_quant_tests() {
  echo "********************************************************"
  echo "******  Running vLLM Quantization tests          *******"
  echo "********************************************************"

  enter_vllm_test_env
  # Quantization Triton kernels: scaled_mm_kernel, awq_dequantize_kernel,
  # awq_gemm_kernel, round_int8, _per_token_quant_int8,
  # _per_token_group_quant_int8, _w8a8_block_int8_matmul,
  # _per_token_group_quant_fp8, _per_token_group_quant_fp8_colmajor,
  # _w8a8_block_fp8_matmul
  TRITON_TEST_SUITE=vllm_quant \
    run_pytest_command -vvv \
      tests/kernels/quantization/test_triton_scaled_mm.py \
      tests/kernels/quantization/test_awq_triton.py \
      tests/kernels/quantization/test_int8_kernel.py \
      tests/kernels/quantization/test_fp8_quant.py \
      tests/kernels/quantization/test_fp8_quant_group.py \
      tests/kernels/quantization/test_block_fp8.py \
      tests/kernels/quantization/test_per_token_group_quant.py \
      tests/kernels/quantization/test_quantized_embedding.py \
      tests/quantization/test_turboquant.py \
      tests/quantization/test_per_token_kv_cache.py \
      tests/kernels/quantization/test_nvfp4_emulation.py
}


run_vllm_linear_attn_tests() {
  echo "********************************************************"
  echo "******  Running vLLM Linear Attention tests      *******"
  echo "********************************************************"

  enter_vllm_test_env
  # Linear attention kernels (MiniMax-Text / Lightning Attention):
  # _fwd_diag_kernel, _fwd_kv_parallel, _fwd_kv_reduce,
  # _fwd_none_diag_kernel, linear_attn_decode_kernel
  TRITON_TEST_SUITE=vllm_linear_attn \
    run_pytest_command -vvv \
      tests/kernels/attention/test_lightning_attn.py
}


run_vllm_deepgemm_tests() {
  echo "********************************************************"
  echo "******  Running vLLM DeepGemm tests              *******"
  echo "********************************************************"

  enter_vllm_test_env
  # DeepGemm MOE kernels: _silu_mul_fp8_quant_deep_gemm, apply_expert_map,
  # _fwd_kernel_ep_scatter_1, _fwd_kernel_ep_scatter_2, _fwd_kernel_ep_gather
  TRITON_TEST_SUITE=vllm_deepgemm \
    run_pytest_command -vvv \
      tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py \
      tests/kernels/moe/test_batched_deepgemm.py \
      tests/kernels/moe/test_deepgemm.py
}


run_vllm_kda_tests() {
  echo "********************************************************"
  echo "******  Running vLLM KDA tests                   *******"
  echo "********************************************************"

  enter_vllm_test_env
  TRITON_TEST_SUITE=vllm_kda \
    run_pytest_command -vvv \
      tests/models/kimi_k3/test_kda.py \
      tests/models/kimi_k3/test_attn_res.py \
      tests/kernels/core/test_fused_rms_norm_gated.py
}


run_vllm_inductor_tests() {
  echo "********************************************************"
  echo "******  Running vLLM Inductor tests              *******"
  echo "********************************************************"

  cd "$TRITON_PROJ/benchmarks/triton_kernels_benchmark/vllm"
  TRITON_TEST_SUITE=vllm_inductor \
    run_pytest_command -vvv \
      test/test_wan22_torch_compile.py
}


run_vllm_tdesc_tests() {
  echo "********************************************************"
  echo "******  Running vLLM tensor descriptor tests     *******"
  echo "********************************************************"

  enter_vllm_test_env

  local VLLM_PROJ="$TRITON_PROJ/vllm"
  local PATCH_FILES=(
    "$TRITON_PROJ/benchmarks/triton_kernels_benchmark/vllm/batched_moe/batched_moe.patch"
    "$TRITON_PROJ/benchmarks/triton_kernels_benchmark/vllm/fused_moe/fused_moe.patch"
    "$TRITON_PROJ/benchmarks/triton_kernels_benchmark/vllm/unified_attention/unified_attention.patch"
  )

  local patch_file
  local applied_patches=()
  local exit_status=0

  for patch_file in "${PATCH_FILES[@]}"; do
    if git -C "$VLLM_PROJ" apply --check "$patch_file" 2>/dev/null; then
      echo "Applying tdesc patch: $patch_file."
      git -C "$VLLM_PROJ" apply "$patch_file"
      applied_patches+=("$patch_file")
    elif git -C "$VLLM_PROJ" apply --reverse --check "$patch_file" 2>/dev/null; then
      echo "Patch already applied, skipping: $patch_file."
    else
      echo "ERROR: Failed to apply tdesc patch: $patch_file" >&2
      echo "The vLLM tree may have an outdated patch or conflicting changes." >&2
      exit_status=1
      break
    fi
  done

  if [ "$exit_status" -eq 0 ]; then
    # Quantized fused_moe launches ignore VLLM_TRITON_USE_TD and take the pointer
    # path, so quantized-only tests (test_block_fp8.py, test_block_int8.py,
    # test_int8_kernel.py, test_triton_moe_ptpc_fp8.py) would only add autotuning
    # time here; they are covered by --vllm-moe and --vllm-quant.
    VLLM_TRITON_USE_TD=1 TRITON_TEST_SUITE=vllm_tdesc \
      run_pytest_command -vvv \
        tests/kernels/moe/test_batched_moe.py \
        tests/kernels/moe/test_moe.py \
        tests/kernels/moe/test_moe_layer.py \
        tests/kernels/attention/test_triton_unified_attention.py \
        || exit_status=$?
  fi

  for patch_file in "${applied_patches[@]}"; do
    echo "Reverting tdesc patch: $patch_file."
    if ! git -C "$VLLM_PROJ" apply -R "$patch_file"; then
      echo "WARNING: Failed to revert tdesc patch: $patch_file." >&2
    fi
  done

  return $exit_status
}


run_vllm_lora_tests() {
  echo "********************************************************"
  echo "******  Running vLLM LoRA tests                  *******"
  echo "********************************************************"

  enter_vllm_test_env
  # LoRA Triton kernels: _lora_shrink_kernel, _lora_expand_kernel,
  # _fused_moe_lora_one_shot_kernel, _fused_moe_lora_small_batch_kernel
  TRITON_TEST_SUITE=vllm_lora \
    run_pytest_command -vvv \
      tests/lora/test_punica_ops.py \
      tests/lora/test_fused_moe_lora_kernel.py
}


run_vllm_batch_invariant_tests() {
  echo "********************************************************"
  echo "******  Running vLLM batch-invariant tests       *******"
  echo "********************************************************"

  enter_vllm_test_env
  # Batch-invariant (VLLM_BATCH_INVARIANT) Triton kernels: _rms_norm_kernel,
  # bmm_kernel, mean_kernel
  TRITON_TEST_SUITE=vllm_batch_invariant \
    run_pytest_command -vvv \
      tests/v1/determinism/test_rms_norm_batch_invariant.py \
      tests/v1/determinism/test_matmul_batch_invariant.py \
      tests/v1/determinism/test_xpu_batch_invariant_ut.py
}


run_vllm_model_ops_tests() {
  echo "********************************************************"
  echo "******  Running vLLM model ops tests             *******"
  echo "********************************************************"

  enter_vllm_test_env
  # Model-specific Triton ops (Inkling norm/sconv, BailingMoe mrope, Dots3
  # fused embed+norm, Qwen3-VL ViT bilinear pos-embed, fused q/kv rmsnorm, packed q/k rope)
  TRITON_TEST_SUITE=vllm_model_ops \
    run_pytest_command -vvv \
      tests/models/inkling/test_mtp_input_fusion.py \
      tests/models/inkling/test_qkvr_prep.py \
      tests/models/inkling/test_sconv_metadata.py \
      tests/model_executor/test_bailing_mrope.py \
      tests/kernels/core/test_fused_embed_norm.py \
      tests/kernels/core/test_vit_bilinear_pos_embed.py \
      tests/kernels/core/test_fused_q_kv_rmsnorm.py \
      tests/kernels/core/test_apply_rotary_emb.py
}


run_triton_kernels_tests() {
  echo "***************************************************"
  echo "******    Running Triton Kernels tests      *******"
  echo "***************************************************"
  cd $TRITON_PROJ/python/triton_kernels

  # available after `capture_runtime_env` call
  gpu_file="$TRITON_TEST_REPORTS_DIR/gpu.txt"
  # BMG, LNL, ARLs, A770
  if [[ -f "$gpu_file" ]] && grep -Eq "(B580|64a0|7d6|7d5|770)" "$gpu_file"; then
    # Using any other number of processes results in an error on small GPUs due to insufficient resources.
    # FIXME: reconsider in the future
    max_procs=1
  else
    # Using any other number of processes results in an error on the PVC due to insufficient resources.
    # FIXME: reconsider in the future
    max_procs=${PYTEST_MAX_PROCESSES:-4}
  fi
  # skipping mxfp, they are part of mxfp_tests suite
  TRITON_TEST_SUITE=triton_kernels \
    run_pytest_command -vvv -n $max_procs --device xpu tests -k 'not test_mxfp'
}

test_triton() {
  if [ "$TEST_UNIT" = true ]; then
    run_unit_tests
  fi
  if [ "$TEST_CORE" = true ]; then
    run_core_tests
  fi
  if [ "$TEST_MINICORE" = true ]; then
    run_minicore_tests
  fi
  if [ "$TEST_INTEL" = true ]; then
    run_intel_tests
  fi
  if [ "$TEST_LANGUAGE" = true ]; then
    run_language_tests
  fi
  if [ "$TEST_MATMUL" = true ]; then
    run_matmul_tests
  fi
  if [ "$TEST_SCALED_DOT" = true ]; then
    run_scaled_dot_tests
  fi
  if [ "$TEST_RUNTIME" = true ]; then
    run_runtime_tests
  fi
  if [ "$TEST_DEBUG" = true ]; then
    run_debug_tests
  fi
  if [ "$TEST_WARNINGS" = true ]; then
    run_warnings_tests
  fi
  if [ "$TEST_TOOLS" = true ]; then
    run_tools_tests
  fi
  if [ "$TEST_REGRESSION" = true ]; then
    run_regression_tests
  fi
  if [ "$TEST_GLUON" == true ]; then
    run_gluon_tests
  fi
  if [ "$TEST_INTERPRETER" = true ]; then
    run_interpreter_tests
  fi
  if [ "$TEST_PROTON" == true ]; then
    run_proton_tests
  fi
  if [ "$TEST_TUTORIAL" = true ]; then
    run_tutorial_tests
  fi
  if [ "$TEST_MICRO_BENCHMARKS" = true ]; then
    run_microbench_tests
  fi
  if [ "$TEST_BENCHMARKS" = true ]; then
    run_benchmarks
  fi
  if [ "$TEST_BENCHMARK_SOFTMAX" = true ]; then
    run_benchmark_softmax
  fi
  if [ "$TEST_BENCHMARK_GEMM" = true ]; then
    run_benchmark_gemm
  fi
  if [ "$TEST_BENCHMARK_FLASH_ATTENTION" = true ]; then
    run_benchmark_flash_attention
  fi
  if [ "$TEST_BENCHMARK_FLEX_ATTENTION" = true ]; then
    run_benchmark_flex_attention
  fi
  if [ "$TEST_INSTRUMENTATION" == true ]; then
    run_instrumentation_tests
  fi
  if [ "$TEST_INDUCTOR" == true ]; then
    run_inductor_tests
  fi
  if [ "$INSTALL_SGL_KERNEL_XPU" == true ]; then
    run_sgl_kernel_xpu_install
  fi
  if [ "$INSTALL_SGLANG" == true ]; then
    run_sglang_install
  fi
  if [ "$TEST_SGLANG" == true ]; then
    run_sglang_tests
  fi
  if [ "$TEST_SGLANG_ATTENTION" == true ]; then
    run_sglang_attention_tests
  fi
  if [ "$TEST_SGLANG_QUANT" == true ]; then
    run_sglang_quant_tests
  fi
  if [ "$TEST_SGLANG_MOE" == true ]; then
    run_sglang_moe_tests
  fi
  if [ "$TEST_SGLANG_MAMBA" == true ]; then
    run_sglang_mamba_tests
  fi
  if [ "$TEST_SGLANG_GDN" == true ]; then
    run_sglang_gdn_tests
  fi
  if [ "$TEST_SGLANG_KDA" == true ]; then
    run_sglang_kda_tests
  fi
  if [ "$TEST_SGLANG_SPEC" == true ]; then
    run_sglang_spec_tests
  fi
  if [ "$TEST_SGLANG_MEMORY" == true ]; then
    run_sglang_memory_tests
  fi
  if [ "$TEST_SGLANG_DIFFUSION" == true ]; then
    run_sglang_diffusion_tests
  fi
  if [ "$TEST_SGLANG_E2E" == true ]; then
    run_sglang_e2e_tests
  fi
  if [ "$INSTALL_LIGER" == true ]; then
    run_liger_install
  fi
  if [ "$TEST_LIGER" == true ]; then
    run_liger_tests
  fi
  if [ "$INSTALL_VLLM" == true ]; then
    run_vllm_install
  fi
  if [ "$TEST_VLLM" == true ]; then
    run_vllm_tests
  fi
  if [ "$TEST_VLLM_SPEC_DECODE" == true ]; then
    run_vllm_spec_decode_tests
  fi
  if [ "$TEST_VLLM_MRV2" == true ]; then
    run_vllm_mrv2_tests
  fi
  if [ "$TEST_VLLM_MOE" == true ]; then
    run_vllm_moe_tests
  fi
  if [ "$TEST_VLLM_TRITON_ATTN" == true ]; then
    run_vllm_triton_attn_tests
  fi
  if [ "$TEST_VLLM_GDN_ATTN" == true ]; then
    run_vllm_gdn_attn_tests
  fi
  if [ "$TEST_VLLM_MAMBA" == true ]; then
    run_vllm_mamba_tests
  fi
  if [ "$TEST_VLLM_QUANT" == true ]; then
    run_vllm_quant_tests
  fi
  if [ "$TEST_VLLM_LINEAR_ATTN" == true ]; then
    run_vllm_linear_attn_tests
  fi
  if [ "$TEST_VLLM_DEEPGEMM" == true ]; then
    run_vllm_deepgemm_tests
  fi
  if [ "$TEST_VLLM_KDA" == true ]; then
    run_vllm_kda_tests
  fi
  if [ "$TEST_VLLM_INDUCTOR" == true ]; then
    run_vllm_inductor_tests
  fi
  if [ "$TEST_VLLM_TDESC" == true ]; then
    run_vllm_tdesc_tests
  fi
  if [ "$TEST_VLLM_LORA" == true ]; then
    run_vllm_lora_tests
  fi
  if [ "$TEST_VLLM_BATCH_INVARIANT" == true ]; then
    run_vllm_batch_invariant_tests
  fi
  if [ "$TEST_VLLM_MODEL_OPS" == true ]; then
    run_vllm_model_ops_tests
  fi
  if [ "$TEST_TRITON_KERNELS" == true ]; then
    run_triton_kernels_tests
  fi
}

install_deps
test_triton
exit $TRITON_TEST_EXIT_CODE
