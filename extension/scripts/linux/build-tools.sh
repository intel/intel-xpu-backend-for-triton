#!/bin/bash
# Build the lit-test drivers (tools/: triton-intel-opt, triton-intel-llvm-opt, triton-intel-translate) in the
# environment the wheel is built in (build-extension-wheel.sh), against the core installed there, with the build
# type of core and of the wheel (asserts on: the backend also has LLVM statistics then).
set -euo pipefail
usage="usage: ${0##*/} BUILD_DIR [LIBPYTHON]   Linux host: the active python3
       ${0##*/} BUILD_DIR LIBPYTHON     manylinux_2_28 container: the build venv \$VENV (/tmp/venv-build-cp311)
Builds the lit-test drivers into BUILD_DIR. They link LIBPYTHON, by default the host Python's shared libpython
(libtriton leaves the Python C API to its process): run lit BUILD_DIR/lit where that libpython is installed."
die() { echo "${0##*/}: $*" >&2; exit 1; }
case ${1:-} in
  -h | --help) echo "$usage"; exit 0 ;;
  "") die "pass BUILD_DIR (see --help)" ;;
  -*) die "unknown option $1 (see --help)" ;;
esac
[ $# -le 2 ] || die "too many arguments (see --help)"
build=$1; libpython=${2:-}
EXT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"

if [ -d /opt/python ]; then  # manylinux: the build venv of build-extension-wheel.sh, clang from dnf
  PY=${VENV:-/tmp/venv-build-cp311}/bin/python
  [ -x "$PY" ] || die "no build venv at ${PY%/bin/python}: run build-extension-wheel.sh first, or set VENV"
  command -v clang >/dev/null || dnf install -y clang lld
else  # Linux host: the active environment
  PY=$(command -v python3) || die "no python3 on PATH"
  for tool in clang clang++ ld.lld; do
    command -v $tool >/dev/null || die "$tool not found: install clang and lld (core's wheels are built with them)"
  done
fi
if [ -z "$libpython" ]; then
  libpython=$("$PY" -c 'import os, sysconfig as s
p = os.path.join(s.get_config_var("LIBDIR") or "", s.get_config_var("INSTSONAME") or "")
print(p if ".so" in os.path.basename(p) and os.path.isfile(p) else "")')
  [ -n "$libpython" ] || die "$PY has no shared libpython: pass LIBPYTHON (see --help)"
fi

set -x
"$PY" -c 'import lit' 2>/dev/null || "$PY" -m pip install -q lit
export PATH="$(dirname "$PY"):$PATH"  # cmake, ninja and lit from the build environment
export CC=clang CXX=clang++
# triton-intel-opt registers the Proton dialect from libtriton; the profiler library is not needed for lit.
cmake -S "$EXT_DIR" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=TritonRelBuildWithAsserts -DCMAKE_LINKER_TYPE=LLD \
  -DTRITON_INTEL_BUILD_TOOLS=ON -DTRITON_INTEL_BUILD_PROTON=OFF -DPython3_EXECUTABLE="$PY" \
  -DTRITON_INTEL_TOOLS_LIBPYTHON="$libpython"
cmake --build "$build" --target triton-intel-opt triton-intel-llvm-opt triton-intel-translate
