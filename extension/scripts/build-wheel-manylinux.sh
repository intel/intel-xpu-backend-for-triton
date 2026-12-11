#!/bin/bash
# Build the triton-intel wheel inside quay.io/pypa/manylinux_2_28_x86_64, with the toolchain core's official
# wheels use (clang + lld from the image's dnf, wheels.yml), against a given core wheel.
#
# usage (inside the container, the repository mounted): extension/scripts/build-wheel-manylinux.sh <core wheel>
#        <output dir> [python tag, default cp311]
# Set BUILD_DIR to keep an incremental build tree.
set -euxo pipefail
core_wheel=$(realpath "$1"); out=$(realpath -m "$2"); py=${3:-cp311}
cd "$(dirname "$0")/.."   # extension/
command -v clang >/dev/null || dnf install -y clang lld
PY=/opt/python/${py}-${py}/bin/python
V=${VENV:-/tmp/venv-build-$py}
[ -x "$V/bin/python" ] || $PY -m venv "$V"
"$V/bin/pip" install -q -U pip "scikit-build-core>=0.10" "nanobind==2.10.2" "cmake>=3.24,<4" ninja auditwheel
"$V/bin/pip" install -q --no-deps --force-reinstall "$core_wheel"
export PATH="$V/bin:$PATH"
export CC=clang CXX=clang++ CMAKE_LINKER_TYPE=LLD
args=()
[ -n "${BUILD_DIR:-}" ] && args+=("-Cbuild-dir=$BUILD_DIR")
raw=$(mktemp -d)
"$V/bin/pip" wheel -v --no-build-isolation --no-deps -w "$raw" "${args[@]}" .
mkdir -p "$out"
# core's libraries come from the core wheel at run time: never bundle them
"$V/bin/auditwheel" repair --exclude 'libtriton*.so' --exclude 'libproton*.so' --exclude 'libpython*' \
  -w "$out" "$raw"/triton_intel-*.whl
ls -la "$out"
