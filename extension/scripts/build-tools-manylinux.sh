#!/bin/bash
# Build the lit-test drivers (tools/: triton-intel-opt, triton-intel-llvm-opt, triton-intel-translate) inside
# the image the wheel is built in (build-wheel-manylinux.sh), against the core wheel installed in that build venv,
# with the build type of core and of the wheel (asserts on: the backend also has LLVM statistics then).
#
# usage (inside the container, extension/ as cwd): build-tools-manylinux.sh <build dir> <libpython.so>
# Run the tests afterwards where that libpython is installed: lit <build dir>/lit
set -euxo pipefail
build=$1; libpython=$2
V=${VENV:-/tmp/venv-build-cp311}
export PATH=$V/bin:$PATH  # cmake, ninja and lit from the build venv
command -v clang >/dev/null || dnf install -y clang lld
"$V/bin/pip" install -q lit
export CC=clang CXX=clang++
# triton-intel-opt registers the Proton dialect from libtriton; the profiler library is not needed for lit.
"$V/bin/cmake" -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=TritonRelBuildWithAsserts -DCMAKE_LINKER_TYPE=LLD \
  -DTRITON_INTEL_BUILD_TOOLS=ON -DTRITON_INTEL_BUILD_PROTON=OFF -DPython3_EXECUTABLE="$V/bin/python" \
  -DTRITON_INTEL_TOOLS_LIBPYTHON="$libpython"
"$V/bin/cmake" --build "$build" --target triton-intel-opt triton-intel-llvm-opt triton-intel-translate
