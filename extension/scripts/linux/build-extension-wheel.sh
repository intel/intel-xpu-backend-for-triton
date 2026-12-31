#!/bin/bash
# Build the triton-intel wheel against the core installed in the build environment, with the toolchain of core's
# official wheels (clang + lld, .github/workflows/wheels.yml).
set -euo pipefail
usage="usage: ${0##*/} [--install] [--out DIR] [CORE_WHEEL]   Linux host: the active python3
       ${0##*/} CORE_WHEEL DIR [PY_TAG]                manylinux_2_28 container (default PY_TAG cp311)
Builds triton-intel with clang and lld against the environment's triton (CORE_WHEEL: install that core first).
  --install  install the wheel into the active environment (pip --no-deps --force-reinstall)
  --out DIR  keep the wheel in DIR
BUILD_DIR=<dir> keeps an incremental build tree."
die() { echo "${0##*/}: $*" >&2; exit 1; }
install=; out=; pos=()
while [ $# -gt 0 ]; do
  case $1 in
    -h | --help) echo "$usage"; exit 0 ;;
    --install) install=1 ;;
    --out) [ $# -gt 1 ] || die "--out needs a directory"; out=$2; shift ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) pos+=("$1") ;;
  esac
  shift
done
[ -z "$out" ] || [ ${#pos[@]} -le 1 ] || die "pass the output directory once: --out DIR or DIR (see --help)"
core_wheel=${pos[0]:-}; out=${out:-${pos[1]:-}}; py=${pos[2]:-cp311}
[[ -z $core_wheel || $core_wheel == *.whl ]] || die "CORE_WHEEL must be a core .whl, not $core_wheel (see --help)"

if [ -d /opt/python ]; then  # manylinux: a build venv of one of the image's Pythons, clang from dnf, auditwheel
  [ -z "$install" ] || die "--install is for a Linux host (see --help)"
  [ -n "$core_wheel" ] && [ -n "$out" ] || die "pass CORE_WHEEL and the output directory DIR (see --help)"
  V=${VENV:-/tmp/venv-build-$py}
  [ -x "$V/bin/python" ] || "/opt/python/$py-$py/bin/python" -m venv "$V"
  PY=$V/bin/python
  command -v clang >/dev/null || dnf install -y clang lld
  "$PY" -m pip install -q -U pip auditwheel
else  # Linux host: the active environment
  [ ${#pos[@]} -le 2 ] || die "PY_TAG selects a Python of the manylinux image: on a host, activate an environment"
  [ -n "$install$out" ] || die "pass --install and/or --out DIR (see --help)"
  PY=$(command -v python3) || die "no python3 on PATH"
  for tool in clang clang++ ld.lld; do
    command -v $tool >/dev/null || die "$tool not found: install clang and lld (core's wheels are built with them)"
  done
fi
core_wheel=${core_wheel:+$(realpath -e "$core_wheel")}
out=${out:+$(realpath -m "$out")}
build_dir=${BUILD_DIR:+$(realpath -m "$BUILD_DIR")}
cd "$(dirname "$0")/../.."   # extension/

[ -z "$core_wheel" ] || "$PY" -m pip install -q --no-deps --force-reinstall "$core_wheel"
"$PY" -c 'import importlib.metadata as m; m.distribution("triton")' 2>/dev/null ||
  die "no triton installed: run build-core-wheel.sh --install first, or pass CORE_WHEEL (see --help)"

set -x
"$PY" -m pip install -q "scikit-build-core>=0.10" "nanobind==2.10.2" "cmake>=3.24,<4" ninja
# an abi3 core (TRITON_STABLE_ABI, upstream's cp312 wheel) needs an abi3 wheel (cmake/TritonIntelModule.cmake)
py_api=$("$PY" -c '
import importlib.metadata as m, re
t = re.search(r"^Tag: (?:cp3(\d+))?\S*-abi3-", m.distribution("triton").read_text("WHEEL") or "", re.M)
print(f"cp3{int(t.group(1) or 12)}" if t else "")')
export PATH="$(dirname "$PY"):$PATH"  # cmake and ninja from the build environment
export CC=clang CXX=clang++
args=(-Ccmake.define.CMAKE_LINKER_TYPE=LLD)
[ -z "$build_dir" ] || args+=("-Cbuild-dir=$build_dir")
[ -z "$py_api" ] || args+=("-Cwheel.py-api=$py_api")
raw=$(mktemp -d)
trap 'rm -rf "$raw"' EXIT
"$PY" -m pip wheel -v --no-build-isolation --no-deps -w "$raw" "${args[@]}" .
whl=$(echo "$raw"/triton_intel-*.whl)
if [ -d /opt/python ]; then
  mkdir -p "$out"
  # core's libraries come from the core wheel at run time: never bundle them
  "$V/bin/auditwheel" repair --exclude 'libtriton*.so' --exclude 'libproton*.so' --exclude 'libpython*' \
    -w "$out" "$whl"
  ls -la "$out"
else
  [ -z "$out" ] || { mkdir -p "$out"; cp "$whl" "$out/"; }
  if [ -n "$install" ]; then
    # --no-deps keeps the installed core: add the other runtime dependency (pyproject.toml) separately
    "$PY" -m pip install --no-deps --force-reinstall "$whl"
    "$PY" -m pip install -q pyelftools
  fi
fi
