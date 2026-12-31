#!/bin/bash
# Build the core wheel the extension supports: upstream Triton at the repository's upstream base (its last upstream
# merge, scripts/sources.py pin), unmodified, with the settings of upstream's wheels (.github/workflows/wheels.yml:
# TRITON_EXT_ENABLED=ON, clang + lld, one abi3 wheel for Python 3.12+).
# The sources come from the commit's objects in this repository (a full clone, the fork merges upstream),
# never from the working tree, whose core files carry the fork's changes.
set -euo pipefail
usage="usage: ${0##*/} [--install] [--out DIR]   Linux host: the active python3
       ${0##*/} DIR [PY_TAG]              manylinux_2_28 container (default PY_TAG cp311)
Builds upstream Triton at scripts/sources.py pin as upstream's wheels are built (clang, lld, abi3 on 3.12+).
  --install  install the wheel into the active environment (pip --no-deps --force-reinstall)
  --out DIR  keep the wheel in DIR"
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
[ -z "$out" ] || [ ${#pos[@]} -eq 0 ] || die "pass the output directory once: --out DIR or DIR (see --help)"
out=${out:-${pos[0]:-}}; py=${pos[1]:-cp311}
ext=$(cd "$(dirname "$0")/../.." && pwd)
repo=$(dirname "$ext")

if [ -d /opt/python ]; then  # manylinux: a build venv of one of the image's Pythons, clang from dnf, auditwheel
  [ -z "$install" ] || die "--install is for a Linux host (see --help)"
  [ -n "$out" ] || die "pass the output directory DIR (see --help)"
  V=${VENV:-/tmp/venv-core-$py}
  [ -x "$V/bin/python" ] || "/opt/python/$py-$py/bin/python" -m venv "$V"
  PY=$V/bin/python
  command -v clang >/dev/null || dnf install -y clang lld
  "$PY" -m pip install -q -U pip auditwheel
else  # Linux host: the active environment
  [ ${#pos[@]} -le 1 ] || die "PY_TAG selects a Python of the manylinux image: on a host, activate an environment"
  [ -n "$install$out" ] || die "pass --install and/or --out DIR (see --help)"
  PY=$(command -v python3) || die "no python3 on PATH"
  for tool in clang clang++ ld.lld; do
    command -v $tool >/dev/null || die "$tool not found: install clang and lld (core's wheels are built with them)"
  done
fi
out=${out:+$(realpath -m "$out")}

set -x
commit=$(python3 "$ext/scripts/sources.py" pin)
src=$(mktemp -d); raw=$(mktemp -d)
trap 'rm -rf "$src" "$raw"' EXIT
git -C "$repo" cat-file -e "$commit^{commit}" 2>/dev/null ||
  git -C "$repo" fetch --depth=1 --no-tags https://github.com/triton-lang/triton.git "$commit"
git -C "$repo" archive "$commit" | tar -x -C "$src"
"$PY" -m pip install -q "setuptools>=70.2.0" wheel "cmake>=3.20,<4.0" "ninja>=1.11.1,!=1.13.0" "nanobind==2.10.2"
export PATH="$(dirname "$PY"):$PATH"  # setup.py runs cmake and ninja from PATH
# git archive has no .git, so setup.py cannot add "+git<hash>" itself; the same suffix as a checkout's
export TRITON_BUILD_WITH_CLANG_LLD=1 TRITON_EXT_ENABLED=1 TRITON_WHEEL_VERSION_SUFFIX="+git${commit:0:8}"
# as wheels.yml: one abi3 wheel for Python 3.12+ (free-threaded Pythons cannot load abi3 wheels)
if "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 12) or "t" in sys.abiflags)'; then
  export TRITON_STABLE_ABI=ON
fi
(cd "$src" && "$PY" -m pip wheel -v --no-build-isolation --no-deps -w "$raw" .)
whl=$(echo "$raw"/triton-*.whl)
if [ -d /opt/python ]; then
  mkdir -p "$out"
  "$V/bin/auditwheel" repair -w "$out" "$whl"
  echo "core ${commit:0:12}: $(ls "$out"/triton-*.whl)"
else
  [ -z "$out" ] || { mkdir -p "$out"; cp "$whl" "$out/"; }
  [ -z "$install" ] || "$PY" -m pip install --no-deps --force-reinstall "$whl"
fi
