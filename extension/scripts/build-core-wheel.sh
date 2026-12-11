#!/bin/bash
# Build the core wheel the extension supports: upstream Triton at the repository's upstream base (its last upstream
# merge, scripts/sources.py pin), unmodified, with the settings of upstream's wheels (.github/workflows/wheels.yml:
# TRITON_EXT_ENABLED=ON, clang + lld; the cp312 wheel is abi3), inside quay.io/pypa/manylinux_2_28_x86_64.
#
# usage (inside the container, the repository mounted): extension/scripts/build-core-wheel.sh <output dir>
#        [python tag, default cp311]
# The sources come from the commit's objects in this repository (a full clone; the fork merges upstream),
# never from the working tree, whose core files carry the fork's changes.
set -euxo pipefail
out=$(realpath -m "$1"); py=${2:-cp311}
ext=$(cd "$(dirname "$0")/.." && pwd)
repo=$(cd "$ext/.." && pwd)
commit=$(python3 "$ext/scripts/sources.py" pin)
command -v clang >/dev/null || dnf install -y clang lld
src=$(mktemp -d)
git -C "$repo" cat-file -e "$commit^{commit}" 2>/dev/null ||
  git -C "$repo" fetch --depth=1 --no-tags https://github.com/triton-lang/triton.git "$commit"
git -C "$repo" archive "$commit" | tar -x -C "$src"
PY=/opt/python/${py}-${py}/bin/python
V=${VENV:-/tmp/venv-core-$py}
[ -x "$V/bin/python" ] || $PY -m venv "$V"
"$V/bin/pip" install -q -U pip "setuptools>=70.2.0" wheel "cmake>=3.20,<4.0" "ninja>=1.11.1,!=1.13.0" "nanobind==2.10.2" auditwheel
export PATH="$V/bin:$PATH"  # setup.py runs cmake and ninja from PATH
# git archive has no .git, so setup.py cannot add "+git<hash>" itself; the same suffix as a checkout's
export TRITON_BUILD_WITH_CLANG_LLD=1 TRITON_EXT_ENABLED=1 TRITON_WHEEL_VERSION_SUFFIX="+git${commit:0:8}"
if [ "$py" = cp312 ]; then export TRITON_STABLE_ABI=ON; fi  # as wheels.yml: one abi3 wheel for Python 3.12+
raw=$(mktemp -d)
(cd "$src" && "$V/bin/pip" wheel -v --no-build-isolation --no-deps -w "$raw" .)
mkdir -p "$out"
"$V/bin/auditwheel" repair -w "$out" "$raw"/triton-*.whl
echo "core ${commit:0:12}: $(ls "$out"/triton-*.whl)"
