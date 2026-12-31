#!/usr/bin/env bash

# Install Helion (https://github.com/pytorch/helion) for testing against this repository's Triton.
#
# Clones Helion into $HELION_DIR (default: ./helion at the project root), checks out the pinned
# commit (helion-pin.txt, or $HELION_PIN) and installs it in editable mode with its [dev] extra.
# Helion depends on neither torch nor triton, so the installed Triton must survive the install;
# the script checks that it does.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPTS_DIR="$ROOT/scripts"
HELION_SCRIPTS_DIR="$SCRIPTS_DIR/helion"
HELION_DIR="${HELION_DIR:-$ROOT/helion}"
HELION_REPO_URL="https://github.com/pytorch/helion"

use_venv=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)
      use_venv=true
      shift
      ;;
    --help)
      cat <<EOF
Usage: $0 [options]

Helion is cloned into \$HELION_DIR, checked out at the pinned commit and installed in editable
mode with its [dev] extra. The installed Triton is kept and checked to be unchanged.

Options:
  --venv     Activate Python virtual environment from .venv/ before installation.
  --help     Show this help message and exit.

Environment variables:
  HELION_PIN  Helion commit hash or tag to install (default: contents of helion-pin.txt).
  HELION_DIR  Helion checkout directory (default: $ROOT/helion).
EOF
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1." >&2
      exit 1
      ;;
  esac
done

if [[ "$use_venv" == true ]]; then
  echo "**** --venv specified: activating virtual environment from .venv. ****"
  if [[ ! -f "$ROOT/.venv/bin/activate" ]]; then
    echo "ERROR: --venv specified, but $ROOT/.venv/bin/activate does not exist." >&2
    exit 1
  fi
  source "$ROOT/.venv/bin/activate"
fi

# Provides the `pip` wrapper (pip or `uv pip`).
source "$SCRIPTS_DIR/pip-utils.sh"

# Use HELION_PIN environment variable if set, otherwise read from file.
if [[ -z "${HELION_PIN:-}" ]]; then
  HELION_PIN="$(<"$HELION_SCRIPTS_DIR/helion-pin.txt")"
fi

echo "**** Helion pin: $HELION_PIN ****"
echo "**** Helion directory: $HELION_DIR ****"

cd "$ROOT"

triton_file() {
  python -c 'import triton; print(triton.__file__)'
}

triton_version() {
  pip show triton 2>/dev/null | awk '/^Version:/ { print $2 }'
}

# True when $HELION_DIR is itself a git work tree. Without this check a leftover $HELION_DIR
# without its own .git makes git walk up and resolve to *this* repository, so the forced
# checkout below would operate on the Triton checkout instead of on Helion.
is_helion_repo() {
  local top dir
  top="$(git -C "$HELION_DIR" rev-parse --show-toplevel 2>/dev/null)" || return 1
  dir="$(cd "$HELION_DIR" && pwd -P)" || return 1
  [[ "$top" == "$dir" ]]
}

############################################################################
# Check the Python environment, then record the installed Triton, to check that installing
# Helion keeps it

echo "**** Python: $(command -v python) ($(python --version 2>&1)) ****"

# Helion's pyproject.toml: requires-python = ">=3.10".
if ! python -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo "ERROR: Helion needs Python >= 3.10." >&2
  echo "ERROR: activate the Python environment with this repository's Triton and an XPU PyTorch." >&2
  exit 1
fi

for module in torch triton; do
  if ! python -c "import $module" 2>/dev/null; then
    echo "ERROR: cannot import $module with $(command -v python)." >&2
    echo "ERROR: activate the Python environment with this repository's Triton and an XPU PyTorch." >&2
    if [[ "${VIRTUAL_ENV:-}" != "$ROOT/.venv" && -f "$ROOT/.venv/bin/activate" ]]; then
      echo "ERROR: (or pass --venv to use $ROOT/.venv)" >&2
    fi
    echo "ERROR: run 'python -c \"import $module\"' for details." >&2
    exit 1
  fi
done

triton_file_before="$(triton_file)"
triton_version_before="$(triton_version)"
echo "**** Triton before installing Helion: $triton_version_before ($triton_file_before) ****"

############################################################################
# Clone and checkout the pinned commit

if [[ ! -e "$HELION_DIR" ]]; then
  git clone "$HELION_REPO_URL" "$HELION_DIR"
elif ! is_helion_repo; then
  echo "ERROR: $HELION_DIR exists but is not a git repository, refusing to modify it." >&2
  echo "ERROR: remove it, or set HELION_DIR to another path." >&2
  exit 1
else
  echo "**** Reusing existing Helion clone at $HELION_DIR ****"
fi

# Fetch tags too: the pin may have been overridden with a newer commit or tag.
if ! git -C "$HELION_DIR" fetch --tags origin; then
  echo "WARNING: git fetch failed, checking out $HELION_PIN from the existing clone." >&2
fi

if ! git -C "$HELION_DIR" checkout --force --detach "$HELION_PIN"; then
  echo "ERROR: cannot check out Helion pin '$HELION_PIN' in $HELION_DIR." >&2
  echo "ERROR: the pin must be a tag, or a commit reachable from a fetched branch or tag." >&2
  exit 1
fi

############################################################################
# Install

# Helion builds with hatchling + hatch-vcs, which needs a version without git metadata;
# upstream CI sets the same value.
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 pip install -e "${HELION_DIR}[dev]"

############################################################################
# Post-install checks

triton_file_after="$(triton_file)"
triton_version_after="$(triton_version)"
if [[ "$triton_file_after" != "$triton_file_before" || "$triton_version_after" != "$triton_version_before" ]]; then
  echo "ERROR: installing Helion changed the installed Triton:" >&2
  echo "ERROR:   before: $triton_version_before ($triton_file_before)" >&2
  echo "ERROR:   after:  $triton_version_after ($triton_file_after)" >&2
  exit 1
fi

for package in pytorch-triton-xpu triton-xpu; do
  if pip show "$package" >/dev/null 2>&1; then
    echo "ERROR: $package is installed and would shadow this repository's Triton." >&2
    exit 1
  fi
done

if ! python -c 'import helion'; then
  echo "ERROR: Helion was installed but 'import helion' fails." >&2
  exit 1
fi

############################################################################
# Summary

echo "**** Helion installed successfully ****"
echo "Helion commit: $(git -C "$HELION_DIR" rev-parse HEAD)"
python -c 'import helion, triton, torch
print(f"Helion: {helion.__file__}")
print(f"Triton: {triton.__version__} ({triton.__file__})")
print(f"PyTorch: {torch.__version__}")'

# Triton's XPU runtime compiles a Python extension at run time, which needs the Python headers.
python_headers="$(python -c 'import sysconfig, os; print(os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")))')"
echo "Python headers (Python.h) found: $python_headers"
if [[ "$python_headers" != True ]]; then
  echo "WARNING: Python.h not found, Triton's XPU runtime may fail to build its extension." >&2
fi

echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-<unset>}"
