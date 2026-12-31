# Helion XPU tests

Scripts for installing and testing [Helion](https://github.com/pytorch/helion) on Intel XPU as part of the Triton CI.

## Scripts

- `helion-pin.txt` - upstream commit, Helion `v1.6.3`. A full SHA, not a tag, so the pin cannot
  move.
- `install-helion.sh` - clones Helion into `$HELION_DIR` (default: `./helion` at the project
  root), checks out the pin and installs it in editable mode. Helion needs torch and Triton at
  run time, but its package metadata doesn't list them, so `pip install` neither installs nor
  replaces them and nothing has to be stripped from its requirements (unlike vLLM and SGLang).
  They must therefore already be installed: an XPU PyTorch and this repository's Triton. The
  script checks this before installing (Python >= 3.10, `import torch`, `import triton`). After
  the install it checks that:
  - the installed Triton is unchanged (same `triton.__file__` and version);
  - `pytorch-triton-xpu` and `triton-xpu` are not installed;
  - `import helion` works.

  It reuses an existing clone, and refuses to touch a `$HELION_DIR` that is not a git
  repository.

## Usage

```bash
# run in the Python environment that has an XPU PyTorch and this repository's Triton
scripts/helion/install-helion.sh

# activate .venv first
scripts/helion/install-helion.sh --venv

# another commit or tag, or another checkout directory
HELION_PIN=v1.6.3 HELION_DIR=/path/to/helion scripts/helion/install-helion.sh
```
