"""Re-save a legacy (pre-1.6, non-zip) torch file in the zip format.

torchbench's maml_omniglot / functorch_maml_omniglot load ``batch.pt`` with
``torch.load(..., weights_only=True)``. PyTorch rejects that for legacy files
(pytorch/pytorch#204437), while torchbench's data bucket still serves one.
torch-xpu-ops tracks the same failure in intel/torch-xpu-ops#6527.

Notes:
- Run it after pinning numpy: the model's safe-globals list names the modules of
  the installed numpy (``numpy.core.*`` on 1.x), so a re-save under a different
  numpy major version would pickle names the model then rejects.
- Run it outside the PyTorch source checkout, or ``import torch`` picks up the
  source tree instead of the installed package.
- It is a no-op for files that are already zip archives, so it can be dropped
  once torchbench ships a re-saved file.

Usage: resave_legacy_torch_file.py <file> [<file> ...]
"""

import os
import sys
import zipfile

import torch


def main(paths):
    for path in paths:
        if not os.path.exists(path):
            print(f"{path}: not found, skipping")
        elif zipfile.is_zipfile(path):
            print(f"{path}: already in zip format, skipping")
        else:
            # The file comes from torchbench's own data bucket.
            torch.save(torch.load(path, weights_only=False), path)
            print(f"{path}: re-saved in zip format")


if __name__ == "__main__":
    main(sys.argv[1:])
