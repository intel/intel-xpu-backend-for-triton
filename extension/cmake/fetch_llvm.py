#!/usr/bin/env python3
"""Download (once) and unpack the LLVM build core was compiled against; print its root.

The archive, its name and its checksum come from cmake/llvm-info.json, the repository's, which is the supported
core's (scripts/sources.py check checks it); the location is core's (python/build_helpers.py).
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://oaitriton.blob.core.windows.net/public/llvm-builds/{name}"


def system_suffix():
    if sys.platform == "win32":
        return "windows-x64"
    if sys.platform == "darwin":
        return "macos-" + ("arm64" if platform.machine() == "arm64" else "x64")
    arch = "arm64" if platform.machine() in ("aarch64", "arm64") else "x64"
    # core's choice: almalinux builds for manylinux (glibc 2.28) hosts, ubuntu ones otherwise
    distro = Path("/etc/os-release").read_text() if Path("/etc/os-release").exists() else ""
    return f"almalinux-{arch}" if ("almalinux" in distro or 'ID="rhel"' in distro or "centos" in distro) \
        else f"ubuntu-{arch}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", required=True)
    ap.add_argument("--suffix", default=os.environ.get("TRITON_INTEL_LLVM_SUFFIX") or None)
    ap.add_argument("--cache", default=os.environ.get("TRITON_INTEL_LLVM_CACHE", str(Path.home() / ".triton" / "llvm")))
    a = ap.parse_args()
    info = json.loads(Path(a.info).read_text())
    suffix = a.suffix or system_suffix()
    name = f"llvm-{info['llvm_hash'][:8]}-{suffix}-{info['build_number']}"
    root = Path(a.cache) / name
    if not (root / "lib" / "cmake" / "mlir").is_dir():
        root.parent.mkdir(parents=True, exist_ok=True)
        archive = root.parent / f"{name}.tar.gz"
        expected = info["sha256sum"][suffix]
        for attempt in range(3):
            if not archive.exists():
                part = archive.with_suffix(".part")
                urllib.request.urlretrieve(URL.format(name=f"{name}.tar.gz"), part)
                part.rename(archive)
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            if digest == expected:
                break
            print(f"{archive}: sha256 {digest} != {expected}, downloading again", file=sys.stderr)
            archive.unlink()
        else:
            raise SystemExit(f"{archive}: no download with sha256 {expected}")
        with tarfile.open(archive) as t:
            t.extractall(root.parent)
    print(root)


if __name__ == "__main__":
    main()
