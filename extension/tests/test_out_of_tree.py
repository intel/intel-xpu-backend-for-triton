"""Behaviour of the extension that the repository's test suites do not exercise: kernel overrides with SPIR-V, the
TRITON_STORE_BINARY_ONLY gap, and `import triton` when the native library cannot be loaded."""
import os
import subprocess
import sys
import textwrap

import pytest

KERNEL = textwrap.dedent('''
    import torch, triton, triton.language as tl

    @triton.jit
    def add(x, y, out, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(out + offs, tl.load(x + offs, mask=m) + tl.load(y + offs, mask=m), mask=m)

    def run():
        n = 4096
        x, y = torch.rand(n, device="xpu"), torch.rand(n, device="xpu")
        out = torch.empty_like(x)
        add[(n // 1024, )](x, y, out, n, BLOCK=1024)
        torch.testing.assert_close(out, x + y)
''')


def _run(tmp_path, code, script_name=None, **env):
    script = tmp_path / (script_name or f"child_{len(list(tmp_path.iterdir()))}.py")
    script.write_text(code)
    e = dict(os.environ, TRITON_CACHE_DIR=str(tmp_path / "cache"))
    e.update(env)
    return subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=e, timeout=600)


def test_kernel_override_with_spirv(tmp_path):
    # TRITON_KERNEL_OVERRIDE with the dumped files, the .spv included (core's parse() reads only cubin/hsaco as
    # binary; bridge e20 adds spv/zebin)
    dump = tmp_path / "dump"
    # one script for both runs: the dump and override directories are keyed by the kernel's source hash, which
    # includes the file the kernel is defined in
    r = _run(tmp_path, KERNEL + "run()\n", "kernel.py", TRITON_KERNEL_DUMP="1", TRITON_DUMP_DIR=str(dump),
             TRITON_ALWAYS_COMPILE="1")
    assert r.returncode == 0, r.stderr[-2000:]
    assert list(dump.rglob("*.spv"))
    r = _run(tmp_path, KERNEL + "run()\n", "kernel.py", TRITON_KERNEL_OVERRIDE="1", TRITON_OVERRIDE_DIR=str(dump),
             TRITON_ALWAYS_COMPILE="1", TRITON_CACHE_DIR=str(tmp_path / "cache2"))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "add.spv" in r.stdout


def test_store_binary_only_reports_the_gap(tmp_path):
    import triton_intel
    if triton_intel.bridges()["e20"] == "core":
        pytest.skip("core stores the backend's binary artifacts itself")
    r = _run(tmp_path, KERNEL + "run()\n", TRITON_STORE_BINARY_ONLY="1")
    assert r.returncode != 0
    assert "TRITON_STORE_BINARY_ONLY=1 is not supported" in r.stderr


@pytest.mark.parametrize("first", ["triton", "triton_intel", "torch"])
def test_import_order(tmp_path, first):
    # core imports the backend inside `import triton`; importing the package first imports triton from inside it
    r = _run(
        tmp_path, f"import {first}\nimport triton, triton_intel\nfrom triton.runtime import driver\n"
        "print('ACTIVE', type(driver.active).__module__, triton_intel.NATIVE_ERROR)\n")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "ACTIVE triton_intel.backend.driver None" in r.stdout


def test_native_library_failure_does_not_break_import_triton(tmp_path):
    # core imports every installed backend inside `import triton`; a broken extension must disable itself
    block = textwrap.dedent('''
        import importlib.abc, sys
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "triton_intel._C_intel":
                    raise ImportError("simulated")
        sys.meta_path.insert(0, Block())
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import triton
        from triton.backends import backends
        import triton_intel
        print("NATIVE_ERROR", triton_intel.NATIVE_ERROR)
        print("WARNED", any("XPU backend is disabled" in str(w.message) for w in caught))
        print("ACTIVE", backends["intel"].driver.is_active())
        import triton.experimental.gluon.language as ttgl  # core's modules still import
        import triton.language.extra
        print("GLUON_OK")
    ''')
    r = _run(tmp_path, block)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "NATIVE_ERROR ImportError: simulated" in r.stdout
    assert "WARNED True" in r.stdout
    assert "ACTIVE False" in r.stdout
    assert "GLUON_OK" in r.stdout


FAKE_IN_TREE_COMPILER = '''
from triton.backends.compiler import BaseBackend


class InTreeBackend(BaseBackend):

    @staticmethod
    def supports_target(target):
        return target.backend == "xpu"

    def hash(self):
        return "in-tree"

    def parse_options(self, options):
        return options

    def add_stages(self, stages, options, language):
        pass

    def load_dialects(self, context):
        pass

    def get_module_map(self):
        return {}
'''

FAKE_IN_TREE_DRIVER = '''
from triton.backends.driver import DriverBase


class InTreeDriver(DriverBase):

    @classmethod
    def is_active(cls):
        return True

    def map_python_to_cpp_type(self, ty):
        return ty

    def get_current_target(self):
        return None

    def get_active_torch_device(self):
        return None

    def get_benchmarker(self):
        return None
'''


def test_a_core_with_the_backend_inside_keeps_it(tmp_path):
    # A triton that already contains an `intel` backend (this repository's own wheel) next to triton-intel: core
    # keeps one of the two `intel` entry points, so triton-intel serves the in-tree backend and changes nothing.
    # The installed core is mirrored with symlinks and given a minimal in-tree `intel` backend.
    import triton
    real = os.path.dirname(triton.__file__)
    site = tmp_path / "site"
    mirror = site / "triton"
    mirror.mkdir(parents=True)
    for entry in os.listdir(real):
        if entry != "backends":
            (mirror / entry).symlink_to(os.path.join(real, entry))
    (mirror / "backends").mkdir()
    for entry in os.listdir(os.path.join(real, "backends")):
        (mirror / "backends" / entry).symlink_to(os.path.join(real, "backends", entry))
    intel = mirror / "backends" / "intel"
    intel.mkdir()
    (intel / "__init__.py").write_text("")
    (intel / "compiler.py").write_text(FAKE_IN_TREE_COMPILER)
    (intel / "driver.py").write_text(FAKE_IN_TREE_DRIVER)
    code = textwrap.dedent('''
        import importlib.util, warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            import triton
            from triton.backends import backends
            import triton_intel
        print("BACKEND", backends["intel"].compiler.__module__, backends["intel"].driver.__name__)
        print("WARNED", any("already contains the Intel XPU backend" in str(x.message) for x in w))
        print("BRIDGES", sorted(set(triton_intel.bridges().values())))
        print("COMPAT", importlib.util.find_spec("triton.language.extra.intel"))
    ''')
    r = _run(tmp_path, code, PYTHONPATH=str(site))
    assert r.returncode == 0, r.stderr
    assert "BACKEND triton.backends.intel.compiler InTreeDriver" in r.stdout, r.stdout
    assert "WARNED True" in r.stdout
    assert "BRIDGES ['not installed']" in r.stdout
    assert "COMPAT None" in r.stdout
