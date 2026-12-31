"""Behaviour of the extension that the repository's test suites do not exercise: kernel overrides with SPIR-V, the
TRITON_STORE_BINARY_ONLY gap, `import triton` when the native library cannot be loaded or core has the backend
inside, and the guards of testing/run_tests.py."""
import importlib.util
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

RUN_TESTS = pathlib.Path(__file__).resolve().parents[1] / "testing" / "run_tests.py"


def _has_xpu() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return hasattr(torch, "xpu") and torch.xpu.is_available()


requires_xpu = pytest.mark.skipif(not _has_xpu(), reason="needs an XPU device")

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
        k = add[(n // 1024, )](x, y, out, n, BLOCK=1024)
        torch.testing.assert_close(out, x + y)
        return k
''')


def _run(tmp_path, code, script_name=None, **env):
    script = tmp_path / (script_name or f"child_{len(list(tmp_path.iterdir()))}.py")
    script.write_text(code)
    e = dict(os.environ, TRITON_CACHE_DIR=str(tmp_path / "cache"))
    e.update(env)
    return subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=e, timeout=600)


@requires_xpu
def test_kernel_override_with_spirv(tmp_path):
    # TRITON_KERNEL_OVERRIDE with the dumped files, the .spv included (core's parse() reads only cubin/hsaco as
    # binary; binary_artifacts bridge adds spv/zebin). A native-code run dumps a .spv too, so check what is launched.
    dump = tmp_path / "dump"
    code = KERNEL + 'k = run()\nprint("SPIR-V LAUNCHED", k.kernel == k.asm["spv"])\n'
    # one script for both runs: the dump and override directories are keyed by the kernel's source hash, which
    # includes the file the kernel is defined in
    r = _run(tmp_path, code, "kernel.py", TRITON_XPU_GEN_NATIVE_CODE="0", TRITON_KERNEL_DUMP="1",
             TRITON_DUMP_DIR=str(dump), TRITON_ALWAYS_COMPILE="1")
    assert r.returncode == 0, r.stderr[-2000:]
    assert list(dump.rglob("*.spv"))
    assert "SPIR-V LAUNCHED True" in r.stdout, r.stdout
    r = _run(tmp_path, code, "kernel.py", TRITON_XPU_GEN_NATIVE_CODE="0", TRITON_KERNEL_OVERRIDE="1",
             TRITON_OVERRIDE_DIR=str(dump), TRITON_ALWAYS_COMPILE="1", TRITON_CACHE_DIR=str(tmp_path / "cache2"))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "add.spv" in r.stdout
    assert "SPIR-V LAUNCHED True" in r.stdout, r.stdout


@requires_xpu
@pytest.mark.skipif(sys.platform == "win32", reason="native code (.zebin) is PyTorch Inductor's default on Linux")
def test_kernel_override_with_zebin(tmp_path):
    # TRITON_KERNEL_OVERRIDE of a native-code kernel (TRITON_XPU_GEN_NATIVE_CODE, which PyTorch Inductor requests on
    # Linux): the kernel is the dumped .zebin, read as bytes by the binary_artifacts bridge, from a fresh cache
    dump = tmp_path / "dump"
    code = KERNEL + 'k = run()\nprint("BINARY", k.metadata.binary_ext, type(k.kernel).__name__, len(k.kernel))\n'
    r = _run(tmp_path, code, "kernel.py", TRITON_XPU_GEN_NATIVE_CODE="1", TRITON_KERNEL_DUMP="1",
             TRITON_DUMP_DIR=str(dump), TRITON_ALWAYS_COMPILE="1")
    assert r.returncode == 0, r.stderr[-2000:]
    zebins = list(dump.rglob("*.zebin"))
    assert zebins
    assert f"BINARY zebin bytes {zebins[0].stat().st_size}" in r.stdout, r.stdout
    r = _run(tmp_path, code, "kernel.py", TRITON_XPU_GEN_NATIVE_CODE="1", TRITON_KERNEL_OVERRIDE="1",
             TRITON_OVERRIDE_DIR=str(dump), TRITON_ALWAYS_COMPILE="1", TRITON_CACHE_DIR=str(tmp_path / "cache2"))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "add.zebin" in r.stdout
    assert f"BINARY zebin bytes {zebins[0].stat().st_size}" in r.stdout, r.stdout


@requires_xpu
def test_store_binary_only_reports_the_gap(tmp_path):
    import triton_intel
    if triton_intel.bridges()["binary_artifacts"] == "core":
        pytest.skip("core stores the backend's binary artifacts itself")
    r = _run(tmp_path, KERNEL + "run()\n", TRITON_STORE_BINARY_ONLY="1")
    assert r.returncode != 0
    assert "TRITON_STORE_BINARY_ONLY=1 is not supported" in r.stderr


@requires_xpu
def test_asm_spvdis_and_pickle(tmp_path):
    # Derived asm["spvdis"] and pickling of CompiledKernel.asm (Inductor compile workers)
    check = textwrap.dedent('''
        import pickle
        k = run()
        assert "spv" in k.asm, sorted(k.asm)
        assert "OpEntryPoint" in k.asm["spvdis"]
        unpickled = pickle.loads(pickle.dumps(k.asm))
        assert unpickled["spv"] == k.asm["spv"]
    ''')
    r = _run(tmp_path, KERNEL + check)
    assert r.returncode == 0, r.stderr[-2000:]


@requires_xpu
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


def _core_with_backend_inside(tmp_path):
    """A site dir whose `triton` is the installed core, mirrored with symlinks, with a minimal in-tree `intel`
    backend added (as in this repository's own wheel)."""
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
    return site


def test_a_core_with_the_backend_inside_keeps_it(tmp_path):
    # A triton that already contains an `intel` backend next to triton-intel: core keeps one of the two `intel`
    # entry points, so triton-intel serves the in-tree backend and changes nothing.
    site = _core_with_backend_inside(tmp_path)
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


def test_run_tests_rejects_in_tree_and_broken_stack(tmp_path):
    # run_tests.py must fail fast instead of running suites against an in-tree wheel or broken native backend
    e = dict(os.environ, PYTHONPATH=str(_core_with_backend_inside(tmp_path)))
    r = subprocess.run([sys.executable, str(RUN_TESTS), "--suites", "extension"], capture_output=True, text=True, env=e,
                       timeout=60)
    assert r.returncode != 0
    assert "in-tree backend" in r.stderr

    # Broken native backend (missing _C_intel) via a sitecustomize hook in a fresh PYTHONPATH dir
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "sitecustomize.py").write_text(
        textwrap.dedent('''
        import importlib.abc, sys
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "triton_intel._C_intel":
                    raise ImportError("simulated")
        sys.meta_path.insert(0, Block())
    '''))
    e2 = dict(os.environ, PYTHONPATH=str(broken))
    r2 = subprocess.run([sys.executable, str(RUN_TESTS), "--suites", "extension"], capture_output=True, text=True,
                        env=e2, timeout=60)
    assert r2.returncode != 0
    assert "native backend is disabled" in r2.stderr


def _run_tests_module():
    spec = importlib.util.spec_from_file_location("_run_tests", RUN_TESTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_tests_pins_its_interpreter_and_absolute_lit_dir(tmp_path, monkeypatch):
    # The fork's shell scripts run `python` from PATH: an active venv must not replace the checked interpreter, and a
    # relative --lit-dir is both lit's argument and its cwd
    run_tests = _run_tests_module()
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "other-venv" / "bin"), os.environ.get("PATH", "")]))
    assert run_tests._env()["PATH"].split(os.pathsep)[0] == os.path.dirname(os.path.abspath(sys.executable))

    lit_dir = tmp_path / "build" / "lit"
    lit_dir.mkdir(parents=True)
    (lit_dir / "lit.site.cfg.py").write_text("")
    calls = []
    monkeypatch.setattr(run_tests, "_check_stack", lambda: None)
    monkeypatch.setattr(run_tests, "_run", lambda name, cmd, cwd, reports: calls.append((cmd, cwd)) or 0)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "--suites", "lit", "--lit-dir", "build/lit", "--reports", "r"])
    assert run_tests.main() == 0
    (cmd, cwd), = calls
    assert cwd == lit_dir.resolve() and cmd[-1] == str(lit_dir.resolve())


def test_run_tests_rejects_another_venv(tmp_path, monkeypatch):
    run_tests = _run_tests_module()
    monkeypatch.setattr(run_tests, "REPO", tmp_path)
    (tmp_path / "scripts" / "skiplist" / "default").mkdir(parents=True)
    monkeypatch.setattr(run_tests, "_check_stack", lambda: pytest.fail("checked the stack before rejecting --venv"))
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "--suites", "core", "--", "--venv"])
    with pytest.raises(SystemExit, match="--venv makes scripts/test-triton.sh activate"):
        run_tests.main()
