"""Smoke test of an installed Triton + Intel XPU backend (fork or triton-intel). Prints one JSON line.

Usage: python -m triton_intel.testing.smoke     (or: python smoke.py)

Checks, each independent of the others:
  vecadd       a vector add matches torch
  dpas         an fp16 matmul matches torch and its TTGIR uses DPAS (ttig.dpas)
  bf16_acc     tl.dot with a bf16 accumulator compiles and matches torch (opening E17)
  tensor_desc  a host tensor descriptor kernel matches torch; out of tree the launcher runs the backend's variant
  asm          CompiledKernel.asm has the backend's artifacts (spv, spvdis, zebin when native) (E20)
  pickle       CompiledKernel.asm survives pickling (what Inductor's compile workers do)
"""
import json
import pickle
import sys
import traceback

import torch
import triton
import triton.language as tl

DEV = "xpu"


@triton.jit
def _add(x, y, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(out + offs, tl.load(x + offs, mask=m) + tl.load(y + offs, mask=m), mask=m)


@triton.jit
def _matmul(a, b, c, M, N, K, ACC_BF16: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.bfloat16 if ACC_BF16 else tl.float32)
    for k in range(0, K, BK):
        x = tl.load(a + rm[:, None] * K + (k + rk)[None, :])
        y = tl.load(b + (k + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(x, y, acc, out_dtype=tl.bfloat16 if ACC_BF16 else tl.float32)
    tl.store(c + rm[:, None] * N + rn[None, :], acc.to(c.dtype.element_ty))


@triton.jit
def _desc_copy(in_desc, out_desc, BM: tl.constexpr, BN: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    tile = in_desc.load([pm * BM, pn * BN])
    out_desc.store([pm * BM, pn * BN], tile * 2)


def vecadd():
    n = 98432
    x, y = torch.rand(n, device=DEV), torch.rand(n, device=DEV)
    out = torch.empty_like(x)
    _add[(triton.cdiv(n, 1024), )](x, y, out, n, BLOCK=1024)
    torch.testing.assert_close(out, x + y)
    return {}


def _mm(dtype, acc_bf16):
    M = N = K = 256
    a = torch.randn(M, K, device=DEV, dtype=dtype)
    b = torch.randn(K, N, device=DEV, dtype=dtype)
    c = torch.empty(M, N, device=DEV, dtype=dtype)
    k = _matmul[(M // 64, N // 64)](a, b, c, M, N, K, acc_bf16, 64, 64, 32)
    ref = (a.float() @ b.float()).to(dtype)
    tol = dict(atol=1.0, rtol=0.05) if acc_bf16 else dict(atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(c, ref, **tol)
    return k


def dpas():
    k = _mm(torch.float16, False)
    ttgir = k.asm["ttgir"]
    if "ttig.dpas" not in ttgir:
        raise AssertionError("no ttig.dpas in TTGIR")
    return {"ttig.dpas": ttgir.count("ttig.dpas")}


def bf16_acc():
    _mm(torch.bfloat16, True)
    return {}


def tensor_desc():
    import importlib
    from triton.tools.tensor_descriptor import TensorDescriptor
    M, N, BM, BN = 256, 256, 64, 64
    x = torch.randn(M, N, device=DEV, dtype=torch.float16)
    y = torch.empty_like(x)
    k = _desc_copy[(M // BM, N // BN)](TensorDescriptor.from_tensor(x, [BM, BN]),
                                       TensorDescriptor.from_tensor(y, [BM, BN]), BM, BN)
    torch.testing.assert_close(y, x * 2)
    driver = importlib.import_module("triton.backends.intel.driver")
    launched = getattr(driver, "launched_kernel", lambda kernel: kernel)(k)
    return {"variant": launched is not k}


def asm():
    k = _mm(torch.float16, False)
    keys = sorted(k.asm.keys())
    if "spv" not in k.asm:
        raise AssertionError(f"asm has no 'spv': {keys}")
    spvdis = k.asm["spvdis"]  # derived on first access, as NVIDIA's sass
    if "OpEntryPoint" not in spvdis:
        raise AssertionError("asm['spvdis'] is not a SPIR-V disassembly")
    return {"keys": keys}


def pickled():
    k = _mm(torch.float16, False)
    pickle.loads(pickle.dumps(k.asm))
    return {}


def main():
    out = {
        "triton": triton.__version__, "triton_file": triton.__file__, "torch": torch.__version__, "device":
        torch.xpu.get_device_name()
    }
    try:
        import triton_intel
        out["bridges"] = triton_intel.bridges()
    except ImportError:
        out["bridges"] = None
    ok = True
    for name, fn in [("vecadd", vecadd), ("dpas", dpas), ("bf16_acc", bf16_acc), ("tensor_desc", tensor_desc),
                     ("asm", asm), ("pickle", pickled)]:
        try:
            out[name] = {"ok": True, **fn()}
        except Exception as e:
            ok = False
            out[name] = {
                "ok": False, "error": f"{type(e).__name__}: {e}"[:400], "where":
                traceback.format_exc().splitlines()[-3:]
            }
    if out["bridges"] is not None:
        out["bridges_after"] = triton_intel.bridges()
    print(json.dumps(out, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
