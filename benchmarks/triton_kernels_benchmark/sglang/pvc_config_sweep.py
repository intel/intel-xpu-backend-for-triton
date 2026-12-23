"""Temporary (#8803, #9393): time the descriptor path of _fwd_kernel on a Max 1100, page size 1. Not for merging.

off = the pointer path, as on main; on = #9393; k32 = on with 32-key tiles; all = on whatever the prefix length.
Times are relative to off, 8 calls back to back."""
import contextlib
import os
import statistics
import time
from unittest import mock

import torch

from triton_kernels_benchmark.sglang.extended_attention_benchmark import gen_args
from sglang.kernels.ops.attention import extend_attention as ea

SYNC = torch.xpu.synchronize
HEADS = [(32, 8, 128), (12, 2, 128), (32, 32, 96), (16, 4, 256)]
LENS = [(1024, 0), (128, 0), (1024, 64), (1024, 128), (1024, 512), (512, 1152)]  # extend, prefix
K32 = {128: (128, 32, 8), 256: (128, 32, 16)}
VARIANTS = {"off": (False, {}), "on": (True, {})}
VARIANTS["k32"] = (True, {"_TENSOR_DESC_BLOCK_SIZES": K32})
VARIANTS["all"] = (True, {"_TENSOR_DESC_MIN_NEW_PER_PREFIX": {128: 0, 256: 0}})


def make_call(name, args, kv_indices, o, taken=None):
    q, ke, ve = args[0][:3]
    kb, vb = args[1]
    qo, kvp, _, mx = args[2]
    on, attrs = VARIANTS[name]
    kernel = ea._fwd_kernel  # pylint: disable=protected-access
    recorder = mock.MagicMock()

    def getitem(grid):

        def launch(*a, **kw):
            taken.append(kw["USE_TENSOR_DESC"])
            return kernel[grid](*a, **kw)

        return launch

    recorder.__getitem__.side_effect = getitem

    def call(n=1):
        patches = dict(attrs, **({"_fwd_kernel": recorder} if taken is not None else {}))
        os.environ["SGLANG_TRITON_XPU_TENSOR_DESC"] = str(on)
        with mock.patch.multiple(ea, **patches) if patches else contextlib.nullcontext():
            for _ in range(n):
                ea.extend_attention_fwd(q, ke, ve, o, kb, vb, qo, kvp, kv_indices, None, True, None, mx, k_scale=1.0,
                                        v_scale=1.0, page_size=1)

    return call


def main():
    p = torch.xpu.get_device_properties(0)
    print(p.name, "sub-slices", p.gpu_subslice_count, "driver", p.driver_version, flush=True)
    for hq, hkv, D in HEADS:
        for E, P in LENS:
            for B in (1, 16):
                torch.manual_seed(0)
                args = gen_args(B, E, P, hq, hkv, D, torch.bfloat16, "xpu")
                # Every prefix token at a random slot, as with page size 1.
                kv_indices = args[2][2][torch.randperm(B * P, device="xpu")]
                fns, ref, err, path = {}, None, 0, {}
                for n in VARIANTS:
                    o, taken = torch.empty_like(args[0][0]), []
                    make_call(n, args, kv_indices, o, taken)()
                    SYNC()
                    ref = o.float() if ref is None else ref
                    err = max(err, (o.float() - ref).abs().max().item())
                    fns[n], path[n] = make_call(n, args, kv_indices, o), taken
                assert path["off"] == [False], path
                ts, names = {n: [] for n in fns}, list(fns)
                for r in range(8):
                    for n in names[r % 4:] + names[:r % 4]:
                        fns[n]()
                        SYNC()
                        t = time.perf_counter()
                        fns[n](8)
                        SYNC()
                        ts[n].append((time.perf_counter() - t) / 8 * 1e3)
                md = {n: statistics.median(t) for n, t in ts.items()}
                base = md["off"]
                mark = {n: "" if path[n][0] else "p" for n in md}  # p: took the pointer path
                times = " ".join(f"{n} {t / base:.3f}{mark[n]}" for n, t in md.items() if n != "off")
                print(f"SWEEP d{D} {hq}/{hkv} {B}x{P}+{E} off {base:.3f} ms | {times} | maxdiff {err:.0e}", flush=True)
                del args, fns, ref
                torch.xpu.empty_cache()


if __name__ == "__main__":
    main()
