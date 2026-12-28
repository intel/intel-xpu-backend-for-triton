"""Temporary (#9393): when does the descriptor path of _fwd_kernel pay off on a Max 1100, page size 1? Not for merging.

off = the pointer path, as on main; on = descriptors; shared = on, but calls without a prefix keep the prefix loop,
so they share the kernel of calls with a short prefix. Times are relative to off. FIRST = first call of a new kernel,
compilation included."""
import math
import os
import statistics
import tempfile
import time
from unittest import mock

import torch

from sglang.kernels.ops.attention import extend_attention as ea

SYNC = torch.xpu.synchronize
HEADS = [(32, 8, 128), (12, 2, 128), (32, 32, 96), (16, 4, 256)]
NO_PREFIX = [[(0, e)] for e in (16, 64, 128, 256)]  # (prefix, new tokens)
PREFIX = [[(64, 1024)]]
# Just above 16384 query heads * new tokens, and long single sequences.
PREFIX_128 = {
    32: [[(64, 520)], [(256, 520)], [(64, 260)] * 2, [(64, 2048)], [(1024, 2048)]],
    12: [[(64, 1400)], [(700, 1400)], [(64, 700)] * 2, [(350, 700)] * 2, [(64, 350)] * 4, [(64, 176)] * 8, [(64, 2048)],
         [(1024, 2048)], [(64, 4096)], [(64, 1400), (0, 1)]],
}
ROUNDS, SEEN = 12, set()


class Launcher:
    """_fwd_kernel, with SKIP_PREFIX off if asked. The same wrapper for every variant, so that all pay for it."""

    def __init__(self, kernel, shared):
        self.kernel, self.shared, self.last = kernel, shared, None

    def __getitem__(self, grid):

        def launch(*args, **kw):
            if self.shared:
                kw["SKIP_PREFIX"] = False
            self.last = (kw["USE_TENSOR_DESC"], kw["SKIP_PREFIX"])
            return self.kernel[grid](*args, **kw)

        return launch


def gen(lens, hq, hkv, D, dtype, device):
    P, E = [p for p, _ in lens], [e for _, e in lens]
    rnd = lambda n, h: torch.empty((n, h, D), dtype=dtype, device=device).normal_(mean=0.1, std=0.2)
    ptr = lambda x: torch.tensor([sum(x[:i]) for i in range(len(x) + 1)], dtype=torch.int32, device=device)
    # Every prefix token at a random slot, as with page size 1.
    slots = torch.randperm(sum(P) + sum(E))[:sum(P)].to(torch.int32).to(device)
    n = sum(P) + sum(E)
    return rnd(sum(E), hq), rnd(sum(E), hkv), rnd(sum(E), hkv), rnd(n, hkv), rnd(n, hkv), ptr(E), ptr(P), slots, max(E)


def run_case(hq, hkv, D, lens, device="xpu"):
    torch.manual_seed(0)
    q, ke, ve, kb, vb, qo, kvp, kvi, mx = gen(lens, hq, hkv, D, torch.bfloat16, device)
    o, launchers = torch.empty_like(q), {}
    kernel = ea._fwd_kernel  # pylint: disable=protected-access

    def call(name, n=1):
        os.environ["SGLANG_TRITON_XPU_TENSOR_DESC"] = str(name != "off")
        # Descriptors for one sequence with a prefix too: the rule under test is off.
        with mock.patch.multiple(ea, _fwd_kernel=launchers[name], _xpu_before_xe2=lambda i: False):
            for _ in range(n):
                ea.extend_attention_fwd(q, ke, ve, o, kb, vb, qo, kvp, kvi, None, True, None, mx, k_scale=1.0,
                                        v_scale=1.0, page_size=1)

    names = ["off", "on"] + (["shared"] if not sum(p for p, _ in lens) else [])
    ref, err = None, 0
    for name in names:
        launchers[name] = Launcher(kernel, name == "shared")
        SYNC()
        t = time.perf_counter()
        call(name)
        SYNC()
        t = time.perf_counter() - t
        assert launchers[name].last[0] == (name != "off"), (name, launchers[name].last)
        key = (hq, hkv, D) + launchers[name].last
        if key not in SEEN:
            SEEN.add(key)
            print(f"FIRST d{D} {hq}/{hkv} desc={key[3]} skip_prefix={key[4]} {t:.2f} s", flush=True)
        ref = o.float() if ref is None else ref
        err = max(err, (o.float() - ref).abs().max().item())
    t = time.perf_counter()
    call("off", 4)
    SYNC()
    n = max(4, min(64, math.ceil(0.01 / ((time.perf_counter() - t) / 4))))  # about 10 ms per sample
    ts = {name: [] for name in names}
    for r in range(ROUNDS):
        for name in names[r % len(names):] + names[:r % len(names)]:
            call(name)
            SYNC()
            t = time.perf_counter()
            call(name, n)
            SYNC()
            ts[name].append((time.perf_counter() - t) / n * 1e3)
    base = statistics.median(ts["off"])
    out = []
    for name in names[1:]:
        lo, hi = (sorted(x / base for x in ts[name])[i] for i in (2, -3))
        out.append(f"{name} {statistics.median(ts[name]) / base:.3f} [{lo:.2f} {hi:.2f}]")
    label = f"{len(lens)}x{lens[0][0]}+{lens[0][1]}" if len(set(lens)) == 1 else "+".join(f"({p},{e})" for p, e in lens)
    times = " ".join(out)
    print(f"SWEEP d{D} {hq}/{hkv} {label} off {base:.3f} ms | {times} | maxdiff {err:.0e}", flush=True)


def main():
    os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="sweep-")  # read at each compilation
    p = torch.xpu.get_device_properties(0)
    print(p.name, "sub-slices", p.gpu_subslice_count, "driver", p.driver_version, flush=True)
    for hq, hkv, D in HEADS:
        for lens in NO_PREFIX + PREFIX + (PREFIX_128[hq] if D == 128 else []):
            run_case(hq, hkv, D, lens)


if __name__ == "__main__":
    main()
