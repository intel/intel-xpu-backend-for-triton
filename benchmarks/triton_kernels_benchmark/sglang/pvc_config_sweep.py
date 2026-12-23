"""Temporary (#8803): time the XPU paged extend-attention kernel on a Max 1100. Not for merging.

old = the split kernel (bf2ad77b7c), prev = bbc6d3307a, rule = the installed one. ms per call, 8 calls back to back."""
import importlib.util
import os
import statistics
import sys
import tempfile
import time

import torch

from triton_kernels_benchmark.sglang.extended_attention_benchmark import gen_args, PAGE_SIZE
from sglang.kernels.ops.attention import extend_attention as ea

SYNC = torch.xpu.synchronize
SHAPES = [  # B, extend, prefix, H_Q, H_KV, D
    (1, 512, 1152, 32, 8, 128),
    (16, 512, 1152, 32, 8, 128),
    (64, 512, 1152, 32, 8, 128),
    (16, 512, 1152, 28, 4, 128),
    (1, 1024, 0, 32, 8, 128),
    (16, 1024, 0, 32, 8, 128),
    (16, 1024, 0, 12, 2, 128),
    (1, 1024, 7168, 32, 8, 128),
    (1, 512, 3584, 12, 2, 128),
    (4, 1024, 1024, 32, 8, 128),
    (16, 256, 1792, 32, 8, 128),
    (32, 128, 1920, 32, 8, 128),
    (1, 512, 1152, 32, 32, 96),
    (16, 512, 1152, 32, 32, 96),
    (16, 1024, 0, 32, 32, 96),
    (1, 1024, 0, 16, 4, 256),
    (16, 1024, 0, 16, 4, 256),
    (16, 512, 1152, 16, 4, 256),
    (1, 1024, 7168, 16, 4, 256),
    (64, 512, 1152, 12, 2, 128),
    (16, 1024, 7168, 32, 8, 128),
    (64, 512, 1152, 32, 32, 96),
    (32, 128, 1920, 16, 4, 256),
]


def load(name, src):
    path = os.path.join(tempfile.mkdtemp(), f"{name}.py")
    with open(path, "w", encoding="utf-8") as out:
        out.write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_file(name):
    with open(os.path.join(os.path.dirname(__file__), f"pvc_{name}.txt"), encoding="utf-8") as f:
        return load(name, f.read())


MODS = {"old": load_file("ea_split"), "prev": load_file("ea_prev"), "rule": ea}


def make_call(mod, args, o):
    q, ke, ve = args[0][:3]
    kb, vb = args[1]
    qo, kvp, kvi, mx = args[2]
    return lambda: mod.extend_attention_fwd(q, ke, ve, o, kb, vb, qo, kvp, kvi, None, True, None, mx, k_scale=1.0,
                                            v_scale=1.0, page_size=PAGE_SIZE, extend_kv_indices=args[3])


def main():
    p = torch.xpu.get_device_properties(0)
    print(p.name, "sub-slices", p.gpu_subslice_count, "driver", p.driver_version, "architecture", hex(p.architecture),
          flush=True)
    assert ea._xpu_before_xe2(0), "the settings for GPUs before Xe2 are not used"  # pylint: disable=protected-access
    shapes = SHAPES[:int(os.environ.get("SWEEP_MAX", len(SHAPES)))]
    for B, E, P, hq, hkv, D in shapes:
        torch.manual_seed(0)
        args = gen_args(B, E, P, hq, hkv, D, torch.bfloat16, "xpu")
        fns, ref, err = {}, None, {}
        for n, m in MODS.items():
            o = torch.empty_like(args[0][0])
            fn = make_call(m, args, o)
            try:
                fn()
                SYNC()
            except Exception as e:  # pylint: disable=broad-except
                print(f"    {n}: {type(e).__name__} {str(e)[:120]}", flush=True)
                continue
            out = o.float()
            ref = out if ref is None else ref
            err[n] = (out - ref).abs().max().item()
            fns[n] = fn
        ts, names = {n: [] for n in fns}, list(fns)
        for r in range(9):
            k = r % len(names)
            for n in names[k:] + names[:k]:
                fns[n]()
                SYNC()
                t = time.perf_counter()
                for _ in range(8):
                    fns[n]()
                SYNC()
                ts[n].append((time.perf_counter() - t) / 8 * 1e3)
        md = {n: statistics.median(t) for n, t in ts.items()}
        best = min(md, key=md.get)
        old = md["old"]
        times = " ".join(f"{n} {t / old:.3f}" for n, t in md.items() if n != "old")
        print(
            f"SWEEP d{D} {hq}/{hkv} {B}x{P}+{E} old {old:.3f} ms | {times} | best {best} | "
            f"maxdiff {max(err.values()):.0e}", flush=True)
        del args, fns, ref
        torch.xpu.empty_cache()


if __name__ == "__main__":
    main()
