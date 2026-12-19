"""The Intel pipeliner must not move a load ahead of a store that may write what it reads.

`test_address_load_written_in_loop`: each iteration reads its K offset from idx[i] and stores
idx[i + 1]. Prefetching the dot operands would move the idx load one iteration early, before
that store. num_warps is 1 because one thread stores idx[i + 1] and every warp loads it, which
would otherwise need a barrier between them.

`test_tile_stored_then_loaded`: each iteration stores a tile through one pointer argument, then
loads it as a dot operand through a second argument bound to the same tensor. The schedule
would emit the load ahead of the store. num_warps is 1 because the tile is stored and loaded
by the whole work-group, which would otherwise need a barrier between them.
"""

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_xpu

M, N, K = 128, 64, 512
BM, BN, BK = 128, 64, 64


@triton.jit
def _address_load_kernel(a_ptr, b_ptr, c_ptr, idx_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    b_desc = tl.make_tensor_descriptor(b_ptr, shape=[K, N], strides=[N, 1], block_shape=[BK, BN])
    c_desc = tl.make_tensor_descriptor(c_ptr, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for i in range(0, K // BK):
        koff = tl.load(idx_ptr + i)
        a = a_desc.load([0, koff])
        b = b_desc.load([koff, 0])
        acc = tl.dot(a, b, acc)
        tl.store(idx_ptr + i + 1, koff + BK)
    c_desc.store([0, 0], acc)


@triton.jit
def _store_then_load_kernel(src_ptr, w_ptr, r_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr,
                            BK: tl.constexpr):
    src_desc = tl.make_tensor_descriptor(src_ptr, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    w_desc = tl.make_tensor_descriptor(w_ptr, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    r_desc = tl.make_tensor_descriptor(r_ptr, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    b_desc = tl.make_tensor_descriptor(b_ptr, shape=[K, N], strides=[N, 1], block_shape=[BK, BN])
    c_desc = tl.make_tensor_descriptor(c_ptr, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for i in range(0, K // BK):
        w_desc.store([0, i * BK], src_desc.load([0, i * BK]))
        a = r_desc.load([0, i * BK])
        b = b_desc.load([i * BK, 0])
        acc = tl.dot(a, b, acc)
    c_desc.store([0, 0], acc)


def _operands(device):
    torch.manual_seed(0)
    a = (torch.randn(M, K, device=device) / 8).to(torch.float16)
    b = (torch.randn(K, N, device=device) / 8).to(torch.float16)
    return a, b, a.float() @ b.float()


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific pass")
@pytest.mark.parametrize("num_stages", [1, 2, 3])
def test_address_load_written_in_loop(num_stages, device, with_allocator):
    a, b, ref = _operands(device)
    idx = torch.zeros(K // BK + 1, dtype=torch.int32, device=device)
    c = torch.empty(M, N, dtype=torch.float32, device=device)
    _address_load_kernel[(1, )](a, b, c, idx, M, N, K, BM=BM, BN=BN, BK=BK, num_warps=1, num_stages=num_stages)

    assert idx.tolist() == [i * BK for i in range(K // BK + 1)]
    torch.testing.assert_close(c, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not is_xpu(), reason="XPU-specific pass")
@pytest.mark.parametrize("num_stages", [1, 2, 3])
def test_tile_stored_then_loaded(num_stages, device, with_allocator):
    src, b, ref = _operands(device)
    buf = torch.zeros_like(src)
    c = torch.empty(M, N, dtype=torch.float32, device=device)
    _store_then_load_kernel[(1, )](src, buf, buf, b, c, M, N, K, BM=BM, BN=BN, BK=BK, num_warps=1,
                                   num_stages=num_stages)

    torch.testing.assert_close(buf, src)
    torch.testing.assert_close(c, ref, atol=1e-2, rtol=1e-2)
