import pytest
import torch

import triton
import triton.language as tl


# Adapted from SGLang's Mamba2 `_chunk_state_fwd_kernel`
# (python/sglang/kernels/ops/mamba/triton_ops/ssd_chunk_state.py), without autotuning and the batch dimension.
# `scale` is a rank-1 vector of masked loads under a select, broadcast into the DPAS B operand: narrowing those
# loads' masks with the select condition made IGC raise a floating-point exception at 4 warps (#8788, #9408).
# VARIANT picks how `scale` is broadcast and used:
#   0: `b *= scale[:, None]` (the SGLang kernel)
#   1: `b *= scale.reshape(BLOCK_SIZE_K, 1)`
#   2: as 0, plus `x *= scale[None, :]`
#   3: as 0, plus `acc += tl.sum(scale)`
@triton.jit
def chunk_state_kernel(x_ptr, b_ptr, states_ptr, dt_ptr, dA_cumsum_ptr, seq_idx_ptr, hdim, dstate, chunk_size, seqlen,
                       stride_x_seqlen, stride_x_head, stride_x_hdim, stride_b_seqlen, stride_b_dstate,
                       stride_states_chunk, stride_states_head, stride_states_hdim, stride_states_dstate,
                       stride_dt_chunk, stride_dt_head, stride_dt_csize, stride_seq_idx_seqlen,
                       BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
                       VARIANT: tl.constexpr):
    pid_c = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2)
    num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n
    b_ptr += pid_c * chunk_size * stride_b_seqlen
    x_ptr += pid_c * chunk_size * stride_x_seqlen + pid_h * stride_x_head
    dt_ptr += pid_c * stride_dt_chunk + pid_h * stride_dt_head
    dA_cumsum_ptr += pid_c * stride_dt_chunk + pid_h * stride_dt_head
    seq_idx_ptr += pid_c * chunk_size * stride_seq_idx_seqlen
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    x_ptrs = x_ptr + (offs_m[:, None] * stride_x_hdim + offs_k[None, :] * stride_x_seqlen)
    b_ptrs = b_ptr + (offs_n[None, :] * stride_b_dstate + offs_k[:, None] * stride_b_seqlen)
    dt_ptrs = dt_ptr + offs_k * stride_dt_csize
    dA_cs_last = tl.load(dA_cumsum_ptr + (chunk_size - 1) * stride_dt_csize)
    dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dt_csize
    seq_idx_ptrs = seq_idx_ptr + offs_k * stride_seq_idx_seqlen
    chunk_size_limit = min(chunk_size, seqlen - pid_c * chunk_size)
    seq_idx_last = tl.load(seq_idx_ptr + (chunk_size_limit - 1) * stride_seq_idx_seqlen)
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < hdim) & (offs_k[None, :] < chunk_size_limit - k), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < chunk_size_limit - k) & (offs_n[None, :] < dstate), other=0.0)
        dA_cs_k = tl.load(dA_cumsum_ptrs, mask=offs_k < chunk_size_limit - k, other=0.0)
        seq_idx_k = tl.load(seq_idx_ptrs, mask=offs_k < chunk_size_limit - k, other=-1)
        dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size_limit - k, other=0.0)
        scale = tl.where(seq_idx_k == seq_idx_last, tl.exp(dA_cs_last - dA_cs_k) * dt_k, 0.0)
        if VARIANT == 1:
            b *= scale.reshape(BLOCK_SIZE_K, 1)
        else:
            b *= scale[:, None]
        if VARIANT == 2:
            x *= scale[None, :]
        acc += tl.dot(x, b)
        if VARIANT == 3:
            acc += tl.sum(scale)
        x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
        b_ptrs += BLOCK_SIZE_K * stride_b_seqlen
        dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
        dA_cumsum_ptrs += BLOCK_SIZE_K * stride_dt_csize
        seq_idx_ptrs += BLOCK_SIZE_K * stride_seq_idx_seqlen
    states_ptr += pid_c * stride_states_chunk + pid_h * stride_states_head
    states_ptrs = states_ptr + (offs_m[:, None] * stride_states_hdim + offs_n[None, :] * stride_states_dstate)
    tl.store(states_ptrs, acc, mask=(offs_m[:, None] < hdim) & (offs_n[None, :] < dstate))


@pytest.mark.parametrize("variant", [0, 1, 2, 3])
@pytest.mark.parametrize("hdim, dstate", [(5, 32), (32, 64)])
@pytest.mark.parametrize("block_m, block_n, block_k, num_warps, num_stages", [(32, 32, 32, 4, 3), (64, 64, 64, 4, 2)])
def test_select_under_broadcast(hdim, dstate, block_m, block_n, block_k, num_warps, num_stages, variant, device):
    torch.manual_seed(0)
    seqlen, nheads, chunk_size = 64, 4, 8
    nchunks = seqlen // chunk_size
    x = torch.randn(seqlen, nheads, hdim, device=device)
    b = torch.randn(seqlen, dstate, device=device)
    dt = torch.rand(nchunks, nheads, chunk_size, device=device)
    dA_cumsum = torch.cumsum(-torch.rand(nchunks, nheads, chunk_size, device=device), dim=-1)
    seq_idx = torch.zeros(seqlen, dtype=torch.int32, device=device)
    seq_idx[seqlen // 2 + 3:] = 1  # a sequence boundary inside a chunk
    states = torch.empty(nchunks, nheads, hdim, dstate, device=device)

    grid = (triton.cdiv(hdim, block_m) * triton.cdiv(dstate, block_n), nchunks, nheads)
    chunk_state_kernel[grid](x, b, states, dt, dA_cumsum, seq_idx, hdim, dstate, chunk_size, seqlen, x.stride(0),
                             x.stride(1), x.stride(2), b.stride(0), b.stride(1), states.stride(0), states.stride(1),
                             states.stride(2), states.stride(3), dt.stride(0), dt.stride(1), dt.stride(2),
                             seq_idx.stride(0), BLOCK_SIZE_M=block_m, BLOCK_SIZE_N=block_n, BLOCK_SIZE_K=block_k,
                             VARIANT=variant, num_warps=num_warps, num_stages=num_stages)

    si = seq_idx.view(nchunks, chunk_size)
    same = (si == si[:, -1:]).float()  # c l
    scale = torch.exp(dA_cumsum[..., -1:] - dA_cumsum) * dt * same[:, None, :]  # c h l
    x_scale = scale * scale if variant == 2 else scale
    expected = torch.einsum("cln,chl,clhp->chpn", b.view(nchunks, chunk_size, dstate), x_scale,
                            x.view(nchunks, chunk_size, nheads, hdim))
    if variant == 3:  # one K step per chunk: chunk_size <= BLOCK_SIZE_K
        expected += scale.sum(-1)[:, :, None, None]
    torch.testing.assert_close(states, expected, atol=1e-2, rtol=1e-2)
