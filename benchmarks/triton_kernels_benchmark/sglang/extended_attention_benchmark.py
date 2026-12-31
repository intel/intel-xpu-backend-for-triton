from typing import Optional
from unittest import mock

import torch

import triton_kernels_benchmark as benchmark_suite
from triton_kernels_benchmark.sglang.attention_utils import repeat_kv_heads

from sglang.kernels.ops.attention import extend_attention
from sglang.kernels.ops.attention.extend_attention import (
    extend_attention_fwd, )
from sglang.srt.environ import envs

VALIDATION_ATOL = 3e-2
VALIDATION_RTOL = 3e-2
VALIDATION_MAX_B = 2
VALIDATION_MAX_EXTEND_LEN = 32
VALIDATION_MAX_PREFIX_LEN = 128
# gen_args starts every sequence on a page of PAGE_SIZE slots, as SGLang's paged allocator does, so that on XPU extend
# attention reads every key from the paged KV pool (#8803).
PAGE_SIZE = 64


def gen_args(B, EXTEND_LEN, PREFIX_LEN, H_Q, H_KV, D, dtype, device):

    b_seq_len_prefix = torch.full((B, ), PREFIX_LEN, dtype=torch.int32, device=device)
    b_seq_len_extend = torch.full((B, ), EXTEND_LEN, dtype=torch.int32, device=device)
    b_seq_len = b_seq_len_prefix + b_seq_len_extend

    # Each sequence takes whole pages.
    slots_per_seq = -(-(PREFIX_LEN + EXTEND_LEN) // PAGE_SIZE) * PAGE_SIZE
    b_start_loc = torch.arange(B, dtype=torch.int32, device=device) * slots_per_seq
    b_start_loc_extend = torch.zeros((B, ), dtype=torch.int32, device=device)
    b_start_loc_extend[1:] = torch.cumsum(b_seq_len_extend[:-1], 0)

    kv_indptr = torch.zeros((B + 1, ), dtype=torch.int32, device=device)
    kv_indptr[1:B + 1] = torch.cumsum(b_seq_len_prefix[:B], dim=0)
    kv_indices = torch.zeros((b_seq_len_prefix.sum().item(), ), dtype=torch.int32, device=device)

    for i in range(B):
        kv_indices[kv_indptr[i]:kv_indptr[i + 1]] = torch.arange(b_start_loc[i], b_start_loc[i] + b_seq_len_prefix[i])

    total_token_num = B * slots_per_seq
    extend_token_num = torch.sum(b_seq_len_extend).item()
    k_buffer = torch.empty((total_token_num, H_KV, D), dtype=dtype, device=device).normal_(mean=0.1, std=0.2)
    v_buffer = torch.empty((total_token_num, H_KV, D), dtype=dtype, device=device).normal_(mean=0.1, std=0.2)

    k_extend = torch.empty((extend_token_num, H_KV, D), dtype=dtype, device=device)
    v_extend = torch.empty((extend_token_num, H_KV, D), dtype=dtype, device=device)
    q_extend = torch.empty((extend_token_num, H_Q, D), dtype=dtype, device=device)
    # The rows of each sequence's new tokens in k_buffer / v_buffer, right after its prefix rows.
    extend_kv_indices = torch.empty((extend_token_num, ), dtype=torch.int64, device=device)
    for i in range(B):
        extend_start_in_buffer = b_start_loc[i] + b_seq_len_prefix[i]
        extend_end_in_buffer = b_start_loc[i] + b_seq_len[i]
        extend_start = b_start_loc_extend[i]
        extend_end = b_start_loc_extend[i] + b_seq_len_extend[i]
        k_extend[extend_start:extend_end] = k_buffer[extend_start_in_buffer:extend_end_in_buffer]
        extend_kv_indices[extend_start:extend_end] = torch.arange(extend_start_in_buffer, extend_end_in_buffer)
        v_extend[extend_start:extend_end] = v_buffer[extend_start_in_buffer:extend_end_in_buffer]
        q_extend[extend_start:extend_end] = torch.empty((b_seq_len_extend[i], H_Q, D), dtype=dtype,
                                                        device=device).normal_(mean=0.1, std=0.2)

    o_extend = torch.empty((extend_token_num, H_Q, D), dtype=dtype, device=device)

    b_seq_len_extend = b_seq_len - b_seq_len_prefix
    max_len_extend = torch.max(b_seq_len_extend, 0)[0].item()
    qo_indptr = torch.zeros((B + 1, ), dtype=torch.int32, device=device)
    qo_indptr[1:B + 1] = torch.cumsum(b_seq_len_extend[:B], dim=0)

    params = []
    params.append((q_extend, k_extend, v_extend, o_extend))
    params.append((k_buffer, v_buffer))
    params.append((qo_indptr, kv_indptr, kv_indices, max_len_extend))
    params.append(extend_kv_indices)
    return params


def _extended_attention_torch_ref(q_extend, k_extend, v_extend, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices):
    output = torch.empty_like(q_extend)
    num_batches = qo_indptr.numel() - 1

    for b in range(num_batches):
        q_start = int(qo_indptr[b].item())
        q_end = int(qo_indptr[b + 1].item())
        q_len = q_end - q_start
        kv_start = int(kv_indptr[b].item())
        kv_end = int(kv_indptr[b + 1].item())
        prefix_indices = kv_indices[kv_start:kv_end].long()
        prefix_len = int(prefix_indices.numel())
        total_len = prefix_len + q_len

        q = q_extend[q_start:q_end].float()
        k = torch.cat([k_buffer[prefix_indices], k_extend[q_start:q_end]], dim=0)
        v = torch.cat([v_buffer[prefix_indices], v_extend[q_start:q_end]], dim=0)
        k = repeat_kv_heads(k, q.shape[1]).float()
        v = repeat_kv_heads(v, q.shape[1]).float()

        attn = torch.einsum('thd,shd->hts', q, k) * (q.shape[-1]**-0.5)
        q_idx = torch.arange(q_len, device=q.device).unsqueeze(1)
        k_idx = torch.arange(total_len, device=q.device).unsqueeze(0)
        causal_mask = k_idx > (prefix_len + q_idx)
        attn = attn.masked_fill(causal_mask.unsqueeze(0), float('-inf'))
        attn = torch.softmax(attn, dim=-1)
        output[q_start:q_end] = torch.einsum('hts,shd->thd', attn, v).to(output.dtype)

    return output


def get_dtype(dtype_str: str):
    if dtype_str == 'bfloat16':
        return torch.bfloat16
    if dtype_str == 'float16':
        return torch.float16
    if dtype_str == 'float32':
        return torch.float32
    raise ValueError(f'Unsupported dtype: {dtype_str}')


X_VALS = [[bs, *sizes, mode, dtype]
          for sizes in [(512, 1024 + 128, 32, 8, 128),  #
                        (512, 1024 + 128, 32, 32, 96),  #
                        (512, 1024 + 128, 28, 4, 128)]
          for bs in [1, 16, 32, 64, 128]
          for mode in ['fwd']
          for dtype in ['bfloat16']]
# Prefill with no prefix, as in https://github.com/intel/intel-xpu-backend-for-triton/issues/8803: the heads and head dim
# of Qwen2.5-1.5B, Qwen3-8B and Qwen3.5-4B.
X_VALS += [[bs, *sizes, 'fwd', 'bfloat16'] for sizes in [(1024, 0, 12, 2, 128),  #
                                                         (1024, 0, 32, 8, 128),  #
                                                         (1024, 0, 16, 4, 256)] for bs in [1, 16]]


def get_benchmark(providers_filter: Optional[list[str]] = None):
    """Returns a Mark object with the SGLang extended (append) attention benchmark."""
    supported_providers = {
        'triton': 'triton',
    }
    providers = benchmark_suite.filter_providers(supported_providers, providers_filter)

    # pylint: disable=unused-argument
    @benchmark_suite.perf_report(
        benchmark_suite.Benchmark(
            # argument names to use as an x-axis for the plot
            x_names=['B', 'EXTEND_LEN', 'PREFIX_LEN', 'H_Q', 'H_KV', 'D', 'MODE', 'DTYPE'],
            x_vals=X_VALS,
            line_arg='provider',
            line_vals=list(providers.keys()),
            line_names=list(providers.values()),
            # line styles
            styles=[('green', '-'), ('green', '--'), ('blue', '-'), ('blue', '--')],
            ylabel=['GB/s', 'TFlops'],  # label name for the y-axis
            plot_name='sglang-extended-attn-performance',
            # name for the plot. Used also as a file name for saving the plot.
            args={},
        ))
    def benchmark(B, EXTEND_LEN, PREFIX_LEN, H_Q, H_KV, D, MODE, DTYPE, provider):
        torch.manual_seed(0)
        dtype = get_dtype(DTYPE)

        params = gen_args(B, EXTEND_LEN, PREFIX_LEN, H_Q, H_KV, D, dtype, 'xpu')
        q_extend, k_extend, v_extend, o_extend = params[0]
        k_buffer, v_buffer = params[1]
        qo_indptr, kv_indptr, kv_indices, max_len_extend = params[2]
        extend_kv_indices = params[3]
        custom_mask = None
        mask_indptr = None

        quantiles = [0.5, 0.0, 1.0]
        if provider == 'triton' and MODE == 'fwd':
            triton_fn = lambda: extend_attention_fwd(q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer,
                                                     qo_indptr, kv_indptr, kv_indices, custom_mask, True, mask_indptr,
                                                     max_len_extend, k_scale=1.0, v_scale=1.0, page_size=PAGE_SIZE,
                                                     extend_kv_indices=extend_kv_indices)
            B_val = min(B, VALIDATION_MAX_B)
            EXTEND_LEN_val = min(EXTEND_LEN, VALIDATION_MAX_EXTEND_LEN)
            PREFIX_LEN_val = min(PREFIX_LEN, VALIDATION_MAX_PREFIX_LEN)
            params_ref = gen_args(B_val, EXTEND_LEN_val, PREFIX_LEN_val, H_Q, H_KV, D, dtype, 'xpu')
            q_extend_ref, k_extend_ref, v_extend_ref, o_extend_ref = params_ref[0]
            k_buffer_ref, v_buffer_ref = params_ref[1]
            qo_indptr_ref, kv_indptr_ref, kv_indices_ref, max_len_extend_ref = params_ref[2]
            extend_kv_indices_ref = params_ref[3]

            def triton_ref_fn():
                # The kernel writes into o_extend_ref in place and returns None; return the output for comparison.
                extend_attention_fwd(q_extend_ref, k_extend_ref, v_extend_ref, o_extend_ref, k_buffer_ref, v_buffer_ref,
                                     qo_indptr_ref, kv_indptr_ref, kv_indices_ref, custom_mask, True, mask_indptr,
                                     max_len_extend_ref, k_scale=1.0, v_scale=1.0, page_size=PAGE_SIZE,
                                     extend_kv_indices=extend_kv_indices_ref)
                return o_extend_ref

            torch_ref_fn = lambda: _extended_attention_torch_ref(q_extend_ref, k_extend_ref, v_extend_ref, k_buffer_ref,
                                                                 v_buffer_ref, qo_indptr_ref, kv_indptr_ref,
                                                                 kv_indices_ref)
            benchmark_suite.assert_close(triton_ref_fn, torch_ref_fn, atol=VALIDATION_ATOL, rtol=VALIDATION_RTOL,
                                         err_msg='extended_attention')
            # The timed call reads every key from the paged KV pool, unless the descriptor paths are switched off.
            paged_fn = extend_attention._extend_attention_fwd_xpu_paged  # pylint: disable=protected-access
            with mock.patch.object(extend_attention, '_extend_attention_fwd_xpu_paged', wraps=paged_fn) as paged:
                triton_fn()
            if envs.SGLANG_TRITON_XPU_TENSOR_DESC.get():
                assert paged.call_count == 1, 'extended attention did not take the paged-pool path'
            _, min_ms, max_ms, mean, cv = benchmark_suite.do_bench(triton_fn, n_warmup=10, n_repeat=10,
                                                                   quantiles=quantiles)

        else:
            raise NotImplementedError(f'Unsupported provider {provider} and mode {MODE}')

        N_CTX_TOTAL = PREFIX_LEN + EXTEND_LEN
        N_CTX_EXTEND = EXTEND_LEN

        # Extend attends EXTEND_LEN query tokens over (PREFIX_LEN + EXTEND_LEN) keys: Q@K^T + Attn@V.
        tflops = lambda ms: 2 * 2 * B * H_Q * N_CTX_EXTEND * N_CTX_TOTAL * D * (1e-12) / (ms * 1e-3)
        gbps = lambda ms: B * ((H_Q * N_CTX_EXTEND) + H_KV *
                               (N_CTX_EXTEND + N_CTX_TOTAL) * 2) * D * 2 * (1e-9) / (ms * 1e-3)

        return (gbps(mean), gbps(max_ms), gbps(min_ms)), (tflops(mean), tflops(max_ms), tflops(min_ms)), cv

    return benchmark


if __name__ == '__main__':
    get_benchmark().run(show_plots=False, print_data=True)
