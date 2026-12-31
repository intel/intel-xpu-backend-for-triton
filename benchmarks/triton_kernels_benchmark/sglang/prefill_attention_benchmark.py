from typing import Optional

import torch

import triton_kernels_benchmark as benchmark_suite
from triton_kernels_benchmark.sglang.attention_utils import repeat_kv_heads
from triton_kernels_benchmark.sglang.sycl_tla import import_sycl_tla

from sglang.kernels.ops.attention.prefill_attention import context_attention_fwd

sycl_tla_attention = import_sycl_tla('sgl_kernel.flash_attn.flash_attn_varlen_func')

VALIDATION_ATOL = 3e-2
VALIDATION_RTOL = 3e-2
VALIDATION_MAX_B = 2
VALIDATION_MAX_SEQ_LENS = 64


def gen_args(B, SEQ_LENS, H_Q, H_KV, D, dtype, device):
    max_seq_len = SEQ_LENS
    N_CTX = SEQ_LENS

    # Create random input tensors
    q = torch.randn((B * N_CTX, H_Q, D), device=device, dtype=dtype)
    k = torch.randn((B * N_CTX, H_KV, D), device=device, dtype=dtype)
    v = torch.randn((B * N_CTX, H_KV, D), device=device, dtype=dtype)
    o = torch.zeros((B * N_CTX, H_Q, D), device=device, dtype=dtype)

    # Create per-batch metadata for flattened [B * N_CTX, ...] layout
    b_start_loc = torch.arange(0, (B + 1) * SEQ_LENS, SEQ_LENS, dtype=torch.int32, device=device)
    b_seq_len = torch.full((B, ), SEQ_LENS, dtype=torch.int32, device=device)

    return (q, k, v, o, b_start_loc, b_seq_len, max_seq_len)


def _prefill_attention_torch_ref(q, k, v, b_start_loc, b_seq_len, is_causal):
    output = torch.empty_like(q)
    for b in range(b_seq_len.numel()):
        start = int(b_start_loc[b].item())
        seq_len = int(b_seq_len[b].item())
        q_slice = q[start:start + seq_len].float()
        k_slice = repeat_kv_heads(k[start:start + seq_len], q.shape[1]).float()
        v_slice = repeat_kv_heads(v[start:start + seq_len], q.shape[1]).float()
        attn = torch.einsum('thd,shd->hts', q_slice, k_slice) * (q_slice.shape[-1]**-0.5)
        if is_causal:
            causal_mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device), diagonal=1)
            attn = attn.masked_fill(causal_mask.unsqueeze(0), float('-inf'))
        attn = torch.softmax(attn, dim=-1)
        output[start:start + seq_len] = torch.einsum('hts,shd->thd', attn, v_slice).to(output.dtype)
    return output


def _prefill_attention_triton(q, k, v, o, b_start_loc, b_seq_len, max_seq_len, is_causal):
    # The kernel writes into o in place and returns None; return the output for comparison.
    context_attention_fwd(q, k, v, o, b_start_loc, b_seq_len, max_seq_len, is_causal=is_causal)
    return o


def _prefill_attention_sycl_tla(q, k, v, o, b_start_loc, b_seq_len, max_seq_len, is_causal):  # pylint: disable=unused-argument
    # b_start_loc holds the B + 1 cumulative offsets of the flattened layout, which is cu_seqlens.
    return sycl_tla_attention(q, k, v, b_start_loc, b_start_loc, max_seq_len, max_seq_len, causal=is_causal)


PROVIDER_FNS = {
    'triton': _prefill_attention_triton,
    'sycl-tla': _prefill_attention_sycl_tla,
}


def get_dtype(dtype_str: str):
    if dtype_str == 'bfloat16':
        return torch.bfloat16
    if dtype_str == 'float16':
        return torch.float16
    if dtype_str == 'float32':
        return torch.float32
    raise ValueError(f'Unsupported dtype: {dtype_str}')


X_VALS = [[bs, *sizes, causal, mode, dtype]
          for bs in [1, 16, 32, 64, 128]
          for sizes in [(1024, 32, 8, 128), (1024, 32, 32, 96), (1024, 28, 4, 128)]
          for causal in [True, False]
          for mode in ['fwd']
          for dtype in ['bfloat16']]


def get_benchmark(providers_filter: Optional[list[str]] = None):
    """Returns a Mark object with the SGLang prefill attention benchmark."""
    supported_providers = {
        'triton': 'triton',
    }
    if sycl_tla_attention is not None:
        supported_providers['sycl-tla'] = 'sycl-tla'
    providers = benchmark_suite.filter_providers(supported_providers, providers_filter)

    # pylint: disable=unused-argument
    @benchmark_suite.perf_report(
        benchmark_suite.Benchmark(
            # argument names to use as an x-axis for the plot
            x_names=['B', 'SEQ_LENS', 'H_Q', 'H_KV', 'D', 'CAUSAL', 'MODE', 'DTYPE'],
            x_vals=X_VALS,
            line_arg='provider',
            line_vals=list(providers.keys()),
            line_names=list(providers.values()),
            # line styles
            styles=[('green', '-'), ('green', '--'), ('blue', '-'), ('blue', '--')],
            ylabel=['GB/s', 'TFlops'],  # label name for the y-axis
            plot_name='sglang-prefill-attn-performance',
            # name for the plot. Used also as a file name for saving the plot.
            args={},
        ))
    def benchmark(B, SEQ_LENS, H_Q, H_KV, D, CAUSAL, MODE, DTYPE, provider):
        torch.manual_seed(0)
        dtype = get_dtype(DTYPE)

        q, k, v, o, b_start_loc, b_seq_len, max_seq_len = gen_args(B, SEQ_LENS, H_Q, H_KV, D, dtype, 'xpu')

        quantiles = [0.5, 0.0, 1.0]
        if provider in PROVIDER_FNS and MODE == 'fwd':
            provider_fn = PROVIDER_FNS[provider]
            bench_fn = lambda: provider_fn(q, k, v, o, b_start_loc, b_seq_len, max_seq_len, CAUSAL)
            B_val = min(B, VALIDATION_MAX_B)
            SEQ_LENS_val = min(SEQ_LENS, VALIDATION_MAX_SEQ_LENS)
            q_ref, k_ref, v_ref, o_ref, b_start_loc_ref, b_seq_len_ref, max_seq_len_ref = gen_args(
                B_val, SEQ_LENS_val, H_Q, H_KV, D, dtype, 'xpu')

            provider_ref_fn = lambda: provider_fn(q_ref, k_ref, v_ref, o_ref, b_start_loc_ref, b_seq_len_ref,
                                                  max_seq_len_ref, CAUSAL)
            torch_ref_fn = lambda: _prefill_attention_torch_ref(q_ref, k_ref, v_ref, b_start_loc_ref, b_seq_len_ref,
                                                                CAUSAL)
            benchmark_suite.assert_close(provider_ref_fn, torch_ref_fn, atol=VALIDATION_ATOL, rtol=VALIDATION_RTOL,
                                         err_msg=f'prefill_attention {provider}')
            _, min_ms, max_ms, mean_ms, cv = benchmark_suite.do_bench(bench_fn, n_warmup=10, n_repeat=10,
                                                                      quantiles=quantiles)
        else:
            raise NotImplementedError(f'Unsupported provider {provider} and mode {MODE}')

        N_CTX = SEQ_LENS
        # Attention FLOPs: Q@K^T + Attn@V, each 2 * B * H_Q * N_CTX * N_CTX * D.
        tflops = lambda ms: 2 * 2 * B * H_Q * N_CTX * N_CTX * D * (1e-12) / (ms * 1e-3)
        gbps = lambda ms: B * N_CTX * (H_Q + 2 * H_KV) * D * 2 * (1e-9) / (ms * 1e-3)

        return (gbps(mean_ms), gbps(max_ms), gbps(min_ms)), (tflops(mean_ms), tflops(max_ms), tflops(min_ms)), cv

    return benchmark


if __name__ == '__main__':
    get_benchmark().run(show_plots=False, print_data=True)
