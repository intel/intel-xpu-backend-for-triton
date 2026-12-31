"""SGLang fused MoE benchmark.

Times the whole fused MoE layer (grouped GEMM, activation and combine) for the same routing: SGLang's Triton
`fused_experts` against the SYCL-TLA `fused_experts` of sgl-kernel-xpu.

SGLang's `fused_moe` entry point is not used: on XPU it hands the call to sgl_kernel unless the MoE runner backend
is `triton`, so the `triton` provider would time the SYCL-TLA kernels as well.
"""

import dataclasses
import functools
from types import SimpleNamespace

import torch

import triton_kernels_benchmark as benchmark_suite
from triton_kernels_benchmark.benchmark_testing import DEVICE
from triton_kernels_benchmark.sglang.sycl_tla import import_sycl_tla

from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

sycl_tla_fused_experts = import_sycl_tla('sgl_kernel.moe.fused_experts')

# bf16 activations, fp8 (e4m3) weights with one fp32 scale per BLOCK x BLOCK tile for the fp8 variant.
FP8_BLOCK = 128

# (atol, rtol) by (is_fp8, provider). The fp8 Triton kernel also quantizes the activations, which the torch reference
# does not. Measured on B60 against a reference std of 0.3: max error 0.11 (4% relative L2) for Triton and 0.03 (1%)
# for SYCL-TLA, which only applies the fp8 weights. Rolling the scales by one tile misses these bounds by 4x or more.
VALIDATION_TOLERANCE = {
    (False, 'triton'): (3e-2, 3e-2),
    (False, 'sycl-tla'): (3e-2, 3e-2),
    (True, 'triton'): (1.5e-1, 1e-1),
    (True, 'sycl-tla'): (5e-2, 5e-2),
}
VALIDATION_MAX_TOKENS = 1024

# (intermediate_size, hidden_size, num_experts, topk) of one expert FFN.
MODEL_CONFIGS = [(1408, 2048, 64, 6),  # DeepSeek-V2-Lite
                 (896, 1280, 64, 6),  # DeepSeek-OCR
                 (768, 2048, 128, 8),  # Qwen3-30B-A3B
                 ]
# Decode batches, then the e2e prefill shape (16 requests of 1024 tokens).
NUM_TOKENS = [1, 16, 128, 1024, 16 * 1024]

X_VALS = [[num_tokens, *config] for config in MODEL_CONFIGS for num_tokens in NUM_TOKENS]


def _gen_weight(num_experts, rows, cols, is_fp8):
    """Returns a [num_experts, rows, cols] expert weight with a dequantized std of cols**-0.5 and its fp8 scales."""
    std = cols**-0.5
    w = torch.randn((num_experts, rows, cols), dtype=torch.bfloat16, device=DEVICE)
    if not is_fp8:
        return w.mul_(std), None
    # A random scale per tile exercises the scale layout, which a constant one would not.
    scale = (torch.rand((num_experts, rows // FP8_BLOCK, cols // FP8_BLOCK), device=DEVICE) + 0.5) * std
    return w.to(torch.float8_e4m3fn), scale


@dataclasses.dataclass(frozen=True)
class MoeArgs:  # pylint: disable=too-many-instance-attributes
    a: torch.Tensor
    w1: torch.Tensor
    w2: torch.Tensor
    w1_scale: torch.Tensor | None
    w2_scale: torch.Tensor | None
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    router_logits: torch.Tensor

    def first_tokens(self, num_tokens):
        """The same experts and weights for only the first `num_tokens` tokens."""
        return dataclasses.replace(self, a=self.a[:num_tokens], topk_weights=self.topk_weights[:num_tokens],
                                   topk_ids=self.topk_ids[:num_tokens], router_logits=self.router_logits[:num_tokens])


def gen_args(num_tokens, intermediate_size, hidden_size, num_experts, topk, is_fp8):
    a = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=DEVICE)
    router_logits = torch.randn((num_tokens, num_experts), dtype=torch.float32, device=DEVICE)
    topk_weights, topk_ids = torch.topk(torch.softmax(router_logits, dim=-1), topk)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_ids = topk_ids.to(torch.int32)
    # w1 holds the gate and the up projection, w2 is the down projection.
    w1, w1_scale = _gen_weight(num_experts, 2 * intermediate_size, hidden_size, is_fp8)
    w2, w2_scale = _gen_weight(num_experts, hidden_size, intermediate_size, is_fp8)
    return MoeArgs(a, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, router_logits)


def _dequantize_expert(w, scale):
    """Dequantizes one [rows, cols] expert weight to fp32."""
    if scale is None:
        return w.float()
    rows, cols = w.shape
    tiles = w.float().view(rows // FP8_BLOCK, FP8_BLOCK, cols // FP8_BLOCK, FP8_BLOCK)
    return (tiles * scale[:, None, :, None]).view(rows, cols)


def _fused_moe_torch_ref(args):
    out = torch.zeros(args.a.shape, dtype=torch.float32, device=DEVICE)
    for expert in range(args.w1.shape[0]):
        token_idx, slot_idx = torch.where(args.topk_ids == expert)
        if token_idx.numel() == 0:
            continue
        w1 = _dequantize_expert(args.w1[expert], None if args.w1_scale is None else args.w1_scale[expert])
        w2 = _dequantize_expert(args.w2[expert], None if args.w2_scale is None else args.w2_scale[expert])
        gate, up = (args.a[token_idx].float() @ w1.T).chunk(2, dim=-1)
        expert_out = (torch.nn.functional.silu(gate) * up) @ w2.T
        out.index_add_(0, token_idx, expert_out * args.topk_weights[token_idx, slot_idx].unsqueeze(-1))
    return out.to(args.a.dtype)


def _fp8_kwargs(args):
    if args.w1_scale is None:
        return {}
    return {
        'use_fp8_w8a8': True,
        'w1_scale': args.w1_scale,
        'w2_scale': args.w2_scale,
        'block_shape': [FP8_BLOCK, FP8_BLOCK],
    }


@functools.cache
def _publish_server_args():
    # The Triton kernel reads its config (deterministic inference, ...) from SGLang's published server args.
    set_global_server_args_for_scheduler(ServerArgs(model_path='dummy'))
    # The output allocation of a MoE that is not in place reads the TP group, which only exists after
    # torch.distributed is initialized. This process runs on one GPU, so a group of width 1 stands in.
    get_parallel().override_permanently(tp_group=SimpleNamespace(world_size=1))


def _fused_moe_triton_fn(args):
    _publish_server_args()
    topk_output = StandardTopKOutput(args.topk_weights, args.topk_ids, args.router_logits)
    # The default config computes in place, which would overwrite the input on every call.
    moe_runner_config = MoeRunnerConfig(inplace=False)
    fp8_kwargs = _fp8_kwargs(args)
    return lambda: fused_experts(args.a, args.w1, args.w2, topk_output, moe_runner_config, **fp8_kwargs)


def _fused_moe_sycl_tla_fn(args):
    # The fp8 weights are applied to bf16 activations (W8A16), unlike the Triton W8A8 path.
    fp8_kwargs = _fp8_kwargs(args)
    return lambda: sycl_tla_fused_experts(args.a, args.w1, args.w2, args.topk_weights, args.topk_ids, **fp8_kwargs)


PROVIDER_FN_FACTORIES = {
    'triton': _fused_moe_triton_fn,
    'sycl-tla': _fused_moe_sycl_tla_fn,
}


def get_benchmark(providers_filter: list[str] | None = None, is_fp8: bool = False):
    """Returns a Mark object with the SGLang fused MoE benchmark."""
    supported_providers = {
        'triton': 'triton',
    }
    if sycl_tla_fused_experts is not None:
        supported_providers['sycl-tla'] = 'sycl-tla'
    providers = benchmark_suite.filter_providers(supported_providers, providers_filter)

    @benchmark_suite.perf_report(
        benchmark_suite.Benchmark(
            # argument names to use as an x-axis for the plot
            x_names=['num_tokens', 'intermediate_size', 'hidden_size', 'num_experts', 'topk'],
            x_vals=X_VALS,
            line_arg='provider',
            line_vals=list(providers.keys()),
            line_names=list(providers.values()),
            # line styles
            styles=[('green', '-'), ('blue', '--')],
            ylabel=['GB/s', 'TFlops'],  # label name for the y-axis
            plot_name='sglang-fused-moe-performance' + ('-fp8' if is_fp8 else ''),
            # name for the plot. Used also as a file name for saving the plot.
            args={},
        ))
    def benchmark(num_tokens, intermediate_size, hidden_size, num_experts, topk, provider):
        torch.manual_seed(0)

        args = gen_args(num_tokens, intermediate_size, hidden_size, num_experts, topk, is_fp8)
        make_fn = PROVIDER_FN_FACTORIES[provider]
        bench_fn = make_fn(args)

        # The torch reference loops over the experts, so only the first tokens are checked. Both providers also
        # matched it at 4096 and 16384 tokens on B60 (checked by hand).
        args_ref = args.first_tokens(VALIDATION_MAX_TOKENS)
        provider_ref_fn = make_fn(args_ref)
        torch_ref_fn = lambda: _fused_moe_torch_ref(args_ref)
        atol, rtol = VALIDATION_TOLERANCE[(is_fp8, provider)]
        benchmark_suite.assert_close(provider_ref_fn, torch_ref_fn, atol=atol, rtol=rtol,
                                     err_msg=f'fused_moe {provider}')

        quantiles = [0.5, 0.0, 1.0]
        _, min_ms, max_ms, mean_ms, cv = benchmark_suite.do_bench(bench_fn, n_warmup=10, n_repeat=10,
                                                                  quantiles=quantiles)

        # Per routed token: gate+up GEMM (K x 2N) and down GEMM (N x K), 2 FLOPs per multiply-add.
        num_routed_tokens = num_tokens * topk
        total_flops = 2 * num_routed_tokens * 3 * intermediate_size * hidden_size
        # Only the weights of the experts that received a token are read.
        num_active_experts = int(args.topk_ids.unique().numel())
        weight_bytes = 1 if is_fp8 else 2
        total_bytes = (num_active_experts * 3 * intermediate_size * hidden_size * weight_bytes +
                       num_routed_tokens * hidden_size * 2 + num_tokens * hidden_size * 2)
        tflops = lambda ms: total_flops * 1e-12 / (ms * 1e-3)
        gbps = lambda ms: total_bytes * 1e-9 / (ms * 1e-3)

        return (gbps(mean_ms), gbps(max_ms), gbps(min_ms)), (tflops(mean_ms), tflops(max_ms), tflops(min_ms)), cv

    return benchmark


if __name__ == '__main__':
    get_benchmark().run(show_plots=False, print_data=True)
