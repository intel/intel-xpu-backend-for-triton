# SGLang XPU tests

Install SGLang and run its Triton kernel tests on Intel XPU.

## Scripts

- `install-sglang.sh` - clones SGLang at `sglang-pin.txt`, applies
  the patches below in order, uses `python/pyproject_xpu.toml`, drops
  `torch*`/`triton*`/`sglang-kernel-xpu`/`timm` from the requirements so the
  local torch and Triton survive, installs SGLang editable into
  `$TRITON_PROJ/sglang` without its Rust extensions.
- `sglang-pin.txt` - upstream commit.
- `sglang-test-fix.patch` - XPU fixes on top of the pin.
- `sglang-xpu-extend-attention.patch` - applied after it: on XPU, SGLang's
  extend attention kernel (`_fwd_kernel`) loads Q, K and V of the current chunk
  and stores O through tensor descriptors (2D block IO), with an unmasked loop
  off the diagonal and exp2, in the common causal case with no prefix or a short
  one: at least 2 new tokens per prefix token, 16 with head dim 256 (#8803).
  Head dims are multiples of 8 above 64 and up to 256, except 192. With one KV
  head, rows must also be multiples of 64 bytes.
  Before Xe2 (Data Center GPU Max), calls with a prefix at head dims 104 to 128
  also need at least 16384 query heads * new tokens in the batch. Every other
  call keeps the pointer path, and so does `SGLANG_TRITON_XPU_TENSOR_DESC=0`. It
  adds `test_extend_attention_no_prefix`,
  `test_extend_attention_xpu_unpaged_prefix`, `test_tensor_desc_row_pitch`,
  `test_use_tensor_desc_conditions` and `test_xpu_before_xe2`.
- `sglang-xpu-extend-attention-paged.patch` - applied after it: when the caller
  also passes the new tokens' KV slots (the Triton attention backend does, on
  XPU) and the page size is a multiple of 16, a separate kernel
  (`_fwd_kernel_xpu_paged`) reads every key, prefix and extend, from the paged KV
  pool through tensor descriptors, whatever the prefix length (#8803). Each warp
  ends its loops at its own last row, so none computes keys that the causal mask
  drops for all its rows. The kernel runs 256-row programs from 256 new tokens
  and 768 tokens in all per sequence, on average, if the page size is a multiple
  of 32 (64 with head dim 96), else 128-row ones. It adds
  `test_extend_attention_xpu_paged_pool`,
  `test_extend_attention_xpu_paged_256_rows`, `test_xpu_paged_config`,
  `test_extend_attention_xpu_paged_fallback`, and in the dense backend tests
  `test_xpu_extend_reads_the_paged_pool` and
  `test_xpu_extend_without_saved_kv_keeps_today_path`.
  The patch also changes SGLang's default `--page-size` on XPU from 1 to 64 when
  the prefill attention backend is Triton, because the kernel cannot run at 1
  (#9403). An explicit `--page-size` wins. The default stays 1, with a warning,
  for settings that do not work with 64: a `--chunked-prefill-size` that is not a
  multiple of 64, NGRAM speculative decoding with
  `--speculative-ngram-max-bfs-breadth` above 1 (its default is 10), and the Mamba
  radix cache in `no_buffer` mode or with a `--mamba-track-interval` that is not a
  multiple of 64. The prefix cache reuses whole pages, so with 64 up to 63
  matching tokens per request are computed again. `test_xpu_triton_page_size.py`
  checks these rules.
- `sglang-xpu-extend-attention-max.patch` - applied after it: settings of that
  kernel for GPUs before Xe2 (Data Center GPU Max, #8803). It runs 256-row
  programs from 256 new tokens (and 1536 tokens in all with head dim 128) per
  sequence, else 128-row ones that keep 32-key tiles if the page fits them. Head
  dim 256 has no early end per warp, and nothing uses `dot_b_load_one_k_step`. It
  adds `test_extend_attention_xpu_paged_before_xe2`.
- `sglang-xpu-decode-attention.patch` - applied after it: on Xe2 and newer, decode
  attention with a page size that is a multiple of 64 runs as one kernel launch per
  layer (`_decode_kernel_xpu_paged` in `decode_attention_xpu.py`) that reads 64 KV
  slots at a time through tensor descriptors, instead of the two launches of
  `decode_attention.py`. When a request is longer than 1536 tokens and the batch
  leaves at least half of the Xe-cores idle, each request is split over 8
  work-groups, which `_fwd_kernel_stage2` merges. It covers grouped-query attention
  (2 to 16 query heads per KV head) with head dim 64, 128 or 256 in bf16 or fp16 and
  no sliding window; everything else, and `SGLANG_TRITON_XPU_TENSOR_DESC=0`, keeps
  the two launches. It adds `test_decode_attention_xpu_paged`,
  `test_xpu_paged_decode_num_splits`, `test_xpu_paged_decode_applies`, and in the
  dense backend tests `test_xpu_decode_reads_the_paged_pool`,
  `test_xpu_decode_keeps_today_path` and `test_xpu_decode_conditions`.
- `sglang-xpu-mla-decode-attention.patch` - applied after it: on Xe2 and newer, MLA
  decode attention of DeepSeek V2, V3 and R1 (512 latent and 64 rotary columns) with
  a page size that is a multiple of 64 runs in `_decode_kernel_xpu_paged_mla`
  (`decode_attention_xpu_mla.py`), which reads 64 KV slots at a time through tensor
  descriptors and the latent in four chunks of columns (#8909). It splits each request
  over up to 16 work-groups, fewer in larger batches, which `_fwd_kernel_stage2`
  merges. It takes bf16 and fp16; everything else, and
  `SGLANG_TRITON_XPU_TENSOR_DESC=0`, keeps the kernels of `decode_attention.py`. It
  adds `test_decode_attention_xpu_paged_mla`, `test_xpu_paged_mla_decode_applies`,
  `test_xpu_paged_mla_num_splits` and, in `unittests/mla/test_triton.py`,
  `TestTritonMLAXPUPagedDecode`.
- `install-sgl-kernel-xpu.sh` - builds `sgl-kernel-xpu` at
  `sgl-kernel-xpu-pin.txt` and installs the wheel, providing the `sgl_kernel`
  module. **BMG/Xe2 only**; see `sgl_kernel` below.
- `sgl-kernel-xpu-pin.txt` - upstream `sgl-project/sgl-kernel-xpu` commit.

`import sglang` needs torchvision, which `install-sglang.sh` does not install.
CI builds it from `pytorch/.github/ci_commit_pins/vision.txt`.

## Suites

One flag per kernel family, each with its own `TRITON_TEST_SUITE` and skip list
`scripts/skiplist/<arch>/sglang_<family>.txt`. `--sglang` runs all of them.

| Flag | Test files, relative to `sglang/test/` |
|---|---|
| `--sglang-attention` | `registered/attention/test_create_kvindices.py`, `registered/attention/test_triton_attention_kernels.py`, `registered/attention/unittests/dense/test_triton.py`, `registered/attention/unittests/mla/test_triton.py::TestTritonMLAXPUPagedDecode`, `registered/kernels/ops/attention/test_compute_position.py`, `registered/unit/server_args/test_xpu_triton_page_size.py` |
| `--sglang-quant` | `registered/kernels/ops/quantization/test_fp8_kernel.py`, `test_awq_dequant.py`, `registered/kernels/ops/gemm/test_triton_scaled_mm.py` |
| `--sglang-moe` | `registered/moe/test_fused_moe.py`, `registered/kernels/ops/lora/test_fused_moe_lora_kernel.py` |
| `--sglang-mamba` | `registered/layers/mamba/test_causal_conv1d.py`, `test_mamba_ssm.py`, `test_mamba_ssm_ssd.py` |
| `--sglang-gdn` | `registered/attention/test_chunk_gated_delta_rule.py`, `test_gdn_fused_split_head_ratios.py`, `test_gdn_prefill_layout.py`, `registered/kernels/ops/attention/test_gdn_mis_output.py`, `registered/kernels/ops/elementwise/test_sigmoid_gate_mul.py`, `manual/layers/test_fused_sigmoid_mul.py`, `registered/kernels/ops/layernorm/test_fused_qk_gemma_rmsnorm_gate.py` |
| `--sglang-kda` | `registered/attention/test_kda_kernels.py` |
| `--sglang-spec` | `registered/spec/dspark/test_dspark_kernel_parity.py` |
| `--sglang-memory` | `registered/kernels/ops/memory/test_paged_allocator.py`, `test_write_req_to_token_pool.py` |
| `--sglang-diffusion` | `registered/kernels/ops/diffusion/test_layout.py`: `test_cat_pad_channels_last_3d_bitwise`, `test_dup_up3d_add_bitwise`; `registered/kernels/ops/diffusion/test_rotary_embedding.py` |
| `--sglang-e2e` | `registered/xpu/test_xpu_basic.py` |

Two things to know before editing this:

- Suites run without `-n`. With `-n 4` the attention tests crash an xdist worker
  with a GPU page fault on a single-GPU runner.
- Skip list node ids start at `registered/`, not `test/registered/`: SGLang ships
  `test/pytest.ini`, so `sglang/test` is the pytest rootdir.

## Kernel coverage

Kernel paths are relative to `sglang/python/sglang/`. SGLang moved all Triton
kernels to `kernels/ops/` (RFC #29630), so recheck them after a pin bump.

`--sglang-attention`, the highest-value suite - the first six rows are what
`srt/layers/attention/triton_backend.py` imports:

| Kernels | Source |
|---|---|
| `decode_attention_fwd`, `_normal`, `_grouped` | `kernels/ops/attention/decode_attention.py` |
| `decode_attention_fwd_xpu_paged` | `kernels/ops/attention/decode_attention_xpu.py` |
| `decode_attention_fwd_xpu_paged_mla` | `kernels/ops/attention/decode_attention_xpu_mla.py` |
| `extend_attention_fwd`, `_unified`, `build_unified_kv_indices` | `kernels/ops/attention/extend_attention.py` |
| `context_attention_fwd` | `kernels/ops/attention/prefill_attention.py` |
| `create_flashinfer_kv_indices_triton` | `kernels/ops/attention/kv_indices.py` |
| `get_num_kv_splits_triton` | `kernels/ops/attention/metadata.py` |
| `compute_position_kernel` | `kernels/ops/attention/position.py` |

`unittests/dense/test_triton.py` is the second source of coverage for the first
seven rows, except the MLA one, and the only one that reaches
`get_num_kv_splits_triton`. Instead of calling the kernels directly it drives
`RadixAttention` through the real `TritonAttnBackend` and compares against
HF-style torch reference modules, so it also covers the metadata builders, page
sizes 1/16/32, CUDA-graph decode, split-op extend and spec-verify. Measured
launches for one run: `_fwd_kernel` 55, `_fwd_kernel_stage2` 41,
`_fwd_kernel_stage1` 34, `create_flashinfer_kv_indices_triton` 70,
`get_num_kv_splits_triton` 22, `_fwd_grouped_kernel_stage1` 7.

Upstream gates it on `torch.cuda.is_available()` and registers it for CUDA and
ROCm only; `sglang-test-fix.patch` makes the gate, the RNG seeding and the
capture stream device-agnostic via `get_device_module()` and adds
`register_xpu_ci`. Those hunks are written to be upstreamable as-is.

No SGLang test checks `compute_position_kernel`, so `sglang-test-fix.patch` adds
`test_compute_position.py`. It compares `compute_position_triton` exactly with
`compute_position_torch`, the path non-Triton backends take, for single and
batched prefills and for cached prefixes with lengths around the kernel's
512-wide block.

`--sglang-quant`:

| Kernels | Source |
|---|---|
| `per_token_group_quant_fp8` | `kernels/ops/quantization/fp8_kernel.py` |
| `triton_scaled_mm` | `kernels/ops/gemm/fp8_kernel.py` |
| `awq_dequantize` | `kernels/ops/quantization/awq_triton.py` |

`--sglang-moe`:

| Kernels | Source |
|---|---|
| `fused_moe_lora` | `kernels/ops/lora/moe/fused_moe_lora_kernel.py` |

`--sglang-mamba`. causal conv1d is shared with GDN and KDA, so this suite covers
those paths too:

| Kernels | Source |
|---|---|
| `causal_conv1d_fn`, `causal_conv1d_update` | `kernels/ops/mamba/causal_conv1d_triton.py` |
| `selective_state_update` | `kernels/ops/mamba/triton_ops/mamba_ssm.py` |
| `mamba_chunk_scan_combined`, chunk-cumsum / chunk-state / chunk-scan / state-passing / bmm chain, `chunk_state_varlen` | `kernels/ops/mamba/triton_ops/ssd_*.py` |

`--sglang-gdn`, the only SGLang Triton test upstream registers for XPU
(`register_xpu_ci(est_time=900)`):

| Kernels | Source |
|---|---|
| `chunk_gated_delta_rule` | `kernels/ops/attention/fla/chunk.py` |
| `chunk_gated_delta_rule_fwd_h` | `kernels/ops/attention/fla/chunk_delta_h.py` |
| `chunk_gated_delta_rule_fwd_intra` | `kernels/ops/attention/fla/chunk_fwd.py` |
| `chunk_fwd_o` | `kernels/ops/attention/fla/chunk_o.py` |
| `chunk_local_cumsum` | `kernels/ops/attention/fla/cumsum.py` |
| `recompute_w_u_fwd` | `kernels/ops/attention/fla/wy_fast.py` |
| `fused_recurrent_gated_delta_rule` | `kernels/ops/attention/fla/fused_recurrent.py` |

`fla/chunk.py` and `fla/kda.py` reroute two of these to
`srt/hardware_backend/xpu/kernels/fla/` under `if is_intel:`. The detector reads
`triton.runtime.driver.active.get_current_target().backend` and swallows
`BaseException`, falling back to `"cpu"` - a target-reporting regression in the
fork silently picks the NVIDIA kernels instead of failing.

The suite also covers the other Triton kernels of the Qwen3.5 hybrid layers
(`srt/models/qwen3_5.py`), which XPU runs through Triton:

| Kernels | Source | Test |
|---|---|---|
| `fused_qkvzba_split_reshape_cat_contiguous_kernel` | `kernels/ops/attention/triton_gdn_fused_proj.py` | `test_gdn_fused_split_head_ratios.py` |
| `fused_qkv_split_gdn_prefill_kernel` | `kernels/ops/attention/triton_gdn_fused_proj.py` | `test_gdn_mis_output.py`, `test_gdn_prefill_layout.py` |
| `_layer_norm_fwd_1pass_kernel` | `kernels/ops/attention/fla/layernorm_gated.py` | `test_gdn_prefill_layout.py` |
| `_fused_qk_gemma_rmsnorm_gate_kernel` | `srt/models/utils.py` | `test_fused_qk_gemma_rmsnorm_gate.py` |
| `_fused_sigmoid_mul_kernel` | `kernels/ops/elementwise/elementwise.py` | `test_sigmoid_gate_mul.py`, `test_fused_sigmoid_mul.py` |

Upstream registers these tests for CUDA or ROCm only and hardcodes `"cuda"`;
`sglang-test-fix.patch` switches them to `get_device()` and adds
`register_xpu_ci`. It also turns on two GDN paths that upstream keeps off on
XPU, so that their tests run:

- GDN multi-item scoring (four `test_gdn_mis_output.py` tests). `gdn_triton.py`
  rejects the mapped output on XPU, although XPU runs the upstream `chunk_fwd_o`
  that writes it. The XPU `chunk_gated_delta_rule_fwd_h` rejects
  `inplace_update=False` because it keeps `h` in the state slot between chunks;
  the patch gives it a private copy of the slots instead. The tests pass int64
  slots, which `causal_conv1d_fn_xpu` (sgl-kernel-xpu) rejects, so the patch
  casts them to int32 as the CUDA wrapper does.
- The prefill conv block table (`test_compact_prefill_conv_matches_rectangular_output_and_cache`),
  which `gdn_backend.py` builds, and the test checks, only on CUDA. Without
  sgl-kernel-xpu, XPU runs the same Triton `causal_conv1d_fn`, so the patch
  turns the table on there. With it (BMG CI), `causal_conv1d_fn_xpu` ignores
  the table, so the table stays off and the test is skipped. On the Triton
  path, with 8192 channels and the table shared by 24 layers, it is 1.3-4.2x
  faster for skewed mixed batches (one long prefill plus 63-255 decodes) on
  Max 1550 and B580, and about even for the 8-sequence batch of the test.

The patch also adds a barrier at the end of the chunk loop of the XPU
`chunk_gated_delta_rule_fwd_h` kernel. The kernel stores `h` to global memory and
reloads it for the next chunk with a different split between warps, so without
the barrier it can read old values.

`test_fused_split_qk_norm_matches_existing_rounding` allows 1 ULP on XPU, like
its 198-token variant, because the two kernels sum in a different order.

`test_gdn_decode_fused_proj_conv.py` is left out: the fused decode
projection/conv kernel needs CUDA tensors, and XPU decode falls back to
`fused_qkvzba_split_reshape_cat_contiguous`.

`test_fused_sigmoid_mul.py` is the exception: it is in `test/manual/`, upstream
does not register it for any CI, and it already uses `get_device()`, so it needs
no patch. It is the only test of the gate `qwen3_5.py` passes, a 3D strided view
(`torch.chunk` of the interleaved q/gate, head_dim 256);
`test_sigmoid_gate_mul.py` only tests 2D gates.

`--sglang-kda`:

| Kernels | Source |
|---|---|
| `fused_recurrent_kda`, `kda_gate_chunk_cumsum`, `chunk_kda_scaled_dot_kkt_fwd` | `kernels/ops/attention/fla/kda.py` |
| `fused_recurrent_kda_packed_decode` | `kernels/ops/attention/fla/fused_recurrent.py` |
| `fused_sigmoid_gating_delta_rule_update` | `kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py` |
| `chunk_local_cumsum` | `kernels/ops/attention/fla/cumsum.py` |

`--sglang-spec`:

| Kernels | Source |
|---|---|
| `pad_verify_lens_to_bucket`, `build_qo_indptr` | `kernels/ops/speculative/ragged_verify_kernels.py` |
| `expand_prefill_causally`, `build_page_table_positions`, `build_causal_swa_page_indices` | `kernels/ops/attention/dsv4/attn_metadata_kernels.py` |
| `dspark_accept`, `dspark_attn_metadata`, `dspark_draft_model`, `dspark_schedule`, `dspark_verify_window` | `kernels/ops/speculative/dspark/` |

`--sglang-memory`. The paged KV allocator, used whenever `page_size > 1`. The
test checks every output slot against a scalar oracle, with sentinels for
out-of-range writes, over batch sizes 1-513 (below, at and above the kernels'
256-wide `BLOCK_BS`), page sizes 1/16/128 and int32/int64 lengths, and asserts that
a growing batch does not compile a new variant. Upstream gates it on `torch.cuda.is_available()`
and hardcodes `device="cuda"`; `sglang-test-fix.patch` switches both to
`get_device_module()`/`get_device()` and adds `register_xpu_ci`:

| Kernels | Source |
|---|---|
| `alloc_extend_kernel`, `alloc_decode_kernel` | `kernels/ops/memory/allocator.py` |
| `write_req_to_token_pool_triton` | `kernels/ops/memory/common.py` |

No SGLang test checks `write_req_to_token_pool_triton`, so `sglang-test-fix.patch`
adds `test_write_req_to_token_pool.py`. It launches the kernel the way
`write_cache_indices` does and compares the whole `req_to_token` table, `-1`
sentinels included, with the loop `write_cache_indices` runs without Triton.

`--sglang-diffusion`, the Wan2.2 T2V/I2V kernels of #9050: the causal-VAE cache
kernels of VAE encode and decode, and the DiT RoPE:

| Kernels | Source |
|---|---|
| `_cat_pad_cl3d` (`cat_pad_channels_last_3d`), `_dup_up3d_add_kernel` (`dup_up3d_add`) | `kernels/ops/diffusion/layout/wan_causal_cache_triton.py` |
| `_rotary_embedding_kernel` (`apply_rotary_embedding`) | `kernels/ops/diffusion/rope/rotary_triton.py` |

The two `test_layout.py` tests compare bitwise against the aten chain the kernels replace. The rest
of `test_layout.py` tests other kernels, outside #9050, and is not run. Some of
them are CUDA-only (FlashAttention varlen, the CUDA causal-Conv3d JIT, the USP
head-merge JIT), and the NHWC upsample test hardcodes `"cuda"` although the
kernel is Triton. The Triton tests for `head_group_copy_triton.py`,
`ulysses_qkv_triton.py` and `varlen_pack_pad_triton.py` already pass on XPU with
the patch applied. `test_wan_cached_conv_chunk_loop_bitwise` reaches `_cat_pad_cl3d` through the Wan
VAE too, but needs `sgl_kernel` (`multimodal_gen/runtime/layers/activation.py`)
and `cache_dit`, so it is left out as well. `sglang-test-fix.patch` makes the
device, the module gate and the RNG seeding device-agnostic, and
`install-sglang.sh` installs `imageio` and `diffusers` from the diffusion extra,
which the file's `sglang.multimodal_gen` imports need.

No SGLang test checks `_rotary_embedding_kernel` (upstream only tests the torch
fallback, on CPU), so `sglang-test-fix.patch` adds `test_rotary_embedding.py`.
It compares `apply_rotary_embedding` with `apply_rotary_embedding_native` run in
fp32 for Wan2.2 A14B's 40 heads of 128 (10 per rank at TP=4), and checks that
`select_impl` kept the Triton kernel.

`--sglang-e2e`. The only suite that runs a real forward pass, so the only one
that reaches these two through `ForwardBatch.init_new` and `alloc_for_extend`.
Their values are checked by `test_compute_position.py` and
`test_write_req_to_token_pool.py` in the attention and memory suites:

| Kernels | Source |
|---|---|
| `compute_position_kernel` | `kernels/ops/attention/position.py` |
| `write_req_to_token_pool_triton` | `kernels/ops/memory/common.py` |

It also re-covers the attention kernels through the serving path. Measured
launches for one `bench_one_batch` run on Max 1100: `_fwd_grouped_kernel_stage1`
168, `_fwd_kernel_stage2` 168, `_fwd_kernel` 56, `create_flashinfer_kv_indices_triton`
8, `get_num_kv_splits_triton` 6, `compute_position_kernel` 2,
`write_req_to_token_pool_triton` 2.

Two things it does not give you. It asserts `decode_throughput > 0`, so it catches
a crash or a compile failure in those kernels but not a wrong value. And it needs
model weights (`Qwen/Qwen2.5-1.5B-Instruct`, ungated) plus a server launch, so it
is slower and less hermetic than the kernel suites - hence its own CI entry rather
than joining `sglang-rest`.

## Results on Max 1550

Local run at the current pin, one suite at a time. The skip lists come from it.

| Suite | Result | Time |
|---|---|---|
| `--sglang-attention` | 63 passed, 3 skipped upstream | 318s |
| `--sglang-quant` | 4 passed, 173 subtests | 59s |
| `--sglang-moe` | 10 passed, 408 subtests | 150s |
| `--sglang-mamba` | 1091 passed, 18 skipped upstream | 1501s |
| `--sglang-gdn` | `test_chunk_gated_delta_rule.py`: 33 passed, 1 skipped upstream; the other six files: 355 passed, 1 xfailed | 170s |
| `--sglang-kda` | 16 passed, 7 skipped (6 CUDA-only, 1 ROCm-only) | 1574s |
| `--sglang-spec` | 1 passed, 19 subtests | 25s |
| `--sglang-memory` | 5 passed, 120 subtests | 35s |
| `--sglang-diffusion` | 63 passed | 50s |
| `--sglang-e2e` | not measured locally - needs model weights and a server launch | - |

## Known gaps

- **`sgl_kernel`** (#8013), provided by `install-sgl-kernel-xpu.sh` on BMG only.
  Without it SGLang's `ModelRegistry` catches the `ImportError` and drops 208 of
  219 architectures, leaving 11 encoder/embedding models, so the e2e suite cannot
  load one: Qwen2 falls back to `TransformersForCausalLM`, which is dropped too.
  Three unguarded imports account for all of it, measured at pin `771e613d96`
  with the `activation.py` guard applied - `srt/layers/layernorm.py:102` (156
  models), `srt/layers/rotary_embedding/base.py:75` (161 once layernorm is
  fixed), `srt/layers/attention/vision.py:76` (41). Because of this the
  `sglang-e2e` matrix entry only exists where `install_sgl_kernel_xpu` is set:
  the suite passes on BMG and fails on PVC at `ValueError: Model architectures
  ['TransformersForCausalLM'] are not supported for now`. Guarding the three
  imports would let it run on PVC too, but `RMSNorm.forward_xpu` calls
  `rmsnorm`/`fused_add_rmsnorm` directly, so that needs real torch fallbacks
  rather than deferred import errors.

  `install-sglang.sh` strips the `sglang-kernel-xpu==0.7.0` requirement together
  with the `torch==2.14.0+xpu` pin: the requirement resolves to a prebuilt wheel
  that upstream pairs with that torch, and the pin would replace ours. The
  out-of-band build avoids both (`--no-isolation`, and `dependencies = []`
  upstream, so nothing can replace torch or Triton).

  **No PVC.** `DPCPP_SYCL_TARGET` has no PVC value, and the kernel sources are
  architecture-gated in 79 places with no Xe-HPC branch, so there is nothing to
  target. vllm-xpu-kernels serves `max1100` and `b580` from one wheel
  (`SYCL_SUPPORTED_ARCHS` includes `intel_gpu_pvc`); this cannot.
  Upstream's only artifact is that wheel (`0.7.0` in `sgl-project/whl`,
  served through the `https://docs.sglang.io/whl/xpu/` index): PyPI only has a
  1.2 kB `sglang-kernel-xpu` 0.0.1 placeholder (PyPI `sgl-kernel` is the
  unrelated CUDA package) and the `sgl-kernel-xpu` releases have no assets.

  A `bmg` wheel does load on PVC, and the light ops fall back to SPIR-V JIT
  correctly (on Max 1550: `rmsnorm` bit-exact, `silu_and_mul` 1.2e-03 in fp16,
  `hadamard_transform` runs). The CUTLASS-SYCL kernels do not: one
  `flash_attn_varlen_func` call ran 19m44s in the JIT without finishing. So
  installing it there would trade a loud `ImportError` for a hang.

  The build is slow - at `ada8a03`, 871 ninja targets, 61m41s wall and 34
  CPU-hours at `-j32`, 7.5 GB of output, 83 `libsgl-ops-sycl-*.so`, dominated by
  the AOT CUTLASS-SYCL FMHA/MLA instantiations. `USE_SYCL_JIT=ON` is upstream's
  lever for that; it moves the cost to the first call per configuration and
  needs `icpx` at test time, which the CI shell already provides via
  `setvars.sh`.
- **CUDA-only KDA tests.** Four `test_kda_kernels.py` tests skip on XPU: SGLang
  turns packed decode off on XPU (`supports_packed_decode`, and
  `supports_packed_decode_safe_gate` is `is_cuda()`), and `match_cutedsl_decode`
  emits PTX inline asm. The Triton packed-decode kernel itself is covered by the
  direct `TestKDAPackedDecode` cases. The two `TestKDAPrefillBeyondInt32TokenOffset`
  tests are CUDA-gated upstream: they use `torch.cuda.mem_get_info` and need 20-32
  GiB.
- **Other `unittests/` families are still CUDA-gated.** Only `dense/test_triton.py`
  is enabled here. 29 more files under `registered/attention/unittests/` carry the
  same `torch.cuda.is_available()` gate, including the other Triton-backend rows
  `mla/test_triton.py`, `swa/test_triton.py`, `lightning/test_triton.py`,
  `kda/test_triton.py` and `gdn/test_triton.py`. Seven kits besides
  `speculative_draft_runner.py` also repeat the `torch.cuda` RNG pattern
  (`mla_attention.py`, `gdn_attention.py`, `kda_attention.py`, `mamba2_attention.py`,
  `lightning_attention.py`, `dsa_attention.py`, `dsv4_attention.py`). Enable one
  family at a time.
- **BMG.** `scripts/skiplist/xe2/` is a copy of `default/`; nothing measured on
  B580 yet. `--skip-list` replaces the directory instead of merging, so the
  entries have to be duplicated.
- `install-sglang.sh` pins `xgrammar==0.2.9` (SGLang's CUDA manifest); every
  upstream XPU path pins `0.1.33`.

## CI

| Workflow | Trigger |
|---|---|
| `sglang-tests-reusable.yml` | `workflow_call`, builds the wheel once, then runs the suite matrix |
| `sglang-tests.yml` | `workflow_dispatch` with runner, pin, skip list and `install_sgl_kernel_xpu` overrides |
| `sglang-tests-pvc.yml` | Thursday/Sunday, `max1100` |
| `sglang-tests-bmg.yml` | Thursday/Sunday, `b60`, `skip_list: xe2`, `install_sgl_kernel_xpu: true` |
| `on-label.yml` | label `run-sglang-tests`, both PVC and BMG (BMG leg sets `install_sgl_kernel_xpu`) |

Matrix entries, one report artifact each, aggregated by the `reports` job:

| Entry | Runs |
|---|---|
| `sglang-attention` | `--sglang-attention` |
| `sglang-quant` | `--sglang-quant` |
| `sglang-moe` | `--sglang-moe` |
| `sglang-mamba` | `--sglang-mamba` |
| `sglang-rest` | `--sglang-gdn`, `--sglang-kda`, `--sglang-spec`, `--sglang-memory`, `--sglang-diffusion` |
| `sglang-e2e` | `--sglang-e2e` |

The short suites share `sglang-rest`, like `vllm-rest`. `sglang-e2e` gets its own
entry instead, because it launches a server and downloads model weights. Each
entry installs SGLang itself, because `run_sglang_tests` calls
`install-sglang.sh` - there is no install step in the workflow as there is for
vLLM.

`install_sgl_kernel_xpu` is only set for BMG. The setup job builds the
`sgl-kernel-xpu` wheel once and uploads it, and each matrix entry installs it
with `pip install --no-deps`. The wheel is cached in `/cache`, keyed by the
`sgl-kernel-xpu` pin, AOT target, PyTorch cache key and `icpx` version, so it is
only rebuilt when one of them changes.

## Usage

```bash
# needs torch and triton installed already
bash scripts/sglang/install-sglang.sh

# optional, BMG only: provides `sgl_kernel`. Needs oneAPI.
bash scripts/sglang/install-sgl-kernel-xpu.sh

bash scripts/test-triton.sh --sglang --skip-pip-install --skip-pytorch-install
bash scripts/test-triton.sh --sglang-attention --skip-pip-install --skip-pytorch-install
bash scripts/test-triton.sh --sglang-quant --skip-pip-install --skip-pytorch-install
bash scripts/test-triton.sh --sglang-moe --skip-pip-install --skip-pytorch-install
bash scripts/test-triton.sh --sglang-mamba --skip-pip-install --skip-pytorch-install
bash scripts/test-triton.sh --sglang-gdn --skip-pip-install --skip-pytorch-install
bash scripts/test-triton.sh --sglang-kda --skip-pip-install --skip-pytorch-install
bash scripts/test-triton.sh --sglang-spec --skip-pip-install --skip-pytorch-install
bash scripts/test-triton.sh --sglang-memory --skip-pip-install --skip-pytorch-install
bash scripts/test-triton.sh --sglang-e2e --skip-pip-install --skip-pytorch-install
```

## Reference

- Issue [#7655](https://github.com/intel/intel-xpu-backend-for-triton/issues/7655)
  - the agreed kernel and test list
- Issue [#8013](https://github.com/intel/intel-xpu-backend-for-triton/issues/8013)
  - the `sgl_kernel` gap
- SGLang RFC #29630 - the `sglang.kernels` namespace
- `sgl-project/sgl-kernel-xpu` - the SYCL kernel library, built from source
