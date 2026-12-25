"""Shared helpers for the SGLang attention benchmarks."""

import torch

# (H_Q, H_KV, D) head configurations of the dense (MHA/GQA) attention layers.
# The first three are the original benchmark shapes (only Qwen3-8B matches an e2e model);
# the rest are the remaining e2e models.
DENSE_HEAD_CONFIGS = [(32, 8, 128),  # Qwen3-8B
                      (32, 32, 96),  # original shape, no e2e model
                      (28, 4, 128),  # original shape, no e2e model
                      (12, 2, 128),  # Qwen2.5-1.5B
                      (16, 4, 256),  # Qwen3.5-4B (full-attention layers)
                      (10, 10, 128),  # DeepSeek-OCR
                      ]

# DeepSeek-V2-Lite, absorbed MLA: all 16 query heads attend to one latent KV head. Q/K are
# kv_lora_rank (512) + qk_rope_head_dim (64) = 576 wide, while V and the output are 512 wide.
MLA_HEAD_CONFIG = (16, 1, 576)
MLA_QK_DIM = 576
MLA_V_DIM = 512


def get_v_dim(head_dim: int) -> int:
    """Value/output head dim for a Q/K head dim ``head_dim``.

    It equals ``head_dim`` except for MLA, where V is narrower than Q/K. Deriving it from ``D`` keeps ``D``
    alone enough to identify a row in the benchmark reports.
    """
    return MLA_V_DIM if head_dim == MLA_QK_DIM else head_dim


def repeat_kv_heads(x: torch.Tensor, num_q_heads: int) -> torch.Tensor:
    """Expand grouped-query KV heads to match the number of query heads.

    ``x`` is a ``[tokens, num_kv_heads, head_dim]`` tensor. When ``num_kv_heads``
    already equals ``num_q_heads`` it is returned unchanged; otherwise each KV
    head is repeated ``num_q_heads // num_kv_heads`` times along the head axis.
    """
    if x.shape[1] == num_q_heads:
        return x
    return torch.repeat_interleave(x, num_q_heads // x.shape[1], dim=1)
