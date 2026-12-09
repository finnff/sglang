# SPDX-License-Identifier: Apache-2.0
"""SM120 routed NVFP4 MoE for 1..8 tokens on Marlin-repacked experts (W4A16)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 2048
# Per-rank intermediate size: 512 at TP1, 256 at TP2 (TP shards each expert's columns).
INTERS = (256, 512)
TOP_K = 8
MAX_TOKENS = 8
_MAX_ROUTES = MAX_TOKENS * TOP_K


@cache_once
def _module(inter: int) -> Module:
    return load_jit(
        "nvfp4_moe_lowm_sm120",
        str(inter),
        cuda_files=["moe/nvfp4_moe_lowm_sm120.cuh"],
        cuda_wrappers=[("run", f"sglang::nvfp4_moe_lowm::run<{inter}>")],
    )


def nvfp4_moe_lowm_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    g13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    g2: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Routed-expert sum [M, 2048] BF16 for M <= 8 tokens: top-8 ids int32 and
    fp32 weights, Marlin NVFP4 weights/scales and bf16 processed global scales."""
    tokens = x.shape[0]
    inter = w2.shape[1] * 16
    act = torch.empty((_MAX_ROUTES, inter), dtype=torch.bfloat16, device=x.device)
    routed = torch.empty((_MAX_ROUTES, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if out is None:
        out = torch.empty_like(x)
    _module(inter).run(
        x,
        topk_ids,
        topk_weights,
        w13,
        s13.view(torch.uint8),
        g13,
        w2,
        s2.view(torch.uint8),
        g2,
        act,
        routed,
        out,
        min(tokens * TOP_K, w13.shape[0]),
    )
    return out
