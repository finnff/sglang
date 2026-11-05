"""Weight-only FP8 GEMM for small-M DFlash draft linears and the derived draft head.

Ported from SpecPilot's dflash_de_head.py (Apache-2.0): per-row e4m3 weights, bf16
activations, dequantized in registers ahead of the tensor-core dot.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

_FP8_MAX = 448.0
_MAX_BLOCK_M = 64


@triton.jit
def _w8a16_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n < N
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + (k0 + offs_k)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc += tl.dot(x, tl.trans(w.to(tl.bfloat16)))
    s = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc * s[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def _pick_config(n: int, k: int) -> Tuple[int, int, int, int]:
    """(block_n, block_k, num_warps, num_stages) for M <= 64 on sm_120's 99 KB of smem."""
    block_k = 256 if k % 256 == 0 else 128
    return 32, block_k, 4, 3


def _smem_bytes(block_m, block_n, block_k, stages) -> int:
    return stages * (block_m * block_k * 2 + block_n * block_k * 2)


def w8a16_gemm(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """x [M, K] bf16, weight [N, K] e4m3 row-major, scale [N] fp32 -> [M, N] bf16."""
    m, k = x.shape
    n = weight.shape[0]
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    if m == 0:
        return out
    block_n, block_k, num_warps, num_stages = _pick_config(n, k)
    if k % block_k:
        raise ValueError(f"K={k} must be a multiple of block_k={block_k}")
    for m0 in range(0, m, _MAX_BLOCK_M):
        rows = min(_MAX_BLOCK_M, m - m0)
        block_m = max(16, triton.next_power_of_2(rows))
        stages = num_stages
        bk = block_k
        while _smem_bytes(block_m, block_n, bk, stages) > 88 * 1024:
            if stages > 2:
                stages -= 1
            else:
                bk //= 2
        _w8a16_kernel[(triton.cdiv(n, block_n),)](
            x[m0:],
            weight,
            scale,
            out[m0:],
            rows,
            n,
            k,
            x.stride(0),
            weight.stride(0),
            out.stride(0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=bk,
            num_warps=num_warps,
            num_stages=stages,
        )
    return out


def quantize_rows_fp8(
    weight: torch.Tensor, chunk: int = 8192
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row amax e4m3 copy in row chunks: -> (q [N, K] e4m3, scale [N] fp32)."""
    n, k = weight.shape
    q = torch.empty((n, k), device=weight.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((n,), device=weight.device, dtype=torch.float32)
    for r0 in range(0, n, chunk):
        w = weight[r0 : r0 + chunk].float()
        s = (w.abs().amax(dim=1) / _FP8_MAX).clamp_min(1e-12)
        q[r0 : r0 + chunk] = (w / s[:, None]).clamp_(-_FP8_MAX, _FP8_MAX).to(q.dtype)
        scale[r0 : r0 + chunk] = s
    return q, scale
