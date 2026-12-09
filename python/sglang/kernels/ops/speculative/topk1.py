from __future__ import annotations

import torch
import triton
import triton.language as tl

_DRAFT_TOPK1_BLOCK = 8192


@triton.jit
def _draft_topk1_partial_argmax_kernel(
    logits,
    partial_vals,
    partial_indices,
    logits_row_stride,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # int64 row base: row * stride overflows int32 once bs * vocab reaches 2^31.
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < vocab_size
    vals = tl.load(
        logits + row * logits_row_stride + offsets,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    # Keep NaNs on valid lanes from selecting the masked tail.
    vals = tl.where(vals == vals, vals, -1e30)

    max_val = tl.max(vals, axis=0)
    local_index = tl.argmax(vals, axis=0)
    out_offset = row * num_splits + split
    tl.store(partial_vals + out_offset, max_val)
    tl.store(partial_indices + out_offset, split * BLOCK + local_index)


@triton.jit
def _draft_topk1_finalize_kernel(
    partial_vals,
    partial_indices,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    num_splits: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_splits
    vals = tl.load(
        partial_vals + row * num_splits + offsets,
        mask=mask,
        other=-float("inf"),
    )

    split = tl.argmax(vals, axis=0)
    index = tl.load(partial_indices + row * num_splits + split).to(tl.int64)
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)

    position = tl.load(positions + row)
    tl.store(positions + row, position + 1)


def draft_topk1_postprocess(
    next_token_logits: torch.Tensor,
    positions: torch.Tensor,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
):
    """Argmax draft logits for topk=1 and advance positions.

    PyTorch eager argmax reduces each row with too little parallelism for the
    GLM/DSV4 vocab widths in CUDA graph replay. This split reduction exposes
    the vocab dimension across CTAs, then finalizes one token per row.

    If ``draft_tokens`` is given, the finalize kernel also stores the argmax
    into ``draft_tokens[:, draft_token_column]``, mutating the caller-owned
    buffer in place. ``topk_p`` is returned as constant 1.0: topk=1 drafting
    is greedy and the chain probabilities are unused downstream.
    """
    assert next_token_logits.ndim == 2
    assert next_token_logits.stride(1) == 1
    assert positions.ndim == 1
    assert positions.is_contiguous()
    assert positions.shape[0] == next_token_logits.shape[0]
    assert positions.device == next_token_logits.device
    write_draft_token = draft_tokens is not None
    if write_draft_token:
        assert draft_tokens.ndim == 2
        assert draft_tokens.dtype == torch.long
        assert draft_tokens.device == next_token_logits.device
        assert draft_tokens.shape[0] == next_token_logits.shape[0]
        assert draft_tokens.stride(1) == 1
        assert 0 <= draft_token_column < draft_tokens.shape[1]

    bs, vocab_size = next_token_logits.shape
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=next_token_logits.device)
    topk_index = torch.empty(
        (bs, 1), dtype=torch.int64, device=next_token_logits.device
    )
    if bs == 0:
        return topk_p, topk_index

    block = _DRAFT_TOPK1_BLOCK
    num_splits = triton.cdiv(vocab_size, block)
    partial_vals = torch.empty(
        (bs, num_splits), dtype=torch.float32, device=next_token_logits.device
    )
    partial_indices = torch.empty(
        (bs, num_splits), dtype=torch.int32, device=next_token_logits.device
    )

    _draft_topk1_partial_argmax_kernel[(bs, num_splits)](
        next_token_logits,
        partial_vals,
        partial_indices,
        next_token_logits.stride(0),
        vocab_size,
        num_splits,
        BLOCK=block,
        num_warps=8,
    )
    # Dummy operand for the disabled draft-token slot: the pointer must be
    # valid even though the kernel never dereferences it (gated off by
    # WRITE_DRAFT_TOKEN).
    _draft_topk1_finalize_kernel[(bs,)](
        partial_vals,
        partial_indices,
        topk_p,
        topk_index,
        positions,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        num_splits,
        WRITE_DRAFT_TOKEN=write_draft_token,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=1,
    )
    return topk_p, topk_index


def draft_topk1_argmax_only(next_token_logits: torch.Tensor):
    """Select top-k=1 without mutating caller-owned positions."""
    # The upstream finalizer always advances positions. Draft-extend has already
    # consumed its positions, so absorb that side effect in a discarded buffer.
    scratch_positions = torch.zeros(
        next_token_logits.shape[0],
        dtype=torch.long,
        device=next_token_logits.device,
    )
    return draft_topk1_postprocess(next_token_logits, scratch_positions)


_SHARDED_TOPK1_BLOCK = 2048


@triton.jit
def _draft_topk1_pack_for_ar_kernel(
    partial_vals,
    partial_indices,
    ar_buf,
    bs,
    bs_padded,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    local_vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    in_bounds = row < bs
    offsets = tl.arange(0, BLOCK_S)
    mask = in_bounds & (offsets < num_splits)
    vals = tl.load(
        partial_vals + row * num_splits + offsets,
        mask=mask,
        other=-float("inf"),
    )
    split = tl.argmax(vals, axis=0)
    zero = tl.full((), 0.0, tl.float32)
    max_val = tl.where(in_bounds, tl.max(vals, axis=0) + 0.0, zero)
    local_idx = tl.load(
        partial_indices + row * num_splits + split,
        mask=in_bounds,
        other=0,
    )
    global_idx = tl.where(
        in_bounds,
        (rank * local_vocab_size + local_idx).to(tl.float32),
        zero,
    )

    # Write [max_val, global_idx] to this rank's slot and 0.0 to all peer slots
    # so a single floating-point all_reduce (sum) gathers every rank's pair.
    stride_rank = tl.cast(bs_padded, tl.int64) * 2
    for d in tl.static_range(world_size):
        base = d * stride_rank + row * 2
        if d == rank:
            tl.store(ar_buf + base, max_val)
            tl.store(ar_buf + base + 1, global_idx)
        else:
            tl.store(ar_buf + base, zero)
            tl.store(ar_buf + base + 1, zero)


@triton.jit
def _draft_topk1_merge_ranks_kernel(
    ar_out,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    bs_padded,
    world_size: tl.constexpr,
    BLOCK_W: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    ADVANCE_POS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    stride_rank = tl.cast(bs_padded, tl.int64) * 2
    d = tl.arange(0, BLOCK_W)
    mask = d < world_size
    vals = tl.load(
        ar_out + d * stride_rank + row * 2,
        mask=mask,
        other=-float("inf"),
    )
    # Lowest rank wins on tie -> lowest global index, matching torch.argmax.
    best_rank = tl.argmax(vals, axis=0).to(tl.int64)
    win_idx = tl.load(ar_out + best_rank * stride_rank + row * 2 + 1).to(tl.int64)

    tl.store(topk_index + row, win_idx)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, win_idx)
    if ADVANCE_POS:
        pos = tl.load(positions + row)
        tl.store(positions + row, pos + 1)


def draft_topk1_sharded_postprocess(
    local_logits: torch.Tensor,
    tp_group,
    positions: torch.Tensor | None = None,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
):
    """TP-sharded topk=1 draft argmax using a tiny push-only all_reduce instead of
    gathering full draft logits across TP ranks.

    Bit-identical to ``draft_topk1_postprocess(all_gather(local_logits))``.
    """
    assert local_logits.ndim == 2
    assert local_logits.stride(1) == 1
    advance_pos = positions is not None
    if advance_pos:
        assert positions.ndim == 1
        assert positions.is_contiguous()
        assert positions.shape[0] == local_logits.shape[0]
        assert positions.device == local_logits.device
    write_draft_token = draft_tokens is not None
    if write_draft_token:
        assert draft_tokens.ndim == 2
        assert draft_tokens.dtype == torch.long
        assert draft_tokens.device == local_logits.device
        assert draft_tokens.shape[0] == local_logits.shape[0]
        assert draft_tokens.stride(1) == 1
        assert 0 <= draft_token_column < draft_tokens.shape[1]

    bs, local_vocab_size = local_logits.shape
    world_size = tp_group.world_size
    rank = tp_group.rank_in_group
    assert world_size * local_vocab_size <= (1 << 24), (
        f"Global draft vocab {world_size * local_vocab_size} exceeds exact fp32 integer range"
    )

    device = local_logits.device
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=device)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=device)
    if bs == 0:
        return topk_p, topk_index

    block = _SHARDED_TOPK1_BLOCK
    num_splits = triton.cdiv(local_vocab_size, block)
    partial_vals = torch.empty((bs, num_splits), dtype=torch.float32, device=device)
    partial_indices = torch.empty((bs, num_splits), dtype=torch.int32, device=device)

    _draft_topk1_partial_argmax_kernel[(bs, num_splits)](
        local_logits,
        partial_vals,
        partial_indices,
        local_logits.stride(0),
        local_vocab_size,
        num_splits,
        BLOCK=block,
        num_warps=8,
    )

    # Ensure ar_buf byte size is a multiple of 16 for CustomAllReduceV2.
    bs_padded = bs if (world_size * bs * 2) % 4 == 0 else bs + 1
    ar_buf = torch.empty((world_size, bs_padded, 2), dtype=torch.float32, device=device)
    _draft_topk1_pack_for_ar_kernel[(bs_padded,)](
        partial_vals,
        partial_indices,
        ar_buf,
        bs,
        bs_padded,
        rank=rank,
        world_size=world_size,
        local_vocab_size=local_vocab_size,
        num_splits=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        num_warps=1,
    )

    ar_out = tp_group.all_reduce(ar_buf)

    _draft_topk1_merge_ranks_kernel[(bs,)](
        ar_out,
        topk_p,
        topk_index,
        positions if advance_pos else topk_index,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        bs_padded,
        world_size=world_size,
        BLOCK_W=triton.next_power_of_2(world_size),
        WRITE_DRAFT_TOKEN=write_draft_token,
        ADVANCE_POS=advance_pos,
        num_warps=1,
    )
    return topk_p, topk_index


def draft_topk1_sharded_argmax_only(local_logits: torch.Tensor, tp_group):
    """TP-sharded topk=1 draft argmax without mutating positions."""
    return draft_topk1_sharded_postprocess(local_logits, tp_group, positions=None)
