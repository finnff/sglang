"""Draft-side FP8 for DFlash2: weight-only drafter linears and a derived draft head.

Both only change what the drafter proposes. The target keeps its own weights and head
and verifies every token, so outputs stay lossless; acceptance is what can move.
"""

from __future__ import annotations

import json
import logging
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.speculative.dflash_draft_fp8 import (
    quantize_rows_fp8,
    w8a16_gemm,
)
from sglang.srt.distributed.communication_op import tensor_model_parallel_all_gather
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# Rows of the head gathered per all-gather while building the derived head.
_GATHER_ROWS = 8192


class DraftFp8LinearMethod(UnquantizedLinearMethod):
    """A subclass so the fused KV path, which screens on the unquantized method and
    has already copied the K/V rows it needs, stays enabled."""

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shape = x.shape
        out = w8a16_gemm(
            x.reshape(-1, shape[-1]), layer.weight_fp8, layer.weight_fp8_scale
        )
        return out.view(*shape[:-1], out.shape[-1])


def quantize_draft_linears(layers, *, free_qkv: bool) -> int:
    """Swap each layer's backbone linears to FP8 and return the bf16 bytes freed.

    The weights are per-rank shards, so this works under TP without any gathering.
    free_qkv is False when the unfused KV path still has to slice qkv_proj.weight.
    """
    freed = 0
    for layer in layers:
        attn, mlp = layer.self_attn, layer.mlp
        for module, free in (
            (attn.qkv_proj, free_qkv),
            (attn.o_proj, True),
            (mlp.gate_up_proj, True),
            (mlp.down_proj, True),
        ):
            if module.bias is not None:
                raise ValueError("FP8 draft linears do not support bias")
            weight = module.weight
            module.weight_fp8, module.weight_fp8_scale = quantize_rows_fp8(weight.data)
            module.quant_method = DraftFp8LinearMethod()
            if free:
                freed += weight.numel() * weight.element_size()
                weight.data = weight.data.new_empty(0)
    return freed


def load_draft_vocab(path: str) -> torch.Tensor:
    with open(path) as f:
        ids = json.load(f)["ids"]
    return torch.tensor(sorted(ids), dtype=torch.long)


class DerivedDraftHead:
    """An FP8 copy of (a subset of) the target head, used for proposals only.

    The target head is sharded in contiguous vocab ranges, but real-traffic tokens
    pile up at low ids, so keeping each rank's own rows would leave one rank reading
    most of the set. The kept ids are dealt round-robin across ranks instead, which
    needs rows from the peer's shard: they are all-gathered once here.
    """

    def __init__(self, lm_head, ids: Optional[torch.Tensor]) -> None:
        parallel = get_parallel()
        tp_size, tp_rank = int(parallel.tp_size), int(parallel.tp_rank)
        weight = lm_head.weight
        device = weight.device
        if tp_size == 1:
            part_rows = int(lm_head.org_vocab_size)
        else:
            shard = lm_head.shard_indices
            if int(shard.num_added_elements) != 0:
                raise ValueError("derived draft head does not support added vocab")
            part_rows = int(shard.num_org_elements_padded)
            if int(shard.org_vocab_start_index) != tp_rank * part_rows:
                raise ValueError("derived draft head expects contiguous vocab shards")
        if ids is None:
            ids = torch.arange(int(lm_head.org_vocab_size), dtype=torch.long)
        self.tp_size = tp_size
        self.sub_to_full = ids[tp_rank::tp_size].to(device).contiguous()
        rows = int(self.sub_to_full.numel())
        self.weight = torch.empty(
            (rows, weight.shape[1]), device=device, dtype=torch.float8_e4m3fn
        )
        self.scale = torch.empty((rows,), device=device, dtype=torch.float32)
        with torch.no_grad():
            self._fill(weight, part_rows)
        if tp_rank == 0:
            logger.info(
                "DFLASH derived draft head: fp8, %d rows/rank of %d, %.1f MB/rank",
                rows,
                int(lm_head.org_vocab_size),
                self.weight.numel() / 2**20,
            )

    def _fill(self, weight: torch.Tensor, part_rows: int) -> None:
        for start in range(0, part_rows, _GATHER_ROWS):
            stop = min(start + _GATHER_ROWS, part_rows)
            gathered = tensor_model_parallel_all_gather(
                weight[start:stop].contiguous(), dim=0
            )
            for rank in range(self.tp_size):
                lo = rank * part_rows + start
                hi = rank * part_rows + stop
                dst = torch.nonzero(
                    (self.sub_to_full >= lo) & (self.sub_to_full < hi)
                ).squeeze(-1)
                if dst.numel() == 0:
                    continue
                src = self.sub_to_full[dst] - lo + rank * (stop - start)
                q, s = quantize_rows_fp8(gathered.index_select(0, src))
                self.weight[dst] = q
                self.scale[dst] = s

    def topk(
        self, hidden: torch.Tensor, k: int, radix_topk
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Local top-k, then the same gather and merge as the full head."""
        vals, idx = radix_topk(w8a16_gemm(hidden, self.weight, self.scale), k)
        ids = self.sub_to_full[idx.long()]
        if self.tp_size == 1:
            return ids, vals
        gathered_vals = tensor_model_parallel_all_gather(vals.float(), dim=-1)
        gathered_ids = tensor_model_parallel_all_gather(ids, dim=-1)
        top_vals, sel = torch.topk(gathered_vals, k, dim=-1)
        return torch.gather(gathered_ids, -1, sel), top_vals
