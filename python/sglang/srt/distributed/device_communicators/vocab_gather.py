"""All-gather of a vocab-parallel row block across a TP group.

Every implementation takes this rank's ``[rows, local_width]`` slice and returns
``[rows, world_size * local_width]`` with the ranks' slices side by side, the
layout ``GroupCoordinator.all_gather(dim=-1)`` produces.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from functools import cached_property
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_P2P_SMALL_MAX_ELEMS = 8192


@triton.jit
def _p2p_gather_small_kernel(
    Src,
    BufPtrs,
    FlagPtrs,
    State,
    Out,
    N,
    rank: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """2-GPU PCIe P2P posted-write all-gather into [2, N] float32, CUDA-graph safe."""
    epoch = tl.load(State) + 1
    slot = (epoch & 1).to(tl.int64)
    peer: tl.constexpr = 1 - rank
    peer_buf = (
        tl.load(BufPtrs + peer).to(tl.pointer_type(tl.float32)) + slot * SLOT_STRIDE
    )
    my_buf = (
        tl.load(BufPtrs + rank).to(tl.pointer_type(tl.float32)) + slot * SLOT_STRIDE
    )
    offs = tl.arange(0, BLOCK)
    for base in range(0, N, BLOCK):
        idx = base + offs
        mask = idx < N
        v = tl.load(Src + idx, mask)
        tl.store(peer_buf + idx, v, mask)
        tl.store(Out + rank * N + idx, v, mask)
    tl.debug_barrier()
    tl.inline_asm_elementwise(
        "fence.sc.sys; mov.b32 $0, $1;",
        "=r,r",
        [tl.full([1], 0, tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    peer_flag = tl.load(FlagPtrs + peer).to(tl.pointer_type(tl.uint32))
    my_flag = tl.load(FlagPtrs + rank).to(tl.pointer_type(tl.uint32))
    tl.atomic_xchg(peer_flag, epoch, sem="release", scope="sys")
    seen = tl.atomic_add(my_flag, 0, sem="acquire", scope="sys")
    while (seen.to(tl.int32) - epoch.to(tl.int32)) < 0:
        seen = tl.atomic_add(my_flag, 0, sem="acquire", scope="sys")
    tl.debug_barrier()
    for base in range(0, N, BLOCK):
        idx = base + offs
        mask = idx < N
        v = tl.load(my_buf + idx, mask)
        tl.store(Out + peer * N + idx, v, mask)
    tl.store(State, epoch)


class VocabGather(ABC):
    """``[rows, local] -> [rows, world_size * local]``, ranks side by side."""

    @abstractmethod
    def __call__(self, local: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def gather_stacked(self, local: torch.Tensor) -> torch.Tensor:
        """Gather compact row blocks as [world_size * rows, local_width]."""
        ...


class LocalVocabGather(VocabGather):
    """A group of one: the slice is the whole row."""

    def __call__(self, local: torch.Tensor) -> torch.Tensor:
        return local

    def gather_stacked(self, local: torch.Tensor) -> torch.Tensor:
        return local


class NcclVocabGather(VocabGather):
    """The group coordinator's all_gather along the last dim (NCCL ring)."""

    def __init__(self, group) -> None:
        self.group = group

    def __call__(self, local: torch.Tensor) -> torch.Tensor:
        return self.group.all_gather(local, dim=-1)

    def gather_stacked(self, local: torch.Tensor) -> torch.Tensor:
        return self.group.all_gather(local, dim=0)


class P2PVocabGather(VocabGather):
    """2-GPU unicast PCIe P2P posted-write gather for small slices (e.g., draft partials)."""

    def __init__(
        self,
        *,
        group,
        small_buf: torch.Tensor,
        small_hdl,
        flag_buf: torch.Tensor,
        flag_hdl,
        fallback: VocabGather,
    ) -> None:
        self.rank = int(group.rank_in_group)
        self.world_size = int(group.world_size)
        self.fallback = fallback
        self._small_buf = small_buf
        self._small_hdl = small_hdl
        self._flag_buf = flag_buf
        self._flag_hdl = flag_hdl
        dev = small_buf.device
        with torch.inference_mode(False), torch.no_grad():
            self._buf_ptrs = torch.tensor(
                small_hdl.buffer_ptrs, device=dev, dtype=torch.int64
            )
            self._flag_ptrs = torch.tensor(
                flag_hdl.buffer_ptrs, device=dev, dtype=torch.int64
            )
            self._state = torch.zeros(1, device=dev, dtype=torch.uint32)

    def _gather_small_f32(self, local_f32: torch.Tensor) -> torch.Tensor:
        out = torch.empty(
            (2 * local_f32.shape[0], local_f32.shape[1]),
            dtype=torch.float32,
            device=local_f32.device,
        )
        _p2p_gather_small_kernel[(1,)](
            local_f32,
            self._buf_ptrs,
            self._flag_ptrs,
            self._state,
            out,
            local_f32.numel(),
            rank=self.rank,
            SLOT_STRIDE=_P2P_SMALL_MAX_ELEMS,
            BLOCK=256,
            num_warps=4,
        )
        return out

    def gather_stacked(self, local: torch.Tensor) -> torch.Tensor:
        if (
            local.is_contiguous()
            and local.dtype == torch.float32
            and 0 < local.numel() <= _P2P_SMALL_MAX_ELEMS
        ):
            return self._gather_small_f32(local)
        return self.fallback.gather_stacked(local)

    def __call__(self, local: torch.Tensor) -> torch.Tensor:
        if (
            local.is_contiguous()
            and local.ndim == 2
            and local.nbytes > 0
            and local.nbytes <= _P2P_SMALL_MAX_ELEMS * 4
            and (local.shape[1] * local.element_size()) % 4 == 0
        ):
            f32_view = local.view(torch.float32)
            gathered = self._gather_small_f32(f32_view).view(local.dtype)
            rows, width = local.shape
            if rows == 1:
                return gathered.view(1, 2 * width)
            return (
                gathered.view(2, rows, width)
                .transpose(0, 1)
                .reshape(rows, 2 * width)
            )
        return self.fallback(local)


def _try_make_p2p_vocab_gather(group, fallback: VocabGather) -> Optional[VocabGather]:
    if group.world_size != 2 or not torch.cuda.is_available() or torch.version.hip:
        return None
    try:
        import torch.distributed._symmetric_memory as symm_mem

        dev = torch.device("cuda", torch.cuda.current_device())
        with torch.inference_mode(False), torch.no_grad():
            small_buf = symm_mem.empty(
                (2 * _P2P_SMALL_MAX_ELEMS,), dtype=torch.float32, device=dev
            )
            small_hdl = symm_mem.rendezvous(small_buf, group=group.device_group)
            flag_buf = symm_mem.empty((4,), dtype=torch.uint32, device=dev)
            flag_buf.zero_()
            flag_hdl = symm_mem.rendezvous(flag_buf, group=group.device_group)
            flag_hdl.barrier()
        if (
            len(small_hdl.buffer_ptrs) != 2
            or len(flag_hdl.buffer_ptrs) != 2
            or any(p == 0 for p in small_hdl.buffer_ptrs)
            or any(p == 0 for p in flag_hdl.buffer_ptrs)
        ):
            return None
        if group.rank_in_group == 0:
            logger.info("PCIe P2P vocab gather enabled (world_size=2)")
        return P2PVocabGather(
            group=group,
            small_buf=small_buf,
            small_hdl=small_hdl,
            flag_buf=flag_buf,
            flag_hdl=flag_hdl,
            fallback=fallback,
        )
    except Exception as e:
        if group.rank_in_group == 0:
            logger.warning("PCIe P2P vocab gather unavailable, using NCCL: %s", e)
        return None


# Collective: every rank of the group must call this, in the same order, outside
# CUDA-graph capture. The returned multicast alias is 0 when the group has none.
def _alloc_symm(
    group, shape: Tuple[int, int], dtype: torch.dtype
) -> Tuple[torch.Tensor, int]:
    from torch._C._distributed_c10d import _SymmetricMemory

    # a GroupCoordinator names the allocation by its cpu_group, as
    # CustomAllReduceV2 does; a torch process group names it itself
    pg = getattr(group, "cpu_group", group)
    buf = _SymmetricMemory.empty_strided_p2p(
        (shape[0] * shape[1],),
        [1],
        dtype,
        torch.device("cuda", torch.cuda.current_device()),
        pg.group_name,
    )
    mc_ptr = int(_SymmetricMemory.rendezvous(buf).multicast_ptr)
    return buf.view(shape), mc_ptr


class NVLinkVocabGather(VocabGather):
    """The NVLink collectives on the group's multicast symmetric workspace.

    A slice that fits one slot of the push plane takes the push kernel into a
    fresh tensor; a larger one that fits ``pull_out`` takes the pull kernel into
    that symmetric-memory output, which is reused every call; anything else goes
    to ``fallback``, the NCCL ring. Both kernels gather along the row axis, so
    the ranks come back stacked and are transposed into place. ``pull_out`` is
    allocated here: the allocation is collective and captured graphs keep its
    address.
    """

    def __init__(
        self,
        *,
        lease,
        group,
        local_width: int,
        dtype: torch.dtype,
        symm_rows: int,
        fallback: VocabGather,
    ) -> None:
        self._lease = lease
        self.world_size = int(group.world_size)
        self.fallback = fallback
        self.pull_out: Optional[torch.Tensor] = None
        self.pull_mc_ptr = 0
        if symm_rows > 0:
            out, mc_ptr = _alloc_symm(
                group, (self.world_size * symm_rows, local_width), dtype
            )
            if mc_ptr != 0:
                self.pull_out, self.pull_mc_ptr = out, mc_ptr
                logger.info(
                    "NVLink vocab gather: pull output %s (%d MB)",
                    tuple(out.shape),
                    out.numel() * out.element_size() >> 20,
                )
            else:
                logger.warning("NVLink vocab gather: no multicast alias, pull path off")

    # the shared workspace is allocated on first use, not at construction
    @cached_property
    def comm(self):
        from .configs.custom_all_reduce_v2 import get_all_reduce_config

        # the custom all-reduce's tuned widths, which these kernels launch with
        config = get_all_reduce_config(self._lease.world_size)
        return self._lease.get_communicator(
            push_blocks=config.num_push_blocks, pull_blocks=config.num_pull_blocks
        )

    @property
    def slot_bytes(self) -> int:
        return self._lease.request.push_slot_bytes

    def __call__(self, local: torch.Tensor) -> torch.Tensor:
        rows = local.shape[0]
        if local.nbytes <= self.slot_bytes:
            return self._push(local)
        total_rows = self.world_size * rows
        if self.pull_out is not None and total_rows <= self.pull_out.shape[0]:
            return self._pull(local, self.pull_out[:total_rows])
        return self.fallback(local)

    def gather_stacked(self, local: torch.Tensor) -> torch.Tensor:
        # Compact argmax partials need rank-major output, no symmetric pull buffer.
        if (
            local.is_contiguous()
            and local.shape[1] * local.element_size() % 16 == 0
            and local.nbytes <= self.slot_bytes
        ):
            return self._push_stacked(local)
        return self.fallback.gather_stacked(local)

    def _push(self, local: torch.Tensor) -> torch.Tensor:
        return self._unstack(self._push_stacked(local))

    def _push_stacked(self, local: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication import nvlink_comm

        rows, width = local.shape
        gathered = torch.empty(
            (self.world_size * rows, width), dtype=local.dtype, device=local.device
        )
        nvlink_comm.all_gather_push(self.comm, local, gathered)
        return gathered

    def _pull(self, local: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication import nvlink_comm

        nvlink_comm.all_gather_pull(self.comm, local, out, out_mc_ptr=self.pull_mc_ptr)
        full = self._unstack(out)
        # the transpose copies except at one row, where it would alias the
        # shared buffer that the next call overwrites
        return full.clone() if full.data_ptr() == out.data_ptr() else full

    def _unstack(self, gathered: torch.Tensor) -> torch.Tensor:
        rows = gathered.shape[0] // self.world_size
        width = gathered.shape[1]
        if rows == 1:
            return gathered.view(1, self.world_size * width)
        return (
            gathered.view(self.world_size, rows, width)
            .transpose(0, 1)
            .reshape(rows, self.world_size * width)
        )


def _nvlink_lease(group, *, local_width: int, dtype: torch.dtype, symm_rows: int):
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        V2_PUSH_SLOT,
        WorkspaceRequest,
        request_group_workspace,
    )

    # the kernels move 16-byte vectors along the row
    if local_width % (128 // torch.finfo(dtype).bits) != 0:
        return None
    # the pull path needs semaphores; any request gets at least one per SM
    lease = request_group_workspace(
        group,
        WorkspaceRequest(
            owner="vocab_gather",
            push_slot_bytes=V2_PUSH_SLOT,
            semaphores=int(symm_rows > 0),
        ),
    )
    if lease is None or not lease.has_multicast:
        return None
    return lease


def _default_symm_rows() -> int:
    try:
        from sglang.srt.runtime_context import get_exec, get_schedule

        return int(
            get_schedule().max_running_requests
            or get_exec().graph.cuda_graph_config.decode.max_bs
            or 0
        )
    except Exception:
        return 0


def make_vocab_gather(
    group,
    *,
    local_width: int,
    dtype: torch.dtype = torch.float32,
    prefer_nvlink: bool = True,
    symm_rows: Optional[int] = None,
) -> VocabGather:
    """The gather for ``group``: local for a group of one, NVLink when the
    group's symmetric workspace has multicast (and ``prefer_nvlink``),
    the NCCL ring otherwise. ``symm_rows`` is the row capacity of the NVLink
    gather's symmetric-memory output for slices past the push slot; None sizes
    it for the server's largest batch, 0 leaves those slices to NCCL."""
    if group is None or group.world_size == 1:
        return LocalVocabGather()
    nccl = NcclVocabGather(group)
    if not prefer_nvlink:
        return nccl
    if symm_rows is None:
        symm_rows = _default_symm_rows()
    lease = _nvlink_lease(
        group, local_width=local_width, dtype=dtype, symm_rows=symm_rows
    )
    if lease is None:
        p2p = _try_make_p2p_vocab_gather(group, nccl)
        return p2p if p2p is not None else nccl
    return NVLinkVocabGather(
        lease=lease,
        group=group,
        local_width=local_width,
        dtype=dtype,
        symm_rows=symm_rows,
        fallback=nccl,
    )
