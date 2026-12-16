"""CPU <-> remote store transfers.

This edge has no native engine: every byte moves through a ``StorageBackend``
(PCFS or mooncake-store), so the class is little more than the host-side
geometry those backends read in ``attach``.
"""

import time
from multiprocessing.connection import Connection
from typing import List, Union

import torch
from torch.multiprocessing import Queue as MPQueue

from flexkv.common.debug import flexkv_logger
from flexkv.common.pool import PoolId
from flexkv.common.storage import KVCacheLayout
from flexkv.common.transfer import TransferType
from flexkv.external.mooncake_store_keys import PoolKind
from flexkv.storage.allocator import HugePageTensorHandle, materialize_worker_tensor
from flexkv.transfer.backends import MooncakeStoreBackend, StorageBackend
from flexkv.transfer.geometry import ChunkStrides, EdgeGeometry, HostSide
from flexkv.transfer.worker_op import DEFERRED_COMPLETION, WorkerTransferOp, WorkerTransferResult
from flexkv.transfer.workers.runtime import TransferWorkerBase


def _mooncake_kv_merge_key(op, merge_kv: bool):
    if not merge_kv or isinstance(op, dict):
        return None
    if (getattr(op, "pool_id", PoolId.FULL_KV) != PoolId.FULL_KV
            or getattr(op, "is_swa", False)
            or getattr(op, "mooncake_store_swa_block_hashes", None) is not None):
        return None
    if getattr(op, "mooncake_store_block_hashes", None) is None:
        return None
    if op.transfer_type != TransferType.REMOTE2H:
        return None
    return op.transfer_type


def iter_mooncake_transfer_items(batch_ops, merge_kv: bool = False):
    """Group only adjacent same-direction FULL KV ops from one pipe drain."""
    items = []
    pending = []
    pending_key = None
    for op in batch_ops:
        key = _mooncake_kv_merge_key(op, merge_kv)
        if key is None or key != pending_key:
            if pending:
                items.append(pending if len(pending) > 1 else pending[0])
            pending = []
            pending_key = key
            if key is None:
                items.append(op)
            else:
                pending.append(op)
        else:
            pending.append(op)
    if pending:
        items.append(pending if len(pending) > 1 else pending[0])
    return items


class CPURemoteTransferWorker(TransferWorkerBase):
    """CPU<->Remote edge.  The remote tier's engine is a ``StorageBackend``.

    This worker owns exactly what is true of the edge regardless of who is on
    the far side: the CPU pool, its layout, and the block ids an op names.
    Everything else -- remote files, PCFS node ids, remote strides, or a
    key/value client and its block hashes -- belongs to the backend.

    It used to own the PCFS half directly, and that is precisely why
    mooncake-store could not reuse it: a key/value store has no remote layout
    to compute strides from, so it grew a second worker class that duplicated
    this one's CPU-side geometry. Both are backends now
    (``PcfsRemoteBackend``, ``MooncakeStoreBackend``), and adding a third
    remote tier adds no worker at all.
    """

    def _iter_transfer_items(self, batch_ops):
        backend = self._backend
        merge_kv = (isinstance(backend, MooncakeStoreBackend)
                    and not backend.concurrent_read_batches
                    and backend.pool_kind == PoolKind.KV)
        return iter_mooncake_transfer_items(batch_ops, merge_kv=merge_kv)

    def _run_merged_mooncake_kv(self, ops) -> None:
        transfer_start_ns = time.perf_counter_ns()
        start_time = time.time()
        completions = None
        try:
            backend = self._backend
            assert isinstance(backend, MooncakeStoreBackend)
            entries = []
            for op in ops:
                src, dst = self.get_transfer_block_ids(
                    op, pinned=backend.needs_pinned_block_ids)
                entries.append((op, src, dst))
            completions = backend.transfer_merged_blocks(self, entries)
            if len(completions) != len(ops):
                raise ValueError("Mooncake completion count does not match original ops")
        except Exception:
            flexkv_logger.error(
                "Merged Mooncake transfer failed; reporting all blocks unsuccessful "
                f"for op_ids={[op.transfer_op_id for op in ops]}",
                exc_info=True,
            )
            completions = None
        end_time = time.time()
        for index, op in enumerate(ops):
            block_results = (False,) * int(op.valid_block_num)
            try:
                if completions is not None:
                    block_results, moved = completions[index]
                    if len(block_results) != int(op.valid_block_num):
                        raise ValueError("Mooncake block result count does not match original op")
                    self._log_transfer_performance(op, moved, start_time, end_time)
            except Exception:
                flexkv_logger.error(
                    f"Merged Mooncake completion failed for op {op.transfer_op_id}; "
                    "reporting all blocks unsuccessful",
                    exc_info=True,
                )
                block_results = (False,) * int(op.valid_block_num)
            self._emit_transfer_result(
                op, WorkerTransferResult(
                    op.transfer_op_id, block_results,
                    native_bw_bps=(
                        getattr(op, "native_bw_bps", 0.0)
                        if block_results and all(block_results) else 0.0
                    ),
                ),
                transfer_start_ns)

    def __init__(self,
                 worker_id: int,
                 transfer_conn: Connection,
                 finished_ops_queue: MPQueue,
                 op_buffer_tensor: torch.Tensor,
                 cpu_blocks: Union[List[torch.Tensor], torch.Tensor, HugePageTensorHandle],
                 cpu_kv_layout: KVCacheLayout,
                 dtype: torch.dtype,
                 backend: StorageBackend,
                 cpu_numa_regions: tuple[tuple[int, int, int], ...] = ()):
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)
        # Same flag that decides whether per-op block ids get pinned: a backend
        # that never hands block ids to CUDA gains nothing from pinning the
        # shared op buffer either, and mooncake-store never did.
        if backend.needs_pinned_block_ids:
            self._pin_op_buffer()

        # Read before materializing: only the handle knows the mapping's
        # aligned length, which is >= the logical pool and is what an external
        # RDMA registration must cover. A plain tensor pool maps exactly what
        # it holds, so None means "logical size is the mapped size".
        self.cpu_blocks_mapped_size = (
            int(cpu_blocks.aligned)
            if isinstance(cpu_blocks, HugePageTensorHandle) else None
        )
        self.cpu_numa_regions = tuple(cpu_numa_regions)
        cpu_blocks = materialize_worker_tensor(cpu_blocks)
        self.cpu_blocks = cpu_blocks
        # Same gate as the op buffer above, for the same reason: this edge is
        # CPU<->remote, so a backend that never feeds CUDA must not pin here
        # either. Pinning calls cudaHostAlloc, and this worker never binds a
        # device, so that lands a primary context on GPU0 (~338 MiB) and
        # charges it to whichever rank shares that GPU -- while every consumer
        # of these pointers only reads them back with ``.item()``.
        self.cpu_layer_ptrs = self._get_layer_ptrs(
            cpu_blocks, pin=backend.needs_pinned_block_ids)
        self.cpu_kv_layout = cpu_kv_layout
        self.dtype = dtype

        self.num_layers = cpu_kv_layout.num_layer
        self.num_cpu_blocks = cpu_kv_layout.num_block
        self.kv_dim = cpu_kv_layout.kv_dim
        self.num_kv_heads = cpu_kv_layout.num_kv_heads
        self.has_multi_group = (
            getattr(cpu_kv_layout, "layer_groups", None) is not None
        )

        self._attach_backend(backend, self._build_geometry(cpu_kv_layout, dtype))

        # A CUDA-free backend must leave this process entirely off the GPU: any
        # pinned host allocation here calls cudaHostAlloc and, since this worker
        # never binds a device, lands a primary context on GPU0 (~338 MiB)
        # charged to whichever rank shares that GPU, pushing its allocator into
        # map/unmap thrash. Assert the invariant directly -- note that
        # ``torch.cuda.is_initialized()`` stays False in that case, because the
        # caching host allocator bypasses torch's lazy init, so it cannot be
        # used to detect this. ``is_pinned()`` touches no CUDA state.
        if not backend.needs_pinned_block_ids and self.cpu_layer_ptrs.is_pinned():
            flexkv_logger.warning(
                "[worker %s] backend %s needs no CUDA, but cpu_layer_ptrs is "
                "pinned: this process is holding ~338 MiB on GPU0. Look for a "
                "stray pin_memory/.cuda() call on this worker's init path.",
                self.worker_id, backend.name,
            )

    def _build_geometry(
        self, cpu_kv_layout: KVCacheLayout, dtype: torch.dtype
    ) -> EdgeGeometry:
        """This edge, in the terms every remote engine reads it in.

        There is no ``ssd`` or ``gpu`` side: a remote tier is reached from the
        CPU pool and nothing else, so a backend asking for either gets a
        sentence saying so rather than an ``AttributeError``.
        """
        itemsize = dtype.itemsize
        if self.has_multi_group:
            # Groups differ in chunk size, so there is no uniform (layer, kv)
            # chunk. get_block_stride() is already bytes for this layout, and
            # is the whole block.
            block_stride = int(cpu_kv_layout.get_block_stride())
            strides = None
            bytes_per_block = block_stride
        else:
            block_stride = cpu_kv_layout.get_block_stride() * itemsize
            chunk_bytes = cpu_kv_layout.get_chunk_size() * itemsize
            strides = ChunkStrides(
                chunk_bytes=chunk_bytes,
                kv_stride=cpu_kv_layout.get_kv_stride() * itemsize,
                layer_stride=cpu_kv_layout.get_layer_stride() * itemsize,
                block_stride=block_stride,
            )
            # Not ``block_stride``: that is the *addressing* stride between
            # consecutive blocks of one chunk, which under LAYERFIRST is one
            # chunk rather than the whole block.
            bytes_per_block = chunk_bytes * self.num_layers * self.kv_dim
        return EdgeGeometry(
            num_layers=self.num_layers,
            kv_dim=self.kv_dim,
            num_kv_heads=self.num_kv_heads,
            dtype=dtype,
            has_multi_group=self.has_multi_group,
            bytes_per_block=bytes_per_block,
            cpu=HostSide(
                layout=cpu_kv_layout,
                blocks=self.cpu_blocks,
                layer_ptrs=self.cpu_layer_ptrs,
                block_stride=block_stride,
                mapped_size=self.cpu_blocks_mapped_size,
                strides=strides,
                numa_regions=getattr(self, "cpu_numa_regions", ()),
            ),
        )

    def has_deferred_completions(self) -> bool:
        return bool(getattr(self, "_pending_reads", None))

    def poll_deferred_completions(self) -> None:
        self._report_reads(drain=False)

    def drain_deferred_completions(self) -> None:
        self._report_reads(drain=True)

    def _report_reads(self, *, drain):
        pending = getattr(self, "_pending_reads", None)
        if not pending:
            return
        for future, (op, started_ns, started_s) in tuple(pending.items()):
            if not drain and not future.done():
                continue
            try:
                results, elapsed = self._backend.finish_read(future)
                moved = sum(results) * self._backend.block_size_bytes
                op.native_bw_bps = moved / elapsed if elapsed > 0 and all(results) else 0.0
                self._log_transfer_performance(op, moved, started_s, time.time())
            except Exception:
                flexkv_logger.exception("Mooncake read failed for op %s", op.transfer_op_id)
                results = (False,) * op.valid_block_num
            pending.pop(future)
            self._emit_transfer_result(
                op, WorkerTransferResult(
                    op.transfer_op_id, results,
                    native_bw_bps=op.native_bw_bps if results and all(results) else 0.0,
                ), started_ns,
            )

    def launch_transfer(self, transfer_op: WorkerTransferOp):
        backend = self._backend
        if not (isinstance(backend, MooncakeStoreBackend) and backend.concurrent_read_batches
                and transfer_op.transfer_type == TransferType.REMOTE2H):
            return self._run_backend(transfer_op)
        self.poll_deferred_completions()
        started_ns, started_s = time.perf_counter_ns(), time.time()
        try:
            src, dst = self.get_transfer_block_ids(transfer_op, pinned=False)
            future = backend.submit_read(transfer_op, src, dst)
        except Exception:
            flexkv_logger.exception("Cannot admit Mooncake read for op %s", transfer_op.transfer_op_id)
            future = None
        if future is None:
            return WorkerTransferResult(
                transfer_op.transfer_op_id, (False,) * transfer_op.valid_block_num,
            )
        if not hasattr(self, "_pending_reads"):
            self._pending_reads = {}
        self._pending_reads[future] = transfer_op, started_ns, started_s
        return DEFERRED_COMPLETION
