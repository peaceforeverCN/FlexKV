from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from flexkv.common.pool import PoolId
from flexkv.common.transfer import TransferOp, TransferType, LayerwiseTransferOp


@dataclass(frozen=True)
class WorkerTransferResult:
    """Worker-to-scheduler completion with optional per-block outcomes."""

    transfer_op_id: int
    block_results: Optional[Tuple[bool, ...]] = None
    native_bw_bps: float = 0.0


class _DeferredCompletion:
    """``launch_transfer`` return value meaning "launched, report it later".

    The worker loop normally reports an op the moment ``launch_transfer``
    returns, because returning *was* the completion. A pipelined layerwise op
    breaks that: it returns once the copies are enqueued, and only a drain
    marker can say when the source blocks are free. So it hands back this
    sentinel and takes over the reporting itself.

    A distinct type rather than ``None`` or ``NotImplemented``: the loop's
    existing branch is a plain truthiness test, and every other falsy return
    already means "this op failed". Confusing the two would mark a healthy
    transfer as failed and tear down its graph.
    """

    __slots__ = ()

    def __bool__(self) -> bool:  # pragma: no cover - guard against misuse
        raise TypeError(
            "DEFERRED_COMPLETION must be compared by identity, not truthiness"
        )

    def __repr__(self) -> str:
        return "DEFERRED_COMPLETION"


DEFERRED_COMPLETION = _DeferredCompletion()


@dataclass
class WorkerTransferOp:
    transfer_op_id: int
    transfer_graph_id: int
    transfer_type: TransferType
    src_slot_id: int
    dst_slot_id: int
    valid_block_num: int
    src_block_ids: np.ndarray
    dst_block_ids: np.ndarray
    src_block_node_ids: Optional[np.ndarray]
    mooncake_store_block_hashes: Optional[np.ndarray] = None
    mooncake_store_swa_block_hashes: Optional[list] = None
    # Which KV pool this op's block ids index. Not a different kind of
    # transfer -- same direction, same layout -- so it travels with the op and
    # selects the pool binding on the worker side, instead of being inferred
    # from which worker the engine happened to pick.
    pool_id: PoolId = PoolId.FULL_KV
    layer_id: int = 0
    layer_granularity: int = -1
    prof_submitted_ns: int = 0
    native_bw_bps: float = 0.0
    # Rows: (CPU Mamba slot, draft page ordinal, GPU Full page id).
    mamba_draft_pages: Optional[np.ndarray] = None

    @property
    def is_swa(self) -> bool:
        """Kept for the readers that predate ``pool_id``; see PoolId."""
        return self.pool_id is PoolId.SWA

    def __init__(self, transfer_op: TransferOp):
        self.transfer_op_id = transfer_op.op_id
        self.transfer_graph_id = transfer_op.graph_id
        self.transfer_type = transfer_op.transfer_type
        self.src_slot_id = transfer_op.src_slot_id
        self.dst_slot_id = transfer_op.dst_slot_id
        self.valid_block_num = transfer_op.valid_block_num
        # Always preserve optional src_block_node_ids from TransferOp
        self.src_block_node_ids = transfer_op.src_block_node_ids
        self.mooncake_store_block_hashes = transfer_op.mooncake_store_block_hashes
        self.mooncake_store_swa_block_hashes = transfer_op.mooncake_store_swa_block_hashes
        self.pool_id = getattr(transfer_op, "pool_id", PoolId.FULL_KV)
        self.mamba_draft_pages = getattr(transfer_op, "mamba_draft_pages", None)
        self.layer_id = int(getattr(transfer_op, "layer_id", 0) or 0)
        self.layer_granularity = int(
            getattr(transfer_op, "layer_granularity", -1) or -1)

        if self.src_slot_id == -1 or self.dst_slot_id == -1:
            self.src_block_ids = transfer_op.src_block_ids
            self.dst_block_ids = transfer_op.dst_block_ids
        elif (transfer_op.mooncake_store_block_hashes is not None
              or transfer_op.mooncake_store_swa_block_hashes is not None):
            # Mooncake ops need block ids even when slot ids are set.
            self.src_block_ids = transfer_op.src_block_ids
            self.dst_block_ids = transfer_op.dst_block_ids
        else:
            self.src_block_ids = np.empty(0)
            self.dst_block_ids = np.empty(0)


@dataclass
class WorkerLayerwiseTransferOp:
    transfer_op_id: int
    transfer_graph_id: int
    transfer_type: TransferType
    src_block_ids_h2d: np.ndarray
    dst_block_ids_h2d: np.ndarray
    # Always non-None: LayerwiseTransferOp normalizes missing SWA ids to empty
    # np.int64 arrays. Empty arrays signal cpp that this transfer carries no SWA.
    swa_src_block_ids_h2d: np.ndarray
    swa_dst_block_ids_h2d: np.ndarray
    counter_id: int  # Counter set index for triple buffering eventfd notification
    layer_id: int = 0
    layer_granularity: int = -1
    prof_submitted_ns: int = 0
    mamba_src_block_ids_h2d: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    mamba_dst_block_ids_h2d: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    mamba_draft_pages: Optional[np.ndarray] = None

    def __init__(self, transfer_op: LayerwiseTransferOp):
        self.transfer_op_id = transfer_op.op_id
        self.transfer_graph_id = transfer_op.graph_id
        assert transfer_op.transfer_type == TransferType.LAYERWISE
        self.transfer_type = transfer_op.transfer_type
        self.src_block_ids_h2d = transfer_op.src_block_ids_h2d
        self.dst_block_ids_h2d = transfer_op.dst_block_ids_h2d
        self.swa_src_block_ids_h2d = transfer_op.swa_src_block_ids_h2d
        self.swa_dst_block_ids_h2d = transfer_op.swa_dst_block_ids_h2d
        self.mamba_src_block_ids_h2d = transfer_op.mamba_src_block_ids_h2d
        self.mamba_dst_block_ids_h2d = transfer_op.mamba_dst_block_ids_h2d
        self.mamba_draft_pages = getattr(transfer_op, "mamba_draft_pages", None)
        self.counter_id = transfer_op.counter_id
        self.layer_id = int(getattr(transfer_op, "layer_id", 0) or 0)
        self.layer_granularity = int(
            getattr(transfer_op, "layer_granularity", -1) or -1)
