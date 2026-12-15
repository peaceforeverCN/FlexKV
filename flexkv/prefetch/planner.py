"""Mooncake chunk planner using existing transfer graphs and deferred publication.

Only detached CPU staging is allocated, lazily per window. Full sequence hashes
are constructed once. Completion and publication are deliberately separate.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace
import threading
import time
from typing import Any, Optional, Tuple

import numpy as np

from flexkv.cache.cache_engine import (
    DeferredCacheInsert,
    DeferredPublishResult,
    MooncakeLoadResult,
)
from flexkv.cache.swa_cache_engine import SWAOpConstructor
from flexkv.common.block import SequenceMeta, as_immutable_int64_tokens
from flexkv.common.pool import PoolId
from flexkv.common.transfer import DeviceType, TransferOp, TransferOpGraph, TransferType
from flexkv.prefetch.types import (
    PrefetchCapacityExhausted,
    PrefetchSessionCapacityExhausted,
)


@dataclass
class PrefetchContext:
    tokens: np.ndarray
    namespace: Optional[list[str]]
    client_id: int
    future: Optional[Future] = None
    sequence: Optional[SequenceMeta] = None
    node: Any = None
    checkpoint_node: Any = None
    checkpoint_pool: PoolId = PoolId.FULL_KV
    checkpoint_slot_bytes: int = 0
    query_start_block: int = 0
    prepared_prefix: Any = None
    min_load_tokens: int = 0
    bootstrap_query: bool = False
    checkpoints: Tuple[int, ...] = ()
    reusable_end: int = 0
    pinned_bytes: int = 0
    released: bool = False
    cancel_query: threading.Event = field(default_factory=threading.Event)
    confirmed_blocks: int = 0
    query_published: bool = False
    query_invalidated: bool = False
    query_lock: threading.Lock = field(default_factory=threading.Lock)
    options: Any = None
    adopted: bool = False
    query_latency_s: Optional[float] = None
    remote_observation: Any = None


@dataclass
class PrefetchChunk:
    begin: int
    end: int
    nbytes: int
    graph: TransferOpGraph
    pending: DeferredCacheInsert
    op_id: int
    done: bool = False
    failed: bool = False
    completion: Any = None
    resolved: bool = False
    checkpoint_op_id: Optional[int] = None
    checkpoint_completion: Any = None
    mamba_slot: int = -1


class MooncakeChunkPlanner:
    def __init__(self, engine, max_pinned_bytes):
        self.engine = engine
        self.cache = engine.cache_engine
        from flexkv.prefetch.budget import resolve_prefetch_budget

        if (
            isinstance(max_pinned_bytes, bool)
            or not isinstance(max_pinned_bytes, int)
            or max_pinned_bytes <= 0
        ):
            raise ValueError("max_pinned_bytes must be a positive integer")
        budget = resolve_prefetch_budget(
            engine.model_config,
            engine.cache_config,
            cpu_blocks=int(self.cache.cpu_cache_engine.num_total_blocks),
        )
        self.block_size = budget.tokens_per_block
        self.block_bytes = budget.block_bytes
        self.swa_slot_bytes = budget.swa_slot_bytes
        self.mamba_op_constructor = SWAOpConstructor(self.cache, pool_id=PoolId.MAMBA)
        self.max_pinned_bytes = min(max_pinned_bytes, budget.byte_limit)
        self.pinned_bytes = 0
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="flexkv-prefetch-query"
        )
        self._query_client = None
        self._bootstrap_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="flexkv-bootstrap-query"
        )
        self._bootstrap_query_client = None
        self._contexts = {}
        self._contexts_lock = threading.Lock()
        self._closed = False
        self._max_query_contexts = int(engine.cache_config.prefetch_max_sessions)

    def begin(self, tokens, namespace, client_id, options, *, prepared_prefix=None):
        from flexkv.common.block import PreparedPrefix

        options.validate()
        checkpoint_pool = PoolId.from_is_swa(options.swa_aware)
        slot_bytes = self.swa_slot_bytes if options.swa_aware else 0
        if options.mamba_aware:
            if not self.mamba_op_constructor.enabled:
                raise ValueError("Mamba prefetch requires enabled Mamba storage and transfer")
            slot_bytes = self.engine.cache_config.mamba.snapshot_bytes
            if not slot_bytes or slot_bytes <= 0:
                raise ValueError("Mamba prefetch requires registered checkpoint geometry")
            checkpoint_pool = PoolId.MAMBA
        if self.max_pinned_bytes < self.block_bytes + slot_bytes:
            raise PrefetchCapacityExhausted("L2 pool cannot fit a speculative block")
        if options.swa_aware and not self.cache.swa_op_constructor.enabled:
            raise ValueError("SWA prefetch requires enabled SWA storage and transfer")
        tokens = np.asarray(tokens)
        if tokens.ndim != 1 or tokens.dtype != np.int64:
            raise ValueError("prefetch token_ids must be a one-dimensional int64 array")
        if options.candidate_start_token > len(tokens):
            raise ValueError("candidate_start_token exceeds request length")
        if prepared_prefix is not None and (
            not isinstance(prepared_prefix, PreparedPrefix)
            or not prepared_prefix.covers(tokens, self.block_size, namespace)
        ):
            raise ValueError("prepared prefix does not match prefetch query")
        context = PrefetchContext(
            as_immutable_int64_tokens(tokens),
            list(namespace) if namespace else None,
            client_id,
            checkpoint_pool=checkpoint_pool,
            checkpoint_slot_bytes=slot_bytes,
            prepared_prefix=prepared_prefix,
            min_load_tokens=options.min_load_tokens,
            bootstrap_query=options.bootstrap_query,
            options=options,
        )
        executor = (
            self._bootstrap_executor if context.bootstrap_query else self.executor
        )
        with self._contexts_lock:
            if self._closed:
                raise RuntimeError("prefetch planner is closed")
            if len(self._contexts) >= self._max_query_contexts:
                raise PrefetchSessionCapacityExhausted(
                    "prefetch query capacity exhausted"
                )
            self._contexts[id(context)] = context
            try:
                context.future = executor.submit(self._query, context)
            except BaseException:
                self._contexts.pop(id(context), None)
                raise
        try:
            context.future.add_done_callback(lambda _: self._query_done(context))
        except BaseException:
            self.cancel_unadopted(context)
            context.future.add_done_callback(lambda _: self._forget_context(context))
            raise
        return context

    def _wake_owner(self):
        runtime = getattr(self.engine, "_runtime", None)
        if runtime is not None and not getattr(runtime, "stopping", False):
            try:
                runtime.wake.set()
            except OSError:
                if not getattr(runtime, "stopping", False):
                    raise
            with runtime.changed:
                runtime.changed.notify_all()

    def _forget_context(self, context):
        with self._contexts_lock:
            if self._contexts.get(id(context)) is context:
                del self._contexts[id(context)]

    def _query_done(self, context):
        if context.cancel_query.is_set() and not context.adopted:
            self._forget_context(context)
        self._wake_owner()

    def cancel_unadopted(self, context):
        if not isinstance(context, PrefetchContext):
            raise ValueError("invalid prefetch query context")
        with context.query_lock:
            if context.adopted:
                return
            with self._contexts_lock:
                if self._contexts.get(id(context)) is not context:
                    return
            self.cancel_query(context)
            if context.future.done():
                self._forget_context(context)
        self._wake_owner()

    def cancel_unadopted_queries(self):
        with self._contexts_lock:
            pending = tuple(self._contexts.values())
        for context in pending:
            self.cancel_unadopted(context)

    def adopt(
        self, context, tokens, namespace, client_id, options, *, prepared_prefix=None
    ):
        from flexkv.common.block import PreparedPrefix

        if not isinstance(context, PrefetchContext):
            raise ValueError("invalid prefetch query context")
        ids = np.asarray(tokens)
        with context.query_lock:
            with self._contexts_lock:
                registered = self._contexts.get(id(context)) is context
            if (
                not registered
                or context.adopted
                or context.released
                or context.cancel_query.is_set()
                or context.options != options
                or context.bootstrap_query != options.bootstrap_query
                or context.client_id != client_id
                or tuple(context.namespace or ()) != tuple(namespace or ())
                or ids.ndim != 1
                or ids.dtype != np.int64
                or not np.array_equal(context.tokens, ids)
            ):
                raise ValueError("prefetch query identity mismatch")
            original = context.prepared_prefix
            if original is not prepared_prefix:
                if (
                    not isinstance(original, PreparedPrefix)
                    or not isinstance(prepared_prefix, PreparedPrefix)
                    or original.transport_id != prepared_prefix.transport_id
                    or original.tokens_per_block != prepared_prefix.tokens_per_block
                    or original.namespace != prepared_prefix.namespace
                    or not np.array_equal(original.tokens, prepared_prefix.tokens)
                ):
                    raise ValueError("prefetch query prepared prefix mismatch")
            context.prepared_prefix = prepared_prefix
            if prepared_prefix is not None and context.remote_observation is not None:
                prepared_prefix.record_remote_observation(
                    context.checkpoint_pool, context.remote_observation
                )
            context.adopted = True
        return context

    @property
    def metadata_drained(self):
        with self._contexts_lock:
            return all(context.future.done() for context in self._contexts.values())

    def _record_remote_observation(self, context, observation):
        with context.query_lock:
            context.remote_observation = observation
            prefix = context.prepared_prefix
            if prefix is not None:
                prefix.record_remote_observation(context.checkpoint_pool, observation)

    def _publish_query(self, context, sequence, confirmed_blocks, checkpoints):
        with context.query_lock:
            context.sequence = sequence
            context.confirmed_blocks = int(confirmed_blocks)
            context.checkpoints = tuple(checkpoints)
            context.query_published = True
        self._wake_owner()

    def remote_match_tokens(self, context: PrefetchContext) -> Optional[int]:
        if context.query_invalidated:
            return None
        if context.future.done():
            sequence, matched = context.future.result()
            context.sequence = sequence
            return int(matched) * self.block_size if sequence is not None else 0
        with context.query_lock:
            if not context.query_published:
                return None
            return context.confirmed_blocks * self.block_size

    @staticmethod
    def _checkpoint_match(local, pool_id):
        if pool_id == PoolId.MAMBA:
            return int(local.mamba_hit_blocks), local.last_mamba_node
        if pool_id == PoolId.SWA:
            return int(local.swa_hit_blocks), local.last_swa_node
        return int(local.num_matched_blocks), None

    def _resume_block(self, sequence: SequenceMeta, pool_id: PoolId) -> int:
        """The CPU-resident prefix this prefetch can extend, in blocks.

        Must stay the same expression as ``resolve``: it decides where the
        cursor starts, so the scan has to begin exactly there.
        """
        with self.cache._cache_tree_lock:
            local = self.cache.cpu_cache_engine.match(sequence)
            checkpoint, _ = self._checkpoint_match(local, pool_id)
            return min(int(local.num_matched_blocks), checkpoint)

    def _query(self, context: PrefetchContext) -> Tuple[Optional[SequenceMeta], int]:
        started = time.monotonic()
        try:
            return self._query_impl(context)
        finally:
            context.query_latency_s = max(0.0, time.monotonic() - started)

    def _query_impl(self, context: PrefetchContext) -> Tuple[Optional[SequenceMeta], int]:
        # Network queries occur without the radix lock. The query client belongs
        # exclusively to this executor, not foreground GET/PUT. Only the local
        # boundary match below takes the cache lock, for one radix walk.
        from flexkv.external.mooncake_store_keys import (
            PoolKind, XXH64_STORE_PROTOCOL, store_hash_bits, store_sequence_hashes,
        )
        from flexkv.external.mooncake_store_utils import (
            MooncakeStoreClient,
            MooncakeStoreConfig,
        )

        if context.cancel_query.is_set():
            return None, 0
        with context.query_lock:
            prefix = context.prepared_prefix
        remote = self.cache.remote_cache_engine
        key_protocol = getattr(remote, "key_protocol", XXH64_STORE_PROTOCOL)
        checkpoint_kind = {
            PoolId.SWA: PoolKind.SWA,
            PoolId.MAMBA: PoolKind.MAMBA,
        }.get(context.checkpoint_pool)
        hash_bits = store_hash_bits(key_protocol, checkpoint_kind or PoolKind.KV)
        sequence = (
            prefix.match(context.tokens, self.block_size, context.namespace, hash_bits=hash_bits)
            if prefix is not None
            else None
        )
        sequence_from_prefix = sequence is not None
        if sequence is None:
            if key_protocol != XXH64_STORE_PROTOCOL:
                raise ValueError("XXH3-128 Mooncake Store query requires a matching prepared prefix")
            sequence = SequenceMeta(context.tokens, self.block_size, context.namespace)
        # Validate all rows before creating a query client or querying a batch.
        block_hashes = store_sequence_hashes(sequence, key_protocol, checkpoint_kind or PoolKind.KV)
        # Anchor the scan at the boundary a transfer could resume from, not at
        # token 0. Publication is contiguous by construction (_pin_prefix
        # asserts the published prefix is resident, and _commit_deferred_insert
        # discards staging that starts beyond the tree), so no block below that
        # boundary can be mounted, and no span above it is reachable unless the
        # block sitting on the boundary exists. Scanning from 0 therefore both
        # re-asks the store about blocks the CPU tier already holds -- the
        # common case, and every key costs a round trip -- and hides any stored
        # span whose own prefix has since been evicted.
        start_block = (
            0
            if context.bootstrap_query
            else self._resume_block(sequence, context.checkpoint_pool)
        )
        context.query_start_block = start_block
        observation = (
            prefix.remote_observation(context.checkpoint_pool) if prefix is not None else None
        )
        if observation is not None:
            covered, observed_start, observed_end, observed_checkpoints = observation
            if (
                sequence.num_blocks <= covered
                and start_block >= observed_start
                and sequence_from_prefix
            ):
                context.checkpoints = tuple(
                    end for end in observed_checkpoints if end <= len(context.tokens)
                )
                matched = max(start_block, min(sequence.num_blocks, observed_end))
                if context.checkpoint_pool != PoolId.FULL_KV:
                    matched = max(
                        start_block,
                        max(
                            (end // self.block_size for end in context.checkpoints),
                            default=0,
                        ),
                    )
                self._record_remote_observation(
                    context,
                    (sequence.num_blocks, start_block, matched, context.checkpoints),
                )
                return sequence, matched
        client = (
            self._bootstrap_query_client
            if context.bootstrap_query
            else self._query_client
        )
        if client is None and start_block < sequence.num_blocks:
            config = MooncakeStoreConfig.from_file(
                self.engine.cache_config, override_global_segment_size=0
            )
            client = MooncakeStoreClient(config, query_only=True, background_query_setup=True)
            if context.bootstrap_query:
                self._bootstrap_query_client = client
            else:
                self._query_client = client
        matched = start_block
        checkpoints = []
        metadata_fault = False
        bounded_query = getattr(client, "batch_exists_bounded", None)
        for begin in range(start_block, sequence.num_blocks, 256):
            if context.cancel_query.is_set():
                break
            hashes = block_hashes[begin : begin + 256]
            keys = [remote._build_pool_key(h, PoolKind.KV) for h in hashes]
            checkpoint_keys = (
                [remote._build_pool_key(h, checkpoint_kind) for h in hashes]
                if checkpoint_kind is not None else []
            )
            if bounded_query is not None:
                exists = bounded_query(keys + checkpoint_keys, wait_for_setup=True)
            elif checkpoint_keys:
                exists = client.batch_exists_impl(keys + checkpoint_keys)
            else:
                count = int(client.batch_exists(keys))
                if not 0 <= count <= len(keys):
                    raise RuntimeError("invalid Mooncake metadata result")
                exists = [1] * count + [0] * (len(keys) - count)
            if exists is None:
                metadata_fault = True
                break
            if len(exists) != len(keys) + len(checkpoint_keys):
                raise RuntimeError("invalid Mooncake metadata result")
            count = next((i for i, found in enumerate(exists[:len(keys)]) if found != 1), len(keys))
            checkpoints.extend(
                (begin + i + 1) * self.block_size
                for i, found in enumerate(exists[len(keys):len(keys) + count])
                if found == 1
            )
            metadata_fault = -1 in exists
            matched += count
            usable = matched
            if context.checkpoint_pool != PoolId.FULL_KV:
                usable = (
                    checkpoints[len(checkpoints) - 1] // self.block_size
                    if checkpoints else start_block
                )
            self._publish_query(context, sequence, usable, checkpoints)
            if metadata_fault or count != len(keys):
                break
        context.checkpoints = tuple(checkpoints)
        if context.checkpoint_pool != PoolId.FULL_KV:
            # The plan can only extend to an exact checkpoint boundary.
            matched = (
                checkpoints[len(checkpoints) - 1] // self.block_size
                if checkpoints
                else start_block
            )
        if not metadata_fault and not context.cancel_query.is_set():
            self._record_remote_observation(
                context,
                (sequence.num_blocks, start_block, matched, context.checkpoints),
            )
        return sequence, matched

    def resolve(self, context: PrefetchContext) -> Optional[Tuple[int, int]]:
        remote_tokens = self.remote_match_tokens(context)
        if remote_tokens is None and not context.query_invalidated:
            return None
        if context.sequence is None:
            return 0, 0
        queried_from = context.query_start_block
        with self.cache._cache_tree_lock:
            local = self.cache.cpu_cache_engine.match(context.sequence)
            # Insert-after keeps inflight staging outside the tree: every
            # matched block has completed its transfer and is safe to reuse.
            checkpoint, _ = self._checkpoint_match(local, context.checkpoint_pool)
            start = min(int(local.num_matched_blocks), checkpoint)
            if start < queried_from:
                context.query_invalidated = True
                self.cancel_query(context)
            start *= self.block_size
            target = start if context.query_invalidated else max(start, remote_tokens)
            if target - start < context.min_load_tokens:
                return start, start
            if context.bootstrap_query and target == start:
                return start, start
            if not self._pin_prefix(context, start, initial=True):
                return None
        return start, target

    def _match_prefix(self, context, end):
        prefix = copy(context.sequence)
        prefix.token_ids = prefix.token_ids[:end]
        prefix.block_hashes = prefix.block_hashes[: end // self.block_size]
        return self.cache.cpu_cache_engine.match(prefix)

    @staticmethod
    def _unlock_checkpoint(cpu, context):
        node = context.checkpoint_node
        if node is None:
            return
        if context.checkpoint_pool == PoolId.MAMBA:
            node.dec_mamba_lock_ref()
            cpu.unlock(node)
            cpu._drain_unmounted_mamba_slots()
        else:
            node.dec_swa_lock_ref()
            cpu.unlock(node)
        context.checkpoint_node = None

    def _pin_prefix(
        self,
        context: PrefetchContext,
        end: int,
        reserved_to_release: int = 0,
        *,
        initial: bool = False,
    ) -> bool:
        cpu = self.cache.cpu_cache_engine
        local = self._match_prefix(context, end)
        if int(local.num_matched_blocks) * self.block_size != end:
            raise RuntimeError("prefetch published prefix is not resident")
        node = local.last_node
        # Locks protect whole nodes/ancestors, including a resident suffix beyond
        # our requested boundary. Charge that actual span, without splitting
        # existing nodes just for accounting.
        blocks, ancestor = 0, node
        while ancestor is not None:
            blocks += ancestor.size()
            ancestor = ancestor.parent
        checkpoint, checkpoint_node = self._checkpoint_match(local, context.checkpoint_pool)
        amount = blocks * self.block_bytes + (
            context.checkpoint_slot_bytes if checkpoint_node is not None else 0
        )
        delta = amount - context.pinned_bytes
        reserved = self.engine._prefetch.reserved_bytes - reserved_to_release
        if self.pinned_bytes + delta + reserved > self.max_pinned_bytes:
            if initial and self.pinned_bytes + delta > self.max_pinned_bytes:
                raise PrefetchCapacityExhausted(
                    "prefetch pinned-prefix capacity exhausted"
                )
            return False
        if node is not None:
            cpu.lock_node(node)
        # Acquire the new snapshot pin before releasing the previous lease.
        try:
            if checkpoint_node is not None:
                if context.checkpoint_pool == PoolId.MAMBA:
                    cpu._pin_mamba_node(checkpoint_node)
                else:
                    cpu._pin_swa_node(checkpoint_node)
        except Exception:
            if node is not None:
                cpu.unlock(node)
            raise
        if context.node is not None:
            cpu.unlock(context.node)
        self._unlock_checkpoint(cpu, context)
        context.node = node
        context.checkpoint_node = checkpoint_node
        context.reusable_end = checkpoint * self.block_size
        self.pinned_bytes += delta
        context.pinned_bytes = amount
        return True

    def reserve(self, context, begin, target, options, available_bytes):
        block_bytes = self.block_bytes
        # Reserve enough pin budget for *all* detached buffers too: multiple
        # inflight chunks must not collectively exceed the future pin budget.
        remaining_pin = (
            self.max_pinned_bytes
            - self.pinned_bytes
            - self.engine._prefetch.reserved_bytes
        )
        available_bytes = min(available_bytes, remaining_pin)
        # Leave room for a complete SWA/state snapshot in a checkpoint chunk.
        snapshot_bytes = context.checkpoint_slot_bytes
        available_bytes -= snapshot_bytes
        blocks = min(
            options.chunk_max_blocks,
            available_bytes // block_bytes,
            (target - begin) // self.block_size,
        )
        if blocks <= 0:
            return None
        end = begin + blocks * self.block_size
        known_checkpoints = context.checkpoints
        checkpoints = [point for point in known_checkpoints if begin < point <= end]
        if checkpoints:
            end = checkpoints[len(checkpoints) - 1]
            blocks = (end - begin) // self.block_size
        needs_snapshot = end in known_checkpoints
        with self.cache._cache_tree_lock:
            cpu = self.cache.cpu_cache_engine
            try:
                physical = self.cache._take_cpu_blocks(
                    context.client_id,
                    num_required_blocks=blocks,
                    protected_node=context.node,
                    strict=True,
                )
            except RuntimeError:
                return None
            slot = -1
            is_mamba = context.checkpoint_pool == PoolId.MAMBA
            try:
                if needs_snapshot:
                    allocate = cpu._alloc_mamba_slot if is_mamba else cpu._alloc_swa_slot
                    slot = allocate(protected_node=context.node)
                    if slot < 0:
                        cpu.recycle(physical)
                        return None
                graph = TransferOpGraph()
                start_block, end_block = (
                    begin // self.block_size,
                    end // self.block_size,
                )
                op = TransferOp(
                    graph_id=graph.graph_id,
                    transfer_type=TransferType.REMOTE2H,
                    src_block_ids=np.arange(start_block, end_block, dtype=np.int64),
                    dst_block_ids=physical,
                    dp_client_id=context.client_id,
                    mooncake_store_block_hashes=context.sequence.block_hashes[
                        start_block:end_block
                    ],
                )
                graph.add_transfer_op(op)
                pending = DeferredCacheInsert(
                    device_type=DeviceType.CPU,
                    sequence_meta=context.sequence,
                    physical_blocks=physical,
                    staged_start_block=start_block,
                    remote_start_block=start_block,
                    requested_end_block=end_block,
                    load_result=MooncakeLoadResult(),
                    publish_result=DeferredPublishResult(),
                )
                checkpoint_op_id = None
                if needs_snapshot:
                    constructor = (
                        self.mamba_op_constructor if is_mamba else self.cache.swa_op_constructor
                    )
                    checkpoint_op_id = constructor.build_swa_op(
                        graph,
                        TransferType.REMOTE2H,
                        src_slot_ids=np.array([0], dtype=np.int64),
                        dst_slot_ids=np.array([slot], dtype=np.int64),
                        dp_client_id=context.client_id,
                        mooncake_tail_hashes=list(context.sequence.block_hashes[end_block - 1:end_block]),
                    )
                    if checkpoint_op_id is None:
                        raise RuntimeError("prefetch checkpoint transfer is unavailable")
                    if not is_mamba:
                        pending = replace(
                            pending,
                            swa_slot=slot,
                            swa_anchor_block=end_block - 1,
                            swa_load_result=MooncakeLoadResult(),
                        )
                return PrefetchChunk(
                    begin,
                    end,
                    blocks * block_bytes + (snapshot_bytes if needs_snapshot else 0),
                    graph,
                    pending,
                    op.op_id,
                    checkpoint_op_id=checkpoint_op_id,
                    mamba_slot=slot if is_mamba else -1,
                )
            except BaseException:
                cpu.recycle(physical)
                if slot >= 0:
                    free_slot = cpu._free_mamba_slot if is_mamba else cpu._free_swa_slot
                    free_slot(slot)
                raise

    def submit_batch(self, chunks):
        graphs = [chunk.graph for chunk in chunks]
        for handle in self.engine.transfer_handles:
            handle.submit_batch(graphs)

    @staticmethod
    def complete(chunk, completion):
        if completion.op_id == -1:
            chunk.done = True
            chunk.failed = completion.failed
        elif completion.op_id == chunk.op_id:
            chunk.completion = completion
        elif completion.op_id == chunk.checkpoint_op_id:
            chunk.checkpoint_completion = completion

    def commit(self, context, chunk):
        if chunk.resolved:
            raise RuntimeError("prefetch chunk resolved twice")
        completion = chunk.completion
        expected = (chunk.end - chunk.begin) // self.block_size
        bitmap = None if completion is None else completion.block_results
        if chunk.failed or bitmap is None or len(bitmap) != expected:
            self.discard(context, chunk)
            return chunk.begin
        chunk.pending.load_result.record(completion)
        checkpoint = chunk.checkpoint_completion
        if (
            chunk.pending.swa_load_result is not None
            and checkpoint is not None
            and checkpoint.block_results is not None
            and len(checkpoint.block_results) == 1
        ):
            chunk.pending.swa_load_result.record(checkpoint)
        with self.cache._cache_tree_lock:
            try:
                node = self.cache._commit_deferred_insert(chunk.pending)
                chunk.resolved = True
                result = chunk.pending.publish_result
                published = 0 if result.failed else (result.published_remote_blocks or 0)
                end = chunk.begin + published * self.block_size
                if (chunk.mamba_slot >= 0 and end == chunk.end and checkpoint is not None
                        and not checkpoint.failed and checkpoint.block_results == (True,)):
                    self._mount_mamba_checkpoint(context, chunk, node)
            finally:
                self._free_staged_mamba(chunk)
            if not self._pin_prefix(context, end, reserved_to_release=chunk.nbytes):
                # Concurrent publication may extend the node we would lock.
                # The new bytes stay cached, but only the existing lease is
                # guaranteed for this result; never overrun the pin budget.
                return chunk.begin
            return end

    def _mount_mamba_checkpoint(self, context, chunk, node):
        cpu = self.cache.cpu_cache_engine
        if node is None:
            # An overlapping writer may have covered this chunk inside a
            # longer resident node. Split at the exact checkpoint boundary.
            local = self._match_prefix(context, chunk.end)
            if int(local.num_matched_blocks) != chunk.pending.requested_end_block:
                return
            node = self.cache._matched_boundary_node(local, chunk.pending.requested_end_block)
            if node is None:
                node = cpu.split_node_at_match(local)
        if node is not None and not node.has_mamba():
            cpu.index.set_mamba(node, chunk.mamba_slot)
            chunk.mamba_slot = -1

    def _free_staged_mamba(self, chunk):
        if chunk.mamba_slot >= 0:
            self.cache.cpu_cache_engine._free_mamba_slot(chunk.mamba_slot)
            chunk.mamba_slot = -1

    def discard(self, context, chunk):
        if chunk.resolved:
            return
        with self.cache._cache_tree_lock:
            self.cache.cpu_cache_engine.recycle(chunk.pending.physical_blocks)
            if chunk.pending.swa_slot >= 0:
                self.cache.cpu_cache_engine._free_swa_slot(chunk.pending.swa_slot)
            self._free_staged_mamba(chunk)
            chunk.resolved = True

    @staticmethod
    def result_end(context: PrefetchContext, committed: int) -> int:
        """Only a resident checkpoint can extend a stateful request."""
        if context.checkpoint_pool != PoolId.FULL_KV:
            return min(committed, context.reusable_end)
        return committed

    def release(self, context: PrefetchContext) -> None:
        if context.released:
            return
        self.cancel_query(context)
        if not context.future.done():
            raise RuntimeError("cannot release an undrained prefetch query")
        context.released = True
        with self.cache._cache_tree_lock:
            if context.node is not None:
                self.cache.cpu_cache_engine.unlock(context.node)
                context.node = None
            self._unlock_checkpoint(self.cache.cpu_cache_engine, context)
            self.pinned_bytes -= context.pinned_bytes
            context.pinned_bytes = 0
        self._forget_context(context)

    @staticmethod
    def cancel_query(context: PrefetchContext) -> None:
        context.cancel_query.set()
        context.future.cancel()

    def shutdown(self) -> None:
        with self._contexts_lock:
            self._closed = True
            pending = tuple(self._contexts.values())
        for context in pending:
            self.cancel_query(context)
        self.executor.shutdown(wait=True, cancel_futures=True)
        self._bootstrap_executor.shutdown(wait=True, cancel_futures=True)
        for context in pending:
            self._forget_context(context)
