"""Concurrency tests for completion-time Mooncake PUT publication."""

import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


pytest.importorskip("flexkv.c_ext")

from flexkv.cache.cache_engine import (
    CacheEngine,
    CacheStrategy,
    GlobalCacheEngine,
)
from flexkv.cache.radixtree import MatchResult
from flexkv.common.block import SequenceMeta
from flexkv.common.transfer import DeviceType, TransferType
from flexkv.common.type import MatchResultAccel


pytestmark = pytest.mark.unit


class _MooncakeRemoteStub:
    """Key-addressed remote tier: block ids and radix mutation are no-ops."""

    def __init__(self, kv_hit: int = 0):
        self.kv_hit = kv_hit

    def match(self, sequence_meta):
        hit = min(self.kv_hit, sequence_meta.num_blocks)
        return MatchResultAccel(
            num_matched_blocks=hit,
            kv_matched_blocks=hit,
            physical_blocks=np.arange(hit, dtype=np.int64),
            matched_pos="global",
        )

    def take(self, num_required_blocks, protected_node=None, strict=True):
        del protected_node, strict
        return np.zeros(num_required_blocks, dtype=np.int64)

    def recycle(self, physical_blocks):
        del physical_blocks


def _sequence(tokens):
    return SequenceMeta(
        token_ids=np.asarray(tokens, dtype=np.int64),
        tokens_per_block=1,
    )


def _manager(remote_hit: int = 0, enable_ssd: bool = False):
    manager = object.__new__(GlobalCacheEngine)
    manager._cache_tree_lock = threading.RLock()
    manager._metrics_collector = None
    manager.tokens_per_block = 1
    manager.index_accel = False
    manager.use_mooncake_store_backend = True
    manager.enable_kv_sharing = False
    manager.cache_config = SimpleNamespace(
        tokens_per_block=1,
        enable_cpu=True,
        enable_ssd=enable_ssd,
        enable_remote=True,
        enable_p2p_cpu=False,
        enable_p2p_ssd=False,
    )
    manager.cpu_cache_engine = CacheEngine(
        device_type=DeviceType.CPU,
        num_total_blocks=32,
        tokens_per_block=1,
        evict_ratio=0.1,
    )
    manager.ssd_cache_engine = (
        CacheEngine(
            device_type=DeviceType.SSD,
            num_total_blocks=32,
            tokens_per_block=1,
            evict_ratio=0.1,
        )
        if enable_ssd else None
    )
    manager.remote_cache_engine = _MooncakeRemoteStub(remote_hit)
    manager.cache_engines = {
        DeviceType.CPU: manager.cpu_cache_engine,
        DeviceType.REMOTE: manager.remote_cache_engine,
    }
    if manager.ssd_cache_engine is not None:
        manager.cache_engines[DeviceType.SSD] = manager.ssd_cache_engine
    manager.swa_op_constructor = SimpleNamespace(enabled=False)
    manager.match_all = lambda sequence_meta, temp_cache_strategy: (
        manager.cpu_cache_engine.match(sequence_meta),
        (manager.ssd_cache_engine.match(sequence_meta)
         if manager.ssd_cache_engine is not None else MatchResult()),
        manager.remote_cache_engine.match(sequence_meta),
    )
    manager._empty_put_return = lambda request_id: pytest.fail(
        f"unexpected empty PUT plan for request {request_id}")
    return manager


def _plan(manager, request_id, sequence, gpu_blocks=None):
    if gpu_blocks is None:
        gpu_blocks = np.arange(sequence.num_blocks, dtype=np.int64) + 100
    return manager._put_impl_global(
        request_id=request_id,
        sequence_meta=sequence,
        block_mask_start=0,
        block_mask_end=sequence.num_blocks,
        gpu_block_ids=np.asarray(gpu_blocks, dtype=np.int64),
        temp_cache_strategy=CacheStrategy(ignore_ssd=True),
        dp_client_id=0,
    )


def _find_op(plan_or_graph, transfer_type):
    graph = getattr(plan_or_graph, "transfer_graph", plan_or_graph)
    return next(
        op for op in graph._op_map.values()
        if op.transfer_type == transfer_type and not op.is_swa
    )


def _pending_for(plan, device_type=DeviceType.CPU):
    """The plan's staging for one tier, wherever it was routed.

    A tier with its own writer ops publishes from ``tier_commits`` (on the last
    of those ops); one without stays on the whole-graph ``deferred_inserts``
    path. Tests that exercise the commit itself do not care which.
    """
    for pending in plan.deferred_inserts:
        if pending.device_type == device_type:
            return pending
    for tier in plan.tier_commits:
        if tier.pending.device_type == device_type:
            return tier.pending
    raise AssertionError(f"plan stages nothing for {device_type.name}")


def _seed_ready(engine, sequence):
    blocks = engine.take(sequence.num_blocks)
    node = engine.insert(sequence, blocks)
    assert node is not None
    return blocks, node


def _start_put(manager, request_id, sequence, gpu_block_start):
    token_mask = np.ones(sequence.num_blocks, dtype=np.int64)
    slot_mapping = np.arange(
        gpu_block_start,
        gpu_block_start + sequence.num_blocks,
        dtype=np.int64,
    )
    graph, _, callback, op_callbacks, _ = manager.put(
        request_id=request_id,
        token_ids=sequence.token_ids.copy(),
        token_mask=token_mask,
        slot_mapping=slot_mapping,
        dp_client_id=0,
    )

    def finish():
        """Drain this plan the way the transfer engine does.

        Each tier publishes when its own writer ops report in, so the op
        callbacks come first; the plan handle then releases the pins and
        whatever the early commits parked.
        """
        for op_callback in op_callbacks.values():
            op_callback()
        callback()

    finish.keywords = callback.keywords
    return graph, finish


def test_cpu_ssd_duplicate_put_fresh_rematch_recycles_loser_after_split():
    manager = _manager(enable_ssd=True)
    target = _sequence([1, 2, 3, 4])
    existing_branch = _sequence([1, 2, 9])
    cpu_seed, cpu_anchor = _seed_ready(
        manager.cpu_cache_engine, existing_branch)
    ssd_seed, ssd_anchor = _seed_ready(
        manager.ssd_cache_engine, existing_branch)
    initial_cpu_locks = cpu_anchor.lock_cnt
    initial_ssd_locks = ssd_anchor.lock_cnt

    first_graph, first_callback = _start_put(manager, 1, target, 100)
    first_cpu = _find_op(first_graph, TransferType.D2H).dst_block_ids.copy()
    first_ssd = _find_op(
        first_graph, TransferType.H2DISK).dst_block_ids.copy()
    second_graph, second_callback = _start_put(manager, 2, target, 200)
    second_cpu = _find_op(second_graph, TransferType.D2H).dst_block_ids.copy()
    second_ssd = _find_op(
        second_graph, TransferType.H2DISK).dst_block_ids.copy()

    for callback in (first_callback, second_callback):
        locked = callback.keywords["node_to_unlock"]
        assert locked[DeviceType.CPU] is cpu_anchor
        assert locked[DeviceType.SSD] is ssd_anchor
        # Both tiers publish on their own writers' completion.
        pending_tiers = {
            tier.pending.device_type
            for tier in callback.keywords["tier_commits"]
        }
        assert pending_tiers == {DeviceType.CPU, DeviceType.SSD}
        assert callback.keywords["deferred_inserts"] == []
    assert cpu_anchor.lock_cnt == initial_cpu_locks + 2
    assert ssd_anchor.lock_cnt == initial_ssd_locks + 2

    # The second completion owns both tails and splits the pre-existing branch.
    second_callback()
    assert cpu_anchor.size() == 1
    assert ssd_anchor.size() == 1
    assert cpu_anchor.lock_cnt == initial_cpu_locks + 1
    assert ssd_anchor.lock_cnt == initial_ssd_locks + 1

    # The first completion must rematch both trees and recycle both duplicate
    # staging allocations without disturbing the winning path.
    first_callback()
    assert cpu_anchor.lock_cnt == initial_cpu_locks
    assert ssd_anchor.lock_cnt == initial_ssd_locks

    expected_by_tier = (
        (manager.cpu_cache_engine, cpu_seed, first_cpu, second_cpu),
        (manager.ssd_cache_engine, ssd_seed, first_ssd, second_ssd),
    )
    for engine, seed, loser, winner in expected_by_tier:
        target_match = engine.match(target)
        branch_match = engine.match(existing_branch)
        np.testing.assert_array_equal(
            target_match.physical_blocks,
            np.concatenate((seed[:2], winner)),
        )
        np.testing.assert_array_equal(branch_match.physical_blocks, seed)
        assert target_match.num_matched_blocks == target.num_blocks
        assert branch_match.num_matched_blocks == existing_branch.num_blocks
        assert engine.mempool._free_mask[loser].all()
        assert not engine.mempool._free_mask[winner].any()
        assert engine.mempool.num_used_blocks == engine.index.total_cached_blocks()


@pytest.mark.parametrize("finish_second_first", [False, True])
def test_duplicate_puts_publish_one_owner_and_recycle_the_loser(
    finish_second_first,
):
    manager = _manager()
    sequence = _sequence([1, 2, 3])
    first = _plan(manager, 1, sequence)
    second = _plan(manager, 2, sequence)
    first_blocks = _pending_for(first).physical_blocks.copy()
    second_blocks = _pending_for(second).physical_blocks.copy()

    assert manager.cpu_cache_engine.index.total_cached_blocks() == 0
    assert manager.cpu_cache_engine.mempool.num_used_blocks == 6

    winner, loser = ((second, first) if finish_second_first
                     else (first, second))
    manager._commit_deferred_insert(_pending_for(winner))
    manager._commit_deferred_insert(_pending_for(loser))

    expected = second_blocks if finish_second_first else first_blocks
    duplicate = first_blocks if finish_second_first else second_blocks
    match = manager.cpu_cache_engine.match(sequence)
    np.testing.assert_array_equal(match.physical_blocks, expected)
    assert match.num_matched_blocks == 3
    assert manager.cpu_cache_engine.mempool.num_used_blocks == 3
    assert manager.cpu_cache_engine.mempool._free_mask[duplicate].all()
    assert not manager.cpu_cache_engine.mempool._free_mask[expected].any()


@pytest.mark.parametrize("finish_second_first", [False, True])
def test_overlapping_puts_fresh_rematch_and_split_without_leaking(
    finish_second_first,
):
    manager = _manager()
    first_sequence = _sequence([1, 2])
    second_sequence = _sequence([1, 3])
    first = _plan(manager, 1, first_sequence)
    second = _plan(manager, 2, second_sequence)
    first_blocks = _pending_for(first).physical_blocks.copy()
    second_blocks = _pending_for(second).physical_blocks.copy()

    ordered = (second, first) if finish_second_first else (first, second)
    for plan in ordered:
        manager._commit_deferred_insert(_pending_for(plan))

    first_match = manager.cpu_cache_engine.match(first_sequence)
    second_match = manager.cpu_cache_engine.match(second_sequence)
    expected_shared = second_blocks[0] if finish_second_first else first_blocks[0]
    assert first_match.physical_blocks.tolist() == [
        expected_shared, first_blocks[1]]
    assert second_match.physical_blocks.tolist() == [
        expected_shared, second_blocks[1]]
    assert manager.cpu_cache_engine.index.total_cached_blocks() == 3
    assert manager.cpu_cache_engine.mempool.num_used_blocks == 3


def test_put_never_uses_detached_staging_as_the_mooncake_source():
    """Insert-after has no unready node; staging is simply not on the tree.

    The invariant the removed readiness flag protected still has to hold: a
    concurrent PUT that has allocated CPU staging but has not completed its
    D2H must not have those blocks picked up as someone else's upload source.
    """
    manager = _manager()
    sequence = _sequence([1, 2, 3])
    inflight = _plan(manager, 1, sequence)
    staged = _find_op(inflight, TransferType.D2H).dst_block_ids.copy()
    assert manager.cpu_cache_engine.index.total_cached_blocks() == 0

    plan = _plan(manager, 2, sequence)
    d2h = _find_op(plan, TransferType.D2H)
    h2remote = _find_op(plan, TransferType.H2REMOTE)

    # All three blocks come from this request's own GPU data.
    assert len(d2h.dst_block_ids) == 3
    np.testing.assert_array_equal(h2remote.src_block_ids, d2h.dst_block_ids)
    assert not set(staged.tolist()) & set(h2remote.src_block_ids.tolist())


def test_ready_cpu_hit_retries_a_missing_mooncake_upload_without_d2h():
    manager = _manager(remote_hit=0)
    sequence = _sequence([1, 2, 3])
    initial = _plan(manager, 1, sequence)
    manager._commit_deferred_insert(_pending_for(initial))
    cached = manager.cpu_cache_engine.match(sequence).physical_blocks.copy()

    retry = _plan(manager, 2, sequence)
    op_types = {
        op.transfer_type for op in retry.transfer_graph._op_map.values()
    }
    assert TransferType.D2H not in op_types
    assert TransferType.H2REMOTE in op_types
    np.testing.assert_array_equal(
        _find_op(retry, TransferType.H2REMOTE).src_block_ids,
        cached,
    )
    assert retry.deferred_inserts == []
    # The mooncake REMOTE tier is key-addressed, so nothing is staged locally;
    # the CPU source it uploads from is the pre-existing node, pinned for the
    # graph's lifetime.
    assert retry.tier_commits == []
    assert retry.node_to_unlock[DeviceType.CPU] is not None


def test_duplicate_put_recycles_its_swa_slot_without_replacing_the_winner():
    manager = _manager()
    sequence = _sequence([1, 2])
    engine = manager.cpu_cache_engine
    freed_slots = []
    engine.swa_pool = SimpleNamespace(
        free=lambda slot: freed_slots.append(int(slot)))

    first = _pending_for(_plan(manager, 1, sequence))
    second = _pending_for(_plan(manager, 2, sequence))
    first = replace(first, swa_slot=7)
    second = replace(second, swa_slot=8)

    winner = manager._commit_deferred_insert(first)
    manager._commit_deferred_insert(second)

    assert winner.has_swa()
    assert winner.swa_host_slot == 7
    assert freed_slots == [8]


def test_p2p_publication_happens_once_for_the_inserted_ready_node():
    manager = _manager()
    sequence = _sequence([1, 2])
    engine = manager.cpu_cache_engine
    engine.local_index = SimpleNamespace(insert_and_publish=Mock())

    first = _pending_for(_plan(manager, 1, sequence))
    second = _pending_for(_plan(manager, 2, sequence))
    first = replace(first, publish_to_peer=True)
    second = replace(second, publish_to_peer=True)

    inserted = manager._commit_deferred_insert(first)
    manager._commit_deferred_insert(second)

    engine.local_index.insert_and_publish.assert_called_once_with(inserted)
    assert engine.match(sequence).num_matched_blocks == 2


class _MooncakePutSDK:
    def __init__(self):
        self.values = {}
        self.writes = []
        self.reads = []
        self.exists_calls = []
        self.entered = threading.Event()
        self.allow_put = threading.Event()
        self.allow_put.set()
        self.fail_put = False

    def batch_is_exist(self, keys):
        self.exists_calls.append(list(keys))
        return [int(key in self.values) for key in keys]

    def batch_put_from(self, keys, pointers, sizes):
        import ctypes

        assert sum(sizes) <= 4
        self.entered.set()
        if not self.allow_put.wait(timeout=5):
            raise TimeoutError("fake Mooncake writer was not released")
        if self.fail_put:
            return [-1] * len(keys)
        for key, pointer, size in zip(keys, pointers, sizes):
            self.values[key] = ctypes.string_at(pointer, size)
        self.writes.extend(keys)
        return [0] * len(keys)

    def batch_get_into(self, keys, pointers, sizes):
        import ctypes

        self.reads.append(list(keys))
        results = []
        for key, pointer, size in zip(keys, pointers, sizes, strict=True):
            payload = self.values.get(key)
            if payload is not None and len(payload) == size:
                ctypes.memmove(pointer, payload, size)
                results.append(size)
            else:
                results.append(-1)
        return results


def _mooncake_swa_case(swa_enabled=True, num_blocks=3):
    import torch

    from flexkv.cache.swa_cache_engine import SWAOpConstructor
    from flexkv.common.config import SWAPoolConfig
    from flexkv.external.mooncake_store_keys import PoolKind
    from flexkv.external.mooncake_store_utils import (
        MooncakeStoreCacheEngine,
        MooncakeStoreClient,
        MooncakeStoreConfig,
    )
    from flexkv.transfer.backends import MooncakeStoreBackend
    from flexkv.transfer.workers import CPURemoteTransferWorker

    sequence = SequenceMeta(
        np.arange(1, num_blocks + 1, dtype=np.int64),
        tokens_per_block=1,
        namespace=["model", "snapshotgrid:8"],
    )
    manager = _manager(remote_hit=num_blocks)
    manager.cache_config.enable_swa_transfer = swa_enabled
    if swa_enabled:
        manager.cpu_cache_engine = CacheEngine(
            device_type=DeviceType.CPU, num_total_blocks=32,
            tokens_per_block=1, evict_ratio=0.1,
            swa_config=SWAPoolConfig(
                enabled=True, num_slots=8, pin_memory=False))
        manager.cache_engines[DeviceType.CPU] = manager.cpu_cache_engine
    manager.swa_op_constructor = SWAOpConstructor(manager)
    sdk = _MooncakePutSDK()
    client = MooncakeStoreClient(MooncakeStoreConfig(max_put_batch_bytes=4), defer_setup=True)
    client._is_setup = True
    client._store = sdk
    remote = object.__new__(MooncakeStoreCacheEngine)
    remote.tokens_per_block = 1
    remote._swa_enabled = swa_enabled
    remote.mooncake_store_client = client
    remote.pp_rank = 1
    remote.pp_size = 2
    remote.node_layer_start = 0
    remote.node_layer_end = 1
    remote.total_layers = 2
    remote.layout_version = ""
    for block_hash in sequence.block_hashes:
        sdk.values[remote._build_pool_key(str(block_hash), PoolKind.KV)] = b"full"
    manager.remote_cache_engine = remote
    manager.cache_engines[DeviceType.REMOTE] = remote
    backend = object.__new__(MooncakeStoreBackend)
    backend.pool_kind = PoolKind.SWA
    backend.mooncake_client = client
    backend.pp_rank = remote.pp_rank
    backend.pp_size = remote.pp_size
    backend.node_layer_start = remote.node_layer_start
    backend.node_layer_end = remote.node_layer_end
    backend.total_layers = remote.total_layers
    backend.layout_version = remote.layout_version
    backend.mamba_draft_tail_tag = ""
    backend.block_size_bytes = 4
    backend._cpu_buffer = torch.arange(32, dtype=torch.uint8)
    worker = object.__new__(CPURemoteTransferWorker)
    worker.worker_id = 0
    worker._backend = backend
    worker._log_transfer_performance = Mock()
    return manager, sequence, sdk, worker


def test_mooncake_put_repairs_missing_remote_swa_when_full_kv_already_exists():
    from flexkv.external.mooncake_store_keys import PoolKind
    from flexkv.transfer.worker_op import WorkerTransferOp

    manager, sequence, sdk, worker = _mooncake_swa_case()
    remote = manager.remote_cache_engine
    tail_hash = str(sequence.block_hashes[-1])
    tail_key = remote._build_pool_key(tail_hash, PoolKind.SWA)
    other_grid = SequenceMeta(
        sequence.token_ids.copy(), 1, namespace=["model", "snapshotgrid:16"])
    assert tail_hash != str(other_grid.block_hashes[-1])
    assert tail_key.endswith("_FlexKV_swa_pp_rank_1_of_2")
    full_values = dict(sdk.values)
    matched = remote.match(sequence)
    assert matched.kv_matched_blocks == sequence.num_blocks
    assert matched.swa_hit_blocks == 0
    plan = _plan(manager, 1, sequence)
    remote_ops = [op for op in plan.transfer_graph._op_map.values()
                  if op.transfer_type == TransferType.H2REMOTE]
    assert len(remote_ops) == 1 and remote_ops[0].is_swa
    remote_op = remote_ops[0]
    assert remote_op.mooncake_store_swa_block_hashes == [tail_hash]
    swa_d2h = next(op for op in plan.transfer_graph._op_map.values()
                   if op.transfer_type == TransferType.D2H and op.is_swa)
    assert remote_op.predecessors == {swa_d2h.op_id}
    for op_id in plan.finished_ops_ids:
        plan.op_callback_dict[op_id]()
    tier = plan.tier_commits[0]
    assert tier.committed and tier.pinned_node.lock_cnt > 0
    assert not tier.pinned_node.has_swa()
    assert manager.cpu_cache_engine.swa_pool.num_used == 1
    sdk.allow_put.clear()
    results = []
    thread = threading.Thread(target=lambda: results.append(
        worker._run_backend(WorkerTransferOp(remote_op))))
    thread.start()
    try:
        assert sdk.entered.wait(timeout=5)
        assert results == []
        assert tail_key not in sdk.values
        assert not tier.pinned_node.has_swa()
        assert manager.cpu_cache_engine.swa_pool.num_used == 1
    finally:
        sdk.allow_put.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert len(results) == 1 and results[0].block_results == (True,)
    assert sdk.writes == [tail_key]
    slot = int(remote_op.src_block_ids[0])
    assert sdk.values[tail_key] == bytes(range(slot * 4, slot * 4 + 4))
    assert {key: sdk.values[key] for key in full_values} == full_values
    assert remote.match(sequence).swa_hit_blocks == sequence.num_blocks
    worker._log_transfer_performance.assert_called_once()
    assert worker._log_transfer_performance.call_args.args[1] == 4
    manager._transfer_callback(
        plan.node_to_unlock, plan.buffer_to_free,
        plan.deferred_inserts, plan.tier_commits, plan.deferred_release)
    assert tier.pinned_node is None
    assert manager.cpu_cache_engine.match(sequence).last_node.has_swa()


def test_mooncake_put_skips_remote_when_full_and_swa_are_present():
    from flexkv.external.mooncake_store_keys import PoolKind

    manager, sequence, sdk, _ = _mooncake_swa_case()
    key = manager.remote_cache_engine._build_pool_key(
        str(sequence.block_hashes[-1]), PoolKind.SWA)
    sdk.values[key] = b"swa"
    plan = _plan(manager, 1, sequence)
    assert all(op.transfer_type != TransferType.H2REMOTE
               for op in plan.transfer_graph._op_map.values())
    assert sdk.writes == []
    assert sdk.values[key] == b"swa"


def test_mooncake_put_without_swa_keeps_existing_full_skip():
    manager, sequence, sdk, _ = _mooncake_swa_case(swa_enabled=False)
    plan = _plan(manager, 1, sequence)
    assert all(not op.is_swa and op.transfer_type != TransferType.H2REMOTE
               for op in plan.transfer_graph._op_map.values())
    assert sdk.writes == []


@pytest.mark.parametrize("tail_present", [False, True])
def test_mooncake_swa_repair_checks_exact_tail_before_longer_checkpoint(tail_present):
    from flexkv.external.mooncake_store_keys import PoolKind

    manager, sequence, sdk, _ = _mooncake_swa_case(num_blocks=4)
    remote = manager.remote_cache_engine
    sdk.values[remote._build_pool_key(
        str(sequence.block_hashes[3]), PoolKind.SWA)] = b"later"
    tail_hash = str(sequence.block_hashes[2])
    key = remote._build_pool_key(tail_hash, PoolKind.SWA)
    if tail_present:
        sdk.values[key] = b"tail"
    plan = manager._put_impl_global(
        request_id=1, sequence_meta=sequence,
        block_mask_start=1, block_mask_end=3,
        gpu_block_ids=np.array([101, 102], dtype=np.int64),
        temp_cache_strategy=CacheStrategy(ignore_ssd=True), dp_client_id=0)
    remote_ops = [op for op in plan.transfer_graph._op_map.values()
                  if op.transfer_type == TransferType.H2REMOTE]
    assert [key] in sdk.exists_calls
    assert len(remote_ops) == int(not tail_present)
    if remote_ops:
        assert remote_ops[0].is_swa
        assert remote_ops[0].mooncake_store_swa_block_hashes == [tail_hash]


def test_mooncake_swa_only_writer_failure_reports_no_transferred_bytes():
    from flexkv.external.mooncake_store_keys import PoolKind
    from flexkv.transfer.worker_op import WorkerTransferOp

    manager, sequence, sdk, worker = _mooncake_swa_case()
    plan = _plan(manager, 1, sequence)
    op = next(op for op in plan.transfer_graph._op_map.values()
              if op.transfer_type == TransferType.H2REMOTE)
    sdk.fail_put = True
    result = worker._run_backend(WorkerTransferOp(op))
    assert result.block_results == (False,)
    assert worker._log_transfer_performance.call_args.args[1] == 0
    key = manager.remote_cache_engine._build_pool_key(
        str(sequence.block_hashes[-1]), PoolKind.SWA)
    assert key not in sdk.values
    assert sdk.writes == []
    assert manager.cpu_cache_engine.swa_pool.num_used == 1


@pytest.fixture
def store_key_case(monkeypatch):
    import torch

    from flexkv.common.block import PreparedPrefix
    from flexkv.external.mooncake_store_keys import PoolKind
    from flexkv.external.mooncake_store_utils import (
        MooncakeStoreCacheEngine, MooncakeStoreClient, MooncakeStoreConfig,
    )
    from flexkv.prefetch.planner import MooncakeChunkPlanner, PrefetchContext
    from flexkv.transfer.backends import MooncakeStoreBackend

    sdk = _MooncakePutSDK()
    config = MooncakeStoreConfig(max_put_batch_bytes=4, max_get_batch_bytes=4)
    client = MooncakeStoreClient(config, defer_setup=True)
    client._is_setup, client._store = True, sdk
    monkeypatch.setattr(MooncakeStoreConfig, "from_file", lambda *_, **__: config)
    monkeypatch.setattr(
        "flexkv.external.mooncake_store_utils.MooncakeStoreClient", Mock(return_value=client),
    )
    cache_config = SimpleNamespace(
        tokens_per_block=1, mooncake_store_pp_rank=1, mooncake_store_pp_size=4,
        mooncake_store_node_layer_start=3, mooncake_store_node_layer_end=6,
        mooncake_store_total_layers=12, mooncake_store_layout_version="layout7",
    )
    remote = MooncakeStoreCacheEngine(cache_config)
    backend = MooncakeStoreBackend(cache_config, PoolKind.KV)
    backend.mooncake_client = client
    backend._cpu_buffer = torch.tensor([11, 12, 21, 22, 0, 0, 0, 0], dtype=torch.uint8)
    backend.block_size_bytes = 2
    planner = MooncakeChunkPlanner.__new__(MooncakeChunkPlanner)
    planner.block_size = 1
    planner.cache = SimpleNamespace(remote_cache_engine=remote)
    planner.engine = SimpleNamespace(cache_config=cache_config)
    planner._bootstrap_query_client = client

    def prepared(bits=64, count=2, pool=None):
        tokens = np.arange(count, dtype=np.int64)
        prefix = PreparedPrefix(tokens, 1, hash_bits=bits)
        context = PrefetchContext(tokens, None, 0, bootstrap_query=True, prepared_prefix=prefix)
        if pool is not None:
            context.checkpoint_pool = pool
        return context, prefix.sequence()

    try:
        yield sdk, remote, backend, planner, prepared
    finally:
        client.shutdown_get_workers()


def _store_key_op(hashes, direction, pool):
    return SimpleNamespace(
        transfer_op_id=1, transfer_type=direction, valid_block_num=2,
        pool_id=pool, mooncake_store_block_hashes=hashes, mooncake_store_swa_block_hashes=None,
    )


@pytest.mark.parametrize("wide", [False, True], ids=["legacy", "xxh3-128"])
def test_mooncake_exists_get_put_share_object_keys(store_key_case, wide):
    from flexkv.common.pool import PoolId
    from flexkv.external.mooncake_store_keys import XXH3_128_STORE_PROTOCOL

    sdk, remote, backend, planner, prepared = store_key_case
    suffix = "_FlexKV_lv_layout7_pp_rank_1_of_4"
    if wide:
        remote.key_protocol = backend.key_protocol = XXH3_128_STORE_PROTOCOL
        context, sequence = prepared(128)
        sequence.block_hashes[:] = [[0xfedcba9876543210, 1], [0xfedcba9876543210, 2]]
        keys = [
            "xxh3-128-v1:0000000000000001fedcba9876543210" + suffix,
            "xxh3-128-v1:0000000000000002fedcba9876543210" + suffix,
        ]
        with np.printoptions(formatter={"int": lambda _: "hidden"}):
            assert str(sequence.block_hashes[0]) == str(sequence.block_hashes[1])
    else:
        context, sequence = prepared()
        sequence.block_hashes = np.array([-7, (1 << 63) - 1], dtype=np.int64)
        keys = ["-7" + suffix, "9223372036854775807" + suffix]

    src, dst = np.array([0, 1]), np.array([2, 3])
    put = _store_key_op(sequence.block_hashes, TransferType.H2REMOTE, PoolId.FULL_KV)
    get = _store_key_op(sequence.block_hashes, TransferType.REMOTE2H, PoolId.FULL_KV)
    with np.printoptions(formatter={"int": lambda _: "hidden"}):
        assert backend.transfer_blocks(None, put, src, dst) == ((True, True), 4)
    assert sdk.writes == keys and list(sdk.values.values()) == [bytes([11, 12]), bytes([21, 22])]
    assert remote.match(sequence).kv_matched_blocks == 2
    assert sdk.exists_calls[-1] == keys
    with np.printoptions(threshold=1, edgeitems=0, formatter={"int": lambda _: "???"}):
        assert planner._query_impl(context) == (sequence, 2)
        assert sdk.exists_calls[-1] == keys
        assert backend.transfer_blocks(None, get, src, dst[::-1]) == ((True, True), 4)
    assert sdk.reads == [keys]
    assert backend._cpu_buffer.tolist()[4:] == [21, 22, 11, 12]


@pytest.mark.parametrize("bad", [
    "legacy-rows", "legacy-tagged", "legacy-overflow", "legacy-overflow-text", "legacy-extra",
    "wide-scalar", "wide-signed", "wide-extra", "wide-wrong-lanes", "wide-mamba", "wide-swa",
    "wide-native-mismatch", "wrong-version",
])
def test_mooncake_rejects_bad_key_batches_before_io(store_key_case, monkeypatch, bad):
    from flexkv.common.pool import PoolId
    from flexkv.external.mooncake_store_keys import PoolKind, XXH3_128_STORE_PROTOCOL

    sdk, remote, backend, planner, prepared = store_key_case
    pool = {"wide-mamba": PoolId.MAMBA, "wide-swa": PoolId.SWA}.get(bad, PoolId.FULL_KV)
    wide = bad.startswith("wide-")
    context, sequence = prepared(128 if wide else 64, pool=pool)
    if wide:
        remote.key_protocol = backend.key_protocol = XXH3_128_STORE_PROTOCOL
    if bad == "wrong-version":
        remote.key_protocol = backend.key_protocol = "xxh3-128-v2"
    if pool == PoolId.MAMBA:
        remote._mamba_enabled = True
        backend.pool_kind = PoolKind.MAMBA
    if pool == PoolId.SWA:
        remote._swa_enabled = True
        backend.pool_kind = PoolKind.SWA
    hashes = {
        "legacy-rows": lambda: np.ones((2, 2), dtype=np.uint64),
        "legacy-tagged": lambda: ["7", "xxh3-128-v2:" + "a" * 32],
        "legacy-overflow": lambda: [7, 1 << 64],
        "legacy-overflow-text": lambda: ["7", str(1 << 64)],
        "legacy-extra": lambda: [7, 8, 9],
        "wide-scalar": lambda: np.ones(2, dtype=np.uint64),
        "wide-signed": lambda: sequence.block_hashes.view(np.int64),
        "wide-extra": lambda: np.ones((3, 2), dtype=np.uint64),
        "wide-wrong-lanes": lambda: np.ones((2, 3), dtype=np.uint64),
    }.get(bad, lambda: sequence.block_hashes)()
    sequence.block_hashes = hashes
    rejection = ValueError
    if bad == "wide-native-mismatch":
        from flexkv import c_ext

        monkeypatch.setattr(c_ext, "HASH128_ABI", 2)
        rejection = RuntimeError
    planner._bootstrap_query_client = None
    factory = Mock(side_effect=AssertionError("must reject before creating the Store client"))
    monkeypatch.setattr("flexkv.external.mooncake_store_utils.MooncakeStoreClient", factory)
    with pytest.raises(rejection):
        remote.match(sequence)
    with pytest.raises(rejection):
        planner._query_impl(context)
    factory.assert_not_called()

    slots = np.array([0, 1])
    put = _store_key_op(hashes, TransferType.H2REMOTE, pool)
    get = _store_key_op(hashes, TransferType.REMOTE2H, pool)
    if pool == PoolId.SWA:
        put.mooncake_store_swa_block_hashes = get.mooncake_store_swa_block_hashes = hashes
    assert backend.transfer_blocks(None, put, slots, slots) == ((False, False), 0)
    assert backend.transfer_blocks(None, get, slots, slots) == ((False, False), 0)
    with pytest.raises(rejection):
        backend.submit_read(get, slots, slots)
    assert not (sdk.exists_calls or sdk.reads or sdk.writes)


def test_mooncake_unnegotiated_query_rejects_wide_prefix_before_io(store_key_case):
    sdk, remote, _, planner, prepared = store_key_case
    context, sequence = prepared(128, count=0)
    with pytest.raises(ValueError, match="protocol mismatch"):
        remote.match(sequence)
    with pytest.raises(ValueError, match="protocol mismatch"):
        planner._query_impl(context)
    assert not sdk.exists_calls


def test_mooncake_planner_validates_later_batches_before_first_exists(store_key_case):
    sdk, _, _, planner, prepared = store_key_case
    context, sequence = prepared(count=257)
    sequence.block_hashes = [7] * 256 + [np.array([7, 1], dtype=np.uint64)]
    with pytest.raises(ValueError):
        planner._query_impl(context)
    assert not sdk.exists_calls and not context.query_published


def test_mooncake_legacy_key_goldens():
    from flexkv.external.mooncake_store_keys import PoolKind, build_key

    assert build_key(np.uint64((1 << 64) - 1), PoolKind.KV) == "18446744073709551615_FlexKV"
    assert build_key(np.int64(-(1 << 63)), PoolKind.KV) == "-9223372036854775808_FlexKV"
    assert build_key("0007", PoolKind.SWA) == "0007_FlexKV_swa"
    assert build_key(np.str_("0007"), PoolKind.KV) == "0007_FlexKV"
    assert build_key("abc", PoolKind.SWA, pp_rank=2, pp_size=4) == "abc_FlexKV_swa_pp_rank_2_of_4"
    assert build_key(7, PoolKind.MAMBA) == "7_FlexKV_mamba"
    tags = dict(pp_rank=2, pp_size=4, node_layer_start=2, node_layer_end=6,
                total_layers=12, layout_version="layout7", mamba_draft_tail_tag="abc")
    assert build_key(7, PoolKind.MAMBA, **tags) == "7_FlexKV_mamba_draft_tail_v1_abc_lv_layout7_pp_rank_2_of_4"
    assert build_key(7, PoolKind.MAMBA, **dict(tags, node_layer_start=0, node_layer_end=12)) == (
        "7_FlexKV_mamba_draft_tail_v1_abc_lv_layout7"
    )


def test_mooncake_wide_key_requires_type_version_and_both_words():
    from flexkv.external.mooncake_store_keys import (
        PoolKind, StoreHash128, XXH3_128_STORE_PROTOCOL, build_key,
    )

    protocol = XXH3_128_STORE_PROTOCOL
    for bad in (-1, 1 << 128, True, 2.0):
        with pytest.raises(ValueError):
            StoreHash128(bad)
    digest = StoreHash128((1 << 128) - 1)
    assert build_key(digest, PoolKind.KV, key_protocol=protocol) == (
        "xxh3-128-v1:ffffffffffffffffffffffffffffffff_FlexKV"
    )
    with pytest.raises(ValueError):
        build_key(digest, PoolKind.KV)
    with pytest.raises(ValueError):
        build_key(digest, PoolKind.KV, key_protocol="xxh3-128-v2")
    with pytest.raises(ValueError):
        build_key(7, PoolKind.KV, key_protocol=protocol)
    for kind in (PoolKind.SWA, PoolKind.MAMBA):
        with pytest.raises(ValueError):
            build_key(digest, kind, key_protocol=protocol)
    for raw in ("[7 0]", "xxh3-128-v1:" + "0" * 32, np.array([7, 0], dtype=np.uint64)):
        with pytest.raises(ValueError):
            build_key(raw, PoolKind.KV)
