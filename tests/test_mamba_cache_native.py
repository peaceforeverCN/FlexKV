"""Production-import and C++ parity tests (CPU; requires built flexkv.c_ext)."""
import numpy as np
import pytest

pytest.importorskip("torch")
c_ext = pytest.importorskip("flexkv.c_ext")

from flexkv.cache.cache_engine import CacheEngineAccel, GlobalCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import (
    CacheConfig, GLOBAL_CONFIG_FROM_ENV, MambaPoolConfig, ModelConfig, SWAPoolConfig,
)
from flexkv.common.pool import PoolId
from flexkv.common.transfer import DeviceType, TransferType

pytestmark = pytest.mark.unit


def _seq(n):
    return SequenceMeta(np.arange(n, dtype=np.int64), tokens_per_block=2)


def _insert(tree, n):
    import torch
    sequence = _seq(n)
    return tree.insert(torch.arange(n // 2, dtype=torch.int64),
                       sequence.block_hashes_i64(), sequence.num_blocks, -1)


def test_native_independent_match_split_and_tombstone():
    import torch
    tree = c_ext.CRadixTreeIndex(2)
    leaf = _insert(tree, 8)
    tree.set_swa(leaf, 0)
    tree.set_mamba(leaf, 0)
    parent = tree.split_node(leaf, 2)
    tree.set_mamba(parent, 1)
    result = tree.match_prefix(_seq(6).block_hashes_i64(), 3, False)
    assert result.num_matched_blocks == 3
    assert result.mamba_hit_blocks == 2
    assert result.last_mamba_node.mamba_host_slot == 1
    assert result.swa_hit_blocks == 0
    tree.promote_mamba(leaf)
    output = torch.empty(0, dtype=torch.int64)
    assert tree.evict_mamba(output, 1) == 1
    assert output.numel() == 0
    assert tree.drain_freed_mamba_slots() == [1]
    assert tree.drain_freed_swa_slots() == []
    result = tree.match_prefix(_seq(8).block_hashes_i64(), 4, False)
    assert result.mamba_hit_blocks == 4
    # The unlocked leaf is deleted atomically, then its tombstone parent.
    assert tree.evict_mamba(output, 1) == 1
    assert set(output.tolist()) == {0, 1, 2, 3}
    assert tree.drain_freed_mamba_slots() == [0]
    assert tree.drain_freed_swa_slots() == [0]
    assert tree.is_empty()


@pytest.mark.parametrize("victim,pin", [("mamba", "swa"), ("swa", "mamba")])
def test_native_other_sidecar_lock_prevents_full_deletion(victim, pin):
    import torch
    tree = c_ext.CRadixTreeIndex(2)
    leaf = _insert(tree, 4)
    tree.set_swa(leaf, 5)
    tree.set_mamba(leaf, 5)
    getattr(leaf, "inc_" + pin + "_lock_ref")()
    output = torch.empty(0, dtype=torch.int64)
    assert tree.evict(output, 2) == 0
    assert getattr(tree, "evict_" + victim)(output, 1) == 1
    assert output.numel() == 0
    assert getattr(leaf, "has_" + pin)()
    getattr(leaf, "dec_" + pin + "_lock_ref")()
    assert tree.evict(output, 2) == 2
    assert tree.drain_freed_mamba_slots() == [5]
    assert tree.drain_freed_swa_slots() == [5]


@pytest.mark.parametrize("accelerated", [False, True], ids=["python", "native"])
def test_cpu_planner_public_interface(monkeypatch, accelerated):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", accelerated)
    config = CacheConfig(tokens_per_block=2, num_cpu_blocks=32)
    config.mamba = MambaPoolConfig(enabled=True, num_cpu_slots=4)
    config.enable_mamba_transfer = True
    value = GlobalCacheEngine(config, ModelConfig(num_layers=1, head_size=64))
    tokens = np.arange(8, dtype=np.int64)
    plan = value.put(1, tokens, None, tokens, 0, mamba_aware=True)
    assert len(plan[3]) == 2
    assert value.cpu_cache_engine.index.total_cached_blocks() == 0
    for callback in plan[3].values():
        callback()
    plan[2]()
    read = value.get(2, tokens, None, tokens, 0, mamba_aware=True)
    assert read[1].sum() == 8
    assert {op.pool_id for op in read[0]._op_map.values()
            if op.transfer_type == TransferType.H2D} == {PoolId.FULL_KV, PoolId.MAMBA}
    read[0].set_gpu_blocks(np.arange(4, dtype=np.int64), None, np.array([13], dtype=np.int64))
    state = next(op for op in read[0]._op_map.values() if op.pool_id == PoolId.MAMBA)
    assert state.dst_block_ids.tolist() == [13]
    read[2]()
    # The shorter endpoint has Full data but no state; do a checkpoint-only PUT.
    short = tokens[:4]
    backfill = value.put(3, short, None, short, 0, mamba_aware=True)
    assert backfill[1].sum() == 0
    assert backfill[0].num_ops == 1
    for callback in backfill[3].values():
        callback()
    backfill[2]()
    assert value.cpu_cache_engine.match(_seq(4)).mamba_hit_blocks == 2
    value.reset()
    assert value.cpu_cache_engine.mamba_pool.num_used == 0


def test_native_pools_have_independent_capacity_and_full_reclaims_both():
    import torch
    engine = CacheEngineAccel(
        DeviceType.CPU, 16, 2, 0,
        swa_config=SWAPoolConfig(enabled=True, num_slots=2,
                                 num_swa_layers=1, bytes_per_token_per_layer=8),
        mamba_config=MambaPoolConfig(enabled=True, num_cpu_slots=3))
    assert engine._alloc_swa_slot() == 0
    assert engine._alloc_mamba_slot() == 0
    node = engine.insert(_seq(4), engine.take(2))
    engine.index.set_swa(node, 0)
    engine.index.set_mamba(node, 0)
    assert (engine.swa_pool.num_free, engine.mamba_pool.num_free) == (1, 2)
    evicted = torch.empty(0, dtype=torch.int64)
    assert engine.index.evict(evicted, 2) == 2
    engine.recycle(evicted.numpy())
    assert (engine.swa_pool.num_free, engine.mamba_pool.num_free) == (2, 3)
    assert engine.mempool.num_free_blocks == 16


@pytest.mark.parametrize("accelerated", [False, True])
def test_default_put_remains_full_only(monkeypatch, accelerated):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", accelerated)
    cfg = CacheConfig(tokens_per_block=2, num_cpu_blocks=32)
    cfg.mamba = MambaPoolConfig(enabled=True, num_cpu_slots=3)
    cfg.enable_mamba_transfer = True
    value = GlobalCacheEngine(cfg, ModelConfig(num_layers=1, head_size=64))
    tokens = np.arange(8, dtype=np.int64)
    plan = value.put(1, tokens, None, tokens, 0)
    assert all(op.pool_id == PoolId.FULL_KV for op in plan[0]._op_map.values())
    for callback in plan[3].values():
        callback()
    plan[2]()
    match = value.cpu_cache_engine.match(_seq(8))
    assert match.num_matched_blocks == 4
    assert match.mamba_hit_blocks == 0
    assert value.cpu_cache_engine.mamba_pool.num_used == 0


@pytest.mark.parametrize("accelerated", [False, True], ids=["python", "native"])
def test_multitier_planner_public_interface(monkeypatch, accelerated):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", accelerated)
    config = CacheConfig(tokens_per_block=2, num_cpu_blocks=32,
                         enable_ssd=True, num_ssd_blocks=32,
                         enable_remote=True, num_remote_blocks=32)
    config.mamba = MambaPoolConfig(enabled=True, num_cpu_slots=4,
                                   num_ssd_slots=3, num_remote_slots=2)
    config.enable_mamba_transfer = True
    value = GlobalCacheEngine(config, ModelConfig(num_layers=1, head_size=64))
    assert [value.cache_engines[tier].mamba_pool.num_slots
            for tier in (DeviceType.CPU, DeviceType.SSD, DeviceType.REMOTE)] == [4, 3, 2]
    tokens = np.arange(8, dtype=np.int64)
    plan = value.put(1, tokens, None, tokens, 0, mamba_aware=True)
    cpu_ops = [op for op in plan[0]._op_map.values() if op.transfer_type == TransferType.D2H]
    for op in cpu_ops:
        plan[3][op.op_id]()
    cpu_node = value.cpu_cache_engine.match(_seq(8)).last_mamba_node
    assert cpu_node is not None and cpu_node.mamba_lock_ref > 0
    assert value.cpu_cache_engine._evict_mamba_slots(1) == 0
    assert value.ssd_cache_engine.match(_seq(8)).mamba_hit_blocks == 0
    for op_id, callback in plan[3].items():
        callback()  # Includes duplicate CPU completions.
    plan[2]()
    for engine in value.cache_engines.values():
        assert engine.match(_seq(8)).mamba_hit_blocks == 4
        assert engine.mempool.num_used_blocks == 4
        assert engine.mamba_pool.num_used == 1
    value.cpu_cache_engine.reset()
    read = value.get(2, tokens, None, tokens, 0, mamba_aware=True)
    assert read[1].sum() == 8
    assert any(op.transfer_type == TransferType.DISK2H for op in read[0]._op_map.values())
    for callback in read[3].values():
        callback()
    read[2]()
    assert value.cpu_cache_engine.match(_seq(8)).mamba_hit_blocks == 4
    value.reset()
    for engine in value.cache_engines.values():
        assert engine.mamba_pool.num_used == 0
        assert engine.mempool.num_used_blocks == 0


def test_old_native_extension_fails_closed():
    # Missing methods are not silently treated as Full-only Mamba matches.
    assert hasattr(c_ext.CRadixTreeIndex, "set_mamba"), "Rebuild flexkv.c_ext for Mamba support"
    assert hasattr(c_ext.CMatchResult, "mamba_hit_blocks")


def test_queued_probe_follows_live_checkpoint_without_promoting_lru():
    from concurrent.futures import Future
    from threading import RLock
    from types import SimpleNamespace as NS

    import torch
    from flexkv.integration.sglang.connector import FlexKVConnector
    from flexkv.kvmanager import KVManager
    from flexkv.kvtask import KVTaskEngine
    from flexkv.server.request import CpuPrefixProbeSpec

    tree = c_ext.CRadixTreeIndex(2)
    leaf = _insert(tree, 8)
    tree.set_mamba(leaf, 0)
    parent = tree.split_node(leaf, 2)
    tree.set_mamba(parent, 1)
    tree.promote_mamba(leaf)
    engine = GlobalCacheEngine.__new__(GlobalCacheEngine)
    engine.index_accel = True
    engine.tokens_per_block = 2
    engine._cache_tree_lock = RLock()
    engine.cache_config = NS(enable_p2p_cpu=False, enable_cpu=True, enable_mamba_transfer=True)
    engine.cpu_cache_engine = NS(index=tree, mamba_enabled=True)
    spec = CpuPrefixProbeSpec(_seq(8).block_hashes, 0, 3, 2, mamba_aware=True)
    assert engine.peek_cpu_prefix_batch([spec]) == ([4], [None])

    def submit(fn, *args):
        f = Future()
        f.set_result(fn(*args))
        return f

    task = KVTaskEngine.__new__(KVTaskEngine)
    task.shutdown = lambda: None  # No runtime thread or transport is created.
    task.cache_engine = engine
    task.cache_config = engine.cache_config
    task._update_tasks = lambda timeout: None
    task._runtime = NS(submit=submit, is_owner=True)
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = False
    manager.kv_task_engine = task
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.kv_manager = manager
    connector._sync_ctx = NS(is_sync_leader=True)
    connector._swa_kv_pool = None
    connector._mamba_state_groups = [object()]
    connector.page_size = 2
    prefix = connector.prepare_tokenizer_prefix(np.arange(6))
    assert connector.probe_tokenizer_prefix(prefix).result() == ([4], [None])
    assert connector.submit_cpu_prefix_probe([("r", np.arange(6), None)]).result() == ([4], [None])
    output = torch.empty(0, dtype=torch.int64)
    assert tree.evict_mamba(output, 1) == 1
    assert tree.drain_freed_mamba_slots() == [1]
    assert connector.probe_tokenizer_prefix(prefix).result() == ([0], [None])
    assert engine.peek_cpu_prefix_batch([spec]) == ([0], [None])
