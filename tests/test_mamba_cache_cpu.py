"""Numpy-only executable tests for independent Mamba indexing and CPU plans.

Run directly with ``python3 tests/test_mamba_cache_cpu.py`` on machines without
PyTorch/native extensions. AST loading executes the real index, allocator,
planner, task manager, transfer graph and commit code without their GPU import
side effects. Hashing (SHA256 test backend), tracing/logging, runtime scheduling
and transport polling are replaced. These tests are not native/CUDA or
byte-transfer validation; see test_mamba_cache_native.py.
"""
import ast
import copy
import hashlib
import heapq
import itertools
import logging
from operator import index
from dataclasses import dataclass, field, replace, InitVar
from enum import Enum, IntEnum, auto
from functools import partial, wraps
from pathlib import Path
import sys
import threading
import time
import types
from typing import *
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class _StripImports(ast.NodeTransformer):
    def visit_Import(self, node):
        return None

    def visit_ImportFrom(self, node):
        return None


def _load(relative, env, names=None):
    tree = ast.parse((ROOT / relative).read_text())
    if names is not None:
        tree.body = [node for node in tree.body
                     if getattr(node, "name", None) in names
                     or (isinstance(node, ast.Assign) and any(
                         isinstance(target, ast.Name) and target.id in names
                         for target in node.targets))]
    else:
        tree.body = [node for node in tree.body if not isinstance(node, ast.If)]
    tree = _StripImports().visit(tree)
    tree.body.insert(0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
    ast.fix_missing_locations(tree)
    exec(compile(tree, str(ROOT / relative), "exec"), env)


class _Hasher:
    def __init__(self):
        self.reset()

    def reset(self):
        self.value = hashlib.sha256()

    def update(self, value):
        self.value.update(value.tobytes())

    def digest(self):
        return int.from_bytes(self.value.digest()[:8], "little", signed=True)


def _hashes(tokens, block_size, hasher):
    result = []
    for offset in range(0, len(tokens) // block_size * block_size, block_size):
        hasher.update(tokens[offset:offset + block_size])
        result.append(hasher.digest())
    return np.array(result, dtype=np.int64)


def _environment():
    module = types.ModuleType("_mamba_cpu_spec")
    sys.modules[module.__name__] = module
    env = module.__dict__
    env.update({key: value for key, value in globals().items() if not key.startswith("__")})
    noop = lambda *args, **kwargs: None
    env.update(Hasher=_Hasher, HashType=int, gen_hashes=_hashes,
               get_hash_size=lambda: 8, _INT64=np.dtype(np.int64),
               nvtx=types.SimpleNamespace(annotate=lambda *a, **kw: lambda f: f,
                   start_range=noop, end_range=noop, push_range=noop, pop_range=noop),
               flexkv_logger=types.SimpleNamespace(error=noop, debug=noop, info=noop,
                   is_enabled_for=lambda *a: False),
               summarize_id_tensor=lambda *a: "ids",
               eviction_log_aggregator=types.SimpleNamespace(record=noop),
               GLOBAL_CONFIG_FROM_ENV=types.SimpleNamespace(enable_layerwise_transfer=False),
               DEVICE_TYPE=["CPU", "GPU", "SSD", "REMOTE"],
               _VALID_EVICTION_POLICIES={"lru", "lfu", "slru", "fifo", "mru", "filo"})
    _load("flexkv/common/pool.py", env, {"PoolId"})
    _load("flexkv/common/hash_utils.py", env, {"HASH_BITS_LEGACY", "HASH_BITS_WIDE"})
    _load("flexkv/common/block.py", env, {"SequenceMeta", "_get_namespace_hash_key", "format_block_hash"})
    _load("flexkv/common/type.py", env)
    _load("flexkv/common/transfer.py", env)
    _load("flexkv/cache/mempool.py", env)
    _load("flexkv/cache/radixtree.py", env, {"MatchResult", "RadixNode", "RadixTreeIndex"})
    _load("flexkv/cache/mamba_cache_engine.py", env)
    _load("flexkv/cache/swa_cache_engine.py", env, {"SWAPutChainOpIds", "SWAOpConstructor"})
    _load("flexkv/cache/cache_engine.py", env, {"CacheStrategy"})
    env["DEFAULT_CACHE_STRATEGY"] = env["CacheStrategy"]()
    env["CPUONLY_CACHE_STRATEGY"] = env["CacheStrategy"](ignore_ssd=True, ignore_remote=True)
    _load("flexkv/cache/cache_engine.py", env, {
        "_synchronized_cache_tree", "TransferPlanHandle", "RequestWindow", "resolve_get_cache_strategy",
        "DeferredCacheInsert", "DeferredPublishResult", "DeferredRelease",
        "DeferredTierCommit", "PutTransferPlan", "GetTransferPlan",
        "CacheEngine", "GlobalCacheEngine"})
    env.update(on_runtime=lambda f=None, **kw: f if f is not None else (lambda f: f),
               get_nvtx_default_color=lambda: 0)
    _load("flexkv/common/request.py", env, {"StoreReservationError", "KVResponse", "KVResponseStatus"})
    _load("flexkv/kvtask.py", env, {
        "TaskStatus", "TaskType", "KVTask", "KVTaskManager", "KVTaskEngine",
        "TASK_STATUS_TO_RESPONSE_STATUS", "convert_to_response_status",
        "PPStageMappingCoordinator", "validate_mamba_draft_gpu_blocks"})
    return env


ENV = _environment()
TPB = 2


def seq(values, namespace=None):
    return ENV["SequenceMeta"](np.array(values, dtype=np.int64), TPB, namespace)


def ids(*values):
    return np.array(values, dtype=np.int64)


def planner(slots=4, blocks=32):
    cfg = types.SimpleNamespace(enabled=True, num_cpu_slots=slots)
    engine = ENV["CacheEngine"](ENV["DeviceType"].CPU, blocks, TPB, 0,
                                 mamba_config=cfg)
    value = ENV["GlobalCacheEngine"].__new__(ENV["GlobalCacheEngine"])
    value.cpu_cache_engine = engine
    value.cache_engines = {ENV["DeviceType"].CPU: engine}
    value._cache_tree_lock = threading.RLock()
    value.tokens_per_block = TPB
    value.use_mooncake_store_backend = False
    value._metrics_collector = None
    value.index_accel = False
    value.ssd_cache_engine = value.remote_cache_engine = None
    value.swa_op_constructor = types.SimpleNamespace(enabled=False)
    value._empty_put_return = lambda request_id: ENV["PutTransferPlan"].empty()
    value.cache_config = types.SimpleNamespace(
        mamba=cfg, tokens_per_block=TPB, enable_cpu=True,
        enable_mamba_transfer=True, enable_swa_transfer=False,
        enable_ssd=False, enable_remote=False, enable_gds=False,
        enable_p2p_cpu=False, enable_p2p_ssd=False)
    return value


def put(value, tokens, namespace=None, end=None):
    tokens = np.asarray(tokens, dtype=np.int64)
    mask = None if end is None else np.arange(len(tokens)) < end
    size = len(tokens) if end is None else end
    return value.put(1, tokens, mask, np.arange(size, dtype=np.int64), 0,
                     namespace=namespace, mamba_aware=True)


def get(value, tokens, namespace=None, end=None, begin=0, compact=False):
    tokens = np.asarray(tokens, dtype=np.int64)
    end = len(tokens) if end is None else end
    mask = (np.arange(len(tokens)) >= begin) & (np.arange(len(tokens)) < end)
    return value.get(1, tokens, mask, np.arange(end - begin, dtype=np.int64), 0,
                     namespace=namespace, mamba_aware=True, count_only=compact)


def complete(plan, failed=False):
    for callback in plan[3].values():
        callback(types.SimpleNamespace(failed=failed, block_results=None))
    plan[2]()


class MambaIndexTests(unittest.TestCase):
    def setUp(self):
        self.tree = ENV["RadixTreeIndex"](TPB)

    def test_existing_swa_python_invariants(self):
        path = "tests/test_swa_node_mount.py"
        tree = ast.parse((ROOT / path).read_text())
        names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)
                 and (node.name.startswith("test_py_")
                      or node.name.startswith("test_promote_swa_")
                      or node.name in {"_seq", "_phys", "_three_swa_leaves"})}
        # This one imports the production torch-bearing SWAPoolConfig; its
        # allocator/reset equivalent is tested independently below.
        names.discard("test_py_reset_rearms_swa_pool_via_host_pool")
        ENV["TPB"] = TPB
        _load(path, ENV, names)
        for name in sorted(names):
            if name.startswith("test_"):
                with self.subTest(existing=name):
                    ENV[name]()

    def test_split_and_exact_checkpoint_only(self):
        node = self.tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        self.tree.set_mamba(node, 0)
        self.tree.set_swa(node, 0)
        prefix = self.tree.split_node(node, 2)
        self.assertFalse(prefix.has_mamba())
        self.assertFalse(prefix.has_swa())
        self.assertEqual(self.tree.match_prefix(seq(range(6))).mamba_hit_blocks, 0)
        self.tree.set_mamba(prefix, 1)
        result = self.tree.match_prefix(seq(range(6)))
        self.assertEqual(result.num_matched_blocks, 3)
        self.assertEqual(result.mamba_hit_blocks, 2)
        self.assertIs(result.last_mamba_node, prefix)
        self.assertEqual(self.tree.match_prefix(seq(range(8))).mamba_hit_blocks, 4)
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [])

    def test_independent_lru_and_internal_eviction(self):
        node = self.tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        prefix = self.tree.split_node(node, 2)
        self.tree.set_mamba(prefix, 0)
        self.tree.set_mamba(node, 1)
        self.tree.set_swa(prefix, 0)
        self.tree.set_swa(node, 1)
        self.tree.promote_swa(prefix)
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual(count, 1)
        self.assertEqual(len(blocks), 0)
        self.assertTrue(prefix.has_swa())
        self.assertFalse(prefix.has_mamba())
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [0])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [])
        self.assertEqual(self.tree.match_prefix(seq(range(8))).mamba_hit_blocks, 4)

    def test_cross_pool_pin_prevents_leaf_deletion(self):
        for victim, pin in (("mamba", "swa"), ("swa", "mamba")):
            tree = ENV["RadixTreeIndex"](TPB)
            node = tree.insert(seq(range(4)), ids(0, 1))
            tree.set_swa(node, 0)
            tree.set_mamba(node, 0)
            getattr(node, "inc_" + pin + "_lock_ref")()
            self.assertEqual(len(tree.evict(2)[0]), 0)
            blocks, count = getattr(tree, "evict_" + victim)(1)
            self.assertEqual((len(blocks), count), (0, 1))
            self.assertTrue(getattr(node, "has_" + pin)())
            getattr(node, "dec_" + pin + "_lock_ref")()
            blocks, _ = tree.evict(2)
            self.assertEqual(len(blocks), 2)
            self.assertEqual(tree.drain_freed_mamba_slots(), [0])
            self.assertEqual(tree.drain_freed_swa_slots(), [0])

    def test_leaf_deletion_cascades_but_stops_at_other_live_sidecar(self):
        node = self.tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        prefix = self.tree.split_node(node, 2)
        self.tree.set_mamba(node, 0)
        self.tree.set_swa(prefix, 0)
        blocks, _ = self.tree.evict_mamba(1)
        self.assertEqual(list(blocks), [2, 3])
        self.assertEqual(self.tree.total_cached_blocks(), 2)
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [0])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [])
        self.tree.record_freed_swa_slot(prefix)
        self.tree.insert(seq(range(8)), ids(2, 3))
        self.tree.set_mamba(self.tree.match_prefix(seq(range(8))).last_node, 1)
        blocks, _ = self.tree.evict_mamba(1)
        self.assertEqual(set(blocks), {0, 1, 2, 3})
        self.assertTrue(self.tree.is_empty())

    def test_full_shrink_frees_both_once(self):
        node = self.tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        self.tree.set_mamba(node, 7)
        self.tree.set_swa(node, 7)
        self.assertEqual(list(self.tree.evict(1)[0]), [3])
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [7])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [7])
        self.tree.evict(3)
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [])

    def test_mamba_pin_and_full_pin_have_distinct_effect(self):
        node = self.tree.insert(seq(range(4)), ids(0, 1))
        self.tree.set_mamba(node, 3)
        node.inc_mamba_lock_ref()
        self.assertEqual(self.tree.evict_mamba(1)[1], 0)
        node.dec_mamba_lock_ref()
        node.lock()
        self.assertEqual(self.tree.evict_mamba(1)[1], 1)
        self.assertEqual(self.tree.total_cached_blocks(), 2)
        node.unlock()

    def test_probe_does_not_heat_mamba_lru(self):
        a = self.tree.insert(seq(range(4)), ids(0, 1))
        b = self.tree.insert(seq(range(10, 14)), ids(2, 3))
        self.tree.set_mamba(a, 0)
        self.tree.set_mamba(b, 1)
        self.tree.match_prefix(seq(range(4)), update_cache_info=False)
        self.tree.evict_mamba(1)
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [0])

    def test_merge_moves_both_sidecars_and_respects_pins(self):
        node = self.tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        parent = self.tree.split_node(node, 2)
        for pool in ("swa", "mamba"):
            getattr(self.tree, "set_" + pool)(parent, 0)
            getattr(self.tree, "set_" + pool)(node, 1)
        node.inc_mamba_lock_ref()
        with self.assertRaises(RuntimeError):
            self.tree.merge_child(parent)
        node.dec_mamba_lock_ref()
        self.tree.merge_child(parent)
        self.assertEqual(parent.mamba_host_slot, 1)
        self.assertEqual(parent.swa_host_slot, 1)
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [0])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [0])


class MambaPlannerTests(unittest.TestCase):
    def test_default_public_put_remains_full_only(self):
        value = planner()
        tokens = np.arange(8, dtype=np.int64)
        plan = value.put(1, tokens, None, tokens, 0)
        self.assertTrue(all(op.pool_id == ENV["PoolId"].FULL_KV
                            for op in plan[0]._op_map.values()))
        complete(plan)
        match = value.cpu_cache_engine.match(seq(range(8)))
        self.assertEqual(match.num_matched_blocks, 4)
        self.assertEqual(match.mamba_hit_blocks, 0)
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
        self.assertEqual(value.put(2, tokens, None, tokens, 0)[0].num_ops, 0)

    def test_joint_publish_and_get_barrier_pins(self):
        value = planner()
        plan = put(value, range(8))
        self.assertEqual(value.cpu_cache_engine.index.total_cached_blocks(), 0)
        self.assertEqual(len(plan[3]), 2)
        first = next(iter(plan[3].values()))
        first()
        self.assertEqual(value.cpu_cache_engine.index.total_cached_blocks(), 0)
        complete(plan)
        engine = value.cpu_cache_engine
        self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 4)
        self.assertEqual(engine.mamba_pool.num_used, 1)
        read = get(value, range(8))
        self.assertEqual(int(read[1].sum()), 8)
        graph = read[0]
        state = next(op for op in graph._op_map.values() if op.pool_id == ENV["PoolId"].MAMBA)
        self.assertEqual(state.dst_block_ids.tolist(), [-1])
        self.assertEqual(len(graph._op_map[read[4]].predecessors), 2)
        node = engine.match(seq(range(8))).last_mamba_node
        self.assertEqual(node.mamba_lock_ref, 1)
        self.assertEqual(engine._evict_mamba_slots(1), 0)
        read[2].abort()
        read[2]()  # idempotent, including abort/completion races
        self.assertEqual(node.mamba_lock_ref, 0)
        self.assertEqual(node.lock_cnt, 0)

    def test_completed_joint_transfer_reports_l2_occupancy_and_slot_pressure(self):
        value = planner(slots=1)
        gauges, evictions = {}, {}
        metrics = types.SimpleNamespace(
            update_mempool_stats=lambda device, total, free: gauges.update({device: (total, free)}),
            record_eviction=lambda device, count: evictions.update({device: count}),
            record_allocation=lambda *_: None,
        )
        value._metrics_collector = value.cpu_cache_engine._metrics_collector = metrics
        complete(put(value, range(8)))
        self.assertEqual(gauges, {"cpu": (32, 28), "cpu_mamba": (1, 0)})
        complete(put(value, range(8, 14)))
        self.assertEqual(gauges, {"cpu": (32, 29), "cpu_mamba": (1, 0)})
        self.assertEqual(evictions, {"cpu": 4, "cpu_mamba": 1})

    def test_full_only_is_not_a_checkpoint_then_state_only_backfill(self):
        value = planner()
        engine = value.cpu_cache_engine
        blocks = engine.take(4)
        engine.insert(seq(range(8)), blocks)
        self.assertEqual(get(value, range(8))[1].sum(), 0)
        plan = put(value, range(8))
        self.assertEqual(plan[1].sum(), 0)
        self.assertEqual(plan[0].num_ops, 1)
        state = next(iter(plan[0]._op_map.values()))
        self.assertEqual(state.pool_id, ENV["PoolId"].MAMBA)
        # Late binding has no Full op and therefore accepts an empty Full map.
        plan[0].set_gpu_blocks(ids(), None, ids(17))
        self.assertEqual(state.src_block_ids.tolist(), [17])
        complete(plan)
        read = get(value, range(8))
        self.assertEqual(read[1].sum(), 8)
        read[2]()

    def test_draft_tail_backfill_from_complete_page_table_and_restore_overlap(self):
        value = planner()
        value.cache_config.mamba.draft_tail_pages = 3
        engine = value.cpu_cache_engine
        sequence = seq(range(10))
        engine.insert(sequence, engine.take(5))
        for failed in (True, False):
            plan = put(value, range(10))
            self.assertEqual(plan[1].sum(), 0)
            self.assertEqual(plan[0].num_ops, 1)
            state = next(iter(plan[0]._op_map.values()))
            with self.assertRaisesRegex(ValueError, "checkpoint's Full GPU page mapping"):
                plan[0].set_gpu_blocks(ids(), None, ids(17), mamba_draft_gpu_blocks=ids(4, 9, 3))
            plan[0].set_gpu_blocks(ids(), None, ids(17), mamba_draft_gpu_blocks=ids(8, 6, 4, 9, 3))
            slot = state.dst_block_ids[0]
            self.assertEqual(state.mamba_draft_pages.tolist(), [[slot, 0, 4], [slot, 1, 9], [slot, 2, 3]])
            self.assertEqual(engine.match(sequence).mamba_hit_blocks, 0)
            complete(plan, failed=failed)
            self.assertEqual(engine.match(sequence).mamba_hit_blocks, 0 if failed else 5)
        self.assertEqual(put(value, range(10))[0].num_ops, 0)
        read = get(value, range(10), begin=8)
        state = next(op for op in read[0]._op_map.values() if op.pool_id == ENV["PoolId"].MAMBA)
        read[0].set_gpu_blocks(ids(11), None, ids(19), mamba_draft_gpu_blocks=ids(11))
        self.assertEqual(state.mamba_draft_pages.tolist(), [[slot, 2, 11]])
        read[2]()

    def test_interior_checkpoint_and_bounded_get(self):
        value = planner()
        complete(put(value, range(8)))
        self.assertEqual(get(value, range(8), end=6)[1].sum(), 0)
        # Full already cached: split at exactly the earlier checkpoint boundary.
        complete(put(value, range(8), end=4))
        read = get(value, range(8), end=6)
        self.assertEqual(read[1].tolist(), [True] * 4 + [False] * 4)
        read[2]()
        read = get(value, range(8), begin=2, end=6, compact=True)
        self.assertEqual((read[1].start, read[1].stop), (2, 4))
        read[2]()

    def test_failed_and_cancelled_writers_never_publish(self):
        for fail in (True, False):
            value = planner()
            plan = put(value, range(8))
            if fail:
                complete(plan, failed=True)
            else:
                plan[2].abort()
            engine = value.cpu_cache_engine
            self.assertTrue(engine.index.is_empty())
            self.assertEqual(engine.mamba_pool.num_used, 0)
            self.assertEqual(engine.mempool.num_free_blocks, 32)
            plan[2].abort()

    def test_missing_writer_completion_fails_closed(self):
        value = planner()
        plan = put(value, range(8))
        next(iter(plan[3].values()))()
        plan[2]()
        self.assertTrue(value.cpu_cache_engine.index.is_empty())
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)

    def test_concurrent_writers_rematch_and_deduplicate(self):
        value = planner()
        a, b = put(value, range(8)), put(value, range(8))
        complete(b)
        complete(a)
        engine = value.cpu_cache_engine
        self.assertEqual(engine.index.total_cached_blocks(), 4)
        self.assertEqual(engine.mempool.num_used_blocks, 4)
        self.assertEqual(engine.mamba_pool.num_used, 1)

    def test_alloc_failure_does_not_leak(self):
        value = planner(blocks=2)
        plan = put(value, range(8))
        self.assertEqual(plan[0].num_ops, 0)
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
        self.assertEqual(value.cpu_cache_engine.mempool.num_free_blocks, 2)

    def test_namespace_and_reset(self):
        value = planner()
        complete(put(value, range(8), namespace=["tenant-a"]))
        self.assertEqual(get(value, range(8), namespace=["tenant-b"])[1].sum(), 0)
        engine = value.cpu_cache_engine
        engine.reset()
        self.assertTrue(engine.index.is_empty())
        self.assertEqual(engine.mamba_pool.num_used, 0)
        self.assertEqual(engine.mempool.num_free_blocks, 32)

    def test_capacity_evicts_leaf_and_recycles_full(self):
        value = planner(slots=1)
        complete(put(value, range(8)))
        complete(put(value, range(10, 18)))
        engine = value.cpu_cache_engine
        self.assertEqual(engine.mamba_pool.num_used, 1)
        self.assertEqual(engine.mempool.num_used_blocks, 4)
        self.assertEqual(engine.match(seq(range(8))).num_matched_blocks, 0)

    def test_unaligned_put_does_not_relabel_checkpoint(self):
        value = planner()
        with self.assertRaises(ValueError):
            put(value, range(7))
        with self.assertRaises(ValueError):
            put(value, range(8), end=5)
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
        self.assertEqual(value.cpu_cache_engine.mempool.num_used_blocks, 0)

    def test_unsupported_modes_rejected(self):
        for attr in ("enable_gds", "enable_p2p_cpu", "enable_p2p_ssd",
                     "enable_kv_sharing", "enable_3rd_remote", "enable_swa_transfer"):
            value = planner()
            setattr(value.cache_config, attr, True)
            with self.assertRaises(NotImplementedError):
                put(value, range(8))
        value = planner()
        value.cache_config.enable_mamba_transfer = False
        with self.assertRaises(ValueError):
            get(value, range(8))

    def test_pressure_and_inflight_plan_accounting(self):
        value = planner(slots=5, blocks=24)
        rng = np.random.RandomState(17)
        pending = []
        for step in range(400):
            if pending and (len(pending) >= 4 or rng.rand() < 0.4):
                plan, is_put = pending.pop(int(rng.randint(len(pending))))
                if rng.rand() < 0.3:
                    plan[2].abort()
                elif is_put:
                    complete(plan)
                else:
                    plan[2]()
            else:
                length = int(rng.randint(1, 5)) * 2
                tokens = np.arange(length) + int(rng.randint(6)) * 20
                is_put = rng.rand() < 0.65
                plan = put(value, tokens) if is_put else get(value, tokens)
                if plan[4] >= 0:
                    pending.append((plan, is_put))
        for plan, _ in pending:
            plan[2].abort()
        engine = value.cpu_cache_engine
        self.assertEqual(engine.mempool.num_used_blocks, engine.index.total_cached_blocks())
        self.assertEqual(engine.mamba_pool.num_used, engine.index.total_mamba_slots())
        queue = [engine.index.root_node]
        while queue:
            node = queue.pop()
            self.assertEqual(node.mamba_lock_ref, 0)
            self.assertEqual(node.lock_cnt, 0)
            queue.extend(node.children.values())
        engine.reset()
        self.assertEqual(engine.mempool.num_used_blocks, 0)
        self.assertEqual(engine.mamba_pool.num_used, 0)

    def test_direct_slot_bind_and_missing_slot_rejected(self):
        value = planner()
        plan = put(value, range(8))
        graph = plan[0]
        with self.assertRaises(ValueError):
            graph.set_gpu_blocks(ids(10, 11, 12, 13))
        graph.set_gpu_blocks(ids(10, 11, 12, 13), None, ids(17))
        state = next(op for op in graph._op_map.values() if op.pool_id == ENV["PoolId"].MAMBA)
        self.assertEqual(state.src_block_ids.tolist(), [17])
        plan[2].abort()


class MambaTaskIntegrationTests(unittest.TestCase):
    @staticmethod
    def task_engine(value):
        # Real task/planner methods, without starting runtime threads or DMA.
        engine = ENV["KVTaskEngine"].__new__(ENV["KVTaskEngine"])
        engine.cache_engine, engine.cache_config = value, value.cache_config
        engine.tasks, engine.graph_to_task = {}, {}
        engine.prefetch_tasks, engine.prefetch_jobs = {}, {}
        engine.task_id_counter, engine.task_id_lock = 1, threading.Lock()
        noop = lambda *args, **kwargs: None
        engine._update_tasks = noop
        engine._log_task_created = engine._log_task_terminal = noop
        engine.tracer = types.SimpleNamespace(trace_request=noop)
        return engine

    def test_state_only_put_retains_task_and_binds_raw_slot(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                value = planner()
                tokens = np.arange(4, dtype=np.int64)
                complete(value.put(0, tokens, None, tokens, 0))
                engine = self.task_engine(value)
                task_id, mask, needs_transfer = engine.put_match_batch([dict(
                    token_ids=tokens, compact_result=compact, mamba_aware=True,
                )])[0]
                count = mask.count if compact else int(np.count_nonzero(mask))
                self.assertEqual(count, 0)
                self.assertTrue(needs_transfer)
                task = engine.tasks[task_id]
                self.assertEqual(task.status, ENV["TaskStatus"].UNREADY)
                self.assertEqual(task.graph.num_ops, 1)
                state = next(iter(task.graph._op_map.values()))
                self.assertEqual(state.pool_id, ENV["PoolId"].MAMBA)
                engine.set_slot_mappings(
                    [task_id], [ids()], mamba_slot_mappings=[ids(7)])
                self.assertEqual(task.status, ENV["TaskStatus"].READY)
                self.assertEqual(state.src_block_ids.tolist(), [7])
                self.assertEqual(task.slot_mapping.size, 0)
                self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 1)
                engine._cancel_task(task_id)
                self.assertNotIn(task_id, engine.tasks)
                self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
                self.assertEqual(value.cpu_cache_engine.mempool.num_used_blocks, 2)
                node = value.cpu_cache_engine.match(seq(tokens)).last_node
                self.assertEqual(node.lock_cnt, 0)

    def test_joint_put_binds_tail_before_full_dedup_and_batches(self):
        value = planner()
        value.cache_config.mamba.draft_tail_pages = 3
        engine = self.task_engine(value)
        engine.model_config = types.SimpleNamespace(pp_size=4)
        graphs, ends = [], []
        for prefix_hits, base in ((4, 0), (3, 100), (0, 200)):
            prefix = np.arange(base, base + prefix_hits * TPB, dtype=np.int64)
            if prefix.size:
                complete(value.put(0, prefix, None, prefix, 0))
            tokens = np.arange(base, base + (4 if base < 200 else 2) * TPB, dtype=np.int64)
            task_id, mask, needed = engine.put_match_batch([
                dict(token_ids=tokens, compact_result=True, mamba_aware=True)])[0]
            self.assertTrue(needed)
            self.assertEqual(mask.start, prefix_hits * TPB)
            mappings = {rank: np.arange(len(tokens), dtype=np.int64) + base + 20 * rank
                        for rank in range(4)}
            for rank in (0, 1, 2):
                mappings[rank] = mappings[rank][mask.start:mask.stop]
            stage_state = {rank: ids(base + rank) for rank in range(4)}
            task = engine.tasks[task_id]
            with self.assertRaisesRegex(ValueError, "Full GPU page mapping"):
                engine.set_slot_mappings([task_id], [mappings[0]],
                                         mamba_slot_mappings=[stage_state[0]])
            self.assertEqual(task.status, ENV["TaskStatus"].UNREADY)
            engine.set_slot_mappings([task_id], [mappings[0]],
                                     mamba_slot_mappings=[stage_state[0]],
                                     pp_slot_mappings=[mappings],
                                     pp_mamba_slot_mappings=[stage_state])
            state = next(op for op in task.graph._op_map.values()
                         if op.pool_id == ENV["PoolId"].MAMBA)
            end = len(tokens) // TPB
            tail = range(max(0, end - 3), end)
            np.testing.assert_array_equal(state.mamba_draft_pages, [
                [state.dst_block_ids[0], ordinal, (base + 60) // TPB + page]
                for ordinal, page in enumerate(tail)])
            full_ops = [op for op in task.graph._op_map.values()
                        if op.pool_id == ENV["PoolId"].FULL_KV
                        and op.transfer_type == ENV["TransferType"].D2H]
            self.assertEqual(len(full_ops), int(end > prefix_hits))
            if full_ops:
                self.assertEqual(full_ops[0].pp_gpu_block_ids[3].tolist(),
                                 [(base + 60) // TPB + page for page in range(prefix_hits, end)])
            graphs.append(task.graph)
            ends.append(task.task_end_op_id)
        batch, _, _ = ENV["merge_to_batch_graph"](1000, graphs, ends, {})
        state = next(op for op in batch._op_map.values() if op.pool_id == ENV["PoolId"].MAMBA)
        self.assertEqual(state.mamba_draft_pages[:, 2].tolist(), [31, 32, 33, 81, 82, 83, 130, 131])
        self.assertEqual(state.pp_gpu_block_ids[3].tolist(), [3, 103, 203])
        for task_id in list(engine.tasks):
            engine._cancel_task(task_id)

    def test_ring_put_stages_report_separate_tail_and_full_miss_tables(self):
        value = planner()
        value.cache_config.mamba.draft_tail_pages = 3
        value.cache_config.mamba.draft_ring = True
        tokens = ids(*range(10))
        complete(value.put(0, tokens[:8], None, tokens[:8], 0))
        engine = self.task_engine(value)
        engine.model_config = types.SimpleNamespace(pp_size=4)
        task_id, mask, needed = engine.put_match_batch([
            dict(token_ids=tokens, compact_result=True, mamba_aware=True)])[0]
        self.assertTrue(needed)
        self.assertEqual((mask.start, mask.stop), (8, 10))
        graph = engine.tasks[task_id].graph
        ready = []
        coord = ENV["PPStageMappingCoordinator"](4, lambda *args: ready.append(args), self.fail)
        draft = ids(73, 71, 72)  # chronologically ordered, with physical wraparound
        with self.assertRaisesRegex(ValueError, "last PP stage"):
            coord.report(task_id, 0, ids(20, 21), ids(3), mamba_draft_gpu_blocks=draft)
        for rank in (3, 1, 0, 2):
            result = coord.report(task_id, rank, ids(20 + rank * 2, 21 + rank * 2),
                                  ids(3 + rank), mamba_draft_gpu_blocks=draft if rank == 3 else None)
            self.assertEqual(result, "launched" if rank == 2 else "pending")
        self.assertEqual(len(ready), 1)
        tid, full, state, pages = ready[0]
        for invalid in (None, ids(73, 71), ids(73, 71, 72, 70), ids(73, 73, 72), draft.astype(np.int32)):
            with self.assertRaisesRegex(ValueError, "Mamba draft GPU pages"):
                engine.set_slot_mappings([tid], [full[0]], mamba_slot_mappings=[state[0]],
                                         pp_slot_mappings=[full], pp_mamba_slot_mappings=[state],
                                         mamba_draft_gpu_blocks=[invalid])
        engine.set_slot_mappings([tid], [full[0]], mamba_slot_mappings=[state[0]],
                                 pp_slot_mappings=[full], pp_mamba_slot_mappings=[state],
                                 mamba_draft_gpu_blocks=[pages])
        mamba_op = next(op for op in graph._op_map.values() if op.pool_id == ENV["PoolId"].MAMBA)
        full_op = next(op for op in graph._op_map.values() if op.transfer_type == ENV["TransferType"].D2H
                       and op.pool_id == ENV["PoolId"].FULL_KV)
        self.assertEqual(full_op.pp_gpu_block_ids[3].tolist(), [13])
        self.assertEqual(mamba_op.pp_gpu_block_ids[3].tolist(), [6])
        self.assertEqual(mamba_op.mamba_draft_pages.tolist(),
                         [[mamba_op.dst_block_ids[0], i, page] for i, page in enumerate(draft)])
        engine._cancel_task(task_id)

    def test_reused_joint_slot_has_no_gpu_writer(self):
        value = planner()
        value.cache_config.mamba.draft_tail_pages = 3
        complete(put(value, range(6)))
        device = ENV["DeviceType"].SSD
        value.cache_engines[device] = value.ssd_cache_engine = ENV["CacheEngine"](
            device, 32, TPB, 0, mamba_config=value.cache_config.mamba)
        value.cache_config.enable_ssd = True
        engine = self.task_engine(value)
        engine.model_config = types.SimpleNamespace(pp_size=4)
        tokens = np.arange(6, dtype=np.int64)
        task_id, mask, needed = engine.put_match_batch([
            dict(token_ids=tokens, compact_result=True, mamba_aware=True)])[0]
        self.assertTrue(needed)  # SSD tier write-through still has work.
        self.assertEqual(mask.count, 0)
        graph = engine.tasks[task_id].graph
        self.assertFalse(graph._gpu_transfer_op_id)
        engine.set_slot_mappings([task_id], [ids()], mamba_slot_mappings=[ids(2)],
                                 pp_slot_mappings=[{0: ids(), 1: ids(), 2: ids(), 3: tokens + 12}])
        self.assertEqual(engine.tasks[task_id].status, ENV["TaskStatus"].READY)
        self.assertTrue(all(op.mamba_draft_pages is None for op in graph._op_map.values()))
        engine._cancel_task(task_id)

    def test_get_count_only_hit_miss_and_cancel_releases_pins(self):
        value = planner()
        tokens = np.arange(4, dtype=np.int64)
        complete(put(value, tokens))
        engine = self.task_engine(value)
        task_id, count = engine.get_match(tokens, count_only=True, mamba_aware=True)
        self.assertIsInstance(count, int)
        self.assertEqual(count, 4)
        self.assertIn(task_id, engine.tasks)
        self.assertGreater(engine.tasks[task_id].graph.num_ops, 0)
        node = value.cpu_cache_engine.match(seq(tokens)).last_mamba_node
        self.assertEqual(node.mamba_lock_ref, 1)
        self.assertGreater(node.lock_cnt, 0)
        engine._cancel_task(task_id)
        self.assertEqual(node.mamba_lock_ref, 0)
        self.assertEqual(node.lock_cnt, 0)
        self.assertEqual(engine.get_match(
            np.arange(20, 24, dtype=np.int64), count_only=True, mamba_aware=True,
        ), (-1, 0))
        self.assertEqual(engine.tasks, {})
        self.assertEqual(engine.graph_to_task, {})

    def test_masked_put_reserves_only_selected_prefix_in_all_modes(self):
        for compact in (False, True):
            for mamba_aware in (False, True):
                with self.subTest(compact=compact, mamba_aware=mamba_aware):
                    value = planner()
                    engine = self.task_engine(value)
                    tokens = np.arange(4, dtype=np.int64)
                    selected = np.array([True, True, False, False])
                    task_id, mask, needs_transfer = engine.put_match_batch([dict(
                        token_ids=tokens, token_mask=selected,
                        compact_result=compact, mamba_aware=mamba_aware,
                    )])[0]
                    self.assertTrue(needs_transfer)
                    np.testing.assert_array_equal(
                        mask.to_mask() if compact else mask, selected)
                    task = engine.tasks[task_id]
                    self.assertEqual(task.slot_mapping.dtype, np.dtype(np.int64))
                    self.assertEqual(task.slot_mapping.shape, (2,))
                    state_ops = [op for op in task.graph._op_map.values()
                                 if op.pool_id == ENV["PoolId"].MAMBA]
                    self.assertEqual(len(state_ops), int(mamba_aware))
                    engine.set_slot_mappings(
                        [task_id], [ids(0, 1)],
                        mamba_slot_mappings=[ids(7)] if mamba_aware else None)
                    self.assertEqual(task.status, ENV["TaskStatus"].READY)
                    if mamba_aware:
                        self.assertEqual(state_ops[0].src_block_ids.tolist(), [7])
                    engine._cancel_task(task_id)
                    self.assertEqual(engine.tasks, {})
                    self.assertEqual(value.cpu_cache_engine.mempool.num_used_blocks, 0)
                    self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
                    self.assertTrue(value.cpu_cache_engine.index.is_empty())


class MambaLayerwisePPTests(unittest.TestCase):
    def setUp(self):
        ENV["GLOBAL_CONFIG_FROM_ENV"].enable_layerwise_transfer = True

    def tearDown(self):
        ENV["GLOBAL_CONFIG_FROM_ENV"].enable_layerwise_transfer = False

    def engine(self, staging=None, empty_mamba_stage=None):
        graph = ENV["TransferOpGraph"]()
        ops = []
        for pool, src, dst in (
            (ENV["PoolId"].FULL_KV, ids(3, 4), ids(-1, -1)),
            (ENV["PoolId"].MAMBA, ids(7), ids(-1)),
        ):
            op = ENV["TransferOp"](graph_id=graph.graph_id,
                transfer_type=ENV["TransferType"].H2D,
                src_block_ids=src, dst_block_ids=dst, pool_id=pool)
            graph.add_transfer_op(op)
            ops.append(op)
        if staging is not None:
            for op in ops:
                read = ENV["TransferOp"](graph_id=graph.graph_id,
                    transfer_type=staging, pool_id=op.pool_id,
                    src_block_ids=op.src_block_ids + 100,
                    dst_block_ids=op.src_block_ids.copy())
                graph.add_transfer_op(read)
                graph.add_dependency(op.op_id, read.op_id)
        released, submissions = [], []
        parent = ENV["KVTask"](
            task_id=1, task_type=ENV["TaskType"].GET,
            task_end_op_id=ops[-1].op_id, task_end_op_finished=False,
            status=ENV["TaskStatus"].READY, token_ids=np.arange(4),
            slot_mapping=ids(), token_mask=None, graph=graph,
            return_mask=np.ones(4, dtype=np.bool_),
            callback=lambda: released.append(True), op_callback_dict={})
        engine = ENV["KVTaskEngine"].__new__(ENV["KVTaskEngine"])
        engine.tasks, engine.graph_to_task = {1: parent}, {graph.graph_id: 1}
        engine.model_config = types.SimpleNamespace(pp_size=2, nnodes=1)
        engine.cache_config = types.SimpleNamespace(tokens_per_block=2,
            mamba=types.SimpleNamespace(has_pp_stage_layout=True,
                pp_stage_layer_groups=lambda rank: [] if rank == empty_mamba_stage else [1]))
        engine.cache_engine = types.SimpleNamespace(
            slot_mapping_to_block_ids=lambda mapping, tpb: mapping[::tpb] // tpb)
        engine.transfer_handles = [types.SimpleNamespace(submit_batch=submissions.extend)]
        engine.shutdown = lambda: None
        return engine, parent, submissions, released

    def test_joint_get_uses_actual_hit_end_and_skips_l1_overlap(self):
        value = planner()
        value.cache_config.mamba.draft_tail_pages = 3
        complete(put(value, range(10)))
        engine = MambaTaskIntegrationTests.task_engine(value)
        engine.model_config = types.SimpleNamespace(pp_size=4, nnodes=1)
        engine.cache_config.mamba.has_pp_stage_layout = False
        tokens = np.arange(14, dtype=np.int64)
        task_id, count = engine.get_match(
            tokens, token_mask=tokens >= 6, mamba_aware=True, count_only=True)
        self.assertEqual(count, 4)  # requested through page 7; checkpoint at page 5
        parent = engine.tasks[task_id]
        state = next(op for op in parent.graph._op_map.values()
                     if op.pool_id == ENV["PoolId"].MAMBA)
        self.assertEqual(state.mamba_draft_range, (0, 1, 2))
        submissions = []
        engine.transfer_handles = [types.SimpleNamespace(submit_batch=submissions.extend)]
        engine.shutdown = lambda: None
        first = engine.launch_pp_stage_load(task_id, 0, ids(20, 21, 32, 33), ids(17), True, 1)
        op = next(iter(submissions[-1]._op_map.values()))
        self.assertIsNone(op.mamba_draft_pages)
        for layerwise in (False, True):
            if layerwise:
                # Fuse a separate GET plan to exercise both stage-local clone paths.
                task_id, _ = engine.get_match(tokens, token_mask=tokens >= 6,
                                              mamba_aware=True, count_only=True)
            child = engine.launch_pp_stage_load(task_id, 3, ids(80, 81, 100, 101), ids(33),
                                                layerwise, 1)
            op = next(op for op in submissions[-1]._op_map.values()
                      if op.transfer_type == ENV["TransferType"].LAYERWISE
                      or op.pool_id == ENV["PoolId"].MAMBA)
            self.assertEqual(op.target_pp_rank, 3)
            np.testing.assert_array_equal(op.mamba_draft_pages,
                                          [[state.src_block_ids[0], 1, 40],
                                           [state.src_block_ids[0], 2, 50]])
            engine.tasks[child].callback()
            for pp_rank in ((0, 1, 2) if layerwise else (1, 2)):
                engine.cancel_pp_stage_load(task_id, pp_rank)
        engine.tasks[first].callback()
        self.assertEqual(value.cpu_cache_engine.match(seq(range(10))).last_mamba_node.mamba_lock_ref, 0)

    def test_ring_exact_draft_only_and_deeper_joint_get(self):
        value = planner()
        value.cache_config.mamba.draft_tail_pages = 3
        value.cache_config.mamba.draft_ring = True
        value.cache_config.mamba.has_pp_stage_layout = False
        complete(put(value, range(10), namespace=["tenant-a"]))
        engine = MambaTaskIntegrationTests.task_engine(value)
        engine.model_config = types.SimpleNamespace(pp_size=4, nnodes=1)
        submissions = []
        engine.transfer_handles = [types.SimpleNamespace(submit_batch=submissions.extend)]
        engine.shutdown = lambda: None
        node = value.cpu_cache_engine.match(seq(range(10), ["tenant-a"])).last_mamba_node
        saved_slot = node.mamba_host_slot
        pages = ids(53, 51, 52)
        for length, tenant in ((8, "tenant-a"), (12, "tenant-a"), (10, "tenant-b")):
            self.assertEqual(engine.get_match(ids(*range(length)), cpu_only=True,
                namespace=[tenant], token_mask=np.zeros(length, dtype=bool), mamba_draft_only=True), (-1, 0))
        for layerwise in (False, True):
            tid, count = engine.get_match(ids(*range(10)), cpu_only=True,
                namespace=["tenant-a"], token_mask=np.zeros(10, dtype=bool), mamba_draft_only=True)
            self.assertGreaterEqual(tid, 0)
            self.assertEqual((count, node.mamba_lock_ref), (0, 1))
            with self.assertRaisesRegex(ValueError, "Mamba draft GPU pages"):
                engine.launch_pp_stage_load(tid, 3, ids(), layerwise_transfer=layerwise)
            for rank in range(4):
                before = len(submissions)
                child = engine.launch_pp_stage_load(tid, rank, ids(), layerwise_transfer=layerwise,
                    mamba_draft_gpu_blocks=pages if rank == 3 else None)
                self.assertEqual(node.mamba_lock_ref, 1)
                if rank < 3 and not layerwise:
                    self.assertEqual(len(submissions), before)
                    self.assertEqual(engine.tasks[child].status, ENV["TaskStatus"].COMPLETED)
                    self.assertIsNone(engine.tasks[child].graph)
                    for _ in range(2):
                        response = engine._wait_impl([child], timeout=0, completely=True)[child]
                        self.assertEqual(response.status.value, "success")
                    continue
                op, = submissions[-1]._op_map.values()
                self.assertEqual(op.target_pp_rank, rank)
                self.assertEqual(op.src_block_ids.size, 0)
                self.assertEqual(op.dst_block_ids.size, 0)
                if layerwise:
                    self.assertEqual(op.src_block_ids_h2d.size, 0)
                    self.assertEqual(op.mamba_dst_block_ids_h2d.size, 0)
                if rank < 3:
                    self.assertIsNone(op.mamba_draft_pages)
                else:
                    self.assertEqual(op.mamba_draft_pages.tolist(),
                                     [[saved_slot, i, page] for i, page in enumerate(pages)])
                engine.tasks[child].callback()
            self.assertEqual(node.mamba_lock_ref, 0)

        tokens = ids(*range(14))
        tid, count = engine.get_match(tokens, namespace=["tenant-a"], mamba_aware=True,
                                      token_mask=tokens >= 8, count_only=True)
        self.assertEqual(count, 2)
        child = engine.launch_pp_stage_load(tid, 3, ids(200, 201), ids(7), True, 1,
                                            mamba_draft_gpu_blocks=pages)
        op, = submissions[-1]._op_map.values()
        self.assertEqual(op.dst_block_ids_h2d.tolist(), [100])
        self.assertEqual(op.mamba_dst_block_ids_h2d.tolist(), [7])
        self.assertEqual(op.mamba_draft_pages.tolist(), [[saved_slot, i, page] for i, page in enumerate(pages)])
        engine.tasks[child].callback()
        for rank in range(3):
            engine.cancel_pp_stage_load(tid, rank)
        self.assertEqual(node.mamba_lock_ref, 0)

    def test_stage_zero_layerwise_does_not_wait_for_stage_one_mapping(self):
        engine, parent, submissions, released = self.engine()
        first = engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 3)
        self.assertEqual(len(submissions), 1)
        op = next(iter(submissions[0]._op_map.values()))
        self.assertIsInstance(op, ENV["LayerwiseTransferOp"])
        self.assertEqual((op.target_pp_rank, op.counter_id), (0, 3))
        np.testing.assert_array_equal(op.dst_block_ids_h2d, ids(10, 11))
        np.testing.assert_array_equal(op.mamba_dst_block_ids_h2d, ids(20))
        engine.tasks[first].callback()
        self.assertEqual(parent._pp_stage_remaining, {1})
        self.assertEqual(released, [])
        second = engine.launch_pp_stage_load(1, 1, ids(40, 41, 42, 43), ids(31), True, 5)
        op = next(iter(submissions[1]._op_map.values()))
        self.assertEqual((op.target_pp_rank, op.counter_id), (1, 5))
        np.testing.assert_array_equal(op.dst_block_ids_h2d, ids(20, 21))
        np.testing.assert_array_equal(op.mamba_dst_block_ids_h2d, ids(31))
        engine.tasks[second].callback()
        self.assertEqual(released, [True])
        self.assertEqual(parent.status, ENV["TaskStatus"].COMPLETED)

    def test_no_mamba_stage_needs_no_state_slot(self):
        engine, _, submissions, _ = self.engine(empty_mamba_stage=1)
        engine.launch_pp_stage_load(1, 1, ids(40, 41, 42, 43), None, True, 2)
        op = next(iter(submissions[0]._op_map.values()))
        self.assertEqual(op.target_pp_rank, 1)
        self.assertEqual(op.mamba_src_block_ids_h2d.size, 0)
        self.assertEqual(op.mamba_dst_block_ids_h2d.size, 0)
        self.assertEqual(op.dst_block_ids_h2d.size, 2)

    def test_bad_mapping_fails_before_claiming_stage_or_staging_dma(self):
        engine, parent, submissions, released = self.engine(ENV["TransferType"].DISK2H)
        with self.assertRaises(ValueError):
            engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), None, True, 0)
        self.assertFalse(hasattr(parent, "_pp_stage_launched"))
        self.assertEqual(submissions, [])
        self.assertEqual(released, [])
        engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 0)
        self.assertEqual(len(submissions), 1)

    def test_ssd_staging_once_before_each_stage_layerwise(self):
        engine, parent, submissions, released = self.engine(ENV["TransferType"].DISK2H)
        first = engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 3)
        second = engine.launch_pp_stage_load(1, 1, ids(40, 41, 42, 43), ids(31), True, 5)
        self.assertEqual(len(submissions), 1)
        self.assertEqual({op.transfer_type for op in submissions[0]._op_map.values()},
                         {ENV["TransferType"].DISK2H})
        staging = engine.tasks[engine.graph_to_task[submissions[0].graph_id]]
        staging.callback()
        self.assertEqual(len(submissions), 3)
        self.assertEqual([next(iter(g._op_map.values())).target_pp_rank for g in submissions[1:]], [0, 1])
        engine.tasks[first].callback()
        self.assertEqual(released, [])
        engine.tasks[second].callback()
        self.assertEqual(released, [True])

    def test_staging_failure_never_submits_stage_dma(self):
        engine, parent, submissions, released = self.engine(ENV["TransferType"].DISK2H)
        child = engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 3)
        staging = engine.tasks[engine.graph_to_task[submissions[0].graph_id]]
        staging.transfer_failed = True
        staging.callback()
        self.assertEqual(len(submissions), 1)
        self.assertEqual(engine.tasks[child].status, ENV["TaskStatus"].FAILED)
        self.assertEqual(released, [])
        engine.cancel_pp_stage_load(1, 1)
        self.assertEqual(released, [True])

    def test_cancel_does_not_release_parent_before_launched_stage_drains(self):
        engine, parent, _, released = self.engine()
        child = engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 3)
        engine.cancel_pp_stage_load(1, 0)
        engine.cancel_pp_stage_load(1, 1)
        self.assertEqual(released, [])
        self.assertEqual(parent._pp_stage_inflight, {0})
        engine.tasks[child].callback()
        self.assertEqual(released, [True])
        self.assertEqual(parent.status, ENV["TaskStatus"].CANCELLED)

    def test_unknown_submit_keeps_pins_until_actual_completion(self):
        engine, parent, submissions, released = self.engine()
        def submit_then_raise(graphs):
            submissions.extend(graphs)
            raise RuntimeError("ACK lost after submission")
        engine.transfer_handles[0].submit_batch = submit_then_raise
        with self.assertRaisesRegex(RuntimeError, "ACK lost"):
            engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 3)
        engine.cancel_pp_stage_load(1, 0)
        engine.cancel_pp_stage_load(1, 1)
        self.assertEqual(released, [])
        child = engine.tasks[engine.graph_to_task[submissions[0].graph_id]]
        child.callback()
        self.assertEqual(released, [True])
        self.assertEqual(parent.status, ENV["TaskStatus"].FAILED)

    def test_remote_layerwise_rejected_before_mutating_parent(self):
        engine, parent, submissions, _ = self.engine(ENV["TransferType"].REMOTE2H)
        with self.assertRaisesRegex(ValueError, "remote"):
            engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 0)
        self.assertEqual(submissions, [])
        self.assertFalse(hasattr(parent, "_pp_stage_launched"))

    def test_nonlayerwise_stage_restore_keeps_original_path(self):
        engine, _, submissions, _ = self.engine()
        engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20))
        ops = list(submissions[0]._op_map.values())
        self.assertEqual(len(ops), 2)
        self.assertTrue(all(op.transfer_type == ENV["TransferType"].H2D for op in ops))
        self.assertTrue(all(op.target_pp_rank == 0 for op in ops))

    def test_dispatch_sends_joint_payload_only_to_tail_worker(self):
        _load("flexkv/transfer/completion.py", ENV, {"CompletionContract"})
        _load("flexkv/transfer/transfer_engine.py", ENV, {"TransferEngine"})
        ENV["register_op_to_buffer"] = lambda *args: None
        ENV["get_nvtx_range_color"] = lambda graph_id: 0
        engine = ENV["TransferEngine"].__new__(ENV["TransferEngine"])
        engine.model_config = types.SimpleNamespace(pp_size=4)
        engine.cache_config = types.SimpleNamespace(mamba=types.SimpleNamespace(
            draft_tail_pages=3, has_pp_stage_layout=False))
        received = {rank: [] for rank in range(4)}
        workers = {ENV["WorkerKey"](0, rank): types.SimpleNamespace(submit_transfer=ops.append)
                   for rank, ops in received.items()}
        transfer = ENV["TransferType"]
        engine._workers[ENV["PoolId"].MAMBA] = {transfer.D2H: workers}
        engine._workers[ENV["PoolId"].FULL_KV] = {transfer.LAYERWISE: workers}
        engine.pin_buffer = None
        engine._replica_op_id_counter = itertools.count(10000)
        engine._child_id_to_child, engine._child_to_parent_op_id = {}, {}
        engine.op_id_to_nvtx_range = {}
        pages = np.array([[17, 0, 50], [17, 1, 52]], dtype=np.int64)
        op = ENV["TransferOp"](graph_id=1, transfer_type=transfer.D2H,
            pool_id=ENV["PoolId"].MAMBA, src_block_ids=ids(19), dst_block_ids=ids(17),
            pp_gpu_block_ids={rank: ids(19 + rank) for rank in received},
            mamba_draft_pages=pages)
        engine._assign_op_to_worker(op)
        self.assertEqual(op.pending_count, 4)
        for rank, ops in received.items():
            self.assertEqual(ops[0].src_block_ids.tolist(), [19 + rank])
            if rank == 3:
                np.testing.assert_array_equal(ops[0].mamba_draft_pages, pages)
            else:
                self.assertIsNone(ops[0].mamba_draft_pages)
        op = ENV["LayerwiseTransferOp"](graph_id=2,
            src_block_ids_h2d=ids(3), dst_block_ids_h2d=ids(50),
            mamba_src_block_ids_h2d=ids(17), mamba_dst_block_ids_h2d=ids(22),
            target_pp_rank=3, mamba_draft_pages=pages)
        engine._assign_layerwise_op_to_workers(op)
        self.assertEqual([len(ops) for ops in received.values()], [1, 1, 1, 2])
        np.testing.assert_array_equal(received[3][1].mamba_draft_pages, pages)

    def test_layerwise_dispatch_targets_only_the_allocated_stage(self):
        _load("flexkv/transfer/completion.py", ENV, {"CompletionContract"})
        _load("flexkv/transfer/transfer_engine.py", ENV, {"TransferEngine"})
        ENV["register_op_to_buffer"] = lambda *args: None
        ENV["get_nvtx_range_color"] = lambda graph_id: 0
        engine = ENV["TransferEngine"].__new__(ENV["TransferEngine"])
        received = {0: [], 1: []}
        workers = {ENV["WorkerKey"](0, rank): types.SimpleNamespace(submit_transfer=received[rank].append)
                   for rank in received}
        engine._workers[ENV["PoolId"].FULL_KV] = {ENV["TransferType"].LAYERWISE: workers}
        engine.cache_config = types.SimpleNamespace(mamba=None)
        engine.pin_buffer = None
        engine._replica_op_id_counter = itertools.count(10000)
        engine._child_id_to_child, engine._child_to_parent_op_id = {}, {}
        engine.op_id_to_nvtx_range = {}
        op = ENV["LayerwiseTransferOp"](graph_id=1,
            src_block_ids_h2d=ids(3), dst_block_ids_h2d=ids(10),
            mamba_src_block_ids_h2d=ids(7), mamba_dst_block_ids_h2d=ids(20),
            target_pp_rank=0, counter_id=3)
        engine._assign_layerwise_op_to_workers(op)
        self.assertEqual(len(received[0]), 1)
        self.assertEqual(received[1], [])
        self.assertEqual(op.pending_count, 1)
        np.testing.assert_array_equal(received[0][0].mamba_dst_block_ids_h2d, ids(20))
        op.target_pp_rank = None
        with self.assertRaisesRegex(ValueError, "stage-local"):
            engine._assign_layerwise_op_to_workers(op)
        self.assertEqual(len(received[0]), 1)


if __name__ == "__main__":
    unittest.main()
