"""Numpy-only executable tests for independent Mamba indexing and CPU plans.

Run directly with ``python3 tests/test_mamba_cache_cpu.py`` on machines without
PyTorch/native extensions. AST loading executes the real index, allocator,
planner, task manager, transfer graph and commit code without their GPU import
side effects. Hashing (SHA256 test backend), tracing/logging, runtime scheduling
and transport polling are replaced. These tests are not native/CUDA or
byte-transfer validation; see test_mamba_cache_native.py.
"""
import ast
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
                     if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                     and node.name in names]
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
    _load("flexkv/common/block.py", env, {"SequenceMeta", "_get_namespace_hash_key", "format_block_hash"})
    _load("flexkv/common/type.py", env)
    _load("flexkv/common/transfer.py", env, {
        "DeviceType", "TransferType", "TransferOpStatus", "CompletedOp",
        "CompletionAwareCallback", "TransferOp", "TransferOpGraph",
        "add_virtual_op_for_multiple_finished_ops"})
    env["TransferOp"].is_swa = property(lambda self: self.pool_id == env["PoolId"].SWA)
    env["_GPU_TRANSFER_TYPES"] = {env["TransferType"].H2D, env["TransferType"].D2H,
                                  env["TransferType"].DISK2D, env["TransferType"].D2DISK}
    _load("flexkv/cache/mempool.py", env)
    _load("flexkv/cache/radixtree.py", env, {"MatchResult", "RadixNode", "RadixTreeIndex"})
    _load("flexkv/cache/mamba_cache_engine.py", env)
    _load("flexkv/cache/swa_cache_engine.py", env, {"SWAPutChainOpIds", "SWAOpConstructor"})
    _load("flexkv/cache/cache_engine.py", env, {"CacheStrategy"})
    env["DEFAULT_CACHE_STRATEGY"] = env["CacheStrategy"]()
    _load("flexkv/cache/cache_engine.py", env, {
        "_synchronized_cache_tree", "TransferPlanHandle", "RequestWindow",
        "DeferredCacheInsert", "DeferredPublishResult", "DeferredRelease",
        "DeferredTierCommit", "PutTransferPlan", "GetTransferPlan",
        "CacheEngine", "GlobalCacheEngine"})
    env.update(on_runtime=lambda f=None, **kw: f if f is not None else (lambda f: f),
               get_nvtx_default_color=lambda: 0)
    _load("flexkv/common/request.py", env, {"StoreReservationError"})
    _load("flexkv/kvtask.py", env, {
        "TaskStatus", "TaskType", "KVTask", "KVTaskManager", "KVTaskEngine"})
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


if __name__ == "__main__":
    unittest.main()
