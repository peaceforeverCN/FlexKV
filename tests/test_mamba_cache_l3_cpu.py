"""CPU-executable L3 tests using the production planner, radix and graph.

Only the key-addressed Mooncake backend and DMA completions are simulated.
No CUDA/SSD byte movement is claimed by these tests.
"""
import types
import unittest
from unittest.mock import patch

import numpy as np

import test_mamba_cache_cpu as cpu_spec
from test_mamba_cache_cpu import ENV, TPB, planner, put, get, seq, ids, _load

D = ENV["DeviceType"]
T = ENV["TransferType"]
P = ENV["PoolId"]


class MooncakeTier:
    """A slotless, key-addressed store with namespace-sensitive prefix probes."""
    device_type = D.REMOTE
    mamba_enabled = True

    def __init__(self):
        self.full = set()
        self.states = set()

    def match(self, sequence):
        hashes = sequence.block_hashes.astype(np.uint64)
        full = 0
        for value in hashes:
            if int(value) not in self.full:
                break
            full += 1
        state = max((i + 1 for i in range(full) if int(hashes[i]) in self.states), default=0)
        return types.SimpleNamespace(
            num_matched_blocks=full, kv_matched_blocks=full,
            mamba_hit_blocks=state, physical_blocks=np.arange(full, dtype=np.int64))

    def written(self, op):
        if op.transfer_type == T.H2REMOTE:
            keys = (self.states if op.pool_id == P.MAMBA else self.full)
            keys.update(int(x) for x in op.mooncake_store_block_hashes.astype(np.uint64))


def tier_planner(ssd=True, remote=True, mooncake=False, slots=4, blocks=32):
    value = planner(slots, blocks)
    value.cache_config.use_mooncake_store_backend = value.use_mooncake_store_backend = mooncake
    for device, name, enabled in ((D.SSD, "ssd", ssd), (D.REMOTE, "remote", remote)):
        setattr(value.cache_config, "enable_" + name, enabled)
        if not enabled:
            continue
        engine = (MooncakeTier() if mooncake and device == D.REMOTE else
                  ENV["CacheEngine"](device, blocks, TPB, 0,
                      mamba_config=types.SimpleNamespace(enabled=True, num_cpu_slots=slots)))
        setattr(value, name + "_cache_engine", engine)
        value.cache_engines[device] = engine
    return value


def prefetch(value, tokens, namespace=None):
    tokens = np.asarray(tokens, dtype=np.int64)
    strategy = ENV["CacheStrategy"](ignore_gpu=True)
    return value.get(1, tokens, None, np.zeros_like(tokens), 0, strategy,
                     namespace=namespace, mamba_aware=True)


def select(plan, direction=None, pool=None):
    return [op for op in plan[0]._op_map.values()
            if op.transfer_type != T.VIRTUAL
            and (direction is None or op.transfer_type == direction)
            and (pool is None or op.pool_id == pool)]


def notify(plan, op, failed=False, results=None):
    if (results is None and op.transfer_type == T.REMOTE2H
            and op.mooncake_store_block_hashes is not None):
        results = (not failed,) * len(op.src_block_ids)
    callback = plan[3].get(op.op_id)
    if callback:
        callback(types.SimpleNamespace(failed=failed, block_results=results))


def execute(plan, fail=(), partial=None, finish=True, mooncake=None):
    """Deliver actual-op callbacks in DAG order, including a task-end barrier."""
    visited = set()
    pending = dict(plan[0]._op_map)
    while pending:
        ready = [op for op in pending.values() if op.predecessors <= visited]
        if not ready:
            raise AssertionError("cyclic transfer graph")
        for op in ready:
            if mooncake is not None and op.op_id not in fail:
                mooncake.written(op)
            notify(plan, op, op.op_id in fail, (partial or {}).get(op.op_id))
            visited.add(op.op_id)
            del pending[op.op_id]
    if finish:
        plan[2]()


def seed(engine, tokens, namespace=None, checkpoint=True):
    sequence = seq(tokens, namespace)
    if isinstance(engine, MooncakeTier):
        hashes = sequence.block_hashes.astype(np.uint64)
        engine.full.update(int(x) for x in hashes)
        if checkpoint:
            engine.states.add(int(hashes[-1]))
        return
    blocks = engine.take(sequence.num_blocks)
    node = engine.insert(sequence, blocks)
    if checkpoint:
        engine.index.set_mamba(node, engine._alloc_mamba_slot(node))


class MambaL3PlannerTests(unittest.TestCase):
    def assert_balanced(self, value):
        for engine in value.cache_engines.values():
            if isinstance(engine, MooncakeTier):
                continue
            self.assertEqual(engine.mempool.num_used_blocks, engine.index.total_cached_blocks())
            self.assertEqual(engine.mamba_pool.num_used, engine.index.total_mamba_slots())
            queue = [engine.index.root_node]
            while queue:
                node = queue.pop()
                self.assertEqual(node.lock_cnt, 0)
                self.assertEqual(node.mamba_lock_ref, 0)
                queue.extend(node.children.values())

    def test_default_sidecar_constructor_retains_swa_gating_and_wire_format(self):
        value = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(enable_swa_transfer=True),
            cache_engines={D.CPU: types.SimpleNamespace(swa_enabled=True)})
        constructor = ENV["SWAOpConstructor"](value)
        graph = ENV["TransferOpGraph"]()
        chain = constructor.build_put_chain(
            graph, ids(7), ids(2), ssd_slot_ids=ids(3), remote_slot_ids=ids(4),
            return_op_ids=True, mooncake_tail_hashes=["123"])
        self.assertEqual(graph.num_ops, 3)
        for op in graph._op_map.values():
            self.assertEqual(op.pool_id, P.SWA)
            self.assertIsNone(op.mooncake_store_block_hashes)
        remote = graph._op_map[chain.h2remote_id]
        self.assertEqual(remote.mooncake_store_swa_block_hashes, ["123"])
        self.assertEqual(remote.predecessors, {chain.d2h_id})
        value.cache_config.enable_swa_transfer = False
        self.assertIsNone(constructor.build_put_chain(graph, ids(7), ids(2)))
        self.assertEqual(graph.num_ops, 3)

    def test_ssd_and_pcfs_write_through_cpu_publishes_before_l3(self):
        value = tier_planner()
        plan = put(value, range(8))
        self.assertEqual(len(select(plan)), 6)
        cpu_writers = select(plan, T.D2H)
        self.assertEqual(plan[0]._op_map[plan[4]].predecessors, {op.op_id for op in cpu_writers})
        for op in cpu_writers:
            notify(plan, op)
        cpu = value.cpu_cache_engine
        node = cpu.match(seq(range(8))).last_mamba_node
        self.assertIsNotNone(node)
        self.assertGreater(node.lock_cnt, 0)
        self.assertEqual(node.mamba_lock_ref, 1)
        self.assertEqual(cpu._evict_mamba_slots(1), 0)
        self.assertEqual(value.ssd_cache_engine.match(seq(range(8))).mamba_hit_blocks, 0)
        for direction in (T.H2DISK, T.H2REMOTE):
            for op in select(plan, direction):
                self.assertTrue({x.op_id for x in cpu_writers} <= op.predecessors)
                notify(plan, op)
            engine = value.ssd_cache_engine if direction == T.H2DISK else value.remote_cache_engine
            self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 4)
        plan[2]()
        self.assert_balanced(value)

    def test_each_tier_failure_does_not_roll_back_successful_cpu(self):
        for direction in (T.D2H, T.H2DISK, T.H2REMOTE):
            for pool in (P.FULL_KV, P.MAMBA):
                with self.subTest(direction=direction, pool=pool):
                    value = tier_planner()
                    plan = put(value, range(8))
                    failed = select(plan, direction, pool)[0]
                    execute(plan, fail={failed.op_id})
                    for device, engine in value.cache_engines.items():
                        expected = (direction != T.D2H and not (
                            device == D.SSD and direction == T.H2DISK or
                            device == D.REMOTE and direction == T.H2REMOTE))
                        self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 4 if expected else 0)
                    self.assert_balanced(value)

    def test_partial_pcfs_write_never_mounts_checkpoint(self):
        value = tier_planner(ssd=False)
        plan = put(value, range(8))
        full = select(plan, T.H2REMOTE, P.FULL_KV)[0]
        execute(plan, partial={full.op_id: (True, False, True, True)})
        self.assertEqual(value.cpu_cache_engine.match(seq(range(8))).mamba_hit_blocks, 4)
        self.assertEqual(value.remote_cache_engine.match(seq(range(8))).mamba_hit_blocks, 0)
        self.assert_balanced(value)

    def test_hot_cpu_backfills_empty_l3_without_gpu_transfer(self):
        value = tier_planner()
        seed(value.cpu_cache_engine, range(8))
        plan = put(value, range(8))
        self.assertEqual(plan[1].sum(), 0)
        self.assertFalse(select(plan, T.D2H))
        self.assertEqual(len(select(plan)), 4)
        plan[0].set_gpu_blocks(ids())
        self.assertEqual(value.cpu_cache_engine._evict_mamba_slots(1), 0)
        execute(plan)
        for engine in value.cache_engines.values():
            self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 4)
        self.assertEqual(put(value, range(8))[0].num_ops, 0)
        self.assert_balanced(value)

    def test_full_cached_state_only_backfills_each_tier(self):
        value = tier_planner()
        for engine in value.cache_engines.values():
            seed(engine, range(8), checkpoint=False)
        plan = put(value, range(8))
        self.assertEqual(plan[1].sum(), 0)
        self.assertTrue(all(op.pool_id == P.MAMBA for op in select(plan)))
        self.assertEqual(len(select(plan)), 3)
        plan[0].set_gpu_blocks(ids(), None, ids(71))
        execute(plan)
        self.assert_balanced(value)
        for engine in value.cache_engines.values():
            self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 4)

    def test_masked_put_respects_endpoint_and_existing_full(self):
        value = tier_planner()
        seed(value.cpu_cache_engine, range(4), checkpoint=False)
        tokens = np.arange(12, dtype=np.int64)
        mask = np.arange(12) < 8
        plan = value.put(1, tokens, mask, ids(20, 21, 22, 23, 24, 25, 26, 27), 0,
                         mamba_aware=True)
        self.assertEqual(plan[1].tolist(), [False] * 4 + [True] * 4 + [False] * 4)
        full = select(plan, T.D2H, P.FULL_KV)[0]
        self.assertEqual(full.src_block_ids.tolist(), [12, 13])
        self.assertEqual(len(full.dst_block_ids), 2)
        plan[0].set_gpu_blocks(ids(50, 51), None, ids(7))
        self.assertEqual(full.src_block_ids.tolist(), [50, 51])
        execute(plan)
        for engine in value.cache_engines.values():
            match = engine.match(seq(tokens))
            self.assertEqual((match.num_matched_blocks, match.mamba_hit_blocks), (4, 4))
        self.assert_balanced(value)

    def test_cold_ssd_and_pcfs_restore_full_and_state(self):
        for device in (D.SSD, D.REMOTE):
            with self.subTest(device=device):
                value = tier_planner(ssd=device == D.SSD, remote=device == D.REMOTE)
                source = value.cache_engines[device]
                seed(source, range(8))
                plan = get(value, range(8), begin=2, end=8)
                self.assertEqual(plan[1].sum(), 6)
                direction = T.DISK2H if device == D.SSD else T.REMOTE2H
                reads = select(plan, direction)
                self.assertEqual(len(reads), 2)
                self.assertEqual(len(select(plan, direction, P.FULL_KV)[0].dst_block_ids), 4)
                for op in select(plan, T.H2D):
                    self.assertTrue({x.op_id for x in reads} <= op.predecessors)
                self.assertEqual(len(select(plan, T.H2D, P.FULL_KV)[0].src_block_ids), 3)
                self.assertEqual(value.cpu_cache_engine.match(seq(range(8))).mamba_hit_blocks, 0)
                execute(plan)
                self.assertEqual(value.cpu_cache_engine.match(seq(range(8))).mamba_hit_blocks, 4)
                self.assert_balanced(value)

    def test_deepest_real_checkpoint_cpu_wins_ties_and_no_clamping(self):
        value = tier_planner()
        seed(value.cpu_cache_engine, range(4))
        seed(value.ssd_cache_engine, range(6))
        seed(value.remote_cache_engine, range(8))
        plan = get(value, range(8))
        self.assertTrue(select(plan, T.REMOTE2H))
        plan[2].abort()
        plan = get(value, range(8), end=6)
        self.assertTrue(select(plan, T.DISK2H))
        plan[2].abort()
        seed(value.cpu_cache_engine, range(10, 16))
        seed(value.ssd_cache_engine, range(10, 16))
        plan = get(value, range(10, 16))
        self.assertFalse(select(plan, T.DISK2H))
        self.assertFalse(select(plan, T.REMOTE2H))
        plan[2]()
        value.cpu_cache_engine.reset()
        value.ssd_cache_engine.reset()
        self.assertEqual(get(value, range(8), end=6)[1].sum(), 0)
        self.assert_balanced(value)

    def test_namespaces_unaligned_bounds_and_interior_checkpoint(self):
        value = tier_planner()
        seed(value.ssd_cache_engine, range(8), namespace=["a"])
        self.assertEqual(get(value, range(8), namespace=["b"])[1].sum(), 0)
        self.assertEqual(get(value, range(8), namespace=["a"], end=7)[1].sum(), 0)
        plan = put(value, range(8), namespace=["a"], end=4)
        execute(plan)
        value.cpu_cache_engine.reset()
        plan = get(value, range(8), namespace=["a"], end=6)
        self.assertEqual(plan[1].sum(), 4)
        execute(plan)
        with self.assertRaises(ValueError):
            put(value, range(8), end=5)
        self.assert_balanced(value)

    def test_mooncake_put_keys_and_full_before_checkpoint_publication(self):
        value = tier_planner(mooncake=True)
        plan = put(value, range(8), namespace=["tenant"])
        state = select(plan, T.H2REMOTE, P.MAMBA)[0]
        full = select(plan, T.H2REMOTE, P.FULL_KV)[0]
        self.assertIn(full.op_id, state.predecessors)
        self.assertIsNone(state.mooncake_store_swa_block_hashes)
        self.assertEqual(state.mooncake_store_block_hashes.dtype, np.dtype(np.uint64))
        expected = seq(range(8), ["tenant"]).block_hashes.astype(np.uint64)
        np.testing.assert_array_equal(state.mooncake_store_block_hashes, expected[-1:])
        execute(plan, mooncake=value.remote_cache_engine)
        value.cpu_cache_engine.reset()
        value.ssd_cache_engine.reset()
        plan = prefetch(value, range(8), namespace=["tenant"])
        state = select(plan, T.REMOTE2H, P.MAMBA)[0]
        np.testing.assert_array_equal(state.mooncake_store_block_hashes, expected[-1:])
        self.assertEqual(prefetch(value, range(8), namespace=["other"])[1].sum(), 0)
        execute(plan)
        self.assert_balanced(value)

    def test_mooncake_full_cached_state_only_and_hot_cpu_backfill(self):
        for remote_full in (True, False):
            value = tier_planner(ssd=False, mooncake=True)
            seed(value.cpu_cache_engine, range(8))
            if remote_full:
                seed(value.remote_cache_engine, range(8), checkpoint=False)
            plan = put(value, range(8))
            self.assertFalse(select(plan, T.D2H))
            self.assertEqual(len(select(plan, T.H2REMOTE)), 1 if remote_full else 2)
            execute(plan, mooncake=value.remote_cache_engine)
            self.assertEqual(value.remote_cache_engine.match(seq(range(8))).mamba_hit_blocks, 4)
            self.assert_balanced(value)

    def test_abort_and_late_duplicate_callbacks_are_idempotent(self):
        for operation in ("put", "get"):
            for committed in (False, True):
                value = tier_planner()
                if operation == "get":
                    seed(value.remote_cache_engine, range(8))
                plan = put(value, range(8)) if operation == "put" else get(value, range(8))
                if committed:
                    execute(plan, finish=False)
                plan[2].abort()
                execute(plan)
                plan[2].abort()
                self.assert_balanced(value)
                self.assertEqual(value.cpu_cache_engine.match(seq(range(8))).mamba_hit_blocks,
                                 4 if committed else 0)

    def test_racing_writers_keep_losing_buffers_until_graph_drain(self):
        value = tier_planner()
        a, b = put(value, range(8)), put(value, range(8))
        execute(b)
        for op in select(a, T.D2H):
            notify(a, op)
            notify(a, op)
        cpu = value.cpu_cache_engine
        self.assertEqual(cpu.mempool.num_used_blocks, 8)
        self.assertEqual(cpu.mamba_pool.num_used, 2)
        self.assertEqual(cpu.index.total_cached_blocks(), 4)
        execute(a)
        self.assert_balanced(value)
        for engine in value.cache_engines.values():
            self.assertEqual(engine.mempool.num_used_blocks, 4)
            self.assertEqual(engine.mamba_pool.num_used, 1)

    def test_duplicate_callback_cannot_substitute_missing_writer(self):
        value = tier_planner()
        plan = put(value, range(8))
        full = select(plan, T.D2H, P.FULL_KV)[0]
        for _ in range(3):
            notify(plan, full)
        self.assertTrue(value.cpu_cache_engine.index.is_empty())
        plan[2]()
        self.assert_balanced(value)

    def test_allocation_failure_in_each_tier_and_get_cleanup(self):
        for device in (D.CPU, D.SSD, D.REMOTE):
            for resource in ("slot", "blocks"):
                value = tier_planner()
                engine = value.cache_engines[device]
                if resource == "slot":
                    engine._alloc_mamba_slot = lambda *a: -1
                else:
                    engine.take = lambda **kw: ids()
                plan = put(value, range(8))
                execute(plan)
                self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 0)
                self.assert_balanced(value)
        for resource in ("slot", "blocks"):
            value = tier_planner(blocks=4)
            seed(value.remote_cache_engine, range(8))
            cpu = value.cpu_cache_engine
            if resource == "slot":
                cpu._alloc_mamba_slot = lambda *a: -1
            else:
                cpu.take = lambda **kw: ids()
            plan = get(value, range(8))
            self.assertEqual(plan[0].num_ops, 0)
            self.assert_balanced(value)

    def test_graph_construction_exception_releases_every_tier(self):
        for operation in ("put", "get"):
            value = tier_planner()
            if operation == "get":
                seed(value.remote_cache_engine, range(8))
            with patch.object(ENV["TransferOpGraph"], "add_dependency",
                              side_effect=RuntimeError("injected graph failure")):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    (put if operation == "put" else get)(value, range(8))
            self.assert_balanced(value)
            self.assertTrue(value.cpu_cache_engine.index.is_empty())

    def test_ignore_tier_strategy_and_unsupported_prefetch(self):
        value = tier_planner()
        seed(value.remote_cache_engine, range(8))
        seed(value.ssd_cache_engine, range(4))
        tokens = np.arange(8, dtype=np.int64)
        strategy = ENV["CacheStrategy"](ignore_remote=True)
        plan = value.get(1, tokens, None, tokens, 0, strategy, mamba_aware=True)
        self.assertTrue(select(plan, T.DISK2H))
        self.assertFalse(select(plan, T.REMOTE2H))
        plan[2].abort()
        strategy.ignore_ssd = True
        plan = value.put(1, tokens, None, tokens, 0, strategy, mamba_aware=True)
        self.assertFalse(select(plan, T.H2DISK))
        self.assertFalse(select(plan, T.H2REMOTE))
        execute(plan)
        strategy.ignore_gpu = True
        with self.assertRaises(NotImplementedError):
            value.get(1, tokens, None, tokens, 0, strategy, mamba_aware=True)
        self.assert_balanced(value)

    def test_mooncake_prefetch_then_compute_get_in_both_layerwise_modes(self):
        tokens = np.arange(8, dtype=np.int64)
        for layerwise in (False, True):
            with self.subTest(layerwise=layerwise), patch.object(
                    ENV["GLOBAL_CONFIG_FROM_ENV"], "enable_layerwise_transfer", layerwise):
                value = tier_planner(ssd=False, mooncake=True)
                remote = value.remote_cache_engine
                seed(remote, tokens)
                with patch.object(remote, "match", wraps=remote.match) as probe:
                    self.assertFalse(select(get(value, tokens)))
                    probe.assert_not_called()

                    plan = prefetch(value, tokens)
                    probe.assert_called_once()
                    ops = select(plan)
                    self.assertEqual([op.transfer_type for op in ops], [T.REMOTE2H] * 2)
                    self.assertCountEqual([op.pool_id for op in ops], [P.FULL_KV, P.MAMBA])
                    notify(plan, ops[0])
                    self.assertFalse(select(get(value, tokens)))
                    notify(plan, ops[1])
                    plan[2]()
                    self.assertEqual(plan[1].sum(), len(tokens))

                    restore = get(value, tokens)
                    self.assertEqual(restore[1].sum(), len(tokens))
                    ops = select(restore)
                    self.assertEqual([op.transfer_type for op in ops], [T.H2D] * 2)
                    self.assertCountEqual([op.pool_id for op in ops], [P.FULL_KV, P.MAMBA])
                    probe.assert_called_once()
                    execute(restore)
                self.assert_balanced(value)

    def test_mooncake_prefetch_stages_only_the_suffix_with_one_free_page(self):
        tokens = np.arange(4 * TPB, dtype=np.int64)
        for state_read_fails in (False, True):
            with self.subTest(state_read_fails=state_read_fails):
                value = tier_planner(ssd=False, mooncake=True, blocks=4)
                cpu = value.cpu_cache_engine
                seed(cpu, tokens[:3 * TPB])
                seed(value.remote_cache_engine, tokens)
                prefix = cpu.match(seq(tokens))
                node = prefix.last_mamba_node
                cpu.lock_node(node)
                try:
                    self.assertEqual(cpu.mempool.num_free_blocks, 1)
                    plan = prefetch(value, tokens)
                    ops = select(plan, T.REMOTE2H)
                    self.assertCountEqual([op.pool_id for op in ops], [P.FULL_KV, P.MAMBA])
                    full, = select(plan, T.REMOTE2H, P.FULL_KV)
                    state, = select(plan, T.REMOTE2H, P.MAMBA)
                    self.assertEqual(full.src_block_ids.tolist(), [3])
                    self.assertEqual(len(full.dst_block_ids), 1)
                    np.testing.assert_array_equal(full.mooncake_store_block_hashes,
                                                  seq(tokens).block_hashes[3:])
                    self.assertEqual(node.lock_cnt, 2)
                    execute(plan, fail={state.op_id} if state_read_fails else set())
                    self.assertEqual(node.lock_cnt, 1)
                finally:
                    cpu.unlock(node)

                match = cpu.match(seq(tokens))
                self.assertEqual(match.mamba_hit_blocks, 3 if state_read_fails else 4)
                np.testing.assert_array_equal(match.physical_blocks[:3], prefix.physical_blocks)
                self.assertEqual(plan[1].tolist(), [False] * (3 * TPB) + [not state_read_fails] * TPB)
                self.assert_balanced(value)

    def test_mooncake_prefetch_reads_only_mamba_when_full_kv_is_resident(self):
        value = tier_planner(ssd=False, mooncake=True, blocks=4)
        tokens = np.arange(4 * TPB, dtype=np.int64)
        cpu = value.cpu_cache_engine
        seed(cpu, tokens, checkpoint=False)
        seed(value.remote_cache_engine, tokens)
        resident = cpu.match(seq(tokens))
        self.assertEqual(cpu.mempool.num_free_blocks, 0)

        plan = prefetch(value, tokens)
        state, = select(plan)
        self.assertEqual((state.transfer_type, state.pool_id), (T.REMOTE2H, P.MAMBA))
        self.assertEqual(resident.last_node.lock_cnt, 1)
        execute(plan)

        match = cpu.match(seq(tokens))
        self.assertEqual(match.mamba_hit_blocks, 4)
        np.testing.assert_array_equal(match.physical_blocks, resident.physical_blocks)
        self.assertFalse(plan[1].any())  # No Full KV tokens were pulled from L3.
        self.assert_balanced(value)

    def test_mooncake_prefetch_task_requires_both_pools(self):
        _load("flexkv/common/transfer.py", ENV, {"invoke_op_callback"})
        tokens = np.arange(8, dtype=np.int64)
        outcomes = [(None, None)] + [
            (pool, failure) for pool in (P.FULL_KV, P.MAMBA) for failure in (None, (), "partial")
        ]
        for state_first in (True, False):
            for failed_pool, failure in outcomes:
                with self.subTest(state_first=state_first, failed_pool=failed_pool, failure=failure):
                    value = tier_planner(ssd=False, mooncake=True)
                    seed(value.remote_cache_engine, tokens)
                    engine = cpu_spec.MambaTaskIntegrationTests.task_engine(value)
                    engine._gen_prefetch_key = lambda tokens, namespace: 1
                    engine._runtime = object()
                    engine.shutdown = lambda: None
                    engine.create_prefetch_task(1, tokens, dp_client_id=0, mamba_aware=True)
                    task = engine.tasks[1]
                    by_pool = {
                        op.pool_id: op for op in task.graph._op_map.values()
                        if op.transfer_type == T.REMOTE2H
                    }
                    order = (P.MAMBA, P.FULL_KV) if state_first else (P.FULL_KV, P.MAMBA)
                    completions = []
                    for pool in order:
                        op = by_pool[pool]
                        results = (True,) * len(op.src_block_ids)
                        if pool == failed_pool:
                            results = results[:-1] + (False,) if failure == "partial" else failure
                        completions.append(ENV["CompletedOp"](
                            graph_id=task.graph.graph_id, op_id=op.op_id,
                            transfer_type=T.REMOTE2H.value, block_results=results))
                    completions.append(ENV["CompletedOp"](graph_id=task.graph.graph_id, op_id=-1))
                    engine._get_completed_ops = lambda timeout: completions
                    with patch.dict(ENV, get_global_collector=lambda: None):
                        ENV["KVTaskEngine"]._update_tasks(engine)
                    expected = len(tokens) if failed_pool is None else 0
                    self.assertEqual(task.return_mask.sum(), expected)
                    status = ENV["TaskStatus"].COMPLETED if expected else ENV["TaskStatus"].FAILED
                    self.assertEqual(task.status, status)
                    self.assertEqual(value.cpu_cache_engine.match(seq(tokens)).mamba_hit_blocks * TPB, expected)
                    self.assert_balanced(value)

    def test_get_partial_tail_only_and_noncontiguous_mask(self):
        value = tier_planner()
        seed(value.remote_cache_engine, range(6))
        self.assertEqual(get(value, range(7), begin=6, end=7)[1].sum(), 0)
        for begin in (1, 3):
            with self.assertRaisesRegex(ValueError, "block-aligned start"):
                get(value, range(8), begin=begin)
        tokens = np.arange(8, dtype=np.int64)
        mask = np.array([True, True, False, False, True, True, False, False])
        with self.assertRaisesRegex(ValueError, "contiguous"):
            value.get(1, tokens, mask, ids(0, 1, 4, 5), 0, mamba_aware=True)
        self.assert_balanced(value)

    def test_racing_cold_gets_retain_staging_until_all_h2d_finish(self):
        value = tier_planner(ssd=False)
        seed(value.remote_cache_engine, range(8))
        a, b = get(value, range(8)), get(value, range(8))
        source = value.remote_cache_engine.match(seq(range(8))).last_mamba_node
        self.assertEqual(source.mamba_lock_ref, 2)
        self.assertEqual(value.remote_cache_engine._evict_mamba_slots(1), 0)
        execute(b)
        for op in select(a, T.REMOTE2H):
            notify(a, op)
        self.assertEqual(value.cpu_cache_engine.mempool.num_used_blocks, 8)
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 2)
        execute(a)
        self.assertEqual(value.cpu_cache_engine.mempool.num_used_blocks, 4)
        self.assert_balanced(value)

    def test_rematch_exception_and_late_graph_build_exception_release_staging(self):
        value = tier_planner()
        plan = put(value, range(8))
        with patch.object(value.cpu_cache_engine, "match", side_effect=RuntimeError("rematch failure")):
            with self.assertRaisesRegex(RuntimeError, "rematch failure"):
                for op in select(plan, T.D2H):
                    notify(plan, op)
        plan[2].abort()
        self.assert_balanced(value)
        original = ENV["SWAOpConstructor"].build_swa_op

        def fail_remote(constructor, graph, direction, *args, **kwargs):
            if direction == T.H2REMOTE:
                raise RuntimeError("last tier graph failure")
            return original(constructor, graph, direction, *args, **kwargs)

        with patch.object(ENV["SWAOpConstructor"], "build_swa_op", fail_remote):
            with self.assertRaisesRegex(RuntimeError, "last tier graph failure"):
                put(value, range(8))
        self.assert_balanced(value)

    def test_random_multitier_inflight_pressure(self):
        value = tier_planner(slots=4, blocks=20)
        rng = np.random.RandomState(31)
        plans = []
        for _ in range(300):
            if plans and (len(plans) >= 3 or rng.rand() < .5):
                plan = plans.pop(int(rng.randint(len(plans))))
                if rng.rand() < .4:
                    plan[2].abort()
                else:
                    execute(plan)
            else:
                tokens = np.arange(int(rng.randint(1, 5)) * 2) + int(rng.randint(5)) * 20
                plan = (put if rng.rand() < .6 else get)(value, tokens)
                if plan[4] >= 0:
                    plans.append(plan)
        for plan in plans:
            plan[2].abort()
        self.assert_balanced(value)

    def test_mooncake_prefetch_passes_list_tail_hashes(self):
        tokens = np.arange(8, dtype=np.int64)
        value = tier_planner(ssd=False, mooncake=True)
        seed(value.remote_cache_engine, tokens)
        seen = []
        original = ENV["SWAOpConstructor"].build_swa_op

        def record_build_swa_op(constructor, graph, direction, *args, **kwargs):
            if direction == T.REMOTE2H:
                seen.append(kwargs.get("mooncake_tail_hashes"))
            return original(constructor, graph, direction, *args, **kwargs)

        with patch.object(ENV["SWAOpConstructor"], "build_swa_op", record_build_swa_op):
            plan = prefetch(value, tokens)
            execute(plan)
        self.assertEqual(len(seen), 1)
        self.assertIsInstance(seen[0], list)
        self.assertEqual(len(seen[0]), 1)
        self.assert_balanced(value)


if __name__ == "__main__":
    unittest.main()
