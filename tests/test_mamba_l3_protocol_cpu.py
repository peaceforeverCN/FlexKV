"""CPU contracts for Mamba L3 DAG composition and Mooncake pool isolation.

Executes production methods via the existing AST loader; an in-memory client
replaces the Mooncake SDK. This does not certify native SSD/CUDA or remote I/O.
Run: python3 tests/test_mamba_l3_protocol_cpu.py
"""
import ctypes
import itertools
import types
import unittest
from numbers import Integral
from unittest.mock import MagicMock

import numpy as np

from test_mamba_transport_cpu import Tensor, environment, load

E = environment("_mamba_l3_protocol_spec")
E.update(StorageBackend=object, Integral=Integral, is_mooncake_fault_inject_enabled=lambda: False)
load("flexkv/common/type.py", E, {"MatchResultAccel"})
load("flexkv/external/mooncake_store_keys.py", E)
load("flexkv/external/mooncake_store_utils.py", E, {"MooncakeStoreCacheEngine"})
load("flexkv/transfer/backends.py", E, {"MooncakeStoreBackend"})
PoolId, TT = E["PoolId"], E["TransferType"]
PK = E["PoolKind"]


def make_op(graph, pool, direction, src=(0,), dst=(1,), hashes=None):
    op = E["TransferOp"](
        graph_id=graph.graph_id, pool_id=pool, transfer_type=direction,
        src_block_ids=np.array(src, dtype=np.int64),
        dst_block_ids=np.array(dst, dtype=np.int64),
        mooncake_store_block_hashes=hashes)
    graph.add_transfer_op(op)
    return op


def tier_graph(put=False, remote=False):
    g = E["TransferOpGraph"]()
    gpu_type = TT.D2H if put else TT.H2D
    tier_type = (TT.H2REMOTE if remote else TT.H2DISK) if put else (
        TT.REMOTE2H if remote else TT.DISK2H)
    gpu, tier = [], []
    for pool in (PoolId.FULL_KV, PoolId.MAMBA):
        gpu.append(make_op(g, pool, gpu_type))
        tier.append(make_op(g, pool, tier_type, hashes=np.array([2**63 + 7], dtype=np.uint64)
                            if remote else None))
        if put:
            g.add_dependency(tier[-1].op_id, gpu[-1].op_id)
        else:
            gpu[-1].src_is_staged = True
            g.add_dependency(gpu[-1].op_id, tier[-1].op_id)
    if put and remote:
        g.add_dependency(tier[1].op_id, tier[0].op_id)
    g, end = E["add_virtual_op_for_multiple_finished_ops"](g, [x.op_id for x in gpu], 0)
    return g, end, gpu, tier


class MambaTierGraphTests(unittest.TestCase):
    def test_get_batch_preserves_each_source_dag_and_callbacks(self):
        a, ae, _, _ = tier_graph(remote=False)
        b, be, _, _ = tier_graph(remote=True)
        seen = []
        callbacks = {old: E["CompletionAwareCallback"](
            lambda op, old=old: seen.append((old, op.block_results)))
            for old in list(a._op_map) + list(b._op_map)}
        snapshot = {op.op_id: (op.graph_id, set(op.predecessors), set(op.successors))
                    for g in (a, b) for op in g._op_map.values()}
        merged, end, cbs = E["merge_to_batch_graph"](10, [a, b], [ae, be], callbacks)
        self.assertEqual(len(merged._op_map), 11)
        self.assertEqual(len(cbs), 10)
        self.assertEqual(len(merged._op_map[end].predecessors), 2)
        for op in merged._op_map.values():
            self.assertEqual(op.graph_id, merged.graph_id)
            if op.transfer_type == TT.H2D:
                self.assertTrue(op.src_is_staged)
                self.assertEqual(len(op.predecessors), 1)
                pred = merged._op_map[next(iter(op.predecessors))]
                self.assertEqual(pred.pool_id, op.pool_id)
                self.assertIn(pred.transfer_type, (TT.DISK2H, TT.REMOTE2H))
            if op.transfer_type == TT.REMOTE2H:
                self.assertEqual(int(op.mooncake_store_block_hashes[0]), 2**63 + 7)
            if op.op_id in cbs:
                op.block_results = (False,)
                cbs[op.op_id](op)
        self.assertEqual(len(seen), 10)
        self.assertTrue(all(result == (False,) for _, result in seen))
        self.assertEqual(snapshot, {op.op_id: (op.graph_id, set(op.predecessors), set(op.successors))
                                  for g in (a, b) for op in g._op_map.values()})

    def test_put_batch_keeps_cpu_barrier_and_remote_publication_order(self):
        g, old_end, _, _ = tier_graph(put=True, remote=True)
        merged, end, _ = E["merge_to_batch_graph"](11, [g], [old_end], {})
        sink = merged._op_map[end]
        self.assertEqual({merged._op_map[p].transfer_type for p in sink.predecessors}, {TT.D2H})
        state = next(o for o in merged._op_map.values()
                     if o.pool_id == PoolId.MAMBA and o.transfer_type == TT.H2REMOTE)
        self.assertEqual({merged._op_map[p].transfer_type for p in state.predecessors},
                         {TT.D2H, TT.H2REMOTE})
        self.assertNotIn(end, state.predecessors)
        ready = merged.take_ready_ops()
        self.assertEqual({merged._op_map[p].transfer_type for p in ready}, {TT.D2H})

    def test_state_only_l3_copy_does_not_require_gpu_op(self):
        g = E["TransferOpGraph"]()
        state = make_op(g, PoolId.MAMBA, TT.H2DISK)
        merged, end, _ = E["merge_to_batch_graph"](12, [g], [state.op_id], {})
        self.assertEqual(merged._op_map[end].pool_id, PoolId.MAMBA)
        self.assertEqual(merged._op_map[end].transfer_type, TT.H2DISK)

    def test_mixed_resident_and_staged_batch_has_no_false_dependency(self):
        resident = E["TransferOpGraph"]()
        op = make_op(resident, PoolId.MAMBA, TT.H2D)
        staged, staged_end, _, _ = tier_graph()
        merged, _, _ = E["merge_to_batch_graph"](13, [resident, staged],
                                                 [op.op_id, staged_end], {})
        free = [x for x in merged._op_map.values() if x.transfer_type == TT.H2D and not x.predecessors]
        self.assertEqual(len(free), 1)
        self.assertEqual(free[0].pool_id, PoolId.MAMBA)

    def test_rejects_invalid_l3_shapes_without_mutating_inputs(self):
        for mode in ("mixed", "swa", "dp", "end", "running", "trigger", "dependency", "layerwise_remote"):
            with self.subTest(mode=mode):
                g, end, gpu, tier = tier_graph(remote=mode == "layerwise_remote")
                opts = {}
                if mode == "mixed":
                    make_op(g, PoolId.FULL_KV, TT.D2H)
                elif mode == "swa":
                    make_op(g, PoolId.SWA, TT.H2D)
                elif mode == "dp":
                    tier[0].dp_client_id = 9
                elif mode == "end":
                    end = -1
                elif mode == "running":
                    tier[0].status = E["TransferOpStatus"].RUNNING
                elif mode == "trigger":
                    g._trigger_ops.add(tier[0].op_id)
                elif mode == "dependency":
                    gpu[0].predecessors.add(-999)
                else:
                    opts["layerwise_transfer"] = True
                ids = set(g._op_map)
                with self.assertRaises(ValueError):
                    E["merge_to_batch_graph"](14, [g], [end], {}, **opts)
                self.assertEqual(set(g._op_map), ids)

    def test_existing_full_swa_and_mooncake_graph_contracts(self):
        count = 0
        for name in ("test_batch_graph_merge.py", "test_set_gpu_blocks_swa.py",
                     "test_merge_to_batch_graph_swa_callbacks.py",
                     "test_swa_state_sidecars.py", "test_mooncake_batch_merge.py"):
            env = E.copy()
            env["pytest"] = types.SimpleNamespace(
                raises=lambda error, match=None: self.assertRaisesRegex(error, match)
                if match else self.assertRaises(error))
            load("tests/" + name, env)
            tests = []
            for symbol, value in env.items():
                if symbol.startswith("test_") and callable(value):
                    tests.append((symbol, value))
                elif symbol.startswith("Test") and isinstance(value, type):
                    tests.extend((symbol + "." + method, getattr(value(), method))
                                 for method in dir(value) if method.startswith("test_"))
            for symbol, test in tests:
                with self.subTest(source=name, test=symbol):
                    test()
                    count += 1
        self.assertEqual(count, 45)


class MambaLayerwiseGraphTests(unittest.TestCase):
    def test_message_defaults_positional_compatibility_and_worker_ids(self):
        cls = E["LayerwiseTransferOp"]
        ids = lambda *items: np.array(items, dtype=np.int64)
        # All historical positional arguments retain their original positions.
        op = cls(7, ids(1, 2), ids(31, 32), None, None, 4, 2, 3, 5)
        self.assertEqual((op.dp_client_id, op.counter_id, op.layer_id,
                          op.layer_granularity, op.target_pp_rank), (4, 2, 3, 5, None))
        for name in ("mamba_src_block_ids_h2d", "mamba_dst_block_ids_h2d"):
            self.assertEqual(getattr(op, name).dtype, np.dtype(np.int64))
            self.assertEqual(getattr(op, name).size, 0)
        op = cls(7, ids(1, 2), ids(31, 32), None, None, 4, 2, 3, 5,
                 ids(8), ids(91), 1)
        env = E.copy()
        load("flexkv/transfer/worker_op.py", env, {"WorkerLayerwiseTransferOp"})
        worker_op = env["WorkerLayerwiseTransferOp"](op)
        self.assertEqual(op.target_pp_rank, 1)
        for name in ("src_block_ids_h2d", "dst_block_ids_h2d",
                     "mamba_src_block_ids_h2d", "mamba_dst_block_ids_h2d"):
            self.assertIs(getattr(worker_op, name), getattr(op, name))
        self.assertEqual(worker_op.swa_src_block_ids_h2d.size, 0)
        self.assertEqual((worker_op.counter_id, worker_op.layer_id,
                          worker_op.layer_granularity), (2, 3, 5))
        with self.assertRaisesRegex(ValueError, "SWA \\+ Mamba"):
            cls(7, ids(), ids(), ids(1), ids(2),
                mamba_src_block_ids_h2d=ids(3), mamba_dst_block_ids_h2d=ids(4))
        with self.assertRaises(AssertionError):
            cls(7, ids(), ids(), mamba_src_block_ids_h2d=ids(1))
        with self.assertRaises(AssertionError):
            cls(7, ids(), ids(), mamba_src_block_ids_h2d=np.array([1], dtype=np.int32),
                mamba_dst_block_ids_h2d=ids(2))

    def test_cpu_fusion_keeps_independent_ids_stage_and_source_callbacks(self):
        graphs, ends, callbacks, seen = [], [], {}, []
        for i in range(2):
            graph = E["TransferOpGraph"]()
            full = make_op(graph, PoolId.FULL_KV, TT.H2D,
                           src=(10 + i * 2, 11 + i * 2), dst=(40 + i * 2, 41 + i * 2))
            state = make_op(graph, PoolId.MAMBA, TT.H2D,
                            src=(90 + i,), dst=(70 + i,))
            full.target_pp_rank = state.target_pp_rank = 1
            graph, end = E["add_virtual_op_for_multiple_finished_ops"](
                graph, [full.op_id, state.op_id], 0)
            for op in graph._op_map.values():
                callbacks[op.op_id] = E["CompletionAwareCallback"](
                    lambda result, old=op.op_id: seen.append((old, result)))
            graphs.append(graph)
            ends.append(end)
        merged, end, cbs = E["merge_to_batch_graph"](
            20, graphs, ends, callbacks, layerwise_transfer=True, counter_id=2)
        self.assertEqual(merged.num_ops, 1)
        op = merged._op_map[end]
        self.assertIsInstance(op, E["LayerwiseTransferOp"])
        self.assertEqual((op.target_pp_rank, op.counter_id), (1, 2))
        self.assertEqual(op.src_block_ids_h2d.tolist(), [10, 11, 12, 13])
        self.assertEqual(op.dst_block_ids_h2d.tolist(), [40, 41, 42, 43])
        self.assertEqual(op.mamba_src_block_ids_h2d.tolist(), [90, 91])
        self.assertEqual(op.mamba_dst_block_ids_h2d.tolist(), [70, 71])
        self.assertEqual(op.swa_src_block_ids_h2d.size, 0)
        self.assertEqual(set(cbs), {end})
        for failed in (False, True):
            seen.clear()
            result = E["CompletedOp"](merged.graph_id, end, failed=failed)
            cbs[end](result)
            self.assertEqual({old for old, _ in seen}, set(callbacks))
            self.assertEqual(len(seen), len(callbacks))
            self.assertTrue(all(actual is result for _, actual in seen))

    def test_state_only_stage_local_get_keeps_full_and_swa_empty(self):
        graph = E["TransferOpGraph"]()
        state = make_op(graph, PoolId.MAMBA, TT.H2D, src=(9,), dst=(51,))
        state.target_pp_rank = 2
        # An already bound stage may retain its mapping for diagnostics, but
        # fusion must use the stage-local IDs rather than another stage's IDs.
        state.pp_gpu_block_ids = {1: np.array([31], dtype=np.int64),
                                  2: state.dst_block_ids}
        merged, end, _ = E["merge_to_batch_graph"](
            24, [graph], [state.op_id], {}, layerwise_transfer=True)
        op = merged._op_map[end]
        self.assertEqual(op.target_pp_rank, 2)
        self.assertEqual(op.src_block_ids_h2d.size, 0)
        self.assertEqual(op.swa_src_block_ids_h2d.size, 0)
        self.assertEqual(op.mamba_src_block_ids_h2d.tolist(), [9])
        self.assertEqual(op.mamba_dst_block_ids_h2d.tolist(), [51])

    def test_ssd_callbacks_keep_pool_results_at_cpu_ready(self):
        graphs, ends, callbacks, seen = [], [], {}, []
        for _ in range(2):
            graph, end, gpu, tier = tier_graph()
            for op in graph._op_map.values():
                callbacks[op.op_id] = E["CompletionAwareCallback"](
                    lambda result, old=op.op_id: seen.append((old, result)))
            graphs.append(graph)
            ends.append(end)
        merged, end, cbs = E["merge_to_batch_graph"](
            21, graphs, ends, callbacks, layerwise_transfer=True)
        fused = merged._op_map[end]
        reads = [op for op in merged._op_map.values() if op.transfer_type == TT.DISK2H]
        self.assertEqual(len(reads), 2)
        self.assertEqual({op.pool_id for op in reads}, {PoolId.FULL_KV, PoolId.MAMBA})
        self.assertEqual(fused.predecessors, {op.op_id for op in reads})
        self.assertEqual(set(merged.take_ready_ops()), fused.predecessors)
        expected = {}
        for read in reads:
            result = E["CompletedOp"](merged.graph_id, read.op_id, num_blocks=2,
                                      block_results=(True, False))
            cbs[read.op_id](result)
            for i, graph in enumerate(graphs):
                old = next(op for op in graph._op_map.values()
                           if op.pool_id == read.pool_id and op.transfer_type == TT.DISK2H)
                expected[old.op_id] = (i == 0,)
            merged.mark_completed(read.op_id)
        self.assertEqual({old: result.block_results for old, result in seen}, expected)
        self.assertEqual(set(merged.take_ready_ops()), {end})
        self.assertNotIn(end, {old for old, _ in seen})
        failure = E["CompletedOp"](merged.graph_id, end, failed=True)
        cbs[end](failure)
        self.assertEqual({old for old, _ in seen}, set(callbacks))
        self.assertTrue(all(result is failure for old, result in seen if old not in expected))

    def test_ssd_spans_share_state_dependency_and_one_completion_sink(self):
        graph, old_end, gpu, tier = tier_graph()
        tier[0].layer_id, tier[0].layer_granularity = 0, 2
        extra = make_op(graph, PoolId.FULL_KV, TT.DISK2H)
        extra.layer_id, extra.layer_granularity = 2, 1
        graph.add_dependency(gpu[0].op_id, extra.op_id)
        seen = []
        callbacks = {op.op_id: (lambda old=op.op_id: seen.append(old))
                     for op in (gpu[0], gpu[1], graph._op_map[old_end])}
        merged, end, cbs = E["merge_to_batch_graph"](
            22, [graph], [old_end], callbacks, layerwise_transfer=True)
        layers = [op for op in merged._op_map.values() if op.transfer_type == TT.LAYERWISE]
        self.assertEqual({(op.layer_id, op.layer_granularity) for op in layers}, {(0, 2), (2, 1)})
        self.assertEqual(merged._op_map[end].predecessors, {op.op_id for op in layers})
        self.assertEqual(set(cbs), {end})
        for op in layers:
            reads = [merged._op_map[p] for p in op.predecessors]
            self.assertEqual({p.pool_id for p in reads}, {PoolId.FULL_KV, PoolId.MAMBA})
            self.assertEqual(len(reads), 2)
            full = next(p for p in reads if p.pool_id == PoolId.FULL_KV)
            self.assertEqual((full.layer_id, full.layer_granularity),
                             (op.layer_id, op.layer_granularity))
        cbs[end]()
        self.assertEqual(set(seen), set(callbacks))

    def test_rejects_unsupported_layerwise_batches_without_mutation(self):
        for mode in ("remote", "full_remote", "swa", "dp", "mixed", "put",
                     "target", "target_none", "pp_mapping"):
            with self.subTest(mode=mode):
                graph, end, gpu, tier = tier_graph(remote=mode == "remote", put=mode == "put")
                if mode == "full_remote":
                    tier[0].transfer_type = TT.REMOTE2H
                elif mode == "swa":
                    make_op(graph, PoolId.SWA, TT.H2D)
                elif mode == "dp":
                    gpu[0].dp_client_id = 3
                elif mode == "mixed":
                    make_op(graph, PoolId.MAMBA, TT.D2H)
                elif mode in ("target", "target_none"):
                    for op in graph._op_map.values():
                        op.target_pp_rank = 1
                    gpu[1].target_pp_rank = 2 if mode == "target" else None
                elif mode == "pp_mapping":
                    gpu[1].pp_gpu_block_ids = {0: np.array([3], dtype=np.int64)}
                before = {op.op_id: (op.graph_id, set(op.predecessors), set(op.successors))
                          for op in graph._op_map.values()}
                with self.assertRaises(ValueError):
                    E["merge_to_batch_graph"](23, [graph], [end], {}, layerwise_transfer=True)
                self.assertEqual(before, {op.op_id: (op.graph_id, set(op.predecessors), set(op.successors))
                                          for op in graph._op_map.values()})


class MemoryStore:
    def __init__(self):
        self.values = {}
        self.calls = []

    def batch_exists_impl(self, keys):
        self.calls.append(list(keys))
        return [int(k in self.values) for k in keys]

    def batch_exists(self, keys):
        return next((i for i, k in enumerate(keys) if k not in self.values), len(keys))

    def batch_put(self, keys, ptrs, sizes):
        for key, ptr, size in zip(keys, ptrs, sizes):
            self.values[key] = ctypes.string_at(ptr, size)
        return [True] * len(keys)

    def batch_get(self, keys, ptrs, sizes):
        ok = []
        for key, ptr, size in zip(keys, ptrs, sizes):
            data = self.values.get(key)
            valid = data is not None and len(data) == size
            if valid:
                ctypes.memmove(ptr, data, size)
            ok.append(valid)
        return ok


def probe(store, mamba=True, swa=False):
    obj = E["MooncakeStoreCacheEngine"].__new__(E["MooncakeStoreCacheEngine"])
    obj._mamba_enabled, obj._swa_enabled = mamba, swa
    obj.pp_rank = obj.node_layer_start = obj.node_layer_end = obj.total_layers = 0
    obj.pp_size = 1
    obj.layout_version = ""
    obj.mooncake_store_client = store
    return obj


def backend(store, kind=PK.MAMBA):
    obj = E["MooncakeStoreBackend"].__new__(E["MooncakeStoreBackend"])
    obj.pool_kind = kind
    obj._cpu_buffer = Tensor(np.arange(8 * 64, dtype=np.uint8))
    obj.block_size_bytes = 64
    obj.pp_rank = obj.node_layer_start = obj.node_layer_end = obj.total_layers = 0
    obj.pp_size = 1
    obj.layout_version = ""
    obj.mamba_draft_tail_tag = ""
    obj.mooncake_client = store
    return obj


def worker_op(direction, hashes=(7,), pool=PoolId.MAMBA):
    return types.SimpleNamespace(
        transfer_type=direction, pool_id=pool,
        mooncake_store_block_hashes=np.array(hashes, dtype=np.uint64),
        mooncake_store_swa_block_hashes=None,
        valid_block_num=len(hashes), transfer_op_id=100, native_bw_bps=0)


class MambaMooncakeTests(unittest.TestCase):
    def test_key_namespaces_keep_legacy_keys(self):
        self.assertEqual(E["build_key"](123, PK.KV), "123_FlexKV")
        self.assertEqual(E["build_key"]("abc", PK.SWA), "abc_FlexKV_swa")
        self.assertEqual(E["build_key"](123, PK.MAMBA), "123_FlexKV_mamba")
        self.assertEqual(len({E["build_key"](123, k) for k in PK}), 3)

    def test_joint_probe_exhaustive_holes_and_exact_boundaries(self):
        for kv_bits in itertools.product((0, 1), repeat=4):
            for state_bits in itertools.product((0, 1), repeat=4):
                store = MemoryStore()
                for pool, bits in ((PK.KV, kv_bits), (PK.MAMBA, state_bits)):
                    store.values.update({E["build_key"](i, pool): b"x" for i, bit in enumerate(bits) if bit})
                full = next((i for i, bit in enumerate(kv_bits) if not bit), 4)
                state = max([i + 1 for i in range(full) if state_bits[i]] or [0])
                seq = types.SimpleNamespace(num_blocks=4, block_hashes=np.arange(4, dtype=np.uint64))
                match = probe(store).match(seq)
                self.assertEqual((match.num_matched_blocks, match.kv_matched_blocks, match.mamba_hit_blocks),
                                 (full, full, state))
                self.assertEqual(match.physical_blocks.tolist(), list(range(full)))
                self.assertEqual(len(store.calls), 1)
                self.assertEqual(len(store.calls[0]), 8)

    def test_empty_probe_and_short_sdk_result(self):
        store = MemoryStore()
        p = probe(store)
        match = p.match(types.SimpleNamespace(num_blocks=0, block_hashes=np.empty(0, dtype=np.uint64)))
        self.assertEqual(match.mamba_hit_blocks, 0)
        self.assertEqual(store.calls, [])
        store.batch_exists_impl = lambda _: [1]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            p._mamba_match_length(["1", "2"])

    def test_swa_and_full_probe_semantics_unchanged(self):
        store = MemoryStore()
        store.values.update({E["build_key"](i, PK.KV): b"x" for i in range(4)})
        store.values[E["build_key"](1, PK.SWA)] = b"x"
        seq = types.SimpleNamespace(num_blocks=4, block_hashes=np.arange(4))
        full = probe(store, mamba=False).match(seq)
        swa = probe(store, mamba=False, swa=True).match(seq)
        self.assertEqual((full.num_matched_blocks, full.swa_hit_blocks), (4, 0))
        self.assertEqual((swa.num_matched_blocks, swa.kv_matched_blocks, swa.swa_hit_blocks), (2, 4, 2))

    def test_remote_byte_roundtrip_and_stale_exists_failure(self):
        store = MemoryStore()
        b = backend(store)
        src, dst = np.array([2]), np.array([5])
        expected = b._cpu_buffer.data[128:192].copy()
        result = b.transfer_blocks(None, worker_op(TT.H2REMOTE), src, dst)
        self.assertEqual(result, ((True,), 64))
        p = probe(store)
        self.assertTrue(p.mamba_tail_key_exists("7"))
        b._cpu_buffer.data[320:384] = 0
        self.assertEqual(b.transfer_blocks(None, worker_op(TT.REMOTE2H), src, dst), ((True,), 64))
        np.testing.assert_array_equal(b._cpu_buffer.data[320:384], expected)
        del store.values[E["build_key"](7, PK.MAMBA)]
        self.assertEqual(b.transfer_blocks(None, worker_op(TT.REMOTE2H), src, dst), ((False,), 0))

    def test_remote_keys_do_not_alias_full_or_swa(self):
        store = MemoryStore()
        backends = [backend(store, k) for k in PK]
        for i, b in enumerate(backends):
            b._cpu_buffer.data[:] = 10 + i
            op = worker_op(TT.H2REMOTE, pool=(PoolId.MAMBA if b.pool_kind == PK.MAMBA else PoolId.FULL_KV))
            if b.pool_kind == PK.SWA:
                op.mooncake_store_swa_block_hashes = ["7"]
            self.assertEqual(b.transfer_blocks(None, op, np.array([0]), np.array([0])), ((True,), 64))
        self.assertEqual(len(store.values), 3)
        self.assertEqual(len(set(store.values.values())), 3)

    def test_backend_rejects_wrong_pool_hash_count_or_swa_alias(self):
        b = backend(MemoryStore())
        for case in ("pool", "hashes", "swa", "negative"):
            with self.subTest(case=case):
                op = worker_op(TT.H2REMOTE)
                slots = np.array([0])
                if case == "pool":
                    op.pool_id = PoolId.FULL_KV
                elif case == "hashes":
                    op.mooncake_store_block_hashes = np.array([], dtype=np.uint64)
                elif case == "swa":
                    op.mooncake_store_swa_block_hashes = ["7"]
                else:
                    slots = np.array([-1])
                with self.assertRaises(ValueError):
                    b._keys_and_ptrs(op, slots, np.array([0]))

    def test_remote_partial_results_preserve_per_key_accounting(self):
        store = MemoryStore()
        b = backend(store)
        op = worker_op(TT.H2REMOTE, hashes=(8, 9))
        self.assertEqual(b.transfer_blocks(None, op, np.array([0, 1]), np.array([0, 0])), ((True, True), 128))
        del store.values[E["build_key"](8, PK.MAMBA)]
        result = b.transfer_blocks(None, worker_op(TT.REMOTE2H, hashes=(8, 9)),
                                   np.array([0, 0]), np.array([6, 7]))
        self.assertEqual(result, ((False, True), 64))


class MambaPlannerProtocolIntegrationTests(unittest.TestCase):
    def test_production_mooncake_probe_roundtrip_through_batched_planner(self):
        from unittest.mock import patch
        from test_mamba_cache_cpu import ENV as C, _load, put, seq
        from test_mamba_cache_l3_cpu import prefetch, tier_planner

        # Retain this loader's production enums/classes throughout the graph.
        _load("flexkv/common/transfer.py", C, {
            "merge_to_batch_graph", "_add_batch_sink", "_attach_merged_callbacks",
            "_make_combined_callback"})
        value = tier_planner(ssd=False, mooncake=True)
        remote = probe(MemoryStore())
        value.remote_cache_engine = remote
        value.cache_engines[C["DeviceType"].REMOTE] = remote
        unsigned = C["gen_hashes"]
        payloads = {}

        def execute(plan, batch=False):
            graph, _, handle, callbacks, end = plan
            if batch:
                graph, end, callbacks = C["merge_to_batch_graph"](88, [graph], [end], callbacks)
            pending, finished = dict(graph._op_map), set()
            while pending:
                ready = [op for op in pending.values() if op.predecessors <= finished]
                self.assertTrue(ready)
                for op in ready:
                    results = None
                    if op.transfer_type.name in ("H2REMOTE", "REMOTE2H"):
                        kind = PK.MAMBA if op.pool_id.name == "MAMBA" else PK.KV
                        keys = [E["build_key"](h, kind) for h in op.mooncake_store_block_hashes]
                        if op.transfer_type.name == "H2REMOTE":
                            remote.mooncake_store_client.values.update({key: b"payload" for key in keys})
                        results = tuple(key in remote.mooncake_store_client.values for key in keys)
                        payloads.setdefault(op.transfer_type.name, []).extend(keys)
                    if op.op_id in callbacks:
                        callbacks[op.op_id](C["CompletedOp"](
                            graph_id=graph.graph_id, op_id=op.op_id,
                            transfer_type=op.transfer_type.value, num_blocks=len(op.src_block_ids),
                            block_results=results))
                    finished.add(op.op_id)
                    del pending[op.op_id]
            handle()

        # The real hash backend returns uint64, including its upper half.
        with patch.dict(C, gen_hashes=lambda *a: unsigned(*a).astype(np.uint64)):
            tokens = np.arange(8, dtype=np.int64)
            namespace = ["tenant-a", "model-a"]
            execute(put(value, tokens, namespace=namespace), batch=True)
            sequence = seq(tokens, namespace)
            self.assertEqual(remote.match(sequence).mamba_hit_blocks, 4)
            self.assertEqual(len(remote.mooncake_store_client.values), 5)
            value.cpu_cache_engine.reset()
            plan = prefetch(value, tokens, namespace=namespace)
            self.assertEqual(int(plan[1].sum()), 8)
            execute(plan, batch=True)
            match = value.cpu_cache_engine.match(sequence)
            self.assertEqual(match.mamba_hit_blocks, 4)
            self.assertEqual(set(payloads["H2REMOTE"]), set(payloads["REMOTE2H"]))
            for node in (match.last_node, match.last_mamba_node):
                self.assertEqual(node.lock_cnt, 0)
                self.assertEqual(node.mamba_lock_ref, 0)
            self.assertEqual(remote.match(seq(tokens, ["tenant-b", "model-a"])).mamba_hit_blocks, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
