"""Real Python/C++ radix, native hash, physical CPU slots and completion payloads.

Only the remote network/data worker is substituted by a deterministic byte store;
this suite does not claim a GPU/Mooncake end-to-end run.
"""

from concurrent.futures import Future
from types import SimpleNamespace as NS
import threading
import time

import numpy as np
import pytest

pytest.importorskip("flexkv.c_ext")
from flexkv.cache.cache_engine import CacheEngine, CacheEngineAccel, GlobalCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, ModelConfig, LayerGroupSpec
from flexkv.common.pool import PoolId
from flexkv.common.transfer import CompletedOp, DeviceType, TransferType
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.planner import MooncakeChunkPlanner
from flexkv.prefetch.types import PrefetchOptions


@pytest.fixture(
    params=[CacheEngine, CacheEngineAccel], ids=["python_radix", "cpp_radix"]
)
def env(request):
    cpu = request.param(DeviceType.CPU, 64, 4, 0.1)
    cache = GlobalCacheEngine.__new__(GlobalCacheEngine)
    cache.cache_engines = {DeviceType.CPU: cpu}
    cache.cpu_cache_engine = cpu
    cache._metrics_collector = None
    cache._cache_tree_lock = threading.RLock()
    cache.remote_cache_engine = NS(_build_pool_key=lambda h, kind: h)
    submitted = []
    engine = NS(
        cache_engine=cache,
        cache_config=CacheConfig(tokens_per_block=4),
        model_config=ModelConfig(num_layers=1, num_kv_heads=2, head_size=2),
        transfer_handles=[NS(submit_batch=lambda graphs: submitted.extend(graphs))],
    )
    planner = MooncakeChunkPlanner(engine, 1 << 20)
    planner._query_client = NS(batch_exists=lambda keys: len(keys))
    coordinator = PrefetchCoordinator(planner, max_reserved_bytes=1 << 20)
    engine._prefetch = coordinator
    result = NS(
        cpu=cpu,
        engine=engine,
        planner=planner,
        c=coordinator,
        sent=submitted,
        tokens=np.arange(40, dtype=np.int64),
        data=np.zeros((64, 16), dtype=np.uint8),
    )
    yield result
    for h in list(coordinator.sessions):
        coordinator.release(h)
    # Complete outstanding operations to exercise release after abort.
    for graph in submitted:
        if graph.graph_id in coordinator.graphs:
            finish(result, graph)
    coordinator.tick()
    planner.shutdown()
    assert planner.pinned_bytes == 0
    assert coordinator.reserved_bytes == 0


def start(env, **options):
    h = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=2, **options))
    env.c.sessions[h].context.future.result(timeout=2)
    env.c.tick()
    return h


def finish(env, graph, bitmap=None, failed=False, missing=False):
    op = next(iter(graph._op_map.values()))
    bitmap = bitmap if bitmap is not None else (True,) * len(op.dst_block_ids)
    # Remote values keyed by the full prefix hash; place in actual allocated slots.
    for hash_value, dst, ok in zip(
        op.mooncake_store_block_hashes, op.dst_block_ids, bitmap, strict=False
    ):
        if ok:
            env.data[dst] = int(hash_value) & 255
    if not missing:
        env.c.on_completion(
            CompletedOp(
                graph.graph_id, op.op_id, num_blocks=len(bitmap), block_results=bitmap
            )
        )
    env.c.on_completion(CompletedOp(graph.graph_id, -1, failed=failed))


@pytest.mark.parametrize("block_bytes", [64, 8 * 1024 * 1024])
def test_chunk_size_uses_blocks_across_model_geometries(env, block_bytes):
    # A larger model must not silently shrink an eight-block chunk to 32 MiB.
    env.planner.block_bytes = block_bytes
    env.planner.max_pinned_bytes = env.c.max_reserved_bytes = 1 << 30
    handle = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=8))
    env.c.sessions[handle].context.future.result(timeout=2)
    env.c.tick()
    chunk = next(iter(env.c.sessions[handle].chunks.values()))
    assert chunk.end - chunk.begin == 8 * env.planner.block_size
    assert chunk.nbytes == 8 * block_bytes


@pytest.mark.parametrize(
    "reserved_blocks,pinned_blocks,expected", [(3, 64, 3), (64, 2, 2)]
)
def test_byte_budgets_still_bound_block_sized_chunks(
    env, reserved_blocks, pinned_blocks, expected
):
    env.c.max_reserved_bytes = reserved_blocks * env.planner.block_bytes
    env.planner.max_pinned_bytes = pinned_blocks * env.planner.block_bytes
    handle = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=8))
    env.c.sessions[handle].context.future.result(timeout=2)
    env.c.tick()
    chunk = next(iter(env.c.sessions[handle].chunks.values()))
    assert chunk.end - chunk.begin == expected * env.planner.block_size
    assert env.c.reserved_bytes == expected * env.planner.block_bytes


def test_real_data_chunk_hash_offsets_and_invisible_staging(env):
    h = start(env)
    env.c.tick()
    assert len(env.sent) == 2
    seq = SequenceMeta(env.tokens, 4)
    assert env.cpu.match(seq).num_matched_blocks == 0
    np.testing.assert_array_equal(
        next(iter(env.sent[1]._op_map.values())).mooncake_store_block_hashes,
        seq.block_hashes[2:4],
    )
    finish(env, env.sent[1])
    env.c.tick()
    assert env.cpu.match(seq).num_matched_blocks == 0
    finish(env, env.sent[0])
    for _ in range(20):
        env.c.tick()
        for graph in list(env.sent):
            if (
                graph.graph_id in env.c.graphs
                and not env.c.sessions[h].chunks[graph.graph_id].done
            ):
                finish(env, graph)
        if env.c.snapshot(h).terminal:
            break
    snapshot = env.c.snapshot(h)
    assert snapshot.terminal and snapshot.loaded_tokens == 40
    match = env.cpu.match(seq)
    assert match.num_matched_blocks == 10
    expected = np.repeat(
        (seq.block_hashes.astype(np.uint64) & 255)[:, None], 16, axis=1
    )
    np.testing.assert_array_equal(env.data[match.physical_blocks], expected)
    assert env.cpu.mempool.num_used_blocks == 10


@pytest.mark.parametrize("readonly", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_planner_reuses_readonly_tokens_and_snapshots_writable_input(
    env, readonly, prepared
):
    from flexkv.common.block import PreparedPrefix
    import warnings

    tokens = env.tokens.copy()
    expected = tokens.copy()
    tokens.setflags(write=not readonly)
    prefix = PreparedPrefix(tokens, 4) if prepared else None
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not writable.*")
        context = env.planner.begin(
            tokens, None, 0, PrefetchOptions(), prepared_prefix=prefix
        )
        sequence, blocks = context.future.result(timeout=2)
    assert blocks == 10
    assert not context.tokens.flags.writeable
    assert context.tokens.flags.c_contiguous
    assert (context.tokens is tokens) == readonly
    if prefix is None or readonly:
        assert sequence.token_ids is context.tokens
    if readonly and prefix is not None:
        assert prefix.tokens is tokens
        assert sequence is prefix.sequence()
    if not readonly:
        assert not np.shares_memory(tokens, context.tokens)
        tokens[:] = -1
    np.testing.assert_array_equal(context.tokens, expected)
    np.testing.assert_array_equal(sequence.token_ids, expected)


def test_shorter_retry_reuses_remote_observation_and_hash_chain(env):
    from flexkv.common.block import PreparedPrefix
    from unittest.mock import Mock

    prepared = PreparedPrefix(env.tokens, 4, ["tenant"])
    exists = Mock(side_effect=lambda keys: len(keys))
    env.planner._query_client = NS(batch_exists=exists)
    first = env.planner.begin(
        env.tokens, ["tenant"], 0, PrefetchOptions(), prepared_prefix=prepared
    )
    first_sequence, blocks = first.future.result(timeout=2)
    assert blocks == 10
    second = env.planner.begin(
        env.tokens[:16], ["tenant"], 0, PrefetchOptions(), prepared_prefix=prepared
    )
    sequence, blocks = second.future.result(timeout=2)
    assert blocks == 4
    assert np.shares_memory(sequence.block_hashes, first_sequence.block_hashes)
    exists.assert_called_once()


@pytest.mark.parametrize("first_status,first_blocks", [(None, 0), ([1, -1] + [1] * 8, 1)])
def test_metadata_fault_is_not_cached_as_remote_miss(env, first_status, first_blocks):
    from flexkv.common.block import PreparedPrefix

    prepared = PreparedPrefix(env.tokens, 4)
    replies = iter((first_status, [1] * 10))
    env.planner._query_client = NS(batch_exists_bounded=lambda keys, **kw: next(replies))

    first = env.planner.begin(env.tokens, None, 0, PrefetchOptions(), prepared_prefix=prepared)
    assert first.future.result(timeout=2)[1] == first_blocks
    assert prepared.remote_observation(PoolId.FULL_KV) is None
    second = env.planner.begin(env.tokens, None, 0, PrefetchOptions(), prepared_prefix=prepared)
    assert second.future.result(timeout=2)[1] == 10


def test_remote_observation_does_not_cover_evicted_resume_boundary(env):
    from flexkv.common.block import PreparedPrefix
    from unittest.mock import Mock

    prepared = PreparedPrefix(env.tokens, 4)
    prepared.record_remote_observation(False, (10, 2, 10, ()))
    exists = Mock(side_effect=lambda keys: len(keys))
    env.planner._query_client = NS(batch_exists=exists)
    context = env.planner.begin(
        env.tokens[:16], None, 0, PrefetchOptions(), prepared_prefix=prepared
    )
    _, blocks = context.future.result(timeout=2)
    assert blocks == 4
    exists.assert_called_once()


@pytest.mark.parametrize(
    "bitmap,missing,failed,expected",
    [
        ((True, False), False, False, 4),
        ((False, True), False, False, 0),
        ((True,), False, False, 0),
        ((True, True), True, False, 0),
        ((True, True), False, True, 0),
    ],
)
def test_partial_result_and_out_of_order_tail_recycle(
    env, bitmap, missing, failed, expected
):
    h = start(env)
    env.c.tick()
    finish(env, env.sent[1])
    finish(env, env.sent[0], bitmap, failed, missing)
    env.c.tick()
    s = env.c.snapshot(h)
    assert s.terminal and s.loaded_tokens == expected
    assert env.cpu.mempool.num_used_blocks == expected // 4
    assert (
        env.cpu.match(SequenceMeta(env.tokens, 4)).num_matched_blocks
        == expected // 4
    )


def _probe_counter(env):
    probes = []

    def query(keys):
        probes.append(len(keys))
        return len(keys)

    env.planner._query_client = NS(batch_exists=query)
    return probes


def test_query_resumes_at_the_resident_prefix_instead_of_rescanning(env):
    """The store is asked only about blocks a transfer could actually mount.

    Publication is contiguous, so nothing below the resident prefix can be
    mounted and nothing above it is reachable without the block on the
    boundary. Probing from token 0 therefore re-asks about blocks the CPU tier
    already holds -- the common case, at one key per round trip.
    """
    first = start(env)
    env.c.tick()
    # Land exactly one block: the tail arrives first, so the hole discards it.
    finish(env, env.sent[1])
    finish(env, env.sent[0], (True, False))
    env.c.tick()
    assert env.cpu.match(SequenceMeta(env.tokens, 4)).num_matched_blocks == 1
    env.c.release(first)

    probes = _probe_counter(env)
    second = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=2))
    env.c.sessions[second].context.future.result(timeout=2)
    assert probes == [9]  # blocks 1..9, not all ten
    assert env.c.sessions[second].context.query_start_block == 1
    env.c.tick()
    assert env.c.sessions[second].start == 4


def test_fully_resident_sequence_does_not_contact_the_store(env):
    h = start(env)
    for _ in range(20):
        env.c.tick()
        for graph in list(env.sent):
            if graph.graph_id in env.c.graphs:
                finish(env, graph)
        if env.c.snapshot(h).terminal:
            break
    assert env.cpu.match(SequenceMeta(env.tokens, 4)).num_matched_blocks == 10
    env.c.release(h)

    probes = _probe_counter(env)
    second = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=2))
    env.c.sessions[second].context.future.result(timeout=2)
    assert probes == []
    env.c.tick()
    assert env.c.snapshot(second).terminal
    assert env.c.snapshot(second).stop_reason == "complete"


def test_resident_prefix_shrinking_under_the_query_plans_no_transfer(env):
    """The unprobed gap left by an eviction cannot be bridged contiguously, so
    retire instead of mounting a hole."""
    handle = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=2))
    env.c.sessions[handle].context.future.result(timeout=2)
    env.c.sessions[handle].context.query_start_block = 4
    env.c.tick()
    session = env.c.sessions[handle]
    assert session.start == 0 and session.target == 0
    assert env.c.snapshot(handle).terminal
    assert env.c.snapshot(handle).stop_reason == "complete"
    assert env.sent == []


@pytest.mark.parametrize("policy", ["timeout", "best_effort"])
def test_stop_drains_claimed_chunks_without_issuing_next(env, policy):
    h = start(env, policy=policy, timeout_budget_s=10)
    env.c.tick()
    if policy == "timeout":
        deadline = env.c.sessions[h].deadline
        env.c.clock = lambda: deadline + 1
    else:
        env.c.demand([h])
    env.c.tick()
    assert not env.c.snapshot(h).terminal
    assert len(env.sent) == 2
    finish(env, env.sent[0])
    env.c.tick()
    assert not env.c.snapshot(h).terminal
    finish(env, env.sent[1])
    env.c.tick()
    assert env.c.snapshot(h).terminal
    assert env.c.snapshot(h).loaded_tokens == 16
    assert len(env.sent) == 2


def test_initial_local_prefix_and_concurrent_publication(env):
    seq = SequenceMeta(env.tokens, 4)
    env.cpu.insert(seq, env.cpu.take(2), num_insert_blocks=2)
    h = start(env)
    assert next(iter(env.sent[0]._op_map.values())).src_block_ids.tolist() == [2, 3]
    # A foreground writer publishes a longer prefix while REMOTE2H is inflight.
    env.cpu.insert(seq, env.cpu.take(8), num_insert_blocks=10)
    finish(env, env.sent[0])
    env.c.stop(h, "demand")
    env.c.tick()
    assert env.c.snapshot(h).l3_loaded_spans == ((8, 16),)
    assert env.cpu.mempool.num_used_blocks == 10  # duplicate detached slots recycled
    assert env.planner.pinned_bytes == 10 * env.planner.block_bytes
    env.c.release(h)
    assert env.planner.pinned_bytes == 0


def test_initial_prefix_pin_capacity_stops_without_poisoning_next_session(env):
    seq = SequenceMeta(env.tokens, 4)
    env.cpu.insert(seq, env.cpu.take(10), num_insert_blocks=10)
    env.planner.max_pinned_bytes = 4 * env.planner.block_bytes
    handle = start(env)
    snapshot = env.c.snapshot(handle)
    assert snapshot.terminal and snapshot.stop_reason == "capacity"
    assert snapshot.error is None and snapshot.loaded_tokens == 0
    assert not env.sent and env.planner.pinned_bytes == 0
    assert env.cpu.mempool.num_used_blocks == 10

    env.c.release(handle)
    env.planner.max_pinned_bytes = 10 * env.planner.block_bytes
    retry = start(env)
    assert env.c.snapshot(retry).terminal
    assert env.c.snapshot(retry).reusable_prefix_end_token == len(env.tokens)
    assert env.planner.pinned_bytes == 10 * env.planner.block_bytes


def test_concurrent_long_node_does_not_overrun_pin_budget(env):
    h = start(env)
    env.planner.max_pinned_bytes = 4 * env.planner.block_bytes
    seq = SequenceMeta(env.tokens, 4)
    env.cpu.insert(seq, env.cpu.take(10), num_insert_blocks=10)
    finish(env, env.sent[0])
    env.c.tick()
    assert env.c.snapshot(h).terminal
    assert env.c.snapshot(h).loaded_tokens == 0
    assert env.planner.pinned_bytes <= env.planner.max_pinned_bytes
    assert env.cpu.mempool.num_used_blocks == 10


def test_reset_discards_inflight_without_publishing(env):
    h = start(env)
    env.c.stop_all("reset")
    assert env.cpu.mempool.num_used_blocks == 2
    finish(env, env.sent[0])
    env.c.tick()
    assert env.cpu.mempool.num_used_blocks == 0
    assert env.c.snapshot(h).outcome == "aborted"


def test_namespace_changes_full_chain(env):
    h1 = env.c.start(env.tokens, PrefetchOptions(), namespace=["tenant-A"])
    h2 = env.c.start(env.tokens, PrefetchOptions(), namespace=["tenant-B"])
    a = env.c.sessions[h1].context.future.result(timeout=2)[0]
    b = env.c.sessions[h2].context.future.result(timeout=2)[0]
    assert not np.any(a.block_hashes == b.block_hashes)


def test_metadata_query_is_outside_cache_lock_and_stops_between_batches(env):
    entered, proceed = threading.Event(), threading.Event()
    calls = []

    def query(keys):
        assert not env.engine.cache_engine._cache_tree_lock._is_owned()
        calls.append(len(keys))
        entered.set()
        assert proceed.wait(2)
        return len(keys)

    env.planner._query_client = NS(batch_exists=query)
    h = env.c.start(
        np.arange(3000, dtype=np.int64), PrefetchOptions(policy="best_effort")
    )
    assert entered.wait(2)
    env.c.demand([h])
    env.c.tick()
    assert not env.c.snapshot(h).terminal and not env.c.drained
    proceed.set()
    env.c.sessions[h].context.future.result(timeout=2)
    env.c.tick()
    assert env.c.snapshot(h).terminal and env.c.drained
    assert calls == [256]
    assert env.sent == []


def _cpu_pipe_worker(command, result, shared, allow, shutdown_ack):
    """Independent CPU byte worker using the unchanged graph/result wire format."""
    data = np.frombuffer(shared, dtype=np.uint8).reshape(64, 16)
    while True:
        message = command.recv()
        if message["type"] == "shutdown":
            break
        assert message["type"] == "submit_batch"
        for graph in message["transfer_graphs"]:
            assert allow.wait(10)
            op = next(iter(graph._op_map.values()))
            for h, dst in zip(op.mooncake_store_block_hashes, op.dst_block_ids, strict=True):
                data[dst] = int(h) & 255
            result.send(
                [
                    CompletedOp(
                        graph.graph_id,
                        op.op_id,
                        num_blocks=len(op.dst_block_ids),
                        block_results=(True,) * len(op.dst_block_ids),
                    ),
                    CompletedOp.completed_graph(graph.graph_id),
                ]
            )
    command.close()
    result.close()
    shutdown_ack.set()


def test_actual_graph_ipc_runtime_drain_and_cpu_bytes_without_polling(env):
    from collections import OrderedDict
    import multiprocessing as mp
    from flexkv.kvtask import KVTaskEngine
    from flexkv.transfer_manager import (
        TransferManagerInterProcessHandle,
        TransferManagerHandle,
    )
    from flexkv.prefetch.runtime import TaskRuntime, QueuedTransferHandle

    ctx = mp.get_context("spawn")
    ipc = TransferManagerInterProcessHandle(
        env.engine.model_config, env.engine.cache_config, "inproc://cpu-byte-test"
    )
    shared = ctx.RawArray("B", 64 * 16)
    allow = ctx.Event()
    shutdown_ack = ctx.Event()
    worker = ctx.Process(
        target=_cpu_pipe_worker,
        args=(ipc.command_child_conn, ipc.result_child_conn, shared, allow, shutdown_ack),
    )
    worker.start()
    ipc.process = worker
    handle = TransferManagerHandle.__new__(TransferManagerHandle)
    handle._handle = ipc
    queued = QueuedTransferHandle(handle)
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config, engine.cache_config = (
        env.engine.model_config,
        env.engine.cache_config,
    )
    engine.cache_engine, engine._prefetch = env.engine.cache_engine, env.c
    engine._prefetch_backend, engine._prefetch_options = env.planner, PrefetchOptions()
    engine.tasks, engine.graph_to_task = {}, {}
    engine._terminal_tasks = OrderedDict()
    engine.uncompleted_ops, engine.uncompleted_op_results, engine.uncompleted_graphs = (
        {},
        {},
        {},
    )
    engine.required_completed_count, engine.transfer_handles = 1, [queued]
    env.planner.engine = engine
    engine._runtime = TaskRuntime(engine)
    engine._runtime.start()
    try:
        h = engine.start_prefetch(
            env.tokens, PrefetchOptions(policy="best_effort", chunk_max_blocks=2)
        )
        deadline = time.monotonic() + 10
        while engine.progress_prefetch([h])[h].submitted_chunks < 2:
            assert time.monotonic() < deadline
            time.sleep(0.002)
        stopped = engine.progress_prefetch([h], demand_handles=[h])[h]
        assert not stopped.terminal and stopped.inflight_chunks == 2
        assert env.cpu.mempool.num_used_blocks == 4
        allow.set()
        # No request-side progress calls while bytes and completion messages flow.
        # Use only the runtime's condition and a diagnostic owner snapshot.
        while not engine._runtime.call(lambda: env.c.snapshot(h).terminal):
            assert time.monotonic() < deadline
            with engine._runtime.changed:
                engine._runtime.changed.wait(0.02)
        snapshot = engine.progress_prefetch([h])[h]
        assert snapshot.loaded_tokens == 16 and snapshot.submitted_chunks == 2
        sequence = SequenceMeta(env.tokens, 4)
        match = engine._runtime.call(env.cpu.match, sequence)
        actual = np.frombuffer(shared, dtype=np.uint8).reshape(64, 16)[
            match.physical_blocks
        ]
        expected = np.repeat(
            (sequence.block_hashes[:4].astype(np.uint64) & 255)[:, None], 16, axis=1
        )
        np.testing.assert_array_equal(actual, expected)
        engine.release_prefetch(h)
        assert env.planner.pinned_bytes == 0
    finally:
        allow.set()
        engine.shutdown()
    assert shutdown_ack.is_set()
    assert not engine.transfer_handles[0].thread.is_alive()


def test_compressed_group_reservations_use_exact_block_bytes(env):
    import torch

    env.engine.model_config = ModelConfig(
        num_layers=1,
        num_kv_heads=2,
        kv_dim=1,
        dtype=torch.uint8,
        layer_groups=[
            LayerGroupSpec(1, 1, 3, [0], dtype=torch.uint8, compress_ratio=4)
        ],
    )
    planner = MooncakeChunkPlanner(env.engine, 1024)
    try:
        # 3 bytes per 4-token block. Rounded per-token metrics are zero.
        assert env.engine.model_config.token_size_in_bytes == 0
        assert planner.block_bytes == 3
    finally:
        planner.shutdown()


def _configure_checkpoint_env(env, pool):
    from flexkv.cache.swa_cache_engine import SWAOpConstructor
    from flexkv.common.config import MambaPoolConfig, SWAPoolConfig

    config = env.engine.cache_config
    cache = env.engine.cache_engine
    cache.cache_config = config
    if pool == PoolId.MAMBA:
        config.mamba = MambaPoolConfig(enabled=True, num_cpu_slots=8, snapshot_bytes=64)
        config.enable_mamba_transfer = True
        env.cpu.init_mamba(config.mamba)
        env.checkpoint_pool = env.cpu.mamba_pool
        env.checkpoint_options = {"mamba_aware": True}
    else:
        if not isinstance(env.cpu, CacheEngineAccel):
            pytest.skip("SWA node-mounted snapshots require the C++ radix engine")
        config.swa = SWAPoolConfig(
            enabled=True, num_slots=8, num_swa_layers=1,
            bytes_per_token_per_layer=16, pin_memory=False,
        )
        config.enable_swa_transfer = True
        env.cpu.init_swa(config.swa)
        cache.swa_op_constructor = SWAOpConstructor(cache)
        env.planner.swa_slot_bytes = 64
        env.checkpoint_pool = env.cpu.swa_pool
        env.checkpoint_options = {"swa_aware": True}
    cache.remote_cache_engine._build_pool_key = lambda h, kind: f"{kind.name}:{h}"
    seq = SequenceMeta(env.tokens, 4)
    env.checkpoints = {f"{pool.name}:{seq.block_hashes[i]}" for i in (3, 7)}
    env.planner._query_client = NS(
        batch_exists_impl=lambda keys: [
            int(key.startswith("KV:") or key in env.checkpoints)
            for key in keys
        ]
    )
    return env


@pytest.fixture
def swa_env(env):
    return _configure_checkpoint_env(env, PoolId.SWA)


@pytest.fixture(params=[PoolId.SWA, PoolId.MAMBA], ids=["swa", "mamba"])
def checkpoint_env(env, request):
    env.pool_id = request.param
    return _configure_checkpoint_env(env, request.param)


def finish_checkpoint(
    env, graph, *, full=None, snapshot=True, failed=False, omit_snapshot=False
):
    for op in graph._op_map.values():
        if op.pool_id != PoolId.FULL_KV and omit_snapshot:
            continue
        bitmap = (
            (snapshot,)
            if op.pool_id != PoolId.FULL_KV
            else full if full is not None else (True,) * len(op.dst_block_ids)
        )
        env.c.on_completion(
            CompletedOp(
                graph.graph_id, op.op_id, num_blocks=len(bitmap), block_results=bitmap
            )
        )
    env.c.on_completion(CompletedOp(graph.graph_id, -1, failed=failed))


def test_checkpoint_requires_exact_resident_checkpoint(checkpoint_env):
    env = checkpoint_env
    h = start(env, **env.checkpoint_options)
    env.c.tick()
    assert env.c.sessions[h].target == 32  # Full KV exists to 40.
    first, second = env.c.sessions[h].chunks.values()
    assert first.nbytes == 2 * env.planner.block_bytes
    assert second.nbytes == 2 * env.planner.block_bytes + 64
    assert [op.pool_id for op in first.graph._op_map.values()] == [PoolId.FULL_KV]
    checkpoint = next(op for op in second.graph._op_map.values() if op.pool_id == env.pool_id)
    assert checkpoint.transfer_type == TransferType.REMOTE2H
    if env.pool_id == PoolId.MAMBA:
        np.testing.assert_array_equal(checkpoint.mooncake_store_block_hashes,
                                      SequenceMeta(env.tokens, 4).block_hashes[3:4])
    finish_checkpoint(env, env.sent[0])
    env.c.tick()
    assert env.c.sessions[h].committed == 8
    assert env.c.snapshot(h).loaded_tokens == 0
    finish_checkpoint(env, env.sent[1])
    env.c.tick()
    assert env.c.snapshot(h).loaded_tokens == 16
    while not env.c.snapshot(h).terminal:
        for graph in list(env.sent):
            if (
                graph.graph_id in env.c.graphs
                and not env.c.sessions[h].chunks[graph.graph_id].done
            ):
                finish_checkpoint(env, graph)
        env.c.tick()
    assert env.c.snapshot(h).loaded_tokens == 32
    match = env.cpu.match(SequenceMeta(env.tokens, 4))
    assert env.planner._checkpoint_match(match, env.pool_id)[0] == 8
    assert env.checkpoint_pool.num_free == 6


@pytest.mark.parametrize(
    "snapshot,omit,failed",
    [(False, False, False), (True, True, False), (True, False, True)],
)
def test_checkpoint_failed_snapshot_keeps_previous_checkpoint(checkpoint_env, snapshot, omit, failed):
    env = checkpoint_env
    h = start(env, **env.checkpoint_options)
    env.c.tick()
    finish_checkpoint(env, env.sent[0])
    finish_checkpoint(env, env.sent[1])
    env.c.tick()
    env.c.tick()
    env.c.stop(h, "demand")
    for graph in list(env.sent)[2:]:
        finish_checkpoint(env, graph, snapshot=snapshot, omit_snapshot=omit, failed=failed)
    env.c.tick()
    s = env.c.snapshot(h)
    assert s.terminal and s.loaded_tokens == 16
    assert s.l3_loaded_spans == ((0, 16),)
    assert env.checkpoint_pool.num_free == 7


def test_checkpoint_stop_between_checkpoints_drains_full_but_reports_zero(checkpoint_env):
    env = checkpoint_env
    h = env.c.start(
        env.tokens,
        PrefetchOptions(chunk_max_blocks=2, max_inflight_chunks=1, **env.checkpoint_options),
    )
    env.c.sessions[h].context.future.result(timeout=2)
    env.c.tick()
    env.c.stop(h, "demand")
    assert not env.c.snapshot(h).terminal
    finish_checkpoint(env, env.sent[0])
    env.c.tick()
    assert env.c.snapshot(h).terminal and env.c.snapshot(h).loaded_tokens == 0
    assert env.cpu.mempool.num_used_blocks == 2
    assert env.checkpoint_pool.num_free == 8


def test_checkpoint_abort_releases_snapshot_pins_after_drain(checkpoint_env):
    env = checkpoint_env
    h = start(env, **env.checkpoint_options)
    env.c.tick()
    env.c.release(h)
    for graph in env.sent:
        finish_checkpoint(env, graph)
    env.c.tick()
    assert env.c.snapshot(h).terminal
    assert env.planner.pinned_bytes == 0
    # Abort may retain completed cache data, but it must be evictable after drain.
    if env.pool_id == PoolId.MAMBA:
        env.cpu._evict_mamba_slots(8)
    else:
        env.cpu._evict_swa_slots(8)
    assert env.checkpoint_pool.num_free == 8


def test_checkpoint_reset_discards_all_inflight_staging(checkpoint_env):
    env = checkpoint_env
    h = start(env, **env.checkpoint_options)
    env.c.tick()
    env.c.stop_all("reset")
    for graph in env.sent:
        finish_checkpoint(env, graph)
    env.c.tick()
    assert env.c.snapshot(h).terminal
    assert env.checkpoint_pool.num_free == 8
    assert env.cpu.mempool.num_used_blocks == 0
    assert env.planner.pinned_bytes == 0


@pytest.mark.parametrize("bitmap", [(), (True, True)])
def test_checkpoint_malformed_completion_cannot_publish_checkpoint(checkpoint_env, bitmap):
    env = checkpoint_env
    h = start(env, **env.checkpoint_options)
    env.c.tick()
    env.c.stop(h, "demand")
    finish_checkpoint(env, env.sent[0])
    finish_checkpoint(env, env.sent[1], snapshot=False)
    checkpoint_op = next(op for op in env.sent[1]._op_map.values() if op.pool_id == env.pool_id)
    env.c.on_completion(
        CompletedOp(
            checkpoint_op.graph_id, checkpoint_op.op_id, num_blocks=len(bitmap), block_results=bitmap
        )
    )
    env.c.tick()
    assert env.c.snapshot(h).terminal
    assert env.c.snapshot(h).loaded_tokens == 0
    assert env.checkpoint_pool.num_free == 8


def test_mamba_prefetch_hands_the_checkpoint_pin_to_compute_get(env):
    from flexkv.kvtask import KVTaskEngine

    _configure_checkpoint_env(env, PoolId.MAMBA)
    h = start(env, mamba_aware=True)
    env.c.tick()
    finish_checkpoint(env, env.sent[0])
    finish_checkpoint(env, env.sent[1])
    env.c.tick()

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine._runtime = None
    engine.shutdown = lambda: None
    engine._prefetch = env.c
    engine.cache_engine, engine.cache_config = env.engine.cache_engine, env.engine.cache_config
    engine.cache_config.enable_cpu = True
    engine.cache_engine.use_mooncake_store_backend = True
    engine.cache_engine.tokens_per_block = 4
    engine.tasks, engine.graph_to_task = {}, {}
    engine._update_tasks = lambda timeout: None
    engine.tracer = NS(trace_request=lambda **kwargs: None)

    tid, count, spans = engine.get_match_with_prefetch(
        env.tokens, h, task_id=7, count_only=True, mamba_aware=True,
    )
    assert tid == 7 and count == 16 and spans == ((0, 16),)
    task = engine.tasks[tid]
    ops = [op for op in task.graph._op_map.values() if op.transfer_type != TransferType.VIRTUAL]
    assert [op.transfer_type for op in ops] == [TransferType.H2D] * 2
    assert {op.pool_id for op in ops} == {PoolId.FULL_KV, PoolId.MAMBA}

    node = env.cpu.match(SequenceMeta(env.tokens, 4)).last_mamba_node
    assert node.mamba_lock_ref == 2
    env.c.release(h)
    assert node.mamba_lock_ref == 2  # An already submitted read still owns the lease.
    for graph in env.sent[2:]:
        finish_checkpoint(env, graph)
    env.c.tick()
    assert node.mamba_lock_ref == 1
    assert env.cpu._evict_mamba_slots(8) == 0
    task.callback.abort()
    assert node.mamba_lock_ref == 0


def test_prepared_full_kv_observation_does_not_stand_in_for_mamba_query(env):
    from flexkv.common.block import PreparedPrefix

    _configure_checkpoint_env(env, PoolId.MAMBA)
    prefix = PreparedPrefix(env.tokens, 4)
    prefix.record_remote_observation(False, (10, 0, 10, ()))
    context = env.planner.begin(
        env.tokens, None, 0, PrefetchOptions(mamba_aware=True), prepared_prefix=prefix,
    )
    try:
        assert context.future.result(timeout=2)[1] == 8
        assert prefix.remote_observation(PoolId.MAMBA) == (10, 0, 8, (16, 32))
        assert prefix.remote_observation(False) == (10, 0, 10, ())
    finally:
        env.planner.release(context)


def test_transient_pin_admission_retries_instead_of_terminal_miss(env, monkeypatch):
    context = env.planner.begin(env.tokens, None, 0, PrefetchOptions())
    context.future.result(timeout=2)
    original = env.planner._pin_prefix
    monkeypatch.setattr(env.planner, "_pin_prefix", lambda *args, **kwargs: False)
    try:
        assert env.planner.resolve(context) is None
        monkeypatch.setattr(env.planner, "_pin_prefix", original)
        assert env.planner.resolve(context) == (0, len(env.tokens))
    finally:
        env.planner.release(context)


def test_confirmed_first_window_reads_while_second_exists_is_blocked(env):
    entered, proceed = threading.Event(), threading.Event()
    calls = []

    def query(keys):
        calls.append(len(keys))
        if len(calls) == 2:
            entered.set()
            assert proceed.wait(5)
        return len(keys)

    env.planner._query_client = NS(batch_exists=query)
    handle = env.c.start(np.arange(1200, dtype=np.int64), PrefetchOptions(chunk_max_blocks=2))
    context = env.c.sessions[handle].context
    try:
        assert entered.wait(2)
        assert not context.future.done()
        env.c.converge()
        assert env.c.snapshot(handle).planned_end_token == 1024
        env.c.tick()
        assert len(env.sent) == 1 and env.c.snapshot(handle).stop_reason is None
        finish(env, env.sent[0])
        env.c.tick()
        assert env.c.snapshot(handle).loaded_tokens == 8
        assert not context.future.done() and calls == [256, 44]
        env.c.stop(handle)
        assert not env.c.drained and not env.c.snapshot(handle).terminal
    finally:
        proceed.set()
        context.future.result(timeout=2)


def test_bootstrap_query_does_not_block_foreground_executor(env):
    entered, proceed = threading.Event(), threading.Event()

    def bootstrap(keys):
        entered.set()
        assert proceed.wait(5)
        return len(keys)

    env.planner._bootstrap_query_client = NS(batch_exists=bootstrap)
    early = env.c.start(env.tokens, PrefetchOptions(bootstrap_query=True))
    context = env.c.sessions[early].context
    try:
        assert entered.wait(2)
        foreground = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=2))
        env.c.sessions[foreground].context.future.result(timeout=2)
        env.c.tick()
        assert env.c.snapshot(foreground).submitted_chunks == 1
        assert env.c.snapshot(early).submitted_chunks == 0 and not context.future.done()
        env.c.release(early)
        assert early in env.c.sessions and not env.c.drained
    finally:
        proceed.set()
        context.future.result(timeout=2)
        env.c.tick()
    assert early not in env.c.sessions


@pytest.mark.parametrize("final_count,expected", [(44, 1), (2, 0)])
def test_bootstrap_minload_waits_for_later_confirmed_window(env, final_count, expected):
    entered, proceed = threading.Event(), threading.Event()
    calls = []

    def query(keys):
        calls.append(len(keys))
        if len(calls) == 2:
            entered.set()
            assert proceed.wait(5)
            return final_count
        return len(keys)

    env.planner._bootstrap_query_client = NS(batch_exists=query)
    handle = env.c.start(np.arange(1200, dtype=np.int64), PrefetchOptions(
        bootstrap_query=True, min_load_tokens=1056, chunk_max_blocks=2,
    ))
    context = env.c.sessions[handle].context
    try:
        assert entered.wait(2)
        env.c.converge()
        env.c.tick()
        assert not env.sent and env.c.snapshot(handle).planned_end_token is None
        assert not env.c.snapshot(handle).terminal and env.planner.pinned_bytes == 0
    finally:
        proceed.set()
        context.future.result(timeout=2)
    env.c.tick()
    assert len(env.sent) == expected
    if not expected:
        assert env.c.snapshot(handle).terminal and env.c.snapshot(handle).loaded_tokens == 0


def test_confirmed_narrow_query_prefix_shrink_does_not_mount_unprobed_gap(env):
    tokens = np.arange(1200, dtype=np.int64)
    sequence = SequenceMeta(tokens, 4)
    env.cpu.insert(sequence, env.cpu.take(2), num_insert_blocks=2)
    entered, proceed = threading.Event(), threading.Event()
    calls = []

    def query(keys):
        calls.append(len(keys))
        if len(calls) == 2:
            entered.set()
            assert proceed.wait(5)
        return len(keys)

    env.planner._query_client = NS(batch_exists=query)
    handle = env.c.start(tokens, PrefetchOptions(
        min_load_tokens=1100, chunk_max_blocks=2,
    ))
    context = env.c.sessions[handle].context
    try:
        assert entered.wait(2)
        env.c.converge()
        assert context.query_start_block == 2 and env.planner.pinned_bytes == 0
        physical = env.cpu.take(64, strict=True)
        env.cpu.recycle(physical)
        assert env.cpu.match(sequence).num_matched_blocks == 0
        env.c.tick()
        assert context.query_invalidated and not env.sent
    finally:
        proceed.set()
        context.future.result(timeout=2)
    env.c.converge()
    env.c.tick()
    assert env.c.snapshot(handle).terminal and env.c.snapshot(handle).loaded_tokens == 0
    assert not env.sent and calls == [256, 42]


def test_confirmed_first_read_reconfirms_extended_prefix_pin(env, monkeypatch):
    sequence = SequenceMeta(env.tokens, 4)
    env.cpu.insert(sequence, env.cpu.take(2), num_insert_blocks=2)
    handle = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=2))
    context = env.c.sessions[handle].context
    context.future.result(timeout=2)
    env.c.converge()
    assert env.planner.pinned_bytes == 2 * env.planner.block_bytes
    env.cpu.insert(sequence, env.cpu.take(2), num_insert_blocks=4)
    events = []
    lock, unlock = env.cpu.lock_node, env.cpu.unlock

    def record_lock(node):
        events.append("lock")
        return lock(node)

    def record_unlock(node):
        events.append("unlock")
        return unlock(node)

    monkeypatch.setattr(env.cpu, "lock_node", record_lock)
    monkeypatch.setattr(env.cpu, "unlock", record_unlock)
    env.c.tick()
    assert events[:2] == ["lock", "unlock"]
    assert env.planner.pinned_bytes == 4 * env.planner.block_bytes
    assert next(iter(env.sent[0]._op_map.values())).src_block_ids.tolist() == [4, 5]


def test_confirmed_swa_metadata_does_not_report_durable_checkpoint(swa_env):
    env = swa_env
    tokens = np.arange(1200, dtype=np.int64)
    sequence = SequenceMeta(tokens, 4)
    tail = str(sequence.block_hashes[-1])
    entered, proceed = threading.Event(), threading.Event()
    calls = []

    def query(keys):
        calls.append(len(keys))
        if len(calls) == 2:
            entered.set()
            assert proceed.wait(5)
        return [int(key.startswith("KV:") or key.split(":")[1] == tail) for key in keys]

    env.planner._bootstrap_query_client = NS(batch_exists_impl=query)
    handle = env.c.start(tokens, PrefetchOptions(
        bootstrap_query=True, swa_aware=True, chunk_max_blocks=2,
    ))
    context = env.c.sessions[handle].context
    try:
        assert entered.wait(2)
        env.c.tick()
        assert not env.sent and env.c.snapshot(handle).loaded_tokens == 0
        assert env.planner.pinned_bytes == 0
    finally:
        proceed.set()
        context.future.result(timeout=2)
    env.c.tick()
    assert len(env.sent) == 1 and env.c.snapshot(handle).loaded_tokens == 0
    env.c.stop(handle)
    finish_checkpoint(env, env.sent[0])
    env.c.tick()
    assert env.c.snapshot(handle).terminal and env.c.snapshot(handle).loaded_tokens == 0
    assert env.cpu.match(sequence).swa_hit_blocks == 0


def test_bootstrap_preadmission_queries_under_tree_lock_and_adopts_same_context(env):
    from unittest.mock import Mock

    sequence = SequenceMeta(env.tokens, 4)
    env.cpu.insert(sequence, env.cpu.take(2), num_insert_blocks=2)
    # Production pool keys are strings even when the input is a uint64 hash.
    env.engine.cache_engine.remote_cache_engine._build_pool_key = lambda h, kind: str(h)
    exists = Mock(side_effect=lambda keys: len(keys))
    env.planner._bootstrap_query_client = NS(batch_exists=exists)
    wake = threading.Event()
    env.engine._runtime = NS(wake=wake, changed=threading.Condition())
    options = PrefetchOptions(bootstrap_query=True, chunk_max_blocks=2)
    with env.engine.cache_engine._cache_tree_lock:
        context = env.planner.begin(env.tokens, None, 0, options)
        context.future.result(timeout=2)
    assert wake.wait(2) and context.query_start_block == 0
    assert exists.call_args.args[0] == [str(h) for h in sequence.block_hashes]
    handle = env.c.start(env.tokens, options, query_context=context)
    assert env.c.sessions[handle].context is context and context.adopted
    env.planner.cancel_unadopted(context)
    assert not context.cancel_query.is_set()
    env.c.tick()
    assert env.c.sessions[handle].start == 8 and exists.call_count == 1
    assert next(iter(env.sent[0]._op_map.values())).src_block_ids.tolist() == [2, 3]
    with pytest.raises(ValueError, match="identity"):
        env.c.start(env.tokens, options, query_context=context)


@pytest.mark.parametrize("mismatch", ["tokens", "namespace", "client", "options", "forged"])
def test_bootstrap_query_context_rejects_identity_mismatch(env, mismatch):
    from copy import copy
    from dataclasses import replace

    options = PrefetchOptions(bootstrap_query=True)
    env.planner._bootstrap_query_client = NS(batch_exists=lambda keys: len(keys))
    context = env.planner.begin(env.tokens, ["tenant"], 0, options)
    context.future.result(timeout=2)
    tokens, namespace, client, requested = env.tokens, ["tenant"], 0, options
    supplied = context
    if mismatch == "tokens":
        tokens = env.tokens.copy()
        tokens[-1] += 1
    elif mismatch == "namespace":
        namespace = ["other"]
    elif mismatch == "client":
        client = 1
    elif mismatch == "options":
        requested = replace(options, min_load_tokens=4)
    else:
        supplied = copy(context)
    try:
        with pytest.raises(ValueError, match="identity"):
            env.c.start(tokens, requested, namespace, client, query_context=supplied)
        assert not env.c.sessions and not env.sent and not context.adopted
        if mismatch == "forged":
            assert not context.cancel_query.is_set()
    finally:
        env.planner.cancel_unadopted(context)


def test_bootstrap_query_context_rebinds_canonical_prepared_observation(env):
    import pickle
    from flexkv.common.block import PreparedPrefix
    from unittest.mock import Mock

    original = PreparedPrefix(env.tokens, 4, ["tenant"])
    canonical = pickle.loads(pickle.dumps(original))
    options = PrefetchOptions(bootstrap_query=True)
    exists = Mock(side_effect=lambda keys: len(keys))
    env.planner._bootstrap_query_client = NS(batch_exists=exists)
    context = env.planner.begin(
        env.tokens[:16], ["tenant"], 0, options, prepared_prefix=original,
    )
    context.future.result(timeout=2)
    assert canonical.remote_observation(False) is None
    handle = env.c.start(
        env.tokens[:16], options, ["tenant"], 0,
        prepared_prefix=canonical, query_context=context,
    )
    assert env.c.sessions[handle].context is context and context.prepared_prefix is canonical
    assert canonical.remote_observation(False) == original.remote_observation(False)
    retry = env.planner.begin(
        env.tokens[:8], ["tenant"], 0, options, prepared_prefix=canonical,
    )
    try:
        assert retry.future.result(timeout=2)[1] == 2 and exists.call_count == 1
    finally:
        env.planner.release(retry)


@pytest.mark.parametrize("stop", ["cancel", "reset", "shutdown"])
def test_bootstrap_unadopted_query_is_bounded_cancelled_and_drained(env, monkeypatch, stop):
    from flexkv.prefetch.types import PrefetchSessionCapacityExhausted

    entered, proceed = threading.Event(), threading.Event()

    def query(keys):
        entered.set()
        assert proceed.wait(5)
        return len(keys)

    monkeypatch.setattr(env.planner, "_max_query_contexts", 1)
    env.planner._bootstrap_query_client = NS(batch_exists=query)
    options = PrefetchOptions(bootstrap_query=True)
    context = env.planner.begin(env.tokens, None, 0, options)
    try:
        assert entered.wait(2)
        with pytest.raises(PrefetchSessionCapacityExhausted):
            env.planner.begin(env.tokens, None, 0, options)
        with env.engine.cache_engine._cache_tree_lock:
            if stop == "cancel":
                env.planner.cancel_unadopted(context)
            else:
                env.c.stop_all(stop)
        assert context.cancel_query.is_set() and not env.c.drained
        assert not env.c.sessions and not env.sent and env.planner.pinned_bytes == 0
    finally:
        proceed.set()
        context.future.result(timeout=2)
        env.planner.cancel_unadopted(context)
    assert env.c.drained and not env.planner._contexts
    if stop == "cancel":
        retry = env.planner.begin(env.tokens, None, 0, options)
        retry.future.result(timeout=2)
        env.planner.cancel_unadopted(retry)
        assert not env.planner._contexts


def test_bootstrap_postsubmit_setup_failure_cancels_and_drains(env, monkeypatch):
    entered, proceed, forgotten = threading.Event(), threading.Event(), threading.Event()
    contexts = []
    query = env.planner._query
    forget = env.planner._forget_context

    def blocked_query(context):
        contexts.append(context)
        entered.set()
        assert proceed.wait(5)
        return query(context)

    def record_forget(context):
        forget(context)
        forgotten.set()

    monkeypatch.setattr(env.planner, "_query", blocked_query)
    monkeypatch.setattr(env.planner, "_forget_context", record_forget)
    env.planner._bootstrap_query_client = NS(batch_exists=lambda keys: len(keys))
    add_callback = Future.add_done_callback
    calls = []

    def fail_once(future, callback):
        calls.append(True)
        if len(calls) == 1:
            assert entered.wait(2)
            raise RuntimeError("callback setup failed")
        return add_callback(future, callback)

    monkeypatch.setattr(Future, "add_done_callback", fail_once)
    try:
        with pytest.raises(RuntimeError, match="failed"):
            env.planner.begin(env.tokens, None, 0, PrefetchOptions(bootstrap_query=True))
        context = contexts[0]
        assert context.cancel_query.is_set() and not env.c.drained
        assert not env.c.sessions and env.planner.pinned_bytes == 0
    finally:
        proceed.set()
        contexts[0].future.result(timeout=2)
    assert forgotten.wait(2) and env.c.drained and not env.planner._contexts


@pytest.mark.parametrize("stopped", [False, True])
def test_bootstrap_late_metadata_wake_ignores_only_stopping_socket(env, stopped):
    calls = []
    runtime = NS(stopping=stopped, changed=threading.Condition(), state_lock=threading.Lock())

    def close_during_wake():
        calls.append(True)
        runtime.stopping = True
        raise OSError("wake socket closed")

    runtime.wake = NS(set=close_during_wake)
    env.engine._runtime = runtime
    with runtime.state_lock:
        env.planner._wake_owner()
    assert len(calls) == (0 if stopped else 1)
    runtime.stopping = False
    runtime.wake = NS(set=lambda: (_ for _ in ()).throw(OSError("unexpected wake failure")))
    with pytest.raises(OSError, match="unexpected"):
        env.planner._wake_owner()
    runtime.stopping = True
