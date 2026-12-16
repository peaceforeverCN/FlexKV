"""Regression coverage for ports of FlexKV !24, !28 and !37."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import Mock
import ctypes
import mmap
import os
import pickle
import threading

import numpy as np
import pytest
import torch

from flexkv import c_ext
from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.common.type import PutTokenRange
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.kvtask import KVTaskEngine
from flexkv.kvmanager import KVManager
from flexkv.prefetch.runtime import TaskRuntime, on_runtime
from flexkv.server.client import KVDPClient
from flexkv.server.request import GetMatchRequest, Response
from flexkv.server.server import KVServer
from test_kvtask_lifecycle import _engine, _put, _tokens, TPB


@pytest.mark.parametrize("page", [1, 4, 64])
@pytest.mark.parametrize("kind", ["suffix", "sparse", "empty", "zero", "reverse", "numeric"])
def test_get_mask_range_matches_legacy(page, kind):
    cache = GlobalCacheEngine.__new__(GlobalCacheEngine)
    cache.tokens_per_block = page
    mask = np.zeros(4096, dtype=np.bool_)
    if kind == "suffix":
        mask[513:] = True
    elif kind == "sparse":
        mask[::97] = True
    elif kind == "empty":
        mask = mask[:0]
    elif kind == "reverse":
        mask[513:] = True
        mask = mask[::-1]
    elif kind == "numeric":
        mask = np.arange(19, dtype=np.int64)
    positions = np.where(mask)[0]
    expected = ((0, 0) if not positions.size else
                (int(positions[0]) // page, int(positions[-1]) // page + 1))
    assert cache._get_block_range(mask) == expected


@pytest.mark.parametrize("start,stop,size", [(0, 0, 0), (4, 8, 12), (12, 12, 12)])
def test_compact_range_pickle_and_mask(start, stop, size):
    result = pickle.loads(pickle.dumps(PutTokenRange(start, stop, size)))
    assert result.count == stop - start
    assert result.to_mask().sum() == result.count


@pytest.mark.parametrize("values", [(-1, 2, 3), (0, 4, 3), (2, 1, 3), (0, 1.5, 3)])
def test_compact_range_rejects_bad_bounds(values):
    with pytest.raises((ValueError, TypeError)):
        PutTokenRange(*values)


@pytest.mark.parametrize("tail", [0, 1, TPB - 1])
@pytest.mark.parametrize("compact", [False, True])
def test_put_compact_real_planner_default_mask(tail, compact):
    cache = _engine()
    tokens = np.concatenate((_tokens(812), np.arange(tail, dtype=np.int64)))
    slots = np.broadcast_to(np.int64(0), tokens.shape)
    graph, result, callback, op_callbacks, _ = cache.put(
        1, tokens, None, slots, dp_client_id=0, compact_result=compact, unbound_gpu_slots=compact)
    expected = np.zeros(tokens.size, dtype=np.bool_)
    expected[:4 * TPB] = True
    np.testing.assert_array_equal(result.to_mask() if compact else result, expected)
    for cb in op_callbacks.values():
        cb()
    callback()
    graph, duplicate, cb, op_callbacks, _ = cache.put(
        2, tokens, None, slots, dp_client_id=0, compact_result=compact, unbound_gpu_slots=compact)
    assert (duplicate.count if compact else int(duplicate.sum())) == 0
    for op_cb in op_callbacks.values():
        op_cb()
    cb()


@pytest.mark.parametrize("tail", [0, 1, TPB - 1])
def test_get_count_only_retains_real_swa_plan(tail):
    cache = _engine()
    tokens = _tokens(321)
    _put(cache, tokens)
    tokens = np.concatenate((tokens, np.arange(tail, dtype=np.int64)))
    mask = np.broadcast_to(np.bool_(True), tokens.shape)
    graph, result, callback, op_callbacks, _ = cache.get(
        2, tokens, mask, np.broadcast_to(np.int64(0), tokens.shape),
        dp_client_id=0, swa_aware=True, count_only=True, unbound_gpu_slots=True)
    assert result.count == 4 * TPB
    assert graph.num_ops > 0
    assert any(op.is_swa for op in graph._op_map.values())
    for cb in op_callbacks.values():
        cb()
    callback()


def test_get_count_only_zero_has_no_task_graph():
    cache = _engine()
    tokens = _tokens(421)
    graph, count, callback, op_callbacks, last = cache.get(
        2, tokens, np.ones(tokens.size, dtype=bool),
        np.broadcast_to(np.int64(0), tokens.shape), count_only=True,
        dp_client_id=0, unbound_gpu_slots=True)
    assert (graph, count, callback, op_callbacks, last) == (None, 0, None, {}, -1)


@pytest.mark.parametrize("empty", [False, True])
def test_connector_compact_binds_slots_even_zero_full_transfer(empty):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.model_config = NS(pp_size=1, nnodes=1)
    connector._sync_ctx = NS(is_cross_node_pp=False)
    connector._trim_swa_slot_mapping = lambda value: value
    batch = NS(
        positions=[0], prepared=[(torch.arange(8, dtype=torch.int64), None, 8)],
        matches=[(7, PutTokenRange(8 if empty else 4, 8, 8), True)],
        starts=[dict(rid="r", active=False)],
    )
    active, mappings, swa, positions, skipped = connector._prepare_store_launch(batch)
    assert active == [7] and not skipped and swa == [None] and positions == [0]
    assert mappings[0].tolist() == ([] if empty else [4, 5, 6, 7])
    assert batch.starts[0]["task_id"] == 7


class RuntimeEngine:
    def __init__(self):
        self.transfer_handles = []
        self._prefetch = NS(tick=lambda: 0, sessions={})
        self._runtime = TaskRuntime(self)
        self.value = 0

    def _update_tasks(self, timeout=0):
        pass

    def _reap_completed_tasks(self):
        pass

    def _next_runtime_wakeup(self, timeout):
        return timeout

    @on_runtime(inline=True)
    def increment(self):
        assert self._runtime.is_owner
        self.value += 1
        return self.value


def test_inline_on_caller_then_concurrent_serialized():
    engine = RuntimeEngine()
    assert engine.increment() == 1
    assert engine._runtime._inline_calls == 1
    engine._runtime.start()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: engine.increment(), range(200)))
        assert sorted(results) == list(range(2, 202))
        assert engine.value == 201
    finally:
        engine._runtime.stop()


def test_inline_submission_failure_latches_and_rejects_next():
    engine = RuntimeEngine()
    engine.transfer_handles = [NS(error=RuntimeError("DMA uncertain"))]
    with pytest.raises(RuntimeError, match="uncertain"):
        engine.increment()
    assert engine._runtime.error is not None and engine._runtime.stopping
    with pytest.raises(RuntimeError):
        engine.increment()


class Socket:
    def __init__(self, response=None):
        self.response = response
        self.sent = []

    def send_pyobj(self, value):
        self.sent.append(pickle.loads(pickle.dumps(value)))

    def recv_pyobj(self):
        return self.response


def test_dp_client_and_server_count_only_wire():
    sender = Socket()
    client = NS(dp_client_id=3, send_to_server=sender, _get_task_id=lambda: 8,
                recv_from_server=Socket(Response(dp_client_id=3, task_id=8, mask=12)))
    assert KVDPClient.get_match(client, np.arange(12), None, count_only=True) == (8, 12)
    request = sender.sent[0]
    assert isinstance(request, GetMatchRequest) and request.count_only
    outgoing = Socket()
    engine = NS(get_match=Mock(return_value=(8, 12)))
    server = NS(kv_task_engine=engine, client_manager=NS(get_zmq=lambda _: outgoing))
    KVServer._handle_get_match_request(server, request)
    assert engine.get_match.call_args.kwargs["count_only"] is True
    assert outgoing.sent[0].mask == 12


@pytest.mark.parametrize("prefetch", [False, True])
def test_kvmanager_server_control_count_flag(prefetch):
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = True
    from concurrent.futures import Future
    future = Future()
    future.set_result((7, 16, ()))
    manager.dp_client = NS(get_match=Mock(return_value=(7, 16)),
                           get_match_with_prefetch_async=Mock(return_value=future))
    if prefetch:
        KVManager.get_match_with_prefetch(manager, np.arange(16), "handle", count_only=True)
        call = manager.dp_client.get_match_with_prefetch_async
    else:
        KVManager.get_match(manager, np.arange(16), count_only=True)
        call = manager.dp_client.get_match
    assert call.call_args.kwargs["count_only"] is True


def test_native_idle_poll_observes_both_pipes():
    r0, w0 = os.pipe()
    r1, w1 = os.pipe()
    try:
        assert c_ext.poll_two_fds_idle(r0, r1)
        os.write(w1, b"x")
        assert not c_ext.poll_two_fds_idle(r0, r1)
        os.read(r1, 1)
        os.write(w0, b"x")
        assert not c_ext.poll_two_fds_idle(r0, r1)
    finally:
        for fd in (r0, w0, r1, w1):
            os.close(fd)


def test_native_ring_wrap_backpressure_and_stop():
    buffer = mmap.mmap(-1, c_ext.shm_ring_bytes())
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
    try:
        for seq in range(1, 2050):
            assert c_ext.shm_ring_publish(addr, 2, seq, seq, seq * 64, 1)
            assert c_ext.shm_ring_wait(addr, 1, seq, 1) == (seq, seq * 64)
        assert c_ext.shm_ring_state(addr) == (2049, False)
        c_ext.shm_ring_close(addr)
        with pytest.raises(RuntimeError, match="closed"):
            c_ext.shm_ring_publish(addr, 2, 2050, 0, 0, 1)
    finally:
        buffer.close()


def _gloo_ring_worker(rank, path, mode):
    import torch.distributed as dist
    from flexkv.integration.sglang.local_lookup import ShmLookupChannel
    from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel
    from datetime import timedelta
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank,
                            world_size=2, timeout=timedelta(seconds=20))
    channel = None
    try:
        channel = ShmLookupChannel(dist.group.WORLD)
        for i in range(1030):
            payload = {"task_id": i, "hit": i * 64}
            assert channel.exchange(payload if rank == 0 else None) == payload
        payload = {"task_id": 1030, "hit": 64, "settlement": ((0, 64),)}
        assert channel.exchange(payload if rank == 0 else None) == payload
        if mode == "fallback":
            dist.barrier()
            if rank == 1:
                c_ext.shm_ring_close(channel.addr)
            dist.barrier()
            assert channel.exchange({"task_id": 7, "hit": 64} if rank == 0 else None) is None
            assert channel.closed
        else:
            comm = FlexKVComm.__new__(FlexKVComm)
            comm._lookup_channel = channel
            comm._normalize_scatter_channel = lambda value: value
            comm._validate_scatter_payload = lambda *a, **kw: None
            payload = {"task_id": 7, "hit": 64}
            assert comm.scatter(payload if rank == 0 else {"task_id": -1, "hit": 0},
                channel=FlexKVScatterChannel.LOOKUP) == payload
    finally:
        if channel is not None:
            channel.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["success", "fallback"])
def test_multiprocess_gloo_shm_wrap_and_aligned_fallback(tmp_path, mode):
    torch.multiprocessing.spawn(_gloo_ring_worker,
        args=(str(tmp_path / mode), mode), nprocs=2, join=True)


def _comm_fallback_worker(rank, path, mode):
    import torch.distributed as dist
    from datetime import timedelta
    from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel
    from flexkv.integration.sglang import local_lookup
    os.environ["FLEXKV_LOCAL_LOOKUP_SHM"] = "1"
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank,
        world_size=2, timeout=timedelta(seconds=20))
    original_mmap = local_lookup.mmap.mmap
    comm = None
    try:
        if mode == "init_failure" and rank == 1:
            def fail_map(*args, **kwargs):
                raise OSError("injected mapping failure")
            local_lookup.mmap.mmap = fail_map
        info = NS(model_config=NS(pp_size=1, attn_tp_size=2, attn_cp_size=1),
                  pp_rank=0, attn_tp_rank=rank, attn_cp_rank=0, pp_size_per_node=1)
        comm = FlexKVComm(info, rank, attn_tp_group=dist.group.WORLD,
                         world_group=dist.group.WORLD)
        assert (comm._lookup_channel is None) == (mode == "init_failure")
        for i in range(4):
            payload = {"task_id": i, "hit": 64 * i}
            assert comm.scatter(payload if rank == 0 else {"task_id": -1, "hit": 0},
                channel=FlexKVScatterChannel.LOOKUP) == payload
        if mode == "runtime_failure":
            dist.barrier()
            if rank == 1:
                c_ext.shm_ring_close(comm._lookup_channel.addr)
            dist.barrier()
            for i in range(4, 8):
                payload = {"task_id": i, "hit": 64 * i}
                assert comm.scatter(payload if rank == 0 else {"task_id": -1, "hit": 0},
                    channel=FlexKVScatterChannel.LOOKUP) == payload
            assert comm._lookup_channel is None
        dist.barrier()
    finally:
        local_lookup.mmap.mmap = original_mmap
        if comm is not None and comm._lookup_channel is not None:
            comm._lookup_channel.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["init_failure", "runtime_failure"])
def test_real_comm_all_rank_gloo_fallback(tmp_path, mode):
    torch.multiprocessing.spawn(_comm_fallback_worker,
        args=(str(tmp_path / mode), mode), nprocs=2, join=True)


def test_batch_compact_wait_response_preserves_masks():
    from test_kvtask_lifecycle import _make_task
    task = _make_task(return_mask=[PutTokenRange(0, 4, 8), PutTokenRange(4, 8, 8)])
    task.shed_heavy_resources()
    result = task.response_mask()
    assert [mask.sum() for mask in result] == [4, 4]
    assert all(isinstance(mask, np.ndarray) for mask in result)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_full_only_compact_cuda_byte_exact(compact):
    from flexkv.common.config import CacheConfig, ModelConfig
    from flexkv.common.memory_handle import TensorSharedHandle
    from flexkv.common.transfer import DeviceType, WorkerKey
    from flexkv.storage.storage_engine import StorageEngine
    from flexkv.transfer.transfer_engine import TransferEngine
    from test_swa_control_plane_e2e import (
        make_gpu_pool, make_layout, seed_block, block_bytes, _run_graph,
        NUM_LAYERS, BYTES_PER_TOKEN_PER_LAYER, TOKENS_PER_BLOCK,
        NUM_BLOCKS_CPU, NUM_BLOCKS_GPU, DEVICE_ID,
    )
    torch.cuda.set_device(DEVICE_ID)
    model = ModelConfig(num_layers=NUM_LAYERS, num_kv_heads=1,
        head_size=BYTES_PER_TOKEN_PER_LAYER, kv_dim=1, dtype=torch.uint8,
        tp_size=1, pp_size=1, dp_size=1, cp_size=1)
    config = CacheConfig(tokens_per_block=TOKENS_PER_BLOCK, enable_cpu=True,
        enable_ssd=False, enable_remote=False, num_cpu_blocks=NUM_BLOCKS_CPU)
    config.enable_swa_transfer = False
    pool = make_gpu_pool(NUM_BLOCKS_GPU)
    seed_block(pool, 0, salt=0xC1)
    expected = block_bytes(pool, 0)
    storage = StorageEngine(model, config, num_layers_per_pp_stage=NUM_LAYERS)
    handles = [TensorSharedHandle(pool[layer].contiguous(), DEVICE_ID) for layer in range(NUM_LAYERS)]
    storage.register_gpu_blocks(handles, make_layout(NUM_BLOCKS_GPU), device_id=DEVICE_ID, dtype=torch.uint8)
    worker = TransferEngine(
        gpu_handles={WorkerKey(dp_client_id=0, pp_rank=0): [storage.get_storage_handle(DeviceType.GPU, device_id=DEVICE_ID)]},
        model_config=model, cache_config=config, cpu_handle=storage.get_storage_handle(DeviceType.CPU),
    )
    worker.start()
    try:
        engine = GlobalCacheEngine(config, model)
        tokens = np.arange(TOKENS_PER_BLOCK, dtype=np.int64)
        placeholder = np.broadcast_to(np.int64(0), tokens.shape)
        graph, result, callback, callbacks, end = engine.put(
            1, tokens, None, placeholder if compact else np.arange(TOKENS_PER_BLOCK),
            dp_client_id=0, compact_result=compact, unbound_gpu_slots=compact)
        assert (result.count if compact else result.sum()) == TOKENS_PER_BLOCK
        _run_graph(worker, engine, graph, callbacks, callback, [0], 0, {end})
        pool.zero_()
        torch.cuda.synchronize()
        graph, result, callback, callbacks, end = engine.get(
            2, tokens, None, placeholder if compact else np.arange(3 * TOKENS_PER_BLOCK, 4 * TOKENS_PER_BLOCK),
            dp_client_id=0, count_only=compact, unbound_gpu_slots=compact)
        assert (result.count if compact else result.sum()) == TOKENS_PER_BLOCK
        assert not any(op.is_swa for op in graph._op_map.values())
        _run_graph(worker, engine, graph, callbacks, callback, [3], 0, {end})
        assert block_bytes(pool, 3) == expected
    finally:
        worker.shutdown()


@pytest.mark.parametrize("masked", [False, True])
def test_count_only_preserves_default_mask_and_unbound_view(masked):
    from flexkv.common.transfer import TransferOpGraph
    from test_kvtask_lifecycle import _make_task
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.cache_config = NS(tokens_per_block=4)
    engine.tracer = Mock()
    engine._update_tasks = lambda timeout=0: None
    engine._inflight_prefetch_task = lambda *args: None
    tokens = np.arange(12, dtype=np.int64)
    mask = np.ones(12, dtype=bool) if masked else None
    captured = {}
    def create(**kwargs):
        captured.update(kwargs)
        engine.tasks[7] = _make_task(task_id=7, graph=TransferOpGraph(), return_mask=PutTokenRange(0, 8, 12))
    engine.tasks = {}
    engine.create_get_task = create
    engine._process_empty_graph = lambda task: None
    engine._gen_task_id = lambda: 7
    assert engine.get_match(tokens, token_mask=mask, count_only=True) == (7, 8)
    assert captured["token_mask"] is mask
    assert captured["slot_mapping"].strides == (0,)


def test_native_ring_detects_request_mismatch():
    buffer = mmap.mmap(-1, c_ext.shm_ring_bytes())
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
    try:
        c_ext.shm_ring_publish(addr, 2, 1, 8, 64, 1, 999)
        with pytest.raises(RuntimeError, match="check_tag"):
            c_ext.shm_ring_wait(addr, 1, 1, 1, 1000)
        assert c_ext.shm_ring_state(addr) == (1, True)
    finally:
        buffer.close()


@pytest.mark.parametrize("view", ["contiguous", "strided", "reverse"])
def test_long_prefix_compare_and_hash_view_pickle(view):
    from flexkv.common.block import PreparedPrefix, _same_token_prefix
    tokens = np.arange(8192, dtype=np.int64)
    if view == "strided":
        tokens = np.arange(16384, dtype=np.int64)[::2]
    elif view == "reverse":
        tokens = tokens[::-1]
    stored = tokens.copy()
    assert _same_token_prefix(stored, tokens, len(tokens))
    changed = tokens.copy()
    changed[-1] = -9
    assert not _same_token_prefix(stored, changed, len(tokens))
    prefix = PreparedPrefix(stored, 64, ["namespace"])
    assert prefix.covers(stored, 64, ["namespace"])
    assert not prefix.covers(stored, 64, ["other"])
    sequence = prefix.sequence()
    hashes = sequence.block_hashes_i64()
    assert hashes.data_ptr() == sequence.block_hashes.ctypes.data
    sliced = prefix.match(stored[:4096], 64, ["namespace"])
    assert sliced.block_hashes_i64().numel() == 64
    restored = pickle.loads(pickle.dumps(prefix))
    restored_sequence = restored.sequence()
    assert restored_sequence.block_hashes_i64().data_ptr() == restored_sequence.block_hashes.ctypes.data
    np.testing.assert_array_equal(restored_sequence.block_hashes, sequence.block_hashes)


def test_background_put_setup_prevalidates_and_hashes_once(monkeypatch):
    from concurrent.futures import Future
    from flexkv.common.block import PreparedPrefix
    from flexkv.server.control import ControlClient
    events = []
    token_ids = np.arange(8192, dtype=np.int64)
    future = Future()
    prepared = ControlClient._prepare_commands([(future, "_prepared_put_match_batch", dict(
        requests=[dict(token_ids=token_ids, namespace=["tenant"], compact_result=True)],
        tokens_per_block=64, validate_slots=lambda: events.append("validated"),
    ))])
    assert events == ["validated"] and not future.done()
    _, action, payload = prepared[0]
    assert action == "put_match_batch" and "validate_slots" not in payload
    request = pickle.loads(pickle.dumps(payload["requests"][0]))
    prefix = request["prepared_prefix"]
    assert prefix.sequence()._has_hashes
    assert prefix.covers(request["token_ids"], 64, ["tenant"])
    token_ids[:] = -2
    assert request["token_ids"][0] == 0
    cache = _engine()
    prefix = PreparedPrefix(_tokens(886), TPB)
    sequence = prefix.sequence()
    monkeypatch.setattr(sequence, "gen_hashes", lambda: None)
    graph, result, callback, callbacks, _ = cache.put(
        1, prefix.tokens, None, np.broadcast_to(np.int64(0), prefix.tokens.shape), 0,
        compact_result=True, unbound_gpu_slots=True, prepared_sequence=sequence)
    assert result.count == len(prefix.tokens)
    for cb in callbacks.values():
        cb()
    callback()


def test_background_put_validation_failure_never_reaches_wire():
    from concurrent.futures import Future
    from flexkv.server.control import ControlClient
    future = Future()
    def invalid():
        raise ValueError("bad GPU pages")
    prepared = ControlClient._prepare_commands([(future, "_prepared_put_match_batch", dict(
        requests=[dict(token_ids=np.arange(4))], tokens_per_block=4, validate_slots=invalid,
    ))])
    assert prepared == []
    with pytest.raises(ValueError, match="GPU pages"):
        future.result()


@pytest.mark.parametrize("bad", ["alignment", "gap", "duplicate", "negative"])
def test_store_real_page_validation_rejects_bad_layout(bad):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 4
    values = dict(alignment=[1, 2, 3, 4], gap=[0, 1, 2, 8],
                  duplicate=[0, 1, 2, 3, 0, 1, 2, 3], negative=[-4, -3, -2, -1])[bad]
    batch = NS(positions=[0], prepared=[(torch.tensor(values, dtype=torch.int64), None, len(values))])
    with pytest.raises(ValueError, match="GPU page"):
        connector._validate_store_snapshots(batch)


def test_store_admission_takes_owned_snapshots_and_namespace():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 4
    connector._sync_ctx = NS(needs_sync=False)
    connector._inflight_stores = {}
    connector._new_op_context = Mock()
    tokens, slots, namespace = np.arange(8), torch.arange(8), ["ns"]
    store = dict(rid="r", token_ids=tokens, kv_indices=slots, namespace=namespace)
    batch = connector._prepare_store_batch([store])
    tokens[:] = -8
    slots[:] = -8
    namespace[0] = "changed"
    assert batch.stores[0]["token_ids"].tolist() == list(range(8))
    assert batch.prepared[0][0].tolist() == list(range(8))
    assert batch.stores[0]["namespace"] == ["ns"]
    assert not batch.stores[0]["token_ids"].flags.writeable
    store.update(token_ids=np.arange(8), kv_indices=torch.arange(8), owned_cpu_snapshot=True)
    batch = connector._prepare_store_batch([store])
    assert batch.prepared[0][0].data_ptr() == store["kv_indices"].data_ptr()


def test_background_bootstrap_pauses_without_blocking_foreground():
    engine = RuntimeEngine()
    runtime = engine._runtime
    cleaned = []
    context = object()
    runtime.pause("test", timeout_s=0.4)
    receipt = runtime.submit_background_with_setup(
        lambda query_context: query_context,
        setup=lambda: context, cleanup=lambda value: cleaned.append(value),
    )
    runtime.start()
    try:
        assert runtime.call(lambda: "foreground") == "foreground"
        assert not receipt.done()
        runtime.resume("test")
        assert receipt.result(timeout=2) is context
        assert cleaned == [context]
        assert runtime._callers_waiting == 0
    finally:
        runtime.stop()


def test_background_bootstrap_full_inbox_does_not_start_setup():
    import queue
    engine = RuntimeEngine()
    runtime = engine._runtime
    runtime.background_commands = queue.Queue(maxsize=1)
    runtime.submit_background(lambda: None)
    setup = Mock()
    with pytest.raises(queue.Full):
        runtime.submit_background_with_setup(lambda: None, setup=setup, cleanup=lambda _: None)
    setup.assert_not_called()


def test_prefetch_commit_failure_is_latched_and_never_retried():
    from flexkv.prefetch.coordinator import PrefetchCoordinator
    from collections import OrderedDict
    coordinator = PrefetchCoordinator.__new__(PrefetchCoordinator)
    error = RuntimeError("publication uncertain")
    coordinator.backend = NS(commit=Mock(side_effect=error))
    chunk = NS(done=True, begin=0, end=4)
    session = NS(chunks=OrderedDict([(1, chunk)]), discard_result=False,
                 committed=0, context=NS(), error=None)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="uncertain"):
            coordinator._commit_ready(session)
    coordinator.backend.commit.assert_called_once()
    assert coordinator.fatal_error is error and len(session.chunks) == 1
