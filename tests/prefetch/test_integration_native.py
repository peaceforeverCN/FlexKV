"""Native imports, real task-engine dispatch, ZMQ control and rank agreement."""

from array import array
from concurrent.futures import Future, ThreadPoolExecutor
from collections import OrderedDict
from types import SimpleNamespace as NS
from unittest.mock import Mock
import threading
import time
import uuid

import numpy as np
import pytest
import torch

pytest.importorskip("flexkv.c_ext")
import zmq

from flexkv.common.config import ModelConfig, CacheConfig, SWAPoolConfig
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.kvtask import KVTaskEngine, KVTaskManager, TaskStatus
from flexkv.kvmanager import KVManager
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.runtime import TaskRuntime
from flexkv.prefetch.types import PrefetchOptions, PrefetchCapabilities
from flexkv.server.client import KVDPClient
from flexkv.server.server import KVServer
from flexkv.server.request import ControlRequest, WaitPPStageLoadRequest, WaitRequest
from test_coordinator import Backend, Clock


@pytest.mark.parametrize(
    "enabled,explicit,server_policy,expected",
    [
        (True, "wait_complete", "timeout", False),
        (True, None, "wait_complete", False),
        (True, "timeout", "wait_complete", True),
        (True, None, "timeout", True),
        (True, "best_effort", "wait_complete", True),
        (False, "timeout", "timeout", False),
    ],
)
def test_connector_routes_policy_before_runtime_creation(
    monkeypatch, enabled, explicit, server_policy, expected
):
    import flexkv.integration.sglang.connector as module

    cfg = CacheConfig(
        enable_chunked_prefetch=enabled,
        prefetch_options={"policy": explicit} if explicit is not None else {},
    )
    config = NS(
        cache_config=cfg,
        model_config=ModelConfig(),
        post_init_from_sglang_config=Mock(return_value=NS()),
    )
    monkeypatch.setattr(module.FlexKVConfig, "from_env", lambda: config)

    class ConfigResolved(Exception):
        pass

    # Stop before distributed/GPU setup; routing must already be finalized
    # before the downstream KVManager sees its cache configuration.
    monkeypatch.setattr(module.FlexKVComm, "__init__", Mock(side_effect=ConfigResolved))
    connector = FlexKVConnector.__new__(FlexKVConnector)
    with pytest.raises(ConfigResolved):
        connector.__init__(
            sgl_model_config=NS(),
            server_args=NS(hicache_storage_prefetch_policy=server_policy),
            page_size=64,
            kvcache=None,
            tp_rank=0,
            dp_rank=0,
            pp_rank=0,
            attn_cp_rank=0,
        )
    assert connector._chunked_prefetch is expected
    assert cfg.enable_chunked_prefetch is expected
    if enabled:
        assert cfg.prefetch_options["policy"] == (explicit or server_policy)


@pytest.mark.parametrize("dedup", [False, True])
def test_connector_keeps_snapshot_budget_when_resolving_indexer_group(monkeypatch, dedup):
    import flexkv.integration.sglang.connector as module

    monkeypatch.setenv("FLEXKV_DEDUP_INDEXER_GROUP", "1" if dedup else "0")
    cfg = CacheConfig(swa=SWAPoolConfig(enabled=True))
    config = NS(
        cache_config=cfg,
        model_config=ModelConfig(),
        post_init_from_sglang_config=Mock(return_value=NS()),
    )
    monkeypatch.setattr(module.FlexKVConfig, "from_env", lambda: config)
    monkeypatch.setattr(
        module, "FlexKVComm", lambda **kwargs: NS(all_reduce_min=lambda value: value)
    )
    kvcache = NS(
        kv_buffer=[torch.empty((8, 1, 4))],
        index_k_with_scale_buffer=[
            torch.empty((8, 4), dtype=torch.uint8),
            torch.empty((0, 4), dtype=torch.uint8),
            torch.empty((8, 4), dtype=torch.uint8),
        ],
        skip_topk_layers=[False, True, False],
        swa_kv_pool=NS(kv_buffer=[
            torch.empty((8, 4, 3), dtype=torch.float16),
            torch.empty((8, 4, 5), dtype=torch.uint8),
        ]),
    )

    class GeometryResolved(Exception):
        pass

    # Both geometries must survive constructor setup before capacity sizing
    # and KVManager creation; no GPU registration is needed for this check.
    def check_geometry(self, buffers, indexer_group):
        assert buffers[0] is kvcache.kv_buffer[0]
        assert indexer_group.layer_indices == ((0, 2) if dedup else (0, 1, 2))
        assert cfg.swa.snapshot_bytes == 44
        raise GeometryResolved

    monkeypatch.setattr(
        FlexKVConnector, "_apply_layer_groups_for_cache_sizing", check_geometry
    )
    with pytest.raises(GeometryResolved):
        FlexKVConnector(
            sgl_model_config=NS(), server_args=NS(), page_size=64, kvcache=kvcache,
            tp_rank=0, dp_rank=0, pp_rank=0, attn_cp_rank=0,
        )


@pytest.fixture
def engine():
    e = KVTaskEngine.__new__(KVTaskEngine)
    e.transfer_handles = []
    e.tasks = {}
    e._terminal_tasks = OrderedDict()
    e.graph_to_task = {}
    e._update_tasks = lambda timeout=0: None
    e._wait_impl = lambda *args, **kwargs: {}  # a legacy request remains running
    e._prefetch_options = PrefetchOptions()

    class PreparedBackend(Backend):
        def begin(self, tokens, namespace, client_id, options, *, prepared_prefix=None):
            context = type("Context", (), {})()
            context.tokens = tokens
            context.namespace = namespace
            context.client_id = client_id
            context.prepared_prefix = prepared_prefix
            return context

    e._prefetch = PrefetchCoordinator(PreparedBackend(), clock=Clock())
    e._runtime = TaskRuntime(e)
    e._runtime.start()
    yield e
    e._runtime.stop()
    e._runtime = None  # __del__ has no owned transfer process


def test_runtime_polls_running_store_tail_but_not_held_plan(engine):
    def check():
        engine.tasks[7] = NS(status=TaskStatus.RUNNING)
        engine.graph_to_task[107] = 7
        assert engine._next_runtime_wakeup(0.002) == 0.002
        engine.tasks[7].status = TaskStatus.UNREADY
        assert engine._next_runtime_wakeup(0.002) is None
        engine.tasks.clear()
        engine.graph_to_task.clear()

    engine._runtime.call(check)


@pytest.mark.parametrize("enable_at", [None, "before_start", "after_start"])
def test_nonprefetch_engine_runtime_is_explicit_and_shutdown_safe(monkeypatch, enable_at):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "10000")
    e = KVTaskEngine.__new__(KVTaskEngine)
    e._runtime = None
    e.transfer_handles = []
    e.tasks, e.graph_to_task, e._terminal_tasks = {}, {}, OrderedDict()
    e._update_tasks = lambda timeout=0: None
    pending = None
    try:
        if enable_at == "before_start":
            e.enable_background_runtime()
        assert e._next_runtime_wakeup(0.002) is None
        e.start()
        if enable_at == "after_start":
            assert e._runtime is None
            e.enable_background_runtime()
        if enable_at is not None:
            assert e._runtime is not None
            runtime = e._runtime
            e.enable_background_runtime()
            assert e._runtime is runtime
            runtime.pause((7, "reply"))
            pending = runtime.submit_background(lambda: 42)
            assert runtime.submit(lambda: 7).result(timeout=2) == 7
            e.shutdown()
            assert e._runtime is None and not runtime.thread.is_alive()
            with pytest.raises(RuntimeError, match="stopped"):
                pending.result(timeout=2)
        else:
            assert e._runtime is None
    finally:
        if e._runtime is not None:
            e._runtime.stop()
            e._runtime = None
        e.shutdown()


def test_background_runtime_enable_keeps_existing_chunked_owner(engine):
    runtime = engine._runtime
    handles = engine.transfer_handles
    engine.enable_background_runtime()
    assert engine._runtime is runtime and engine.transfer_handles is handles


def test_nonprefetch_wakeup_tracks_running_graphs_and_retained_results():
    e = KVTaskEngine.__new__(KVTaskEngine)
    e._runtime = None
    e.transfer_handles = []
    e.tasks = {7: NS(status=TaskStatus.RUNNING)}
    e.graph_to_task = {107: 7}
    e._terminal_tasks = OrderedDict()
    assert e._next_runtime_wakeup(0.002) == 0.002
    e.tasks[7].status = TaskStatus.UNREADY
    assert e._next_runtime_wakeup(0.002) is None
    e._terminal_tasks[8] = time.monotonic() - 1799.98
    assert 0 <= e._next_runtime_wakeup(0.002) <= 0.02


def test_retained_result_expires_without_foreground_polling(engine):
    def start():
        engine._prefetch = PrefetchCoordinator(
            Backend(target=0), result_ttl_s=0.03)
        return engine._prefetch.start([1], PrefetchOptions())

    handle = engine._runtime.call(start)
    with engine._runtime.changed:
        assert engine._runtime.changed.wait_for(
            lambda: handle in engine._prefetch.expired, timeout=2)
    assert len(engine._prefetch.backend.releases) == 1


def test_capability_gate_runs_before_any_resource_allocation(monkeypatch):
    init = Mock(side_effect=AssertionError("allocated before validating"))
    monkeypatch.setattr(KVTaskManager, "__init__", init)
    with pytest.raises(ValueError, match="Mooncake"):
        KVTaskEngine(ModelConfig(), CacheConfig(enable_chunked_prefetch=True))
    init.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("prefetch_max_sessions", 0),
        ("prefetch_max_pinned_bytes", -1),
        ("prefetch_result_ttl_s", float("nan")),
    ],
)
def test_invalid_runtime_limit_rejected_before_allocation(monkeypatch, field, value):
    init = Mock(side_effect=AssertionError("allocated before validating"))
    monkeypatch.setattr(KVTaskManager, "__init__", init)
    cfg = CacheConfig(
        enable_chunked_prefetch=True,
        enable_ssd=False,
        use_mooncake_store_backend=True,
        mooncake_store_config_path="unused.json",
    )
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match="limits"):
        KVTaskEngine(ModelConfig(), cfg)
    init.assert_not_called()


def test_real_zmq_control_is_independent_of_pending_legacy_wait(engine, tmp_path):
    from flexkv.cache.cache_engine import CacheEngineAccel, GlobalCacheEngine
    from flexkv.common.block import PreparedPrefix, SequenceMeta
    from flexkv.common.transfer import DeviceType
    from flexkv.server.request import CpuPrefixProbeSpec

    address = "ipc://" + str(tmp_path / "server")
    cpu = CacheEngineAccel(DeviceType.CPU, 16, 2, 0.1)
    probe_ids = np.arange(8, dtype=np.int64)
    cpu.insert(SequenceMeta(probe_ids, 2, ["probe"]), np.arange(4, dtype=np.int64))
    cache = GlobalCacheEngine.__new__(GlobalCacheEngine)
    cache._cache_tree_lock = threading.RLock()
    cache.index_accel, cache.tokens_per_block = True, 2
    cache.cache_config = CacheConfig(tokens_per_block=2)
    cache.cpu_cache_engine = cpu
    cache.swa_op_constructor = NS(enabled=False)
    engine.cache_engine, engine.cache_config = cache, cache.cache_config
    engine._runtime.call(lambda: setattr(engine._prefetch.backend, "target", 0))
    ready, stop = threading.Event(), threading.Event()
    errors = []
    legacy_responses = []
    server = KVServer.__new__(KVServer)
    server.kv_task_engine = engine
    server._prefetch_clients = {}
    server._pending_waits = []
    server.client_manager = NS(
        client_dict={0: None, 1: None},
        get_zmq=lambda cid: NS(send_pyobj=legacy_responses.append),
    )

    def serve():
        ctx = zmq.Context()
        server.context = ctx
        sock = ctx.socket(zmq.PULL)
        sock.bind(address)
        ready.set()
        try:
            while not stop.is_set():
                if sock.poll(2):
                    req = sock.recv_pyobj()
                    if isinstance(req, ControlRequest):
                        server._handle_control(req)
                    else:
                        server._handle_wait_request(req)
                server._drain_control_replies()
                server._drain_pending_waits()
        except BaseException as exc:
            errors.append(exc)
        finally:
            sock.close(0)
            ctx.term()

    worker = threading.Thread(target=serve)
    worker.start()
    assert ready.wait(2)
    client = KVDPClient.__new__(KVDPClient)
    client.server_recv_port, client.dp_client_id = address, 0
    other = KVDPClient.__new__(KVDPClient)
    other.server_recv_port, other.dp_client_id = address, 1
    ctx = zmq.Context()
    send = ctx.socket(zmq.PUSH)
    send.connect(address)
    try:
        send.send_pyobj(
            WaitRequest(dp_client_id=0, wait_task_ids=[99], wait_timeout=10)
        )
        before = time.monotonic()
        assert client.control("capabilities") == PrefetchCapabilities(
            partial_swa_checkpoints=True, admission_observation=True,
            storage_metrics_observation=True, partial_mamba_checkpoints=True,
            recs_target_cap=True, recs_owner_samples=True,
        )
        assert time.monotonic() - before < 2
        assert server._pending_waits and not legacy_responses
        manager = KVManager.__new__(KVManager)
        manager.server_client_mode, manager.dp_client = True, client
        assert manager.submit_cpu_prefix_probe([]).result() == ([], [])
        assert manager.supports_queued_cpu_prefix_probe
        prepared = PreparedPrefix(probe_ids, 2, ["probe"])
        assert manager.submit_cpu_prefix_probe([prepared]).result(timeout=2) == ([8], [None])
        hashes = prepared.sequence().block_hashes
        hits, probe_errors = manager.peek_cpu_prefix_batch([
            CpuPrefixProbeSpec(hashes, 0, 4, 2),
            CpuPrefixProbeSpec(hashes, True, 4, 2),
        ])
        assert hits == [8, None] and probe_errors[0] is None and probe_errors[1]
        assert cpu.match(SequenceMeta(probe_ids, 2, ["probe"])).num_matched_blocks == 4
        early = manager.prefetch_control_async(
            "start_report", token_ids=probe_ids, namespace=["probe"],
            prepared_prefix=prepared, options=PrefetchOptions(policy="best_effort"),
        ).result(timeout=2)
        assert early.state == "admitted" and early.handle is not None
        early_context = engine._runtime.call(
            lambda: engine._prefetch.sessions[early.handle].context
        )
        assert early_context.prepared_prefix is not prepared
        assert early_context.prepared_prefix.covers(probe_ids, 2, ["probe"])
        assert not early_context.prepared_prefix.tokens.flags.writeable
        client.control("release", handle=early.handle)
        early_context.prepared_prefix.record_remote_observation(False, (4, 0, 4, ()))
        retry = client.control(
            "start_report", token_ids=probe_ids[:4], namespace=["probe"],
            prepared_prefix=prepared, options=PrefetchOptions(policy="best_effort"),
        )
        retry_context = engine._runtime.call(
            lambda: engine._prefetch.sessions[retry.handle].context
        )
        assert retry_context.prepared_prefix is early_context.prepared_prefix
        assert retry_context.prepared_prefix.remote_observation(False) == (4, 0, 4, ())
        client.control("release", handle=retry.handle)
        with ThreadPoolExecutor(max_workers=8) as pool:
            caps = list(
                pool.map(lambda _: client.control("capabilities"), range(32))
            )
        assert all(c.protocol_version == 1 for c in caps)
        assert len(server._control_replies) == 2
        assert client._control_owner.thread.is_alive()
        assert client._probe_control_owner.thread.is_alive()
        assert client._control_owner is not client._probe_control_owner
        h = client.control(
            "start",
            token_ids=np.arange(32, dtype=np.int64),
            options=PrefetchOptions(policy="best_effort"),
        )
        with pytest.raises(RuntimeError, match="another client"):
            other.control("progress", handles=[h])
        snapshot = client.control("progress", handles=[h], demand_handles=[h])[
            h
        ]
        assert snapshot.stop_reason in ("demand", "complete")
        from flexkv.prefetch.types import PrefetchHandle

        stale = PrefetchHandle("stale-epoch", 999)
        for handles in ([h], [h, stale], [stale], []):
            snapshots, metrics = manager.prefetch_control_async(
                "progress", handles=handles, demand_handles=handles,
                include_storage_metrics=True,
            ).result(timeout=2)
            assert set(snapshots) == set(handles)
            assert "reserved_bytes" in metrics
            if h in snapshots:
                assert snapshots[h].storage_metrics is metrics
            if stale in snapshots:
                assert snapshots[stale].terminal and not snapshots[stale].lease_valid
        assert isinstance(manager.progress_prefetch([h]), dict)
        snapshots, metrics = manager.progress_prefetch([h], include_storage_metrics=True)
        assert snapshots[h].storage_metrics is metrics
        with pytest.raises(RuntimeError, match="another client"):
            other.control("progress", handles=[h], include_storage_metrics=True)
        client.control("release", handle=h)
        client.control("release", handle=h)

        # Exercise an actual cap over the production control client/socket, with
        # explicit ownership ticks so the mock backend cannot race the proposal.
        backend = engine._prefetch.backend
        tick = engine._prefetch.tick

        def hold_backend_reads():
            backend.target = 20
            backend.block_size = 4
            engine._prefetch.tick = lambda: 0

        engine._runtime.call(hold_backend_reads)
        h = client.control("start", token_ids=np.arange(20), options=PrefetchOptions())
        snapshots, metrics, stamp = client.control(
            "progress", handles=[h], cap_targets=[(h, 11)], include_storage_metrics=True,
            include_recs_owner_sample=True,
        )
        epoch, started, sequence, sampled = stamp
        assert epoch == h.epoch and 0 < started <= sampled <= time.monotonic_ns() and sequence == 1
        assert snapshots[h].storage_metrics is metrics
        _, idle_metrics, idle_stamp = client.control(
            "progress", handles=[], include_storage_metrics=True, include_recs_owner_sample=True,
        )
        assert idle_metrics == metrics and idle_stamp[:3] == (epoch, started, sequence + 1)
        assert idle_stamp[3] >= sampled
        with pytest.raises(RuntimeError, match="owner samples require a storage metrics report"):
            client.control("progress", handles=[], include_recs_owner_sample=True)
        assert snapshots[h].applied_target_cap == snapshots[h].planned_end_token == 8
        assert not snapshots[h].read_complete and snapshots[h].l3_loaded_spans == ()
        assert metrics["partial_fetch_saved_tokens"] == 12
        client.control("release", handle=h)
        expired = client.control("progress", handles=[h], cap_targets=[(h, 0)])[h]
        assert not expired.lease_valid and expired.applied_target_cap is None

        def restore_backend():
            backend.target = 0
            engine._prefetch.tick = tick

        engine._runtime.call(restore_backend)
        engine._runtime.call(lambda: setattr(engine._prefetch, "max_sessions", 1))
        admitted = client.control("start_report", token_ids=np.arange(32, dtype=np.int64))
        assert admitted.state == "admitted" and admitted.handle is not None
        rejected = client.control("start_report", token_ids=np.arange(32, dtype=np.int64))
        assert rejected.state == "capacity_rejected" and rejected.handle is None
        with pytest.raises(RuntimeError, match="another client"):
            other.control("release", handle=admitted.handle)
        gate, entered = threading.Event(), threading.Event()

        def hold_probe_owner():
            entered.set()
            assert gate.wait(5)

        blocked = engine._runtime.submit(hold_probe_owner)
        assert entered.wait(2)
        late_prefix = PreparedPrefix(probe_ids, 2, ["probe"])
        receipt = manager.submit_cpu_prefix_probe([late_prefix])
        late_release = client.control_async("release", handle=admitted.handle)
        try:
            local = queued_connector(manager)
            local.bind_tokenizer_prefix("late", late_prefix)
            local.release_tokenizer_prefix(late_prefix)
            assert local._prepared_prefix_for("late") is None
            assert not receipt.done() and not late_release.done()
            assert admitted.handle in engine._prefetch.sessions
            assert receipt.cancel() is False
        finally:
            gate.set()
        blocked.result(timeout=2)
        assert receipt.result(timeout=2) == ([8], [None])
        assert late_release.result(timeout=2) is None
        client.control("release", handle=admitted.handle)
        assert not legacy_responses
    finally:
        try:
            client.close_control()
        finally:
            try:
                other.close_control()
            finally:
                stop.set()
                worker.join(2)
                send.close(0)
                if worker.is_alive():
                    ctx.destroy(linger=0)
                else:
                    ctx.term()
                server.kv_task_engine = NS(shutdown=lambda: None)
    for peer in (client, other):
        for name in ("_control_owner", "_probe_control_owner"):
            owner = getattr(peer, name, None)
            assert owner is None or not owner.thread.is_alive()
    assert not server._control_replies
    assert not worker.is_alive() and not errors


def test_failed_runtime_cannot_starve_control_receiver(engine):
    server = KVServer.__new__(KVServer)
    replies = []
    server.kv_task_engine = NS(
        _runtime=NS(call=Mock(side_effect=RuntimeError("unhealthy"))),
        _wait_impl=Mock(),
        shutdown=lambda: None,
    )
    server._pending_waits = [(WaitRequest(0, [7], 10), time.monotonic() + 10, {})]
    server.client_manager = NS(
        client_dict={0: None}, get_zmq=lambda cid: NS(send_pyobj=replies.append)
    )
    server._drain_pending_waits()
    assert not server._pending_waits
    assert len(replies) == 1 and replies[0].error_msg == "unhealthy"


def test_pp_wait_runtime_error_has_no_terminal_proof(engine):
    server = KVServer.__new__(KVServer)
    server.kv_task_engine = NS(
        _runtime=NS(call=Mock(side_effect=RuntimeError())),
        _wait_impl=Mock(),
        shutdown=lambda: None,
    )
    tid = (1 << 29) + 99
    request = WaitPPStageLoadRequest(0, [tid], reply_addr="ipc:///test")
    server._pending_waits = [(request, time.monotonic() + 10, {})]
    server._send_wait_reply = Mock()

    server._drain_pending_waits()

    assert not server._pending_waits
    original, reply = server._send_wait_reply.call_args.args
    assert original is request
    assert reply.error_msg == "RuntimeError"
    assert reply.status is None


def test_pp_poll_reply_echoes_sequence_without_blocking_owner():
    import zmq
    from flexkv.common.request import KVResponseStatus
    from flexkv.server.request import WaitPPStageLoadRequest

    server = KVServer.__new__(KVServer)
    socket = Mock()
    server._get_pp_reply_zmq = Mock(return_value=socket)
    server.kv_task_engine = NS(_wait_impl=Mock(return_value={}), shutdown=lambda: None)
    server._pending_waits = []
    request = WaitPPStageLoadRequest(7, [107], wait_timeout=0, reply_addr="ipc:///poll", request_id=4)
    server._handle_wait_pp_stage_load_request(request)
    server._drain_pending_waits()
    reply = socket.send_pyobj.call_args.args[0]
    assert reply.dp_client_id == 7 and reply.request_id == 4
    assert reply.status[107].status == KVResponseStatus.TIMEOUT
    assert socket.send_pyobj.call_args.kwargs == {"flags": zmq.NOBLOCK}
    assert not server._pending_waits

    socket.send_pyobj.side_effect = zmq.Again()
    server._handle_wait_pp_stage_load_request(request)
    server._drain_pending_waits()
    assert not server._pending_waits


def test_running_legacy_cancel_retains_callbacks_until_terminal(engine):
    from flexkv.kvtask import TaskStatus
    from flexkv.common.transfer import CompletedOp
    from test_kvtask_lifecycle import _make_task, _FakeGraph

    callback = Mock()
    task = _make_task(
        task_id=7, graph=_FakeGraph(107), status=TaskStatus.RUNNING, callback=callback
    )
    engine._runtime.call(lambda: engine.tasks.update({7: task}))
    engine._runtime.call(lambda: engine.graph_to_task.update({107: 7}))
    engine.cancel_tasks([7])
    assert engine._runtime.call(lambda: engine.tasks[7]) is task
    assert task.request_returned and task.status == TaskStatus.RUNNING
    callback.assert_not_called()
    engine._get_completed_ops = lambda timeout: [CompletedOp.completed_graph(107)]
    engine._runtime.call(KVTaskManager._update_tasks, engine, 0)
    callback.assert_not_called()
    callback.abort.assert_called_once_with()
    assert 7 not in engine.tasks and 107 not in engine.graph_to_task


def test_terminal_legacy_reaper_preserves_active_ownership(engine):
    from collections import OrderedDict
    from flexkv.kvtask import TaskStatus
    from test_kvtask_lifecycle import _make_task, _FakeGraph

    def install():
        engine.tasks = {
            1: _make_task(
                task_id=1, graph=_FakeGraph(101), status=TaskStatus.COMPLETED
            ),
            2: _make_task(task_id=2, graph=_FakeGraph(102), status=TaskStatus.RUNNING),
        }
        engine.graph_to_task = {102: 2}
        engine._terminal_tasks = OrderedDict({1: time.monotonic() - 2000})
        engine._reap_completed_tasks()
        return set(engine.tasks)

    assert engine._runtime.call(install) == {2}


def test_existing_positional_cache_config_is_preserved():
    from flexkv.common.config import UserConfig

    assert CacheConfig(32).tokens_per_block == 32
    assert UserConfig(8).cpu_cache_gb == 8


def test_user_configuration_propagates_prefetch_limits(monkeypatch):
    from flexkv.common.config import (
        load_user_config_from_env,
        update_default_config_from_user_config,
        RankInfo,
    )

    monkeypatch.setenv("FLEXKV_ENABLE_CHUNKED_PREFETCH", "1")
    monkeypatch.setenv(
        "FLEXKV_PREFETCH_OPTIONS", '{"policy":"timeout","timeout_budget_s":0.02}'
    )
    monkeypatch.setenv("FLEXKV_PREFETCH_MAX_SESSIONS", "17")
    user = load_user_config_from_env()
    cfg = CacheConfig()
    update_default_config_from_user_config(RankInfo(ModelConfig()), cfg, user)
    assert cfg.enable_chunked_prefetch and cfg.prefetch_max_sessions == 17
    assert cfg.prefetch_options["policy"] == "timeout"


@pytest.mark.parametrize("namespace", [None, ["tenant-a"], ["tenant-b", "adapter"]])
def test_connector_forwards_namespace_to_chunked_session(namespace):
    c = FlexKVConnector.__new__(FlexKVConnector)
    c.page_size = 2
    c._prefetch_enabled = c._chunked_prefetch = True
    c._chunked_prefetch_options = PrefetchOptions(policy="best_effort")
    c._prefetch_sessions, c._prefetch_result_sessions = {}, {}
    c._prefetch_loaded_tokens, c._prefetch_loaded_spans = {}, {}
    c._swa_kv_pool = None
    c.kv_manager = Mock()
    c.kv_manager.prefetch_control_async.return_value = Future()
    c._sync_ctx = NS(is_sync_leader=True, needs_sync=False)
    assert c.supports_cache_namespace is True
    assert c.prefetch_async("r", array("q", [1, 2, 3, 4]), namespace=namespace, candidate_start_token=2) == 0
    call = c.kv_manager.prefetch_control_async.call_args
    assert call.args == ("start",)
    assert call.kwargs["token_ids"].tolist() == [1, 2, 3, 4]
    assert call.kwargs["options"].candidate_start_token == 2
    assert call.kwargs["namespace"] == namespace


def queued_connector(manager):
    c = FlexKVConnector.__new__(FlexKVConnector)
    c.page_size = 2
    c._prefetch_enabled = c._chunked_prefetch = c._queued_prefetch = True
    c._chunked_prefetch_options = PrefetchOptions(policy="timeout")
    c._prefetch_sessions, c._prefetch_result_sessions = {}, {}
    c._prepared_lookups = {}
    c._prefetch_loaded_tokens, c._prefetch_loaded_spans = {}, {}
    c._pending_lookups, c._pending_lookup_contexts = {}, {}
    c._swa_kv_pool = None
    c._sync_ctx = NS(is_sync_leader=True, needs_sync=False)
    c.kv_manager = manager
    return c


def native_manager(engine):
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = False
    manager.dp_client_id = 0
    manager.kv_task_engine = engine
    return manager


def test_pending_native_admission_is_not_miss_and_late_cancel_releases(engine):
    engine._runtime.call(lambda: setattr(engine._prefetch.backend, "target", 0))
    gate, entered = threading.Event(), threading.Event()

    def hold_owner():
        entered.set()
        assert gate.wait(3)

    blocked = engine._runtime.submit(hold_owner)
    assert entered.wait(2)
    c = queued_connector(native_manager(engine))
    try:
        assert c.prefetch_async("old", np.arange(4), namespace=["a"]) >= 0
        assert c.check_prefetch_progress("old") is False
        c.cancel_prefetch("old")
        # Reusing the request ID must not publish the old admission's result.
        assert c.prefetch_async("old", np.arange(8), namespace=["b"]) >= 0
        assert c.check_prefetch_progress("old") is False
        c.cancel_prefetch("old")
    finally:
        gate.set()
    blocked.result(timeout=2)
    c._drain_queued_prefetch()
    assert c._prefetch_sessions == {}
    assert not engine._runtime.call(lambda: bool(engine._prefetch.sessions))
    assert len(engine._prefetch.backend.releases) == 2


def test_progress_batches_admitted_requests_and_preserves_loaded_spans(engine):
    from test_coordinator import finish

    c = queued_connector(native_manager(engine))
    c._storage_metrics_observation = c.kv_manager.prefetch_capabilities().storage_metrics_observation
    matches = [Future(), Future()]
    c.kv_manager.get_match_async = Mock(side_effect=matches)
    c.prefetch_async("a", np.arange(32), namespace=["a"])
    c.prefetch_async("b", np.arange(32), namespace=["b"])
    admissions = [entry["admission"] for entry in c._prefetch_sessions.values()]
    handles = [future.result(timeout=2) for future in admissions]
    # Complete actual coordinator chunks rather than manufacture snapshots.
    def complete():
        engine._prefetch.tick()
        for chunk in list(engine._prefetch.backend.sent):
            finish(engine._prefetch, chunk)
        engine._prefetch.tick()

    engine._runtime.call(complete)
    assert c.check_prefetch_progress("a") is False
    future, entries = c._prefetch_progress_batch
    assert {entry["handle"] for entry in entries} == set(handles)
    snapshots, metrics = future.result(timeout=2)
    assert all(snapshot.storage_metrics is metrics for snapshot in snapshots.values())
    with pytest.raises(TypeError, match="read-only"):
        metrics["reserved_bytes"] = 12345
    assert c.kv_manager.progress_prefetch([], include_storage_metrics=True)[1] is metrics
    assert c.check_prefetch_progress("a") is True
    assert c.check_prefetch_progress("b") is True
    assert c.get_recs_metrics() == metrics
    assert isinstance(c.kv_manager.progress_prefetch([]), dict)
    assert c.kv_manager.progress_prefetch([], include_storage_metrics=True)[0] == {}
    assert c.kv_manager.get_match_async.call_count == 2
    for match in matches:
        match.set_result((-1, np.zeros(32, dtype=np.bool_)))
    assert c.pop_prefetch_loaded_span("a") == (20, 0)
    assert c.pop_prefetch_loaded_span("b") == (20, 0)
    c._release_prefetch_result("a")
    c._release_prefetch_result("b")
    c._drain_queued_prefetch()
    assert not engine._prefetch.backend.allocations
    assert len(engine._prefetch.backend.releases) == 2


def test_release_and_reset_drain_retains_allocations_until_completion(engine):
    from test_coordinator import finish

    c = queued_connector(native_manager(engine))
    c.prefetch_async("a", np.arange(32))
    handle = c._prefetch_sessions["a"]["admission"].result(timeout=2)
    engine._runtime.call(engine._prefetch.tick)
    c.cancel_prefetch("a")
    for future in c._prefetch_retirements:
        future.result(timeout=2)
    assert engine._runtime.call(lambda: bool(engine._prefetch.backend.allocations))
    with ThreadPoolExecutor(max_workers=1) as pool:
        drain = pool.submit(c._drain_queued_prefetch)
        assert not drain.done()
        def complete():
            for chunk in list(engine._prefetch.backend.sent):
                finish(engine._prefetch, chunk)
            engine._prefetch.tick()
        engine._runtime.call(complete)
        drain.result(timeout=2)
    assert not engine._prefetch.backend.allocations
    assert engine._runtime.call(lambda: engine._prefetch.snapshot(handle).terminal)
    assert len(engine._prefetch.backend.releases) == 1


def test_delayed_ipc_admission_batches_queue_and_releases_cancelled_late_sessions(engine, tmp_path):
    engine._runtime.call(lambda: setattr(engine._prefetch.backend, "target", 0))
    address = "ipc://" + str(tmp_path / "delayed-control")
    ready, entered, gate, stop = (threading.Event() for _ in range(4))
    errors, batch_sizes, endpoints = [], [], set()
    server = KVServer.__new__(KVServer)
    server.kv_task_engine = engine
    server._prefetch_clients = {}
    server.client_manager = NS(client_dict={0: None})

    def serve():
        context = zmq.Context()
        server.context = context
        recv = context.socket(zmq.PULL)
        recv.bind(address)
        ready.set()
        try:
            while not stop.is_set():
                if not recv.poll(2):
                    continue
                req = recv.recv_pyobj()
                endpoints.add(req.reply_port)
                batch_sizes.append(len(req.payload["calls"]))
                if not entered.is_set():
                    entered.set()
                    assert gate.wait(3)
                server._handle_control(req)
        except BaseException as exc:
            errors.append(exc)
        finally:
            for reply in getattr(server, "_control_replies", {}).values():
                reply.close(0)
            recv.close(0)
            context.term()

    server_thread = threading.Thread(target=serve)
    server_thread.start()
    assert ready.wait(2)
    client = KVDPClient.__new__(KVDPClient)
    client.server_recv_port, client.dp_client_id = address, 0
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode, manager.dp_client = True, client
    c = queued_connector(manager)
    try:
        # The server cannot reply until gate opens. These scheduler operations
        # must return while admission is still blocked.
        assert c.prefetch_async("a", np.arange(8), namespace=["a"]) == 0
        assert entered.wait(2)
        assert c.check_prefetch_progress("a") is False
        c.cancel_prefetch("a")
        for rid in ("b", "c", "d"):
            assert c.prefetch_async(rid, np.arange(8), namespace=[rid]) >= 0
            assert c.check_prefetch_progress(rid) is False
            c.cancel_prefetch(rid)
        gate.set()
        c._drain_queued_prefetch()
        assert not engine._runtime.call(lambda: bool(engine._prefetch.sessions))
        assert len(engine._prefetch.backend.releases) == 4
        assert len(endpoints) == 1
        assert max(batch_sizes) >= 3
    finally:
        gate.set()
        client.close_control()
        stop.set()
        server_thread.join(2)
    assert not server_thread.is_alive() and not errors
    assert not client._control_owner.thread.is_alive()
    server.kv_task_engine = NS(shutdown=lambda: None)


def test_native_async_store_reserves_only_on_existing_task_runtime(engine):
    manager = native_manager(engine)
    manager.dp_client_id = 3
    gate, entered = threading.Event(), threading.Event()
    observed = []

    def hold_owner():
        entered.set()
        assert gate.wait(3)

    def reserve(requests, dp_client_id):
        assert engine._runtime.is_owner
        observed.append((requests, dp_client_id))
        return [(17, np.ones(4, dtype=bool), True)]

    engine.put_match_batch = reserve
    blocked = engine._runtime.submit(hold_owner)
    assert entered.wait(2)
    try:
        future = manager.put_match_batch_async([
            dict(token_ids=torch.arange(4), namespace=["tenant"]),
        ])
        assert not future.done()
        assert not observed
    finally:
        gate.set()
    blocked.result(timeout=2)
    assert future.result(timeout=2)[0][0] == 17
    requests, client_id = observed[0]
    assert client_id == 3
    assert isinstance(requests[0]["token_ids"], np.ndarray)
    assert requests[0]["namespace"] == ["tenant"]


def test_legacy_native_store_future_preserves_scheduler_thread_ownership():
    owner = threading.get_ident()

    def reserve(requests, dp_client_id):
        assert threading.get_ident() == owner
        assert dp_client_id == 4 and requests[0]["namespace"] == ["tenant"]
        return [(17, np.ones(4, dtype=bool), True)]

    manager = native_manager(NS(_runtime=None, put_match_batch=reserve))
    manager.dp_client_id = 4
    future = manager.put_match_batch_async([
        dict(token_ids=np.arange(4), namespace=["tenant"]),
    ])
    assert future.done() and future.result()[0][0] == 17


def test_delayed_store_rpc_shares_control_owner_and_close_cancels_late_reservations(tmp_path):
    from flexkv.common.request import KVResponse, KVResponseStatus, StoreReservationError

    address = "ipc://" + str(tmp_path / "store-control")
    ready, entered, gate, stop = (threading.Event() for _ in range(4))
    errors, endpoints, batches, cancelled = [], set(), [], []
    tasks = {}
    server = KVServer.__new__(KVServer)
    server._prefetch_clients = {}
    server.client_manager = NS(client_dict={0: None})

    def reserve(requests, dp_client_id):
        assert threading.get_ident() == server_thread.ident
        assert dp_client_id == 0
        if any(request["namespace"] == ["fail"] for request in requests):
            raise RuntimeError("queued store match failed")
        results = []
        for request in requests:
            tid = request["task_id"]
            tasks[tid] = request
            if request["namespace"] == ["cleanup"]:
                raise StoreReservationError("rollback incomplete", [tid])
            results.append((tid, np.ones(len(request["token_ids"]), dtype=bool), True))
        return results

    def cancel(task_ids):
        cancelled.extend(task_ids)
        for tid in task_ids:
            tasks.pop(tid, None)

    server.kv_task_engine = NS(
        _runtime=None, tasks=tasks, put_match_batch=reserve,
        cancel_tasks=cancel, try_wait=lambda task_ids: {},
        wait=lambda task_ids, **kwargs: {
            tid: KVResponse(KVResponseStatus.NOTFOUND, tid, None) for tid in task_ids
        },
        shutdown=lambda: None,
    )

    def serve():
        context = zmq.Context()
        server.context = context
        recv = context.socket(zmq.PULL)
        recv.bind(address)
        ready.set()
        try:
            while not stop.is_set():
                if not recv.poll(2):
                    continue
                request = recv.recv_pyobj()
                endpoints.add(request.reply_port)
                batches.append(len(request.payload["calls"]))
                if not entered.is_set():
                    entered.set()
                    assert gate.wait(3)
                server._handle_control(request)
        except BaseException as exc:
            errors.append(exc)
        finally:
            for reply in getattr(server, "_control_replies", {}).values():
                reply.close(0)
            recv.close(0)
            context.term()

    server_thread = threading.Thread(target=serve)
    server_thread.start()
    assert ready.wait(2)
    client = KVDPClient.__new__(KVDPClient)
    client.server_recv_port, client.dp_client_id = address, 0
    client._task_id_lock = threading.Lock()
    client._task_id_counter, client._task_id_range = 0, (0, 10000000)
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode, manager.dp_client = True, client
    request = dict(token_ids=np.arange(4, dtype=np.int64), namespace=["tenant"])
    try:
        first = manager.put_match_batch_async([request, request])
        assert entered.wait(2)
        assert not first.done() and not tasks
        failed = manager.put_match_batch_async([dict(request, namespace=["fail"])])
        cleanup = manager.put_match_batch_async([dict(request, namespace=["cleanup"])])
        later = manager.put_match_batch_async([request])
        assert not failed.done() and not later.done()
        owner = client._control_owner
        gate.set()
        first_matches = first.result(timeout=2)
        with pytest.raises(RuntimeError, match="queued store match failed"):
            failed.result(timeout=2)
        with pytest.raises(StoreReservationError, match="rollback incomplete") as error:
            cleanup.result(timeout=2)
        later_matches = later.result(timeout=2)
        task_ids = [match[0] for match in first_matches + later_matches]
        task_ids.extend(error.value.task_ids)
        assert set(tasks) == set(task_ids)
        assert client._control_owner is owner
        client.close_control()
        assert set(cancelled) == set(task_ids)
        assert not tasks and not server._control_store_tasks
        assert len(endpoints) == 1 and max(batches) >= 2
        assert not owner.thread.is_alive()
    finally:
        gate.set()
        client.close_control()
        stop.set()
        server_thread.join(2)
    assert not server_thread.is_alive() and not errors


def test_control_transport_failure_completes_current_and_queued_store_futures(monkeypatch):
    from flexkv.server import control

    entered, gate = threading.Event(), threading.Event()
    context, send, reply = Mock(), Mock(), Mock()

    def receive():
        entered.set()
        assert gate.wait(3)
        return NS(request_id=-1, result=[], error=None)

    reply.recv_pyobj.side_effect = receive
    monkeypatch.setattr(control.zmq, "Context", lambda: context)
    monkeypatch.setattr(
        control, "get_zmq_socket",
        lambda context, kind, port, bind: reply if bind else send,
    )
    owner = control.ControlClient("unused", 0)
    try:
        first = owner.submit("put_match_batch", requests=[])
        assert entered.wait(2)
        second = owner.submit("put_match_batch", requests=[])
        third = owner.submit("put_match_batch", requests=[])
        assert not first.done() and not second.done() and not third.done()
        gate.set()
        for future in (first, second, third):
            with pytest.raises(control.ControlTransportError, match="sequence mismatch") as error:
                future.result(timeout=2)
            assert error.value.retain_slots
        with pytest.raises(control.ControlTransportError, match="sequence mismatch"):
            owner.close()
    finally:
        gate.set()
        owner.thread.join(2)
    assert not owner.thread.is_alive()
    send.close.assert_called_once_with(linger=0)
    reply.close.assert_called_once_with(linger=0)
    context.term.assert_called_once_with()


@pytest.mark.parametrize("partial_tail", [0, 3])
def test_async_get_holds_real_swa_plan_until_callback_cancel(engine, partial_tail):
    from flexkv.common.block import SequenceMeta
    from test_kvtask_lifecycle import _engine, _put, _tokens, TPB

    tokens = _tokens(31)
    query_tokens = np.concatenate((tokens, np.arange(partial_tail, dtype=np.int64)))
    query_tokens.setflags(write=False)
    query_mask = np.ones(query_tokens.size, dtype=np.bool_)
    query_mask.setflags(write=False)
    engine.cache_engine = _engine()
    engine.cache_config = CacheConfig(tokens_per_block=TPB)
    engine.task_id_lock = threading.Lock()
    engine.task_id_counter = 100
    engine.tracer = NS(trace_request=lambda **kwargs: None)
    engine._runtime.call(_put, engine.cache_engine, tokens)
    manager = native_manager(engine)
    manager.dp_client_id = 0
    entered, gate = threading.Event(), threading.Event()

    def hold_owner():
        entered.set()
        assert gate.wait(3)

    blocked = engine._runtime.submit(hold_owner)
    assert entered.wait(2)
    try:
        future = manager.get_match_async(
            query_tokens, token_mask=query_mask, cpu_only=True, swa_aware=True,
        )
        assert not future.done()
    finally:
        gate.set()
    blocked.result(timeout=2)
    task_id, mask = future.result(timeout=2)
    np.testing.assert_array_equal(
        mask, np.arange(query_tokens.size) < tokens.size,
    )
    assert query_mask.all()

    def pinned():
        seq = SequenceMeta(tokens, TPB)
        seq.gen_hashes()
        node = engine.cache_engine.cpu_cache_engine.match(seq).last_swa_node
        return node.swa_lock_ref

    assert engine._runtime.call(pinned) > 0
    assert engine._runtime.call(lambda: engine.tasks[task_id].status) == TaskStatus.UNREADY
    plan = engine._runtime.call(lambda: engine.tasks[task_id].callback)

    def fail_abort():
        raise RuntimeError("plan abort rejected")

    engine._runtime.call(
        lambda: setattr(engine.tasks[task_id], "callback", NS(abort=fail_abort))
    )
    with pytest.raises(RuntimeError, match="plan abort rejected"):
        manager.cancel_async(task_id).result(timeout=2)
    assert engine._runtime.call(pinned) > 0
    assert engine._runtime.call(lambda: engine.tasks[task_id].status) == TaskStatus.UNREADY
    engine._runtime.call(lambda: setattr(engine.tasks[task_id], "callback", plan))
    # A completion callback runs on TaskRuntime itself. It must enqueue rather
    # than wait on that same thread, while the GET pin survives until cleanup.
    cancellation = Future()
    entered.clear()
    gate.clear()
    blocked = engine._runtime.submit(hold_owner)
    assert entered.wait(2)
    trigger = engine._runtime.submit(lambda: task_id)

    def retire(completed):
        assert engine._runtime.is_owner
        assert pinned() > 0
        cancellation.set_result(manager.cancel_async(completed.result()))

    trigger.add_done_callback(retire)
    gate.set()
    blocked.result(timeout=2)
    cancellation.result(timeout=2).result(timeout=2)
    assert engine._runtime.call(pinned) == 0
    assert engine._runtime.call(lambda: task_id not in engine.tasks)


def test_async_get_and_cancel_failures_remain_future_errors(engine):
    manager = native_manager(engine)
    manager.dp_client_id = 3
    observed = []

    def fail_match(**kwargs):
        assert engine._runtime.is_owner
        observed.append(kwargs)
        raise ValueError("reservation rejected")

    def fail_cancel(task_ids):
        assert engine._runtime.is_owner
        assert task_ids == [17]
        raise RuntimeError("cleanup rejected")

    engine.get_match = fail_match
    engine.cancel_tasks = fail_cancel
    with pytest.raises(ValueError, match="reservation rejected"):
        manager.get_match_async(
            torch.arange(4), torch.tensor([False, False, True, True]),
            cpu_only=True, swa_aware=True, namespace=["tenant", "adapter"],
        ).result(timeout=2)
    kwargs = observed[0]
    assert kwargs["dp_client_id"] == 3
    assert kwargs["cpu_only"] and kwargs["swa_aware"]
    assert kwargs["namespace"] == ["tenant", "adapter"]
    np.testing.assert_array_equal(kwargs["token_ids"], np.arange(4))
    np.testing.assert_array_equal(kwargs["token_mask"], [False, False, True, True])
    with pytest.raises(RuntimeError, match="cleanup rejected"):
        manager.cancel_async(17).result(timeout=2)
    engine._runtime.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        manager.get_match_async(np.arange(4)).result(timeout=2)
    with pytest.raises(RuntimeError, match="stopped"):
        manager.cancel_async(17).result(timeout=2)


def test_legacy_native_get_and_cancel_futures_preserve_owner():
    owner = threading.get_ident()
    calls = []

    def match(**kwargs):
        assert threading.get_ident() == owner
        assert kwargs["dp_client_id"] == 4
        calls.append("get")
        return 17, np.ones(4, dtype=bool)

    def cancel(task_ids):
        assert threading.get_ident() == owner
        assert task_ids == [17]
        calls.append("cancel")

    manager = native_manager(NS(_runtime=None, get_match=match, cancel_tasks=cancel))
    manager.dp_client_id = 4
    future = manager.get_match_async(np.arange(4))
    assert future.done() and future.result()[0] == 17
    cleanup = manager.cancel_async(17)
    assert cleanup.done() and cleanup.result() is None
    assert calls == ["get", "cancel"]


def test_delayed_get_rpc_callback_cancel_errors_and_close_ownership(tmp_path):
    from flexkv.common.request import KVResponse, KVResponseStatus

    address = "ipc://" + str(tmp_path / "get-control")
    ready, entered, gate, stop = (threading.Event() for _ in range(4))
    errors, tasks, cancelled = [], {}, []
    fail_cancel = set()
    server = KVServer.__new__(KVServer)
    server._prefetch_clients = {}
    server.client_manager = NS(client_dict={0: None, 1: None})

    def match(**kwargs):
        assert threading.get_ident() == server_thread.ident
        assert kwargs["dp_client_id"] == 0
        assert kwargs["cpu_only"] and kwargs["swa_aware"]
        np.testing.assert_array_equal(kwargs["token_ids"], np.arange(4))
        np.testing.assert_array_equal(kwargs["token_mask"], [False, False, True, True])
        if kwargs["namespace"] == ["fail"]:
            raise ValueError("GET reservation rejected")
        mask = np.array([False, False, True, True])
        if kwargs["namespace"] == ["miss"]:
            mask[:] = False
        else:
            assert kwargs["namespace"] == ["tenant"]
            tasks[kwargs["task_id"]] = kwargs
        return kwargs["task_id"], mask

    def cancel(task_ids):
        assert threading.get_ident() == server_thread.ident
        if any(tid in fail_cancel for tid in task_ids):
            raise RuntimeError("GET cleanup rejected")
        cancelled.extend(task_ids)
        for tid in task_ids:
            tasks.pop(tid, None)

    server.kv_task_engine = NS(
        _runtime=None, tasks=tasks, get_match=match, cancel_tasks=cancel,
        try_wait=lambda task_ids: {},
        wait=lambda task_ids, **kwargs: {
            tid: KVResponse(KVResponseStatus.NOTFOUND, tid, None) for tid in task_ids
        },
        shutdown=lambda: None,
    )

    def serve():
        context = zmq.Context()
        server.context = context
        recv = context.socket(zmq.PULL)
        recv.bind(address)
        ready.set()
        try:
            while not stop.is_set():
                if not recv.poll(2):
                    continue
                request = recv.recv_pyobj()
                if not entered.is_set():
                    entered.set()
                    assert gate.wait(3)
                server._handle_control(request)
        except BaseException as exc:
            errors.append(exc)
        finally:
            for reply in getattr(server, "_control_replies", {}).values():
                reply.close(0)
            recv.close(0)
            context.term()

    server_thread = threading.Thread(target=serve)
    server_thread.start()
    assert ready.wait(2)
    client = KVDPClient.__new__(KVDPClient)
    client.server_recv_port, client.dp_client_id = address, 0
    client._task_id_lock = threading.Lock()
    client._task_id_counter, client._task_id_range = 0, (0, 10000000)
    other = KVDPClient.__new__(KVDPClient)
    other.server_recv_port, other.dp_client_id = address, 1
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode, manager.dp_client = True, client
    request = dict(
        token_ids=np.arange(4), token_mask=np.array([False, False, True, True]),
        cpu_only=True, swa_aware=True, namespace=["tenant"],
    )
    callback_cleanup = Future()

    def retire(completed):
        assert threading.current_thread() is client._control_owner.thread
        callback_cleanup.set_result(manager.cancel_async(completed.result()[0]))

    try:
        first = manager.get_match_async(**request)
        assert entered.wait(2)
        assert not first.done() and not tasks
        first.add_done_callback(retire)
        failed = manager.get_match_async(**dict(request, namespace=["fail"]))
        miss = manager.get_match_async(**dict(request, namespace=["miss"]))
        held = manager.get_match_async(**request)
        gate.set()
        callback_cleanup.result(timeout=2).result(timeout=2)
        assert first.result()[0] in cancelled
        with pytest.raises(RuntimeError, match="GET reservation rejected"):
            failed.result(timeout=2)
        miss_id, miss_mask = miss.result(timeout=2)
        assert not miss_mask.any()
        task_id, mask = held.result(timeout=2)
        assert mask.sum() == 2 and task_id in tasks
        assert miss_id not in server._control_store_tasks
        with pytest.raises(RuntimeError, match="another control client"):
            other.cancel_async([task_id]).result(timeout=2)
        fail_cancel.add(task_id)
        with pytest.raises(RuntimeError, match="GET cleanup rejected"):
            manager.cancel_async(task_id).result(timeout=2)
        assert task_id in tasks and task_id in server._control_store_tasks
        fail_cancel.clear()
        client.close_control()
        assert task_id in cancelled and not tasks and not server._control_store_tasks
        with pytest.raises(RuntimeError, match="closed"):
            manager.get_match_async(**request).result(timeout=2)
        with pytest.raises(RuntimeError, match="closed"):
            manager.cancel_async(task_id).result(timeout=2)
    finally:
        gate.set()
        fail_cancel.clear()
        client.close_control()
        other.close_control()
        stop.set()
        server_thread.join(2)
    assert not server_thread.is_alive() and not errors


def test_prefetch_key_contract_and_early_wide_rejection_over_zmq(engine, tmp_path, monkeypatch):
    from flexkv.common.block import PreparedPrefix
    from flexkv.common.hash_utils import HASH_BITS_WIDE
    from flexkv.prefetch.planner import MooncakeChunkPlanner
    from flexkv.server.request import IsReadyRequest, RegisterDPClientRequest, StartRequest
    from flexkv.server.server import ClientManager
    from test_kvtask_lifecycle import _engine, TPB

    address = "ipc://" + str(tmp_path / "prefetch-keys")
    cache = _engine()
    engine.cache_engine, engine.cache_config, engine.model_config = cache, cache.cache_config, cache.model_config
    tokens = np.arange(2 * TPB, dtype=np.int64)
    wide = PreparedPrefix(tokens, TPB, hash_bits=HASH_BITS_WIDE)
    store = Mock(return_value=0)
    cache.remote_cache_engine = NS(_build_pool_key=lambda digest, kind: str(digest))
    planner = MooncakeChunkPlanner(engine, 1 << 20)
    planner._query_client = planner._bootstrap_query_client = NS(batch_exists=store)
    planner.begin = Mock(wraps=planner.begin)
    planner.reserve = Mock(wraps=planner.reserve)
    planner.submit_batch = Mock(wraps=planner.submit_batch)
    coordinator = PrefetchCoordinator(planner, max_reserved_bytes=1 << 20)
    engine._runtime.call(lambda: setattr(engine, "_prefetch", coordinator))
    engine.task_id_counter = 100
    engine.is_ready = lambda: True
    server = KVServer.__new__(KVServer)
    server.kv_task_engine, server.model_config = engine, cache.model_config
    server._prefetch_clients = {}
    server.client_manager = ClientManager(1)
    dispatch = server._dispatch_control
    expected = dict(schema_version=1, key_protocol="xxh64-v1", key_width_bytes=8,
                    lane_order="single-u64", wide_prefetch_supported=False)
    replies = iter([
        None, "unknown", {**expected, "schema_version": 0},
        {**expected, "schema_version": True}, {"ready": True, "HASH128_ABI": 1},
        {**expected, "wide_prefetch_supported": True},
    ])

    def dispatch_with_legacy_replies(req, action, payload, **kwargs):
        if action == "prefetch_key_contract":
            value = next(replies)
            if value == "unknown":
                return dispatch(req, "_unknown", payload, **kwargs)
            if value is not None:
                return value
        return dispatch(req, action, payload, **kwargs)

    server._dispatch_control = dispatch_with_legacy_replies
    handlers = {StartRequest: server._handle_start_request,
                RegisterDPClientRequest: server._handle_register_dp_client_request,
                IsReadyRequest: server._handle_is_ready_request, ControlRequest: server._handle_control}
    arrived, errors = [], []
    ready, stop = threading.Event(), threading.Event()

    def serve():
        context = zmq.Context()
        server.context = context
        recv = context.socket(zmq.PULL)
        recv.bind(address)
        ready.set()
        try:
            while not stop.is_set():
                if recv.poll(2):
                    req = recv.recv_pyobj()
                    arrived.append(req)
                    handlers[type(req)](req)
                server._drain_control_replies()
        except BaseException as exc:
            errors.append(exc)
        finally:
            for reply in getattr(server, "_control_replies", {}).values():
                reply.close(0)
            for registered in server.client_manager.client_dict.values():
                registered.send_to_client.close(0)
            recv.close(0)
            context.term()

    worker = threading.Thread(target=serve)
    worker.start()
    assert ready.wait(2)
    client = KVDPClient(address, cache.model_config, 0)
    client.recv_from_server.setsockopt(zmq.RCVTIMEO, 5000)
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode, manager.dp_client, manager.owns_mps = True, client, False
    local = native_manager(engine)
    reply_port = "ipc:///tmp/flexkv-control-" + uuid.uuid4().hex
    raw_reply = client.send_to_server.context.socket(zmq.PULL)
    raw_reply.bind(reply_port)
    raw_reply.setsockopt(zmq.RCVTIMEO, 5000)
    rejection = "production prefetch requires XXH64"
    try:
        manager.start()
        assert manager.is_ready() is True
        assert [type(req) for req in arrived] == [StartRequest, RegisterDPClientRequest, IsReadyRequest]
        assert not hasattr(client, "_control_owner")
        assert local.prefetch_key_contract() == expected

        calls = []
        with monkeypatch.context() as scoped:
            forbidden = Mock(side_effect=AssertionError("SDK must not hash a wide prefix"))
            scoped.setattr(wide, "sequence", forbidden)
            for bootstrap in (False, True):
                payload = dict(token_ids=tokens, prepared_prefix=wide,
                               options=PrefetchOptions(bootstrap_query=bootstrap))
                for action in ("start", "start_report"):
                    calls.append((action, payload))
                    for submit in (manager.prefetch_control_async, client.control_async,
                                   local.prefetch_control_async):
                        with pytest.raises(ValueError, match=rejection):
                            submit(action, **payload)
                for direct in (engine.begin_prefetch_query, engine.start_prefetch, engine.start_prefetch_report):
                    with pytest.raises(ValueError, match=rejection):
                        direct(**payload)
            forbidden.assert_not_called()
        assert wide._sequence is None and not hasattr(client, "_control_owner")

        # A raw current-version sender bypasses SDK guards and arrives as actual
        # 128-bit pickle state. Reject each call without poisoning the batch.
        with monkeypatch.context() as scoped:
            forbidden = Mock(side_effect=AssertionError("preflight must precede owner setup"))
            scoped.setattr(engine, "begin_prefetch_query", forbidden)
            action, payload = calls[-1]
            client.send_to_server.send_pyobj(ControlRequest(0, reply_port, action, payload, request_id=6))
            reply = raw_reply.recv_pyobj()
            assert reply.request_id == 6 and rejection in reply.error
            forbidden.assert_not_called()
        client.send_to_server.send_pyobj(ControlRequest(
            0, reply_port, "batch", {"calls": [*calls, ("capabilities", {})]}, request_id=7,
        ))
        reply = raw_reply.recv_pyobj()
        assert reply.request_id == 7 and reply.error is None
        assert all(item.result is None and rejection in item.error for item in reply.result[:-1])
        assert isinstance(reply.result[-1].result, PrefetchCapabilities)
        assert len(arrived) == 5
        assert all(payload["prepared_prefix"].hash_bits == HASH_BITS_WIDE
                   for _, payload in arrived[-1].payload["calls"][:-1])
        for version in (0, True):
            client.send_to_server.send_pyobj(ControlRequest(
                0, reply_port, "prefetch_key_contract", protocol_version=version, request_id=8,
            ))
            assert "unsupported control protocol version" in raw_reply.recv_pyobj().error

        assert manager.prefetch_key_contract() == expected
        # Neither a successful legacy contract nor an existing control owner
        # authorizes a wide frame, including a direct submit to the outbox.
        action, payload = calls[-1]
        with pytest.raises(ValueError, match=rejection):
            manager.prefetch_control_async(action, **payload)
        with pytest.raises(ValueError, match=rejection):
            client._control_owner.submit(action, **payload).result(timeout=5)
        with pytest.raises(RuntimeError, match="unknown control action"):
            client.prefetch_key_contract()
        for _ in range(4):
            with pytest.raises(RuntimeError, match="unsupported or malformed"):
                manager.prefetch_key_contract()
        assert [req.payload["calls"][0][0] for req in arrived[7:]] == ["prefetch_key_contract"] * 6
        assert client._task_id_counter == 0 and engine.task_id_counter == 100
        assert coordinator._next_id == 0 and not coordinator.sessions and not coordinator.graphs
        assert not engine.tasks and not engine.graph_to_task and not server._prefetch_clients
        assert not planner._contexts and not getattr(engine, "_prepared_prefix_records", {})
        assert planner.pinned_bytes == coordinator.reserved_bytes == cache.cpu_cache_engine.mempool.num_used_blocks == 0
        for mock in (planner.begin, planner.reserve, planner.submit_batch, store):
            mock.assert_not_called()

        # Old/default SDK actions still work after rejected or absent evidence,
        # with no implicit contract read, even with a legacy prepared prefix.
        before = len(arrived)
        assert isinstance(client.control("capabilities"), PrefetchCapabilities)
        report = manager.prefetch_control_async(
            "start_report", token_ids=tokens, prepared_prefix=PreparedPrefix(tokens, TPB),
            options=PrefetchOptions(bootstrap_query=True),
        ).result(timeout=5)
        assert report.state == "admitted" and report.handle.session_id == 0
        client.control("release", handle=report.handle)
        assert [req.payload["calls"][0][0] for req in arrived[before:]] == [
            "capabilities", "start_report", "release",
        ]
    finally:
        try:
            client.close_control()
        finally:
            stop.set()
            worker.join(5)
            raw_reply.close(0)
            client.send_to_server.close(0)
            client.recv_from_server.close(0)
            planner.shutdown()
            server.kv_task_engine = NS(shutdown=lambda: None)
    assert not worker.is_alive() and not errors


def test_server_client_compact_put_and_count_only_real_planner(engine, tmp_path):
    from flexkv.common.type import PutTokenRange
    from test_kvtask_lifecycle import _engine, _put, _tokens
    cache = _engine()
    tokens = _tokens(772)
    _put(cache, tokens)
    def install():
        engine.cache_engine, engine.cache_config = cache, cache.cache_config
        engine.task_id_lock, engine.task_id_counter = threading.Lock(), 100
        engine.prefetch_tasks, engine.prefetch_jobs = {}, {}
        from flexkv.common.block import hash_token
        engine._gen_prefetch_key = hash_token
        engine.tracer = Mock()
    engine._runtime.call(install)
    address = "ipc://" + str(tmp_path / "phase1-control")
    ready, stop = threading.Event(), threading.Event()
    errors = []
    server = KVServer.__new__(KVServer)
    server.kv_task_engine = engine
    server._prefetch_clients = {}
    server._background_store_tasks = set()
    server.client_manager = NS(client_dict={0: None})
    def serve():
        context = zmq.Context()
        server.context = context
        socket = context.socket(zmq.PULL)
        socket.bind(address)
        ready.set()
        try:
            while not stop.is_set():
                if socket.poll(2):
                    server._handle_control(socket.recv_pyobj())
                server._drain_control_replies()
        except BaseException as exc:
            errors.append(exc)
        finally:
            for reply in getattr(server, "_control_replies", {}).values():
                reply.close(0)
            socket.close(0)
            context.term()
    worker = threading.Thread(target=serve)
    worker.start()
    assert ready.wait(2)
    client = KVDPClient.__new__(KVDPClient)
    client.server_recv_port, client.dp_client_id = address, 0
    client._task_id_lock, client._task_id_counter, client._task_id_range = threading.Lock(), 100, (100, 10000)
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode, manager.dp_client = True, client
    manager.cache_config = cache.cache_config
    try:
        task_id, count = manager.get_match_async(tokens, count_only=True, swa_aware=True).result(timeout=5)
        assert count == len(tokens)
        assert task_id in engine.tasks and task_id in server._control_store_tasks
        assert isinstance(engine.tasks[task_id].return_mask, PutTokenRange)
        manager.cancel_async(task_id).result(timeout=5)
        assert task_id not in engine.tasks and task_id not in server._control_store_tasks
        task_id, count = manager.get_match_async(_tokens(773), count_only=True).result(timeout=5)
        assert (task_id, count) == (-1, 0)
        assert not engine.tasks and not server._control_store_tasks
        matches = manager.put_match_batch_async([dict(
            token_ids=_tokens(774), compact_result=True,
        )]).result(timeout=5)
        task_id, result, transfer = matches[0]
        assert isinstance(result, PutTokenRange) and result.count == len(tokens) and transfer
        assert engine.tasks[task_id].slot_mapping.strides == (0,)
        assert task_id in server._control_store_tasks
        manager.cancel_async(task_id).result(timeout=5)
        assert task_id not in engine.tasks and task_id not in server._control_store_tasks
    finally:
        client.close_control()
        stop.set()
        worker.join(5)
    assert not worker.is_alive() and not errors


def test_pp_connector_uses_task_owner_for_admission_and_timeout(engine):
    """Timeout may unblock admission, but inflight DMA must keep its lease."""
    from test_coordinator import finish

    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = False
    manager.kv_task_engine = engine
    c = FlexKVConnector.__new__(FlexKVConnector)
    c._sync_ctx = NS(is_sync_leader=True, pp_size=4, needs_sync=False, is_cross_node_pp=False)
    c._chunked_prefetch = c._prefetch_enabled = True
    c._chunked_prefetch_options = PrefetchOptions(
        policy="timeout", timeout_budget_s=2, fallback_on_timeout=True,
    )
    c.kv_manager = manager
    c._mamba_state_groups = [object()]
    c._swa_kv_pool = None
    c.page_size = 2
    c.enable_queued_prefetch(pp_three_stage=True)
    owner = engine._queued_prefetch
    job = c.make_queued_prefetch("test", np.arange(20), 0)
    assert job.options.mamba_aware
    assert c.submit_queued_prefetch([job], set())
    runtime, coord = engine._runtime, engine._prefetch
    runtime.call(lambda: None)
    state, considered, *_ = c.observe_queued_prefetch()
    assert considered == {job.job_id}
    visible = [(job.job_id, job.rid)]
    c.sync_queued_prefetch(state, visible)
    assert not c.check_prefetch_progress("test")
    runtime.call(setattr, coord.clock, "now", 3)
    runtime.call(lambda: None)
    state, *_ = c.observe_queued_prefetch()
    c.sync_queued_prefetch(state, visible)
    assert c.check_prefetch_progress("test")
    assert job.job_id in state.fallback and job.job_id in state.pending
    assert c.submit_queued_prefetch([], {job.job_id})
    runtime.call(lambda: None)
    assert not coord.backend.releases
    runtime.call(finish, coord, coord.backend.sent[0])
    runtime.call(lambda: None)
    assert len(coord.backend.releases) == 1
    assert owner.state.available_sessions == coord.max_sessions
    assert not owner.state.handles
