"""CPU-only reproductions of current forward-pause integration boundaries."""

import queue
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import zmq

from flexkv.kvmanager import KVManager
from flexkv.kvtask import TaskStatus
from flexkv.prefetch.runtime import QueuedTransferHandle
from flexkv.server.client import KVDPClient
from flexkv.server.control import ControlClient
from flexkv.server.request import GetMatchRequest
from flexkv.server.server import KVServer
from flexkv.server.utils import get_zmq_socket
from test_server_forward_pause import Engine, hint, ipc_server
from test_task_ownership import engine_with_task


def client_for(port):
    client = KVDPClient.__new__(KVDPClient)
    client.dp_client_id = 0
    client.server_recv_port = port
    client._task_id_range = (0, 10000000)
    client._task_id_counter = 0
    client._task_id_lock = threading.Lock()
    return client


def test_same_control_stream_get_is_delayed_until_put_resumes(ipc_server):
    server, port = ipc_server
    client = client_for(port)
    forward = ControlClient(port, 0)
    visited = threading.Event()
    get = server.kv_task_engine.get_match

    def observed_get(**kwargs):
        visited.set()
        return get(**kwargs)

    server.kv_task_engine.get_match = observed_get
    try:
        assert hint(forward, True, 1)
        put = client.put_match_batch_async([{"token_ids": np.arange(4)}])
        lookup = client.get_match_async(np.arange(4))
        with pytest.raises(TimeoutError):
            lookup.result(timeout=0.05)
        assert not put.done() and not lookup.done()
        assert hint(forward, False, 2)
        assert len(put.result(timeout=2)) == 1
        lookup.result(timeout=2)
        assert visited.is_set()
    finally:
        hint(forward, False, 3)
        client.close_control()
        forward.close()


def test_later_batch_get_is_not_sent_while_put_reply_is_pending(ipc_server):
    server, port = ipc_server
    client = client_for(port)
    forward = ControlClient(port, 0)
    visited = threading.Event()
    get = server.kv_task_engine.get_match

    def observed_get(**kwargs):
        visited.set()
        return get(**kwargs)

    server.kv_task_engine.get_match = observed_get
    try:
        assert hint(forward, True, 1)
        put = client.put_match_batch_async([{"token_ids": np.arange(4)}])
        deadline = time.monotonic() + 1
        while not server._pending_control_replies and time.monotonic() < deadline:
            visited.wait(0.002)
        assert server._pending_control_replies and not put.done()
        lookup = client.get_match_async(np.arange(4))
        assert not visited.wait(0.05)
        assert not lookup.done()
        hint(forward, False, 2)
        put.result(timeout=2)
        lookup.result(timeout=2)
        assert visited.is_set()
    finally:
        hint(forward, False, 3)
        client.close_control()
        forward.close()


def test_legacy_synchronous_get_uses_independent_rpc_and_is_not_held_by_put(ipc_server, tmp_path):
    server, port = ipc_server
    client = client_for(port)
    context = zmq.Context()
    reply_port = "ipc://" + str(tmp_path / "legacy-reply")
    client.recv_from_server = get_zmq_socket(context, zmq.PULL, reply_port, True)
    client.recv_from_server.setsockopt(zmq.RCVTIMEO, 2000)
    client.send_to_server = get_zmq_socket(context, zmq.PUSH, port, False)
    reply = get_zmq_socket(server.context, zmq.PUSH, reply_port, False)
    server.client_manager.get_zmq = lambda client_id: reply
    server.request_handlers[GetMatchRequest] = server._handle_get_match_request
    forward = ControlClient(port, 0)
    try:
        hint(forward, True, 1)
        put = client.put_match_batch_async([{"token_ids": np.arange(4)}])
        deadline = time.monotonic() + 1
        while not server._pending_control_replies and time.monotonic() < deadline:
            threading.Event().wait(0.002)
        assert server._pending_control_replies and not put.done()
        _, mask = client.get_match(np.arange(4), None)
        assert not mask.any() and not put.done()
        hint(forward, False, 2)
        put.result(timeout=2)
    finally:
        hint(forward, False, 3)
        client.close_control()
        forward.close()
        client.recv_from_server.close(linger=0)
        client.send_to_server.close(linger=0)
        reply.close(linger=0)
        context.term()


def test_without_pause_same_stream_requests_complete(ipc_server):
    _, port = ipc_server
    client = client_for(port)
    try:
        put = client.put_match_batch_async([{"token_ids": np.arange(4)}])
        lookup = client.get_match_async(np.arange(4))
        assert len(put.result(timeout=2)) == 1
        lookup.result(timeout=2)
    finally:
        client.close_control()


def test_close_wait_blocks_other_clients_server_receive_loop(ipc_server):
    server, port = ipc_server
    first, second = ControlClient(port, 0), ControlClient(port, 1)
    waiting, release = threading.Event(), threading.Event()
    closed, errors = threading.Event(), []
    original_wait = server.kv_task_engine.wait

    def delayed_wait(task_ids, **kwargs):
        waiting.set()
        if not release.wait(2):
            raise TimeoutError("test close wait timed out")
        return original_wait(task_ids, **kwargs)

    def close_first():
        try:
            first.close()
        except Exception as exc:
            errors.append(exc)
        finally:
            closed.set()

    thread = threading.Thread(target=close_first, daemon=True)
    try:
        first.submit("put_match_batch", requests=[{"token_ids": np.arange(4)}]).result(timeout=2)
        server.kv_task_engine.wait = delayed_wait
        thread.start()
        assert waiting.wait(2)
        lookup = second.submit("get_match", token_ids=np.arange(4))
        with pytest.raises(TimeoutError):
            lookup.result(timeout=0.05)
        release.set()
        assert closed.wait(2)
        assert not errors
        lookup.result(timeout=2)
    finally:
        release.set()
        thread.join(timeout=2)
        second.close()
        first.close()


def test_successful_close_releases_reservation_but_leaves_background_id(ipc_server):
    server, port = ipc_server
    client = ControlClient(port, 0)
    try:
        matches = client.submit("put_match_batch", requests=[{"token_ids": np.arange(4)}]).result(timeout=2)
        task_id = matches[0][0]
        assert task_id in server._background_store_tasks
        client.close()
        assert task_id not in server._control_store_tasks
        assert server.kv_task_engine.cancelled == [task_id]
        assert task_id in server._background_store_tasks
    finally:
        client.close()


def test_reset_reuses_closed_probe_and_forward_owner(monkeypatch):
    class Owner:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

        def submit(self, *args, **kwargs):
            if self.closed:
                raise RuntimeError("closed owner")
            return object()

    client = client_for("ipc:///mock")
    regular, probe, forward = Owner(), Owner(), Owner()
    client._control_owner = regular
    client._probe_control_owner = probe
    client._forward_pause_owner = forward
    client.send_to_server = Mock()
    client.recv_from_server = Mock()
    client.recv_from_server.recv_pyobj.return_value = NS(error_msg=None)
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = True
    manager.dp_client = client
    manager._forward_pause_owner = forward
    monkeypatch.setattr("flexkv.server.control.ControlClient", lambda *args: Owner())
    manager.reset()
    assert client._control_owner is None
    assert client._probe_control_owner is probe and probe.closed
    assert manager.forward_pause_owner is forward and forward.closed
    with pytest.raises(RuntimeError, match="closed owner"):
        client.probe_control_async("cpu_prefix_probe", specs=[])
    assert client.control_async("get_match") is not None


def test_full_outbox_rejects_unsubmitted_graph_after_marking_running(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    submitted = []

    def blocked_submit(graph, **kwargs):
        submitted.append(graph)
        entered.set()
        if not release.wait(2):
            raise TimeoutError("test sender timed out")

    original = NS(_handle=NS(), submit=blocked_submit, shutdown=Mock())
    outbox = QueuedTransferHandle(original, capacity=1)
    engine, task, plan = engine_with_task(status=TaskStatus.READY)
    engine.transfer_handles = [outbox]
    monkeypatch.setattr("flexkv.kvtask.nvtx.mark", lambda *args, **kwargs: None)
    try:
        outbox.submit("running")
        assert entered.wait(2)
        outbox.submit("queued")
        assert outbox.queue.full()
        with pytest.raises(queue.Full):
            engine._launch_task(7)
        assert task.status == TaskStatus.RUNNING
        assert all(graph is not task.graph for graph in submitted)
        engine.cancel_tasks([7])
        assert task.cancel_requested and engine.tasks[7] is task
        plan.abort.assert_not_called()
        assert not engine.check_completed(7, completely=True)
    finally:
        release.set()
        outbox.shutdown()
        engine.transfer_handles = []


def test_server_dispatch_disable_flag_does_not_gate_existing_runtime(monkeypatch):
    monkeypatch.setenv("FLEXKV_ASYNC_STORE_DISPATCH_BACKGROUND", "0")
    server = KVServer.__new__(KVServer)
    server.kv_task_engine = Engine()
    server.kv_task_engine.start = server.kv_task_engine.enable_background_runtime
    server.start_server()
    runtime = server.kv_task_engine._runtime
    request = NS(dp_client_id=0, reply_port="existing-owner")
    runtime.pause(timeout_s=0.8)
    try:
        future = server._dispatch_control(request, "put_match_batch", {"requests": [{"token_ids": np.arange(4)}]})
        with pytest.raises(TimeoutError):
            future.result(timeout=0.05)
        runtime.resume()
        assert len(future.result(timeout=2)) == 1
    finally:
        runtime.resume()
        server.kv_task_engine.shutdown()
