from concurrent.futures import Future
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import zmq

from flexkv.common.request import KVResponseStatus
from flexkv.prefetch.runtime import TaskRuntime
from flexkv.server.control import ControlClient
from flexkv.server.forward_pause import ForwardPauseClient
from flexkv.server.request import ControlRequest, ShutdownRequest, StartRequest
from flexkv.server.server import KVServer
from flexkv.server.utils import get_zmq_socket


class Engine:
    def __init__(self):
        self._runtime = None
        self.transfer_handles = []
        self.tasks = {}
        self.stores = []
        self.launched = []
        self.counter = 0

    def start(self):
        pass

    def enable_background_runtime(self):
        self._runtime = TaskRuntime(self)
        self._runtime.start()

    def _update_tasks(self, timeout):
        pass

    def _reap_completed_tasks(self):
        pass

    def _next_runtime_wakeup(self, poll_s):
        return None

    def put_match_batch(self, requests, dp_client_id):
        result = []
        for request in requests:
            self.counter += 1
            self.stores.append(dp_client_id)
            result.append(
                (self.counter, np.ones(len(request["token_ids"]), dtype=bool), True)
            )
        return result

    def get_match(self, **kwargs):
        return -1, np.zeros(len(kwargs["token_ids"]), dtype=bool)

    def launch_tasks(self, task_ids, **kwargs):
        self.launched.extend(task_ids)
        return task_ids

    def cancel_tasks(self, task_ids):
        self.cancelled = list(task_ids)

    def wait(self, task_ids, **kwargs):
        return {tid: NS(status=KVResponseStatus.CANCELLED) for tid in task_ids}

    def try_wait(self, task_ids):
        return self.wait(task_ids)

    def shutdown(self):
        if self._runtime is not None:
            self._runtime.stop()


@pytest.fixture
def ipc_server(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "1000")
    monkeypatch.setenv("FLEXKV_ASYNC_STORE_DISPATCH_BACKGROUND", "1")
    server = KVServer.__new__(KVServer)
    server.context = zmq.Context()
    port = "ipc://" + str(tmp_path / "server")
    server.recv_from_client = get_zmq_socket(server.context, zmq.PULL, port, True)
    server.kv_task_engine = Engine()
    server.client_manager = NS(client_dict={0: object(), 1: object()})
    server._pending_waits = []
    server._prefetch_clients = {}
    server.request_handlers = {ShutdownRequest: server._handle_shutdown_request}
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    sender = get_zmq_socket(server.context, zmq.PUSH, port, False)
    sender.send_pyobj(StartRequest(0))
    yield server, port
    sender.send_pyobj(ShutdownRequest(0))
    thread.join(timeout=3)
    server.recv_from_client.close(linger=0)
    sender.close(linger=0)
    server.context.term()
    assert not thread.is_alive()


def hint(client, paused, sequence, duration=0.8):
    return client.submit(
        "forward_pause",
        paused=paused,
        sequence=sequence,
        deadline=time.monotonic() + duration if paused else 0.0,
    ).result(timeout=2)


def test_server_pause_does_not_block_get_or_resume_and_defers_put_launch(ipc_server):
    server, port = ipc_server
    foreground = ControlClient(port, 0)
    forward = ControlClient(port, 0)
    try:
        assert foreground.submit("forward_pause_capabilities").result(timeout=2) is True
        assert hint(forward, True, 1)
        pending = foreground.submit(
            "put_match_batch", requests=[{"token_ids": np.arange(4)}]
        )
        time.sleep(0.02)
        assert not pending.done()
        assert server.kv_task_engine.stores == []
        task_id, mask = forward.submit("get_match", token_ids=np.arange(4)).result(
            timeout=2
        )
        assert task_id == -1 and not mask.any()
        assert hint(forward, False, 2)
        matches = pending.result(timeout=2)
        assert len(matches) == 1 and server.kv_task_engine.stores == [0]
        assert hint(forward, True, 3)
        launched = foreground.submit(
            "launch", task_ids=[matches[0][0]], slot_mappings=[np.arange(4)]
        )
        time.sleep(0.02)
        assert not launched.done() and server.kv_task_engine.launched == []
        assert hint(forward, False, 4)
        assert launched.result(timeout=2) == [matches[0][0]]
    finally:
        forward.close()
        foreground.close()


def test_shared_server_pause_owners_are_independent_and_stale_hints_ignored(ipc_server):
    server, port = ipc_server
    first, second = ControlClient(port, 0), ControlClient(port, 1)
    try:
        assert hint(first, True, 1)
        assert hint(second, True, 1)
        assert hint(first, False, 2)
        assert server.kv_task_engine._runtime.paused
        assert hint(first, True, 1) is False
        assert hint(second, False, 2)
        assert not server.kv_task_engine._runtime.paused
        assert hint(first, True, 3, duration=-1)
        assert not server.kv_task_engine._runtime.paused
        with pytest.raises(RuntimeError, match="invalid forward pause"):
            first.submit(
                "forward_pause", paused=True, deadline=float("nan"), sequence=4
            ).result(timeout=2)
    finally:
        first.close()
        second.close()


def test_forward_client_coalesces_without_waiting_and_preserves_latest_state(
    monkeypatch,
):
    calls, futures = [], []
    control = Mock()

    def submit(action, **payload):
        calls.append((action, payload))
        future = Future()
        futures.append(future)
        return future

    control.submit.side_effect = submit
    monkeypatch.setattr(
        "flexkv.server.forward_pause.ControlClient", lambda *args: control
    )
    client = ForwardPauseClient("ipc:///tmp/test", 0)
    client.pause()
    for _ in range(100):
        client.resume()
        client.pause()
    client.resume()
    assert len(calls) == 1
    futures[0].set_result(True)
    assert len(calls) == 2
    assert calls[1][1]["paused"] is False
    assert calls[1][1]["sequence"] > calls[0][1]["sequence"]
    futures[1].set_result(True)
    assert client.inflight is None


def test_forward_client_failure_disables_hints_without_failing_scheduler(monkeypatch):
    control = Mock()
    control.submit.side_effect = RuntimeError("offline")
    monkeypatch.setattr(
        "flexkv.server.forward_pause.ControlClient", lambda *args: control
    )
    client = ForwardPauseClient("ipc:///tmp/test", 0)
    client.pause()
    client.resume()
    assert client.failed
    control.submit.assert_called_once()


@pytest.mark.parametrize("background", ["0", "1"])
def test_close_batched_with_put_waits_for_reservation_ownership(
    monkeypatch, background
):
    monkeypatch.setenv("FLEXKV_ASYNC_STORE_DISPATCH_BACKGROUND", background)
    server = KVServer.__new__(KVServer)
    server.context = Mock()
    server.kv_task_engine = Engine()
    server.client_manager = NS(client_dict={0: object()})
    server._prefetch_clients = {}
    server.start_server()
    reply = Mock()
    monkeypatch.setattr("flexkv.server.server.get_zmq_socket", lambda *args: reply)
    request = ControlRequest(
        0,
        "ipc:///tmp/flexkv-control-" + "a" * 32,
        "batch",
        {
            "calls": [
                ("put_match_batch", {"requests": [{"token_ids": np.arange(4)}]}),
                ("close", {}),
            ]
        },
    )
    try:
        server._handle_control(request)
        assert bool(server._pending_control_replies) == (background == "1")
        deadline = time.monotonic() + 2
        while server._pending_control_replies and time.monotonic() < deadline:
            server._drain_control_replies()
            time.sleep(0.001)
        assert server._pending_control_replies == []
        assert server.kv_task_engine.cancelled == [1]
        assert server._control_store_tasks == {}
        reply.send_pyobj.assert_called_once()
        assert reply.send_pyobj.call_args.args[0].result[1].error is None
        reply.close.assert_called_once()
    finally:
        server.kv_task_engine.shutdown()


def test_forward_pause_rejects_unregistered_client(ipc_server):
    _, port = ipc_server
    client = ControlClient(port, 99)
    with pytest.raises(RuntimeError, match="unregistered control client"):
        client.submit(
            "forward_pause", paused=True, deadline=time.monotonic() + 1, sequence=1
        ).result(timeout=2)
    with pytest.raises(RuntimeError, match="unregistered control client"):
        client.close()
