"""Actual background threads and pipes; transfer bytes are tested separately."""

from concurrent.futures import Future, ThreadPoolExecutor
import threading
import time
from types import SimpleNamespace as NS

import pytest

from flexkv.prefetch.runtime import QueuedTransferHandle, TaskRuntime, on_runtime


class Engine:
    def __init__(self):
        self.transfer_handles = []
        self._prefetch = NS(tick=lambda: 0, sessions={}, reserved_bytes=0)
        self.owners = set()
        self.ticks = 0
        self.polling = True
        self._runtime = TaskRuntime(self)

    def _update_tasks(self, timeout):
        self.owners.add(threading.get_ident())
        self.ticks += 1

    def _reap_completed_tasks(self):
        pass

    def _next_runtime_wakeup(self, poll_s):
        return poll_s if self.polling else None

    @on_runtime
    def mutation(self):
        self.owners.add(threading.get_ident())
        return self.ticks


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "invalid"])
def test_forward_pause_limit_rejects_invalid_environment(monkeypatch, value):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", value)
    with pytest.raises(ValueError):
        Engine()


def test_zero_forward_pause_limit_disables_pause(monkeypatch):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "0")
    engine = Engine()
    runtime = engine._runtime
    runtime.pause((7, "reply"))
    runtime.pause((8, "reply"), timeout_s=1)
    assert not runtime.paused and runtime._pause_deadlines == {}
    runtime.start()
    try:
        assert runtime.submit_background(lambda: 42).result(timeout=2) == 42
    finally:
        runtime.stop()


@pytest.mark.parametrize("timeout", [-1, float("nan"), float("inf")])
def test_forward_pause_timeout_rejects_invalid_values(timeout):
    runtime = Engine()._runtime
    with pytest.raises(ValueError, match="timeout_s"):
        runtime.pause(timeout_s=timeout)
    assert not runtime.paused


def test_forward_pause_timeout_clamps_and_expired_request_does_not_reopen(monkeypatch):
    monkeypatch.delenv("FLEXKV_FORWARD_PAUSE_MAX_MS", raising=False)
    runtime = Engine()._runtime
    now = [10.0]
    monkeypatch.setattr("flexkv.prefetch.runtime.time", NS(monotonic=lambda: now[0]))
    owner = (7, "reply")
    runtime.pause(owner, timeout_s=10)
    assert runtime._pause_deadlines[(tuple, owner)] == 10.5
    runtime.resume(owner)
    runtime.pause(owner, timeout_s=0.1)
    assert runtime._pause_deadlines[(tuple, owner)] == 10.1
    now[0] = 10.2
    runtime.pause(owner, timeout_s=0)
    assert not runtime.paused and runtime._pause_deadlines == {}
    runtime.pause(owner)
    assert runtime._pause_deadlines[(tuple, owner)] == 10.7


def test_forward_pause_owners_refresh_and_expire_independently(monkeypatch):
    monkeypatch.delenv("FLEXKV_FORWARD_PAUSE_MAX_MS", raising=False)
    runtime = Engine()._runtime
    assert runtime._max_pause_s == 0.5
    now = [10.0]
    monkeypatch.setattr("flexkv.prefetch.runtime.time", NS(monotonic=lambda: now[0]))
    first, second = (7, "reply-a"), (7, "reply-b")
    runtime.pause(first)
    now[0] = 10.1
    runtime.pause(second)
    runtime.resume()
    runtime.resume(str(first))
    assert runtime.paused and len(runtime._pause_deadlines) == 2
    runtime.resume(first)
    assert runtime.paused and len(runtime._pause_deadlines) == 1
    runtime.pause(first)
    now[0] = 10.3
    runtime.pause(first)
    now[0] = 10.65
    assert runtime.paused and len(runtime._pause_deadlines) == 1
    runtime.resume(second)
    assert runtime.paused
    now[0] = 10.81
    assert not runtime.paused and runtime._pause_deadlines == {}
    runtime.pause(1)
    runtime.pause(True)
    runtime.resume(1)
    assert runtime.paused
    runtime.resume(True)
    assert not runtime.paused


@pytest.mark.parametrize("prefetch_enabled", [False, True])
def test_paused_background_keeps_foreground_completion_and_prefetch_progress(prefetch_enabled, monkeypatch):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "10000")
    engine = Engine()
    runtime = engine._runtime
    session = NS(reason=None, target=2, cursor=0, chunks=[], options=NS(max_inflight_chunks=2))

    def tick():
        if session.cursor >= session.target:
            return 0
        session.cursor += 1
        return 1

    if prefetch_enabled:
        engine._prefetch = NS(tick=tick, sessions={"prefetch": session})
    else:
        del engine._prefetch
    runtime.pause((1, "reply"))
    called = []
    background = runtime.submit_background(lambda: called.append("background"))
    runtime.start()
    try:
        assert runtime.submit(lambda: "foreground").result(timeout=2) == "foreground"
        assert runtime.paused and not background.done() and not background.cancel()
        initial = engine.ticks
        with runtime.changed:
            assert runtime.changed.wait_for(lambda: engine.ticks > initial + 1, timeout=2)
            if prefetch_enabled:
                assert runtime.changed.wait_for(lambda: session.cursor == 2, timeout=2)
        assert called == [] and engine.owners == {runtime.thread.ident}
        runtime.resume((1, "reply"))
        assert background.result(timeout=2) is None
        assert called == ["background"]
    finally:
        runtime.stop()


def test_paused_background_sleeps_until_expiry_then_auto_resumes(monkeypatch):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "100")
    engine = Engine()
    engine.polling = False
    runtime = engine._runtime
    waits = []
    original_wait = runtime.wake.wait

    def wait(timeout):
        waits.append(timeout)
        return original_wait(timeout)

    runtime.wake.wait = wait
    runtime.pause()
    background = runtime.submit_background(lambda: 42)
    runtime.start()
    try:
        assert background.result(timeout=2) == 42
        assert not runtime.paused
        assert waits and all(timeout is None or timeout > 0 for timeout in waits)
        assert engine.ticks < 10
    finally:
        runtime.stop()


def test_foreground_and_background_batches_are_fair():
    engine = Engine()
    engine.polling = False
    runtime = engine._runtime
    called = []
    foreground = [runtime.submit(called.append, ("foreground", i)) for i in range(200)]
    background = [runtime.submit_background(called.append, ("background", i)) for i in range(200)]
    runtime.start()
    try:
        for future in foreground + background:
            future.result(timeout=2)
        assert [i for kind, i in called if kind == "foreground"] == list(range(200))
        assert [i for kind, i in called if kind == "background"] == list(range(200))
        assert called[:8] == [("foreground", i) for i in range(7)] + [("background", 0)]
        assert called[159] == ("background", 19)
        with runtime.changed:
            assert runtime.changed.wait_for(lambda: engine.ticks >= 7, timeout=2)
    finally:
        runtime.stop()


def test_background_capacity_does_not_consume_foreground_capacity(monkeypatch):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "10000")
    import queue

    engine = Engine()
    runtime = engine._runtime
    runtime.background_commands = queue.Queue(maxsize=1)
    runtime.pause()
    pending = runtime.submit_background(lambda: 9)
    with pytest.raises(queue.Full):
        runtime.submit_background(lambda: 10)
    runtime.start()
    try:
        assert runtime.submit(lambda: 7).result(timeout=2) == 7
        assert not pending.done()
        runtime.resume()
        assert pending.result(timeout=2) == 9
    finally:
        runtime.stop()


def test_stop_drains_both_pending_queues_without_cancelling_running_command(monkeypatch):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "10000")
    engine = Engine()
    runtime = engine._runtime
    unblock, blocker = _block_owner(engine)
    runtime.pause()
    called = []
    foreground = runtime.submit(called.append, "foreground")
    background = runtime.submit_background(called.append, "background")
    original_set = runtime.wake.set
    stopped = threading.Event()

    def wake():
        if runtime.stopping:
            stopped.set()
        original_set()

    runtime.wake.set = wake
    stopper = threading.Thread(target=runtime.stop)
    try:
        stopper.start()
        assert stopped.wait(2)
        assert not blocker.cancel() and not foreground.cancel() and not background.cancel()
        unblock.set()
        assert blocker.result(timeout=2) is None
        for future in (foreground, background):
            with pytest.raises(RuntimeError, match="stopped"):
                future.result(timeout=2)
        stopper.join(timeout=2)
        assert not stopper.is_alive() and called == []
        assert runtime.commands.empty() and runtime.background_commands.empty()
        with pytest.raises(RuntimeError, match="stopped"):
            runtime.submit_background(lambda: None)
    finally:
        unblock.set()
        runtime.stop()
        stopper.join(timeout=2)


def test_close_background_rejects_pending_admission_but_preserves_foreground(monkeypatch):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "10000")
    engine = Engine()
    runtime = engine._runtime
    runtime.pause()
    pending = runtime.submit_background(lambda: 9)
    runtime.start()
    try:
        runtime.call(runtime.close_background)
        with pytest.raises(RuntimeError, match="stopped"):
            pending.result(timeout=2)
        runtime.resume()
        with pytest.raises(RuntimeError, match="admission is stopped"):
            runtime.submit_background(lambda: None)
        assert runtime.submit(lambda: 7).result(timeout=2) == 7
    finally:
        runtime.stop()


def test_single_owner_and_unpolled_completion_pump():
    engine = Engine()
    engine._runtime.start()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: engine.mutation(), range(200)))
        deadline = time.monotonic() + 2
        initial = engine.ticks
        while engine.ticks < initial + 2 and time.monotonic() < deadline:
            with engine._runtime.changed:
                engine._runtime.changed.wait(0.05)
        assert engine.ticks >= initial + 2
        assert engine.owners == {engine._runtime.thread.ident}
    finally:
        engine._runtime.stop()


def test_runtime_failure_wakes_callers_and_retains_failure():
    engine = Engine()
    engine._prefetch.tick = lambda: (_ for _ in ()).throw(RuntimeError("injected"))
    engine._runtime.start()
    engine._runtime.thread.join(timeout=2)
    assert not engine._runtime.thread.is_alive()
    with pytest.raises(RuntimeError, match="retained"):
        engine.mutation()


def test_idle_runtime_sleeps_and_command_wakes_it():
    engine = Engine()
    engine.polling = False
    idle = threading.Event()
    original_wait = engine._runtime.wake.wait

    def wait(timeout):
        if timeout is None:
            idle.set()
        return original_wait(timeout)

    engine._runtime.wake.wait = wait
    engine._runtime.start()
    try:
        assert idle.wait(2)
        initial = engine.ticks
        # Several former 2ms polling periods must pass without another tick.
        with engine._runtime.changed:
            assert not engine._runtime.changed.wait_for(
                lambda: engine.ticks != initial, timeout=0.04)
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(engine.mutation).result(timeout=2) == initial
    finally:
        engine._runtime.stop()


def test_idle_runtime_drains_more_than_one_command_batch():
    engine = Engine()
    engine.polling = False
    futures = [Future() for _ in range(200)]
    for future in futures:
        engine._runtime.commands.put((future, lambda: 42, (), {}))
    engine._runtime.start()
    try:
        assert [future.result(timeout=2) for future in futures] == [42] * 200
    finally:
        engine._runtime.stop()


def test_stop_between_loop_entry_and_event_clear_does_not_sleep():
    engine = Engine()
    engine.polling = False
    original_clear = engine._runtime.wake.clear

    def clear():
        engine._runtime.stop()
        original_clear()

    engine._runtime.wake.clear = clear
    engine._runtime.start()
    try:
        engine._runtime.thread.join(timeout=2)
        assert not engine._runtime.thread.is_alive()
    finally:
        engine._runtime.stop()


def test_outbox_hides_blocked_send_and_serializes_writes():
    entered, unblock = threading.Event(), threading.Event()
    threads, received = set(), []

    class Handle:
        _handle = None

        def submit_batch(self, graphs):
            threads.add(threading.get_ident())
            entered.set()
            assert unblock.wait(2)
            received.extend(graphs)

        def shutdown(self):
            pass

    handle = QueuedTransferHandle(Handle())
    try:
        handle.submit_batch([1])
        assert entered.wait(2)
        handle.submit_batch([2])
        assert received == []
        unblock.set()
        handle.queue.join()
        assert received == [1, 2] and len(threads) == 1
    finally:
        unblock.set()
        handle.shutdown()


def test_completion_pipe_wakes_owner_before_long_timer():
    from multiprocessing import Pipe
    from flexkv.prefetch.runtime import WakeupSocket

    reader, writer = Pipe(duplex=False)
    engine = Engine()
    engine.transfer_handles = [NS(completion_reader=reader, error=None)]
    engine._next_runtime_wakeup = lambda poll_s: 10.0
    consumed, idled = threading.Event(), threading.Event()
    original = engine._update_tasks

    def update(timeout):
        original(timeout)
        if reader.poll():
            assert reader.recv() == "complete"
            consumed.set()

    original_wait = WakeupSocket.wait

    def wait(wake, timeout):
        idled.set()
        return original_wait(wake, timeout)

    engine._update_tasks = update
    from unittest.mock import patch
    with patch.object(WakeupSocket, "wait", wait):
        engine._runtime.start()
        try:
            assert idled.wait(2)
            writer.send("complete")
            assert consumed.wait(2)
            assert engine.owners == {engine._runtime.thread.ident}
        finally:
            engine._runtime.stop()
            engine._runtime.stop()
            reader.close()
            writer.close()


def test_completion_notification_does_not_consume_pipe_contents():
    from multiprocessing import Pipe
    from flexkv.prefetch.runtime import WakeupSocket

    reader, writer = Pipe(duplex=False)
    wake = WakeupSocket([reader])
    try:
        writer.send("owned")
        assert wake.wait(1)
        wake.clear()
        assert reader.poll()
        assert reader.recv() == "owned"
        wake.set()
        assert wake.wait(1)
        wake.clear()
        assert not wake.wait(0)
    finally:
        wake.close()
        reader.close()
        writer.close()


def _bootstrap_context():
    return NS(adopted=False, cancel_query=threading.Event(), future=Future(), cleanups=0)


def _cancel_unadopted(context):
    context.cleanups += 1
    if not context.adopted:
        context.cancel_query.set()
        context.future.cancel()


def _block_owner(engine):
    entered, unblock = threading.Event(), threading.Event()

    def block():
        entered.set()
        assert unblock.wait(3)

    engine._runtime.start()
    blocker = engine._runtime.submit(block)
    assert entered.wait(2)
    return unblock, blocker


def test_pause_resume_do_not_wait_for_blocked_owner_or_cancel_inflight():
    engine = Engine()
    runtime = engine._runtime
    unblock, blocker = _block_owner(engine)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(runtime.pause, (7, "reply")).result(timeout=1)
            assert runtime.paused and not blocker.done() and not blocker.cancel()
            pool.submit(runtime.resume, (7, "reply")).result(timeout=1)
            assert not runtime.paused and not blocker.done()
        unblock.set()
        assert blocker.result(timeout=2) is None
    finally:
        unblock.set()
        runtime.stop()


def test_bootstrap_setup_starts_independent_query_with_owner_blocked():
    engine = Engine()
    unblock, blocker = _block_owner(engine)
    query_started, query_finish = threading.Event(), threading.Event()
    context = _bootstrap_context()
    setup_threads, owner_threads = [], []

    def query():
        query_started.set()
        assert query_finish.wait(3)
        return 32

    def start(*, query_context):
        owner_threads.append(threading.get_ident())
        assert query_context is context
        query_context.adopted = True
        return NS(status="admitted", context=query_context)

    with ThreadPoolExecutor(max_workers=1) as network:
        def setup():
            setup_threads.append(threading.get_ident())
            context.future = network.submit(query)
            return context

        try:
            receipt = engine._runtime.submit_with_setup(
                start, setup=setup, cleanup=_cancel_unadopted,
            )
            assert query_started.wait(2)
            assert not receipt.done() and not receipt.running()
            assert setup_threads == [threading.get_ident()]
            assert not context.cancel_query.is_set()
            unblock.set()
            blocker.result(timeout=2)
            result = receipt.result(timeout=2)
            assert result.context is context and result.status == "admitted"
            assert owner_threads == [engine._runtime.thread.ident]
            assert not context.cancel_query.is_set()
            query_finish.set()
            assert context.future.result(timeout=2) == 32
        finally:
            query_finish.set()
            unblock.set()
            engine._runtime.stop()


def test_bootstrap_setup_capacity_rejects_before_network_setup():
    import queue

    engine = Engine()
    engine._runtime.commands = queue.Queue(maxsize=1)
    unblock, blocker = _block_owner(engine)
    setup_calls = []
    try:
        queued = engine._runtime.submit(lambda: 7)
        with pytest.raises(queue.Full):
            engine._runtime.submit_with_setup(
                lambda **kwargs: None,
                setup=lambda: setup_calls.append(True), cleanup=lambda context: None,
            )
        assert setup_calls == []
        unblock.set()
        assert blocker.result(timeout=2) is None
        assert queued.result(timeout=2) == 7
    finally:
        unblock.set()
        engine._runtime.stop()


@pytest.mark.parametrize("outcome", ["cancelled", "capacity_rejected", "failed", "stopped"])
def test_bootstrap_setup_unadopted_cleanup(outcome):
    engine = Engine()
    unblock, blocker = _block_owner(engine)
    context = _bootstrap_context()
    called = []
    stopper = None

    def start(*, query_context):
        called.append(query_context)
        if outcome == "failed":
            raise ValueError("setup adoption failed")
        return NS(status="capacity_rejected")

    try:
        receipt = engine._runtime.submit_with_setup(
            start, setup=lambda: context, cleanup=_cancel_unadopted,
        )
        assert not receipt.done()
        if outcome == "cancelled":
            assert receipt.cancel()
            assert context.cancel_query.is_set()
        elif outcome == "stopped":
            stopped = threading.Event()
            original_set = engine._runtime.wake.set

            def wake():
                if engine._runtime.stopping:
                    stopped.set()
                original_set()

            engine._runtime.wake.set = wake
            stopper = threading.Thread(target=engine._runtime.stop)
            stopper.start()
            assert stopped.wait(2)
        unblock.set()
        blocker.result(timeout=2)
        if outcome == "stopped":
            with pytest.raises(RuntimeError, match="stopped"):
                receipt.result(timeout=2)
        elif outcome == "failed":
            with pytest.raises(ValueError, match="adoption failed"):
                receipt.result(timeout=2)
        elif outcome == "capacity_rejected":
            assert receipt.result(timeout=2).status == "capacity_rejected"
        if outcome != "stopped":
            engine._runtime.call(lambda: None)
        else:
            stopper.join(timeout=2)
            assert not stopper.is_alive()
        assert context.cancel_query.is_set() and context.future.cancelled()
        assert context.cleanups == 1
        assert called == ([] if outcome in ("cancelled", "stopped") else [context])
    finally:
        unblock.set()
        engine._runtime.stop()
        if stopper is not None:
            stopper.join(timeout=2)


def test_bootstrap_setup_failure_does_not_enqueue_or_poison_runtime():
    engine = Engine()
    engine._runtime.start()

    def setup():
        raise ValueError("injected setup failure")

    try:
        with pytest.raises(ValueError, match="injected setup failure"):
            engine._runtime.submit_with_setup(
                lambda **kwargs: None, setup=setup, cleanup=lambda context: None,
            )
        assert engine.mutation() >= 0
    finally:
        engine._runtime.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        engine._runtime.submit_with_setup(
            lambda **kwargs: None, setup=setup, cleanup=lambda context: None,
        )


@pytest.mark.parametrize("outcome", ["admitted", "capacity_rejected", "prune_failed", "setup_failed", "queue_full", "query_capacity"])
def test_bootstrap_server_setup_precedes_owner_prune_and_cleans_up(outcome):
    import queue
    from unittest.mock import Mock

    pytest.importorskip("flexkv.c_ext")
    from flexkv.server.server import KVServer
    from flexkv.server.request import ControlRequest

    context = _bootstrap_context()
    order, received = [], []
    runtime = NS(state_lock=threading.Lock(), error=None, stopping=False, commands=queue.Queue(maxsize=1))
    if outcome == "queue_full":
        runtime.commands.put(None)

    def begin(**payload):
        order.append("setup")
        assert payload["dp_client_id"] == 7
        if outcome == "setup_failed":
            raise ValueError("injected setup failure")
        if outcome == "query_capacity":
            from flexkv.prefetch.types import PrefetchSessionCapacityExhausted

            raise PrefetchSessionCapacityExhausted("injected query capacity")
        return context

    def prune(fn):
        order.append("prune")
        assert order == ["setup", "prune"]
        if outcome == "prune_failed":
            raise RuntimeError("injected prune failure")
        return fn()

    def start(*, query_context, **payload):
        order.append("start")
        assert query_context is context
        assert payload["dp_client_id"] == 7
        received.append(query_context)
        if outcome == "capacity_rejected":
            return NS(status=outcome, handle=None)
        query_context.adopted = True
        return NS(status="admitted", handle="lease")

    runtime.call = prune
    server = KVServer.__new__(KVServer)
    server.kv_task_engine = NS(
        _runtime=runtime, _prefetch=NS(sessions={}, expired={}),
        begin_prefetch_query=begin, start_prefetch_report=start,
        cancel_unadopted_prefetch_query=_cancel_unadopted, shutdown=lambda: None,
    )
    server.client_manager = NS(client_dict={7: object()})
    server._prefetch_clients = {}
    server._prefetch_endpoints = {}
    server._control_store_tasks = {}
    endpoint = "ipc:///tmp/flexkv-control-" + "a" * 32
    reply = Mock()
    server._control_replies = {(7, endpoint): reply}
    payload = {"token_ids": [1, 2], "options": NS(bootstrap_query=True)}
    request = ControlRequest(7, endpoint, "start_report", payload, request_id=42)
    server._handle_control(request)
    response = reply.send_pyobj.call_args.args[0]
    assert "query_context" not in payload
    assert response.request_id == 42
    if outcome == "queue_full":
        assert order == [] and received == []
        assert response.error.startswith("Full:")
        assert context.cleanups == 0
    elif outcome == "setup_failed":
        assert order == ["setup"] and received == []
        assert "injected setup failure" in response.error
        assert context.cleanups == 0
    elif outcome == "query_capacity":
        assert order == ["setup", "prune"] and received == []
        assert response.error is None and response.result.state == "capacity_rejected"
        assert context.cleanups == 0
    else:
        assert context.cleanups == 1
        assert context.cancel_query.is_set() == (outcome != "admitted")
        if outcome == "prune_failed":
            assert received == [] and "injected prune failure" in response.error
        else:
            assert received == [context] and response.error is None
            assert response.result.status == outcome


@pytest.mark.parametrize("invalid", ["client", "protocol", "batch_bound", "context_injection"])
def test_bootstrap_server_validates_before_query_setup(invalid):
    from unittest.mock import Mock

    pytest.importorskip("flexkv.c_ext")
    from flexkv.server.server import KVServer
    from flexkv.server.request import ControlRequest

    server = KVServer.__new__(KVServer)
    begin = Mock(side_effect=AssertionError("setup before validation"))
    server.kv_task_engine = NS(begin_prefetch_query=begin, _runtime=object(), shutdown=lambda: None)
    server.client_manager = NS(client_dict={} if invalid == "client" else {7: object()})
    endpoint = "ipc:///tmp/flexkv-control-" + "a" * 32
    reply = Mock()
    server._control_replies = {(7, endpoint): reply}
    request = ControlRequest(7, endpoint, "start_report", {})
    if invalid == "protocol":
        request.protocol_version = 2
    elif invalid == "batch_bound":
        request.action = "batch"
        request.payload = {"calls": [("start_report", {})] * 1025}
    elif invalid == "context_injection":
        request.payload = {"query_context": object()}
    server._handle_control(request)
    assert reply.send_pyobj.call_args.args[0].error
    begin.assert_not_called()


@pytest.mark.parametrize(
    "query_done", [False, True], ids=["query_running", "query_completed"]
)
@pytest.mark.parametrize("outcome", ["admitted", "session_capacity", "query_capacity"])
def test_bootstrap_native_manager_adopts_same_query_and_canonical_prefix(
    outcome,
    query_done,
    monkeypatch,
):
    """A valid pending receipt outlives the former orphan TTL, even after query completion."""
    import pickle
    import numpy as np

    pytest.importorskip("flexkv.c_ext")
    from flexkv.common.block import PreparedPrefix
    from flexkv.kvmanager import KVManager
    from flexkv.kvtask import KVTaskEngine
    from flexkv.prefetch.coordinator import PrefetchCoordinator
    from flexkv.prefetch.planner import MooncakeChunkPlanner
    from flexkv.prefetch.types import PrefetchOptions

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.transfer_handles = []
    engine.tasks, engine.graph_to_task, engine._terminal_tasks = {}, {}, {}
    engine._update_tasks = lambda timeout: None
    engine._reap_completed_tasks = lambda: None
    engine._prefetch_options = PrefetchOptions(bootstrap_query=True)
    backend = MooncakeChunkPlanner.__new__(MooncakeChunkPlanner)
    backend.engine = engine
    backend.cache = NS(_cache_tree_lock=threading.Lock(), swa_op_constructor=NS(enabled=False))
    backend.block_size, backend.block_bytes, backend.swa_slot_bytes = 4, 16, 0
    backend.max_pinned_bytes, backend.pinned_bytes = 64, 0
    backend.executor = ThreadPoolExecutor(max_workers=1)
    backend._bootstrap_executor = ThreadPoolExecutor(max_workers=1)
    backend._contexts, backend._contexts_lock = {}, threading.Lock()
    backend._closed = False
    backend._max_query_contexts = 1 if outcome == "query_capacity" else 8
    backend._orphan_ttl_s = 30
    timers = []

    class Timer:
        def __init__(self, interval, function, args):
            self.interval, self.function, self.args = interval, function, args
            self.active = False
            timers.append(self)

        def start(self):
            self.active = True

        def cancel(self):
            self.active = False

        def advance(self, elapsed):
            if self.active and elapsed >= self.interval:
                self.active = False
                self.function(*self.args)

    monkeypatch.setattr(threading, "Timer", Timer)
    query_started, query_finish = threading.Event(), threading.Event()
    contexts = []
    observation = (2, 0, 2, ())

    def query(context):
        contexts.append(context)
        backend._record_remote_observation(context, observation)
        query_started.set()
        assert query_finish.wait(3)
        return None, 0

    backend._query = query
    engine._prefetch = PrefetchCoordinator(backend, max_sessions=1)
    engine._prefetch.tick = lambda: 0
    engine._runtime = TaskRuntime(engine)
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode, manager.dp_client_id = False, 7
    manager.kv_task_engine = engine
    ids = np.arange(8, dtype=np.int64)
    prefix = PreparedPrefix(ids, 4, ["tenant"])
    canonical = pickle.loads(pickle.dumps(prefix))
    engine._runtime.start()
    unblock = threading.Event()
    owner_entered = threading.Event()

    def block():
        with backend.cache._cache_tree_lock:
            owner_entered.set()
            assert unblock.wait(3)

    try:
        engine._runtime.call(engine._canonical_prepared_prefix, canonical, 7)
        if outcome == "session_capacity":
            engine._runtime.call(lambda: engine._prefetch.sessions.__setitem__(
                "retained", NS(terminal_at=None, reason="held"),
            ))
        blocker = engine._runtime.submit(block)
        assert owner_entered.wait(2)
        receipt = manager.prefetch_control_async(
            "start_report", token_ids=ids, options=engine._prefetch_options,
            namespace=["tenant"], prepared_prefix=prefix,
        )
        assert query_started.wait(2) and not receipt.done()
        assert len(contexts) == 1 and contexts[0].client_id == 7
        context = contexts[0]
        if query_done:
            query_finish.set()
            context.future.result(timeout=2)
        for timer in timers:
            timer.advance(31)
        assert not receipt.done() and not receipt.running()
        assert not context.adopted and not context.cancel_query.is_set()
        assert backend._contexts[id(context)] is context
        assert not timers
        if outcome == "query_capacity":
            rejected = manager.prefetch_control_async(
                "start_report", token_ids=ids, options=engine._prefetch_options,
                namespace=["tenant"], prepared_prefix=prefix,
            )
            assert rejected.result(timeout=2).state == "capacity_rejected"
            assert len(contexts) == 1
        unblock.set()
        blocker.result(timeout=2)
        result = receipt.result(timeout=2)
        engine._runtime.call(lambda: None)
        context = contexts[0]
        if outcome == "session_capacity":
            assert result.state == "capacity_rejected"
            assert context.cancel_query.is_set() and not context.adopted
        else:
            assert result.state == "admitted"
            session = engine._runtime.call(lambda: engine._prefetch.sessions[result.handle])
            assert session.context is context and context.adopted
            assert context.prepared_prefix is canonical
            assert canonical.remote_observation(False) == observation
            assert not context.cancel_query.is_set()
        query_finish.set()
        context.future.result(timeout=2)
    finally:
        unblock.set()
        query_finish.set()
        engine._runtime.stop()
        engine._runtime = None
        backend.shutdown()


@pytest.mark.parametrize("server_client", [False, True], ids=["native", "server"])
@pytest.mark.parametrize("include_metrics", [None, False, True])
def test_progress_storage_report_crosses_manager_and_real_owner_thread(
    server_client, include_metrics, monkeypatch,
):
    import pickle
    from unittest.mock import Mock

    pytest.importorskip("flexkv.c_ext")
    from flexkv.kvmanager import KVManager
    from flexkv.kvtask import KVTaskEngine
    from flexkv.prefetch.coordinator import PrefetchCoordinator
    from flexkv.server.request import ControlRequest
    from flexkv.server.server import KVServer

    monkeypatch.setenv("FLEXKV_INLINE_RUNTIME_CALL", "0")
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.transfer_handles = []
    engine._update_tasks = lambda timeout: None
    engine._reap_completed_tasks = lambda: None
    engine._next_runtime_wakeup = lambda poll_s: None
    engine._prefetch = PrefetchCoordinator(NS())
    observed_threads = []
    converge = engine._prefetch.converge

    def observe():
        observed_threads.append(threading.get_ident())
        return converge()

    engine._prefetch.converge = observe
    engine._runtime = TaskRuntime(engine)
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode, manager.dp_client_id = server_client, 7
    manager.kv_task_engine = engine
    if server_client:
        server = KVServer.__new__(KVServer)
        server.kv_task_engine = engine
        server.client_manager = NS(client_dict={7: object()})
        server._prefetch_clients, server._prefetch_endpoints = {}, {}
        server._control_store_tasks = {}
        endpoint = "ipc:///tmp/flexkv-control-" + "a" * 32
        reply = Mock()
        server._control_replies = {(7, endpoint): reply}

        def control(action, **payload):
            request = pickle.loads(pickle.dumps(ControlRequest(7, endpoint, action, payload)))
            server._handle_control(request)
            response = pickle.loads(pickle.dumps(reply.send_pyobj.call_args.args[0]))
            assert response.error is None
            future = Future()
            future.set_result(response.result)
            return future

        manager.dp_client = NS(control_async=control)
    payload = {"handles": [], "demand_handles": []}
    if include_metrics is not None:
        payload["include_storage_metrics"] = include_metrics
    engine._runtime.start()
    try:
        engine._runtime.call(setattr, engine._prefetch, "reserved_bytes", 42)
        first = manager.prefetch_control_async("progress", **payload).result(timeout=2)
        engine._runtime.call(setattr, engine._prefetch, "reserved_bytes", 0)
        second = manager.prefetch_control_async("progress", **payload).result(timeout=2)
        if include_metrics:
            assert first[0] == second[0] == {}
            assert first[1]["reserved_bytes"] == 42
            assert second[1]["reserved_bytes"] == 0
        else:
            assert first == second == {}
        assert observed_threads == [engine._runtime.thread.ident] * 2
    finally:
        engine._runtime.stop()
        engine._runtime = None


@pytest.mark.parametrize("server_client", [False, True], ids=["inline", "serialized-control"])
def test_optional_progress_cap_is_atomic_and_owner_applied(server_client, monkeypatch):
    import pickle
    from unittest.mock import Mock

    pytest.importorskip("flexkv.c_ext")
    from flexkv.kvmanager import KVManager
    from flexkv.kvtask import KVTaskEngine
    from flexkv.prefetch.coordinator import PrefetchCoordinator
    from flexkv.prefetch.types import PrefetchCapabilities, PrefetchHandle, PrefetchOptions
    from flexkv.server.request import ControlRequest
    from flexkv.server.server import KVServer
    from test_coordinator import Backend, finish

    monkeypatch.setenv("FLEXKV_INLINE_RUNTIME_CALL", "1")
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.transfer_handles = []
    engine._update_tasks = lambda timeout: None
    engine._reap_completed_tasks = lambda: None
    engine._next_runtime_wakeup = lambda _: None
    backend = Backend(target=32)
    backend.block_size = 4
    coordinator = engine._prefetch = PrefetchCoordinator(backend)
    tick = coordinator.tick
    monkeypatch.setattr(coordinator, "tick", lambda: 0)  # Advance I/O explicitly on the owner.
    cap_threads = []
    apply = coordinator.cap_target

    def apply_on_owner(*args):
        cap_threads.append(threading.get_ident())
        return apply(*args)

    monkeypatch.setattr(coordinator, "cap_target", apply_on_owner)
    demands = Mock(wraps=coordinator.demand)
    monkeypatch.setattr(coordinator, "demand", demands)
    engine._runtime = TaskRuntime(engine)
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode, manager.dp_client_id = server_client, 7
    manager.kv_task_engine = engine
    endpoint = "ipc:///tmp/flexkv-control-" + "a" * 32
    other_endpoint = "ipc:///tmp/flexkv-control-" + "b" * 32
    options = PrefetchOptions(chunk_max_blocks=4)

    if server_client:
        server = KVServer.__new__(KVServer)
        server.kv_task_engine = engine
        server.client_manager = NS(client_dict={7: object(), 8: object()})
        server._prefetch_clients, server._prefetch_endpoints = {}, {}
        server._control_store_tasks = {}
        replies = {(7, endpoint): Mock(), (7, other_endpoint): Mock(), (8, endpoint): Mock()}
        server._control_replies = replies

        def control(action, *, client_id=7, reply_port=endpoint, **payload):
            # Round-trip only objects produced by this test; no external IPC.
            request = pickle.loads(pickle.dumps(ControlRequest(client_id, reply_port, action, payload)))
            server._handle_control(request)
            response = pickle.loads(pickle.dumps(replies[client_id, reply_port].send_pyobj.call_args.args[0]))
            future = Future()
            if response.error:
                future.set_exception(ValueError(response.error))
            else:
                future.set_result(response.result)
            return future

        manager.dp_client = NS(control_async=control)

    def progress(*, handles, **kwargs):
        return manager.prefetch_control_async("progress", handles=handles, **kwargs).result(timeout=2)

    engine._runtime.start()
    try:
        owner = engine._runtime.call
        assert PrefetchCapabilities().recs_target_cap is False
        if server_client:
            assert control("capabilities").result(timeout=2).recs_target_cap is True
            handle = control("start", token_ids=list(range(32)), options=options).result(timeout=2)
            foreign = control("start", client_id=8, token_ids=list(range(32)), options=options).result(timeout=2)
            other = control("start", reply_port=other_endpoint, token_ids=list(range(32)), options=options).result(timeout=2)
        else:
            assert engine.prefetch_capabilities().recs_target_cap is True
            handle = manager.prefetch_control_async(
                "start", token_ids=list(range(32)), options=options,
            ).result(timeout=2)
        old = PrefetchHandle("old-epoch", handle.session_id)
        legacy = progress(handles=[handle])[handle]
        assert legacy.planned_end_token == 32 and legacy.applied_target_cap is None
        demands.reset_mock()
        for bad in (
            None, {handle: 4}, [(handle,)], [(handle, True)], [(handle, -1)],
            [(handle, 4), (handle, 8)], [(handle, 4), (old, 0)],
            [(PrefetchHandle(handle.epoch, True), 4)],
        ):
            with pytest.raises(ValueError, match="prefetch cap"):
                progress(handles=[handle], demand_handles=[handle], cap_targets=bad)
        if server_client:
            with pytest.raises(ValueError, match="require a progress batch"):
                control("release", handle=handle, cap_targets=[(handle, 4)]).result(timeout=2)
            with pytest.raises(ValueError, match="another client"):
                progress(handles=[handle, foreign], demand_handles=[handle],
                         cap_targets=[(handle, 4), (foreign, 4)])
            with pytest.raises(ValueError, match="another control client"):
                progress(handles=[handle, other], demand_handles=[handle],
                         cap_targets=[(handle, 4), (other, 4)])
        demands.assert_not_called()
        assert not cap_threads
        assert owner(coordinator.snapshot, handle).planned_end_token == 32

        owner(tick)
        covered = [handle, old]
        caps = [(handle, 0), (old, 0)]
        snapshots, metrics = progress(handles=covered, cap_targets=caps, include_storage_metrics=True)
        snapshot = snapshots[handle]
        assert snapshot.applied_target_cap == snapshot.planned_end_token == 4
        assert snapshot.inflight_chunks == 1 and snapshot.inflight_bytes == 4
        assert snapshot.lease_valid and not snapshot.terminal and not snapshot.read_complete
        assert snapshot.l3_loaded_spans == () and snapshot.reusable_prefix_end_token == 0
        stale = snapshots[old]
        assert stale.terminal and not stale.lease_valid and stale.applied_target_cap is None
        assert cap_threads == [engine._runtime.thread.ident]
        assert metrics["partial_fetch_sessions"] >= 1
        assert not backend.discards and not backend.releases
        chunk = backend.sent[0]
        owner(finish, coordinator, chunk)
        assert progress(handles=[handle])[handle].read_complete
        owner(tick)
        drained = progress(handles=[handle])[handle]
        assert drained.terminal and drained.reusable_prefix_end_token == 4
        assert drained.l3_loaded_spans == ((0, 4),)
        # A later cap for a sealed lease neither changes the effective target
        # nor adds it to the metrics again. Its ack is historical while live.
        late = progress(handles=[handle], cap_targets=[(handle, 0)])[handle]
        assert late.version == drained.version and late.applied_target_cap == 4
        manager.prefetch_control_async("release", handle=handle).result(timeout=2)
        expired = progress(handles=[handle], cap_targets=[(handle, 0)])[handle]
        assert not expired.lease_valid and expired.applied_target_cap is None
    finally:
        engine._runtime.stop()
        engine._runtime = None
