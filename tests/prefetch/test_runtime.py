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
