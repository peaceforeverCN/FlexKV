"""Single task-state/completion owner and bounded control-IPC outbox."""

from concurrent.futures import Future
from functools import wraps
from multiprocessing.connection import wait as wait_for_readers
import math
import os
import queue
import socket
import threading
import time


def on_runtime(method=None, *, inline=False):
    if method is None:
        return lambda fn: on_runtime(fn, inline=inline)
    @wraps(method)
    def call(self, *args, **kwargs):
        runtime = getattr(self, "_runtime", None)
        if runtime is not None and not runtime.is_owner:
            if inline:
                return runtime.call_inline(method, self, *args, **kwargs)
            return runtime.call(method, self, *args, **kwargs)
        return method(self, *args, **kwargs)
    call._flexkv_inline = inline
    return call


class WakeupSocket:
    """Coalesced commands and completion readiness, drained only by the owner."""

    def __init__(self, readers=()):
        self._reader, self._writer = socket.socketpair()
        self._reader.setblocking(False)
        self._writer.setblocking(False)
        self._readers = (self._reader, *readers)

    def set(self):
        try:
            self._writer.send(b"\0")
        except BlockingIOError:
            pass

    def clear(self):
        try:
            while self._reader.recv(65536):
                pass
        except BlockingIOError:
            pass

    def wait(self, timeout):
        return bool(wait_for_readers(self._readers, timeout))

    def close(self):
        self._reader.close()
        self._writer.close()


class TaskRuntime:
    """Own engine state; callers wait on Futures without consuming result pipes.

    Local transfer pipes wake the owner immediately. The existing timer still
    advances query deadlines and nonselectable handles. Idle work sleeps until
    a command, completion or retained-result expiry. Each pass reserves at
    most one chunk/session to bound control work.
    """

    def __init__(self, engine, poll_s=0.002):
        self.engine = engine
        self.poll_s = poll_s
        self.commands = queue.Queue(maxsize=1024)
        self.background_commands = queue.Queue(maxsize=1024)
        max_pause_ms = float(os.environ.get("FLEXKV_FORWARD_PAUSE_MAX_MS", "500"))
        if not math.isfinite(max_pause_ms) or max_pause_ms < 0:
            raise ValueError("FLEXKV_FORWARD_PAUSE_MAX_MS must be finite and nonnegative")
        self._max_pause_s = max_pause_ms / 1000
        self._pause_deadlines = {}
        self._prefer_background = False
        self._command_count = 0
        self._gate = threading.Lock()
        self._inline_owner = None
        self._inline_calls = 0
        self._callers_waiting = 0
        self._maintenance_due = False
        self._background_closed = False
        self.wake = threading.Event()
        self.changed = threading.Condition()
        self.stopping = False
        self.error = None
        self.state_lock = threading.Lock()
        self.thread = threading.Thread(
            target=self._run, name="flexkv-task-control", daemon=True
        )

    @property
    def is_owner(self):
        return (threading.current_thread() is self.thread
                or threading.get_ident() == self._inline_owner)

    def can_run_inline(self):
        return (os.getenv("FLEXKV_INLINE_RUNTIME_CALL", "1") != "0"
                and not self.stopping and self.error is None
                and not self._maintenance_due and self.commands.empty())

    def call_inline(self, fn, *args, **kwargs):
        if self.is_owner:
            return fn(*args, **kwargs)
        if self.can_run_inline() and self._gate.acquire(blocking=False):
            try:
                if self.can_run_inline():
                    self._inline_owner = threading.get_ident()
                    try:
                        result = fn(*args, **kwargs)
                        for handle in getattr(self.engine, "transfer_handles", ()):
                            if handle.error:
                                raise RuntimeError("transfer submission failed; completion is uncertain") from handle.error
                        return result
                    except BaseException as exc:
                        coordinator = getattr(self.engine, "_prefetch", None)
                        if (not isinstance(exc, Exception)
                                or getattr(coordinator, "fatal_error", None) is not None
                                or any(getattr(h, "error", None) for h in getattr(self.engine, "transfer_handles", ()))):
                            with self.state_lock:
                                self.error = self.error or exc
                                self.stopping = True
                                self.wake.set()
                            self._drain_commands(self.commands)
                            self._drain_commands(self.background_commands)
                        raise
                    finally:
                        self._inline_owner = None
                        with self.changed:
                            self.changed.notify_all()
                        self._inline_calls += 1
                        if self._inline_calls >= 8:
                            self._maintenance_due = True
                        self.wake.set()
            finally:
                self._gate.release()
        return self.call(fn, *args, **kwargs)

    def start(self):
        self.thread.start()

    def call(self, fn, *args, **kwargs):
        if self.is_owner:
            return fn(*args, **kwargs)
        with self.state_lock:
            self._callers_waiting += 1
        try:
            return self.submit(fn, *args, **kwargs).result()
        finally:
            with self.state_lock:
                self._callers_waiting -= 1

    def submit(self, fn, *args, **kwargs):
        """Enqueue without making the caller wait for the state owner."""
        return self._submit(self.commands, fn, args, kwargs)

    def submit_background(self, fn, *args, **kwargs):
        """Defer new background admission; submitted transfers keep progressing."""
        return self._submit(self.background_commands, fn, args, kwargs)

    def _submit(self, commands, fn, args, kwargs):
        future = Future()
        # Session cancellation releases the eventual handle, not the Future.
        future.set_running_or_notify_cancel()
        # Atomically check liveness and enqueue against the final drain.
        with self.state_lock:
            if self.error:
                raise RuntimeError(
                    "FlexKV task runtime failed; inflight buffers retained"
                ) from self.error
            if self.stopping:
                raise RuntimeError("FlexKV task runtime is stopped")
            if commands is self.background_commands and self._background_closed:
                raise RuntimeError("FlexKV background admission is stopped")
            commands.put_nowait((future, fn, args, kwargs))
            self.wake.set()
        return future

    def _expire_pauses(self, now):
        for owner, deadline in tuple(self._pause_deadlines.items()):
            if deadline <= now:
                del self._pause_deadlines[owner]

    @property
    def paused(self):
        with self.state_lock:
            self._expire_pauses(time.monotonic())
            return bool(self._pause_deadlines)

    def pause(self, owner=None, timeout_s=None):
        """Pause new background commands for a bounded, optional remaining window."""
        duration = self._max_pause_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("pause timeout_s must be finite and nonnegative")
        duration = min(duration, self._max_pause_s)
        key = type(owner), owner
        with self.state_lock:
            if self.stopping:
                return
            now = time.monotonic()
            self._expire_pauses(now)
            if duration == 0:
                return
            self._pause_deadlines[key] = now + duration
            self.wake.set()

    def resume(self, owner=None):
        key = type(owner), owner
        with self.state_lock:
            self._expire_pauses(time.monotonic())
            self._pause_deadlines.pop(key, None)
            if not self.stopping:
                self.wake.set()

    @staticmethod
    def _drain_commands(commands):
        while True:
            try:
                future, _, _, _ = commands.get_nowait()
            except queue.Empty:
                break
            if not future.done():
                future.set_exception(RuntimeError("FlexKV task runtime stopped"))

    def close_background(self):
        """Close PUT admission before draining already submitted engine graphs."""
        with self.state_lock:
            self._background_closed = True
        self._drain_commands(self.background_commands)

    def _next_command(self):
        with self.state_lock:
            self._expire_pauses(time.monotonic())
            if self.stopping:
                raise queue.Empty
            queues = (self.commands,)
            if not self._pause_deadlines and not self._background_closed:
                queues = ((self.background_commands, self.commands)
                          if self._command_count % 8 == 7
                          else (self.commands, self.background_commands))
            for commands in queues:
                try:
                    item = commands.get_nowait()
                except queue.Empty:
                    continue
                self._prefer_background = commands is self.commands
                self._command_count += 1
                return item
            raise queue.Empty

    def submit_background_with_setup(self, fn, *args, setup, cleanup, **kwargs):
        return self.submit_with_setup(fn, *args, setup=setup, cleanup=cleanup, background=True, **kwargs)

    def submit_with_setup(self, fn, *args, setup, cleanup, background=False, **kwargs):
        """Start pure query setup before the owner, with bounded pending admission.

        ``cleanup`` must only cancel an unadopted setup context, never mutate
        radix state or release pins. The owner receives the exact local context.
        """
        if "query_context" in kwargs:
            raise ValueError("query_context is internal")
        future = Future()
        with self.state_lock:
            if self.error:
                raise RuntimeError(
                    "FlexKV task runtime failed; inflight buffers retained"
                ) from self.error
            if self.stopping:
                raise RuntimeError("FlexKV task runtime is stopped")
            commands = self.background_commands if background else self.commands
            if background and self._background_closed:
                raise RuntimeError("FlexKV background admission is stopped")
            if commands.full() or self.commands.full():
                raise queue.Full
            context = setup()
            future.add_done_callback(lambda _: cleanup(context))
            try:
                commands.put_nowait((
                    future, fn, args, dict(kwargs, query_context=context),
                ))
            except BaseException:
                future.cancel()
                raise
            self.wake.set()
        return future

    def _run(self):
        try:
            readers = [reader for handle in self.engine.transfer_handles
                       if (reader := getattr(handle, "completion_reader", None)) is not None]
            if readers:
                with self.state_lock:
                    wake = WakeupSocket(readers)
                    if self.wake.is_set():
                        wake.set()
                    self.wake = wake
            while not self.stopping:
                self.wake.clear()
                served_caller = False
                with self._gate:
                    for _ in range(64):
                        try:
                            future, fn, args, kwargs = self._next_command()
                        except queue.Empty:
                            break
                        if not future.running() and not future.set_running_or_notify_cancel():
                            continue
                        if self.stopping:
                            future.set_exception(RuntimeError("FlexKV task runtime stopped"))
                            continue
                        try:
                            future.set_result(fn(*args, **kwargs))
                        except BaseException as exc:
                            future.set_exception(exc)
                            if not isinstance(exc, Exception):
                                raise
                        if self._callers_waiting > 0:
                            served_caller = True
                            break
                    for handle in self.engine.transfer_handles:
                        if handle.error:
                            raise RuntimeError(
                                "transfer submission failed; completion is uncertain"
                            ) from handle.error
                    self.engine._update_tasks(timeout=0)
                    self.engine._reap_completed_tasks()
                    prefetch = getattr(self.engine, "_prefetch", None)
                    submitted = prefetch.tick() if prefetch is not None else 0
                    queued = getattr(self.engine, "_queued_prefetch", None)
                    if queued is not None:
                        queued.publish()
                    self._inline_calls = 0
                    self._maintenance_due = False
                    with self.changed:
                        self.changed.notify_all()
                    active = prefetch.sessions.values() if prefetch is not None else ()
                    runnable = any(
                        s.reason is None and s.target is not None
                        and s.cursor < s.target
                        and len(s.chunks) < s.options.max_inflight_chunks
                        for s in active
                    )
                    timeout = self.engine._next_runtime_wakeup(self.poll_s)
                    with self.state_lock:
                        if self.stopping:
                            break
                        now = time.monotonic()
                        self._expire_pauses(now)
                        background_ready = (not self._pause_deadlines
                                            and not self._background_closed
                                            and not self.background_commands.empty())
                        if ((runnable and submitted) or not self.commands.empty()
                                or background_ready):
                            timeout = 0
                        elif self._pause_deadlines:
                            expiry = max(0, min(self._pause_deadlines.values()) - now)
                            timeout = expiry if timeout is None else min(timeout, expiry)
                if served_caller:
                    time.sleep(0)
                self.wake.wait(timeout)
        except BaseException as exc:
            self.error = exc
        finally:
            with self._gate:
                with self.state_lock:
                    self.stopping = True
                    self._pause_deadlines.clear()
                self._drain_commands(self.commands)
                self._drain_commands(self.background_commands)
                with self.changed:
                    self.changed.notify_all()
                if isinstance(self.wake, WakeupSocket):
                    self.wake.close()

    def stop(self):
        with self.state_lock:
            if not self.stopping:
                self.stopping = True
                self.wake.set()
        if not self.is_owner:
            self.thread.join()


class QueuedTransferHandle:
    """One sender per existing handle. Queued graphs already count as inflight.

    The public handle's data graph and worker protocol are unchanged. A send
    exception is ambiguous: retain target buffers, surface unhealthy runtime,
    and never retry an operation that may already be running.
    """

    def __init__(self, handle, capacity=1024):
        self.closed = False
        self.original = handle
        self._handle = handle._handle
        self.queue = queue.Queue(maxsize=capacity)
        self.error = None
        self.thread = threading.Thread(
            target=self._run, name="flexkv-graph-submit", daemon=True
        )
        self.thread.start()

    def __getattr__(self, name):
        return getattr(self.original, name)

    def submit(self, graph, task_end_op_id=-1):
        self.queue.put_nowait(("submit", (graph,), {"task_end_op_id": task_end_op_id}))

    def submit_batch(self, graphs):
        self.queue.put_nowait(("submit_batch", (graphs,), {}))

    def _run(self):
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                name, args, kwargs = item
                getattr(self.original, name)(*args, **kwargs)
            except BaseException as exc:
                self.error = exc
                return
            finally:
                self.queue.task_done()

    def shutdown(self):
        # Caller has already drained all graphs. Never close a pipe under its
        # writer or free registered buffers on an uncertain-send failure.
        if self.closed:
            return
        if self.error:
            raise RuntimeError(
                "cannot shutdown an uncertain transfer handle"
            ) from self.error
        self.queue.put(None)
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError("transfer outbox did not drain")
        self.original.shutdown()
        self.closed = True
