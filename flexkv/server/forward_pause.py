"""Coalesced, bounded-lifetime forward hints on an isolated control stream."""

import math
import os
import threading
import time

from flexkv.common.debug import flexkv_logger
from flexkv.server.control import ControlClient


class ForwardPauseClient:
    def __init__(self, server_port, client_id):
        self.lock = threading.RLock()
        self.max_pause_s = float(os.getenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "500")) / 1000
        if not math.isfinite(self.max_pause_s) or self.max_pause_s < 0:
            raise ValueError("FLEXKV_FORWARD_PAUSE_MAX_MS must be finite and nonnegative")
        self.control = ControlClient(server_port, client_id)
        self.sequence = 0
        self.desired = (False, 0.0)
        self.inflight = None
        self.failed = False
        self.closed = False

    def pause(self):
        self._set(True)

    def resume(self):
        self._set(False)

    def _set(self, paused):
        with self.lock:
            if self.closed or self.failed or not self.max_pause_s:
                return
            if not paused and not self.desired[0]:
                return
            self.sequence += 1
            self.desired = (paused, time.monotonic() + self.max_pause_s if paused else 0.0)
            if self.inflight is None:
                self._submit()

    def _submit(self):
        sequence = self.sequence
        paused, deadline = self.desired
        try:
            future = self.control.submit(
                "forward_pause", paused=paused, deadline=deadline, sequence=sequence,
            )
            self.inflight = future
            future.add_done_callback(lambda done: self._completed(done, sequence))
        except Exception as exc:
            self.failed = True
            flexkv_logger.warning("[FlexKV] forward hints disabled: %s", exc)

    def _completed(self, future, sequence):
        with self.lock:
            self.inflight = None
            try:
                future.result()
            except Exception as exc:
                self.failed = True
                flexkv_logger.warning("[FlexKV] forward hints disabled: %s", exc)
                return
            if not self.closed and self.sequence != sequence:
                self._submit()

    def close(self):
        with self.lock:
            self.closed = True
            self.sequence += 1
            sequence = self.sequence
            future = self.inflight
        try:
            if future is not None:
                future.result(timeout=30)
            if not self.failed:
                self.control.submit(
                    "forward_pause", paused=False, deadline=0.0, sequence=sequence,
                ).result(timeout=30)
        finally:
            self.control.close()
