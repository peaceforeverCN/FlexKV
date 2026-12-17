"""Batched, in-process PP prefetch. Only the task runtime touches the coordinator."""

from collections import deque
from dataclasses import dataclass, field, replace
import logging
import time
from types import MappingProxyType
from typing import Mapping, NamedTuple, Optional

import numpy as np

from .types import PrefetchOptions

logger = logging.getLogger(__name__)


@dataclass
class BootstrapQuery:
    matched_tokens: Optional[int] = None
    no_load_needed: bool = False


@dataclass(frozen=True)
class QueuedPrefetchRequest:
    job_id: int
    rid: str
    token_ids: np.ndarray
    options: PrefetchOptions
    namespace: Optional[tuple] = None
    prepared_prefix: object = None
    bootstrap_query: Optional[BootstrapQuery] = None
    created_at: float = field(default_factory=time.monotonic)

    @property
    def deadline(self):
        return self.created_at + self.options.budget(len(self.token_ids) - self.options.candidate_start_token)


class QueuedPrefetchResult(NamedTuple):
    queried_tokens: int
    completed_prefix_end: int
    l3_loaded_spans: tuple


@dataclass(frozen=True)
class QueuedPrefetchState:
    epoch: tuple
    available_sessions: int
    pending: frozenset
    ready: Mapping
    reading: Mapping = field(default_factory=dict)
    query_p90_s: Optional[float] = None
    formal_query_backlog: bool = False
    # Local lease identities never travel in the PP frame.
    handles: Mapping = field(default_factory=dict)
    fallback: frozenset = frozenset()


def _p90(samples):
    return sorted(samples)[int(0.9 * (len(samples) - 1))] if samples else None


class QueuedPrefetch:
    def __init__(self, runtime, coordinator):
        self.runtime = runtime
        self.coordinator = coordinator
        self.batch_limit = coordinator.max_batch_graphs
        self.jobs = {}
        self.generation = 0
        self.queries = deque(maxlen=128)
        self.reads = deque(maxlen=128)
        self._published = None
        self._next_deadline = float("inf")
        self.publish()

    @property
    def state(self):
        if self.runtime.stopping or self.runtime.error is not None:
            raise RuntimeError("Prefetch runtime is unavailable") from self.runtime.error
        return self._state

    def submit(self, candidates, releases):
        return self.runtime.submit(self._apply, self.generation, tuple(candidates), tuple(releases))

    def reset(self):
        self.runtime.call(self._reset)

    def _reset(self):
        self.generation += 1
        for handle, _ in self.jobs.values():
            self.coordinator.release(handle)
        self.jobs.clear()
        self.queries.clear()
        self.reads.clear()
        self.publish()

    def _apply(self, generation, candidates, releases):
        if generation != self.generation:
            return frozenset()
        c = self.coordinator
        releases = frozenset(releases)
        for key in releases:
            item = self.jobs.pop(key, None)
            if item is not None:
                c.release(item[0])
        c.reap()
        considered = set()
        for job in candidates:
            if job.job_id in releases:
                considered.add(job.job_id)
                continue
            if len(c.sessions) >= c.max_sessions:
                break
            considered.add(job.job_id)
            remaining = job.deadline - time.monotonic()
            if remaining <= 0 or job.job_id in self.jobs:
                continue
            try:
                options = replace(job.options, timeout_budget_s=remaining)
                handle = c.start(job.token_ids, options, job.namespace,
                                 prepared_prefix=job.prepared_prefix)
            except Exception:
                logger.warning("Prefetch admission failed for job %d", job.job_id, exc_info=True)
                continue
            self.jobs[job.job_id] = (handle, job)
        self.publish()
        return frozenset(considered)

    def publish(self):
        """Publish a consistent view after each owner tick, including lease expiry."""
        c = self.coordinator
        # Hot owner ticks often publish no changes. Do not rebuild terminal
        # snapshots or recompute percentiles while the same read is in flight.
        revision = (c.epoch, self.generation, len(c.sessions), tuple(
            (k, session.version if (session := c.sessions.get(h)) is not None else -1)
            for k, (h, _) in self.jobs.items()
        ))
        now = c.clock()
        if revision == self._published and now < self._next_deadline:
            return
        self._next_deadline = float("inf")
        pending, ready, reading, handles = set(), {}, {}, {}
        fallback = set()
        read_p90 = _p90(self.reads)
        backlog = 0
        for key, (handle, job) in tuple(self.jobs.items()):
            session = c.sessions.get(handle)
            if session is None or session.released or session.discard_result:
                self.jobs.pop(key)
                if session is not None and not session.released:
                    c.release(handle)
                continue
            receipt = job.bootstrap_query
            if receipt is not None and session.target is not None:
                # The scheduler treats matched_tokens as the readiness signal.
                receipt.no_load_needed = session.target <= session.start
                receipt.matched_tokens = session.target
            if session.terminal_at is None:
                handles[key] = handle
                pending.add(key)
                if job.options.fallback_on_timeout and session.reason == "deadline":
                    fallback.add(key)
                    continue
                if job.options.fallback_on_timeout and session.deadline is not None:
                    # "complete" may only mean all reads were submitted. Do
                    # not block admission past the deadline while DMA drains.
                    if now >= session.deadline:
                        fallback.add(key)
                        continue
                    self._next_deadline = min(self._next_deadline, session.deadline)
                if receipt is None and session.target is None:
                    backlog += 1
                if session.read_started_at is not None and session.target is not None and read_p90 is not None:
                    reading[key] = (session.read_started_at + read_p90,
                                    max(0, session.target - session.start))
                continue
            # snapshot() clips spans to backend.result_end, including the
            # last jointly valid Mamba checkpoint on a partial transfer.
            if key in self._state.ready:
                handles[key] = handle
                ready[key] = self._state.ready[key]
                continue
            snap = c.snapshot(handle)
            if snap.query_latency_s is not None:
                self.queries.append(snap.query_latency_s)
            if snap.read_latency_s is not None:
                self.reads.append(snap.read_latency_s)
            if not snap.lease_valid or not snap.l3_loaded_spans:
                self.jobs.pop(key)
                c.release(handle)
                continue
            handles[key] = handle
            ready[key] = QueuedPrefetchResult(
                len(job.token_ids), snap.reusable_prefix_end_token if snap.outcome == "complete" else 0,
                snap.l3_loaded_spans,
            )
        self._state = QueuedPrefetchState(
            (c.epoch, self.generation), max(0, c.max_sessions - len(c.sessions)),
            frozenset(pending), MappingProxyType(ready), MappingProxyType(reading),
            _p90(self.queries), backlog > 1, MappingProxyType(handles), frozenset(fallback),
        )
        self._published = revision
