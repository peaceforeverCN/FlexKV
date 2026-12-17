"""Single-owner session scheduler. The backend owns cache plans, not policy.

Backend methods: begin, resolve, reserve, submit_batch, complete, commit,
discard, release. resolve is nonblocking (None means metadata still pending).
An admitted chunk retains credit through commit/discard, including out-of-order
completion. Transport-accepted work is never cancelled or forgotten.
"""

from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass, field, replace
import logging
import time
import uuid
from typing import Any, Dict, Optional

from .budget import RobustStorageBandwidthTracker
from .policy import freeze_policies, get_policy
from .types import (
    PrefetchCapacityExhausted,
    PrefetchAdmissionClosed,
    PrefetchSessionCapacityExhausted,
    PrefetchHandle,
    PrefetchOptions,
    PrefetchSnapshot,
)


class _StorageMetricsSnapshot(dict):
    """Read-only owner state, serialized as a plain dict for older peers."""

    def _readonly(self, *args, **kwargs):
        raise TypeError("prefetch storage metrics snapshots are read-only")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _readonly

    def __reduce__(self):
        return dict, (dict(self),)


@dataclass
class ChunkRead:
    submitted_at: float
    expected_s: float
    stall_at: float
    stalled: bool = False
    completed_at: Optional[float] = None


@dataclass
class Session:
    handle: PrefetchHandle
    options: PrefetchOptions
    created: float
    deadline: Optional[float]
    context: Any
    target: Optional[int] = None
    start: int = 0
    cursor: int = 0
    committed: int = 0
    chunks: OrderedDict = field(default_factory=OrderedDict)
    spans: list = field(default_factory=list)
    reason: Optional[str] = None
    sealed_seq: Optional[int] = None
    submitted: int = 0
    version: int = 0
    terminal_at: Optional[float] = None
    released: bool = False
    error: Optional[str] = None
    discard_result: bool = False
    sealed_at: Optional[float] = None
    read_budget_s: float = 0.0
    query_latency_s: Optional[float] = None
    read_started_at: Optional[float] = None
    read_latency_s: Optional[float] = None
    target_cap: Optional[int] = None


class PrefetchCoordinator:
    def __init__(
        self,
        backend,
        *,
        clock=time.monotonic,
        max_sessions=128,
        max_reserved_bytes=512 * 1024 * 1024,
        result_ttl_s=60.0,
        max_batch_graphs=32,
        epoch=None,
    ):
        if (
            max_sessions <= 0
            or max_reserved_bytes <= 0
            or max_batch_graphs <= 0
            or result_ttl_s <= 0
        ):
            raise ValueError("prefetch runtime limits must be positive")
        self.backend = backend
        self.clock = clock
        self.max_sessions = max_sessions
        self.max_reserved_bytes = max_reserved_bytes
        self.result_ttl_s = result_ttl_s
        self.max_batch_graphs = max_batch_graphs
        self.epoch = epoch or uuid.uuid4().hex
        self._sample_epoch = self.epoch
        self._sample_epoch_started_ns = time.monotonic_ns()
        self._sample_seq = 0
        self.sessions: Dict[PrefetchHandle, Session] = OrderedDict()
        # Released/expired terminal snapshots only: never retain a context or
        # charge an admission slot after the caller has relinquished its lease.
        self.expired = OrderedDict()
        self.graphs = {}
        self.reserved_bytes = 0
        self.storage = RobustStorageBandwidthTracker()
        self.chunk_reads: Dict[int, ChunkRead] = {}
        self.stalled_chunks = 0
        self.partial_fetch_sessions = 0
        self.partial_fetch_saved_tokens = 0
        self._storage_metrics_key = None
        self._storage_metrics_snapshot = None
        self._next_id = 0
        self.accepting = True
        freeze_policies()

    def start(self, tokens, options=None, namespace=None, client_id=0, *,
              prepared_prefix=None, query_context=None):
        options = options or PrefetchOptions()
        options.validate()
        if not self.accepting:
            raise PrefetchAdmissionClosed("prefetch admission is closed")
        self.reap()
        # Include retained result leases in the admission bound.
        if len(self.sessions) >= self.max_sessions:
            raise PrefetchSessionCapacityExhausted("prefetch session capacity exhausted")
        handle = PrefetchHandle(self.epoch, self._next_id)
        self._next_id += 1
        now = self.clock()
        if query_context is not None and not options.bootstrap_query:
            raise ValueError("query_context requires bootstrap_query")
        context = query_context
        if context is None:
            context = self.backend.begin(
                tokens, namespace, client_id, options,
                **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
            )
        adopt = getattr(self.backend, "adopt", None)
        if query_context is not None and adopt is None:
            raise ValueError("backend cannot adopt a prefetch query")
        if adopt is not None:
            try:
                context = adopt(
                    context, tokens, namespace, client_id, options, prepared_prefix=prepared_prefix,
                )
            except Exception:
                self.backend.cancel_unadopted(context)
                raise
        n = max(0, len(tokens) - options.candidate_start_token)
        deadline = (
            now + options.budget(n)
            if options.policy == "timeout" and not options.bootstrap_query else None
        )
        self.sessions[handle] = Session(
            handle, options, now, deadline, context, read_budget_s=options.budget(n)
        )
        return handle

    def _get(self, handle):
        if not isinstance(handle, PrefetchHandle) or handle.epoch != self.epoch:
            raise KeyError("unknown or stale prefetch handle")
        return self.sessions[handle]

    def seal(self, session, reason):
        if session.reason is None:
            session.reason = reason
            session.sealed_at = self.clock()
            session.sealed_seq = session.submitted
            session.version += 1
            self.backend.cancel_query(session.context)

    def stop(self, handle, reason="request_abort"):
        if handle in self.expired:
            return self.expired[handle]
        session = self._get(handle)
        self.seal(session, reason)
        if reason in ("reset", "shutdown"):
            session.discard_result = True
            if session.terminal_at is not None:
                self._retire(session)
        self._finalize(session)
        return self.snapshot(handle)

    def cap_target(self, handle, end_token: int) -> Optional[int]:
        """Bound future reads of one live lease without touching claimed pages.

        Return the effective cap (not a reusable-hit receipt) or None if the
        owner did not accept one. Duplicate and looser requests are idempotent.
        """
        if type(end_token) is not int or end_token < 0:
            raise ValueError("prefetch cap must be a nonnegative integer token end")
        session = self.sessions.get(handle)
        if session is None or session.released or session.discard_result:
            return None
        if (
            session.reason is not None
            or session.target is None
            or end_token >= session.target
        ):
            return session.target_cap
        block = self.backend.block_size
        floor = max(
            session.cursor, session.start + max(block, session.options.min_load_tokens)
        )
        if session.options.swa_aware or session.options.mamba_aware:
            context = session.context
            with context.query_lock:
                checkpoints = context.checkpoints
                index = bisect_left(checkpoints, max(floor, end_token))
                if index == len(checkpoints):
                    return session.target_cap
                cap = checkpoints[index]
        else:
            cap = max(end_token // block * block, (floor + block - 1) // block * block)
        if cap >= session.target:
            return session.target_cap
        if session.target_cap is None:
            self.partial_fetch_sessions += 1
        self.partial_fetch_saved_tokens += session.target - cap
        session.target = session.target_cap = cap
        session.version += 1
        # Do not seal or cancel here: accept only the future reserve boundary.
        # Normal convergence waits for the metadata future, and in-flight or
        # transport-unknown chunks keep ownership until real completion.
        return cap

    def demand(self, handles):
        for handle in handles:
            if handle in self.expired:
                continue
            session = self._get(handle)
            reason = get_policy(session.options.policy)(
                "demand", self.clock(), session.deadline
            )
            if reason:
                self.seal(session, reason)

    def _observe_stalls(self):
        now = self.clock()
        for read in self.chunk_reads.values():
            if read.completed_at is None and not read.stalled and now >= read.stall_at:
                read.stalled = True
                self.stalled_chunks += 1
                self.storage.note_stall()

    def _published_storage_metrics(self):
        key = (
            self.reserved_bytes, self.max_reserved_bytes, self.stalled_chunks,
            self.storage.scheduler_visible_bw_bps, self.storage.native_bw_bps,
            self.storage.dev_s, self.storage.stall_ewma,
            self.storage.wasted_bytes, self.storage.completed_bytes,
            self.partial_fetch_sessions, self.partial_fetch_saved_tokens,
        )
        if key != self._storage_metrics_key:
            metrics = self.storage.metrics(
                reserved_bytes=self.reserved_bytes, stalled_chunks=self.stalled_chunks,
            )
            values = dict(vars(metrics))
            values.update(
                scheduler_visible_bw_bps=metrics.scheduler_visible_bw_bps,
                wasted_fetch_ratio=metrics.wasted_fetch_ratio,
                capacity_bytes=self.max_reserved_bytes,
                partial_fetch_sessions=self.partial_fetch_sessions,
                partial_fetch_saved_tokens=self.partial_fetch_saved_tokens,
            )
            self._storage_metrics_snapshot = _StorageMetricsSnapshot(values)
            self._storage_metrics_key = key
        return self._storage_metrics_snapshot

    def storage_metrics(self):
        return dict(self._published_storage_metrics())

    def progress_report(self, handles, *, include_recs_owner_sample=False):
        snapshots = {handle: self.snapshot(handle) for handle in handles}
        metrics = self._published_storage_metrics()
        if not include_recs_owner_sample:
            return snapshots, metrics
        if not self.accepting:  # Reset/drain is not evidence of admission capacity.
            return snapshots, metrics, None
        # Sample even when the counters did not change or no request is active.
        # A local monotonic timestamp also fences stale queued/transported frames.
        now_ns = time.monotonic_ns()
        if self._sample_epoch != self.epoch:  # The owner has completed a reset.
            self._sample_epoch = self.epoch
            self._sample_epoch_started_ns = now_ns
            self._sample_seq = 0
        self._sample_seq += 1
        stamp = (self.epoch, self._sample_epoch_started_ns, self._sample_seq, now_ns)
        return snapshots, metrics, stamp

    def tick(self):
        self._observe_stalls()
        batch = []
        self._yielded_to_caller = False
        runtime = getattr(getattr(self.backend, "engine", None), "_runtime", None)
        checked = 0
        # Rotate active requests for fair bounded admission.
        for handle in list(self.sessions):
            session = self.sessions[handle]
            if session.terminal_at is not None:
                continue
            reason = get_policy(session.options.policy)(
                "tick", self.clock(), session.deadline
            )
            if reason:
                self.seal(session, reason)
            self._commit_ready(session)
            self._finalize(session)
            if session.reason is not None:
                continue
            # Resolving and sealing claim no graph budget, so they must not
            # queue behind max_batch_graphs claimants. Otherwise a request whose
            # outcome is already decided -- notably one the store cannot serve
            # at all -- waits whole ticks to learn it has nothing to wait for,
            # and keeps blocking admission while it waits.
            self._converge(session)
            if session.reason is not None or session.terminal_at is not None:
                self.sessions.move_to_end(handle)
                continue
            if len(batch) >= self.max_batch_graphs or (
                checked and self._yield_for_foreground(runtime)
            ):
                break
            checked += 1
            try:
                chunk = self._plan_and_claim(session)
                if chunk is not None:
                    batch.append(chunk)
            except PrefetchCapacityExhausted:
                self.seal(session, "capacity")
                self._finalize(session)
            except Exception as exc:
                session.error = f"{type(exc).__name__}: {exc}"
                self.seal(session, "backend_error")
                self._finalize(session)
            self.sessions.move_to_end(handle)
        if batch:
            # The backend must either accept all descriptors into its bounded
            # outbox or report a known-not-submitted failure. Ambiguous transport
            # failures keep resources retained and make the runtime unhealthy.
            submitted_at = self.clock()
            for chunk in batch:
                expected_s = chunk.nbytes / self.storage.bw_eff_bps
                self.chunk_reads[chunk.graph.graph_id] = ChunkRead(
                    submitted_at, expected_s,
                    submitted_at + self.storage.stall_limit(expected_s),
                )
            self.backend.submit_batch(batch)
            for chunk in batch:
                session = self.graphs[chunk.graph.graph_id]
                if session.read_started_at is None:
                    session.read_started_at = self.clock()
                    session.version += 1
                if (session.options.bootstrap_query and session.options.policy == "timeout"
                        and session.deadline is None):
                    session.deadline = self.clock() + session.read_budget_s
        self.reap()
        return len(batch)

    def _yield_for_foreground(self, runtime):
        if runtime is not None and (
            runtime._callers_waiting > 0 or not runtime.commands.empty()
        ):
            self._yielded_to_caller = True
            return True
        return False

    def converge(self):
        """Publish every outcome that needs no reservation.

        Callable from a control round trip so a caller learns a decided outcome
        without waiting for the next tick. Deliberately excludes _commit_ready:
        a cache mutation failure there has ambiguous ownership and must stop the
        runtime, not surface as one caller's RPC error.
        """
        self._observe_stalls()
        for handle in list(self.sessions):
            session = self.sessions.get(handle)
            if session is not None:
                self._converge(session)

    def _converge(self, session):
        """Advance a session as far as costs no reservation.

        Resolve a finished metadata query and seal whatever that decides, so
        the outcome becomes visible at the next poll rather than the next tick
        that happens to still have graph budget for this session. Reservation
        stays in _plan_and_claim: it allocates staging under the cache lock,
        which does not belong on a control round trip.
        """
        if session.terminal_at is not None or session.reason is not None:
            self._finalize(session)
            return False
        deadline = session.deadline
        # PP bootstrap has an independent metadata budget. Once the query
        # settles, a queued reservation does not consume the read budget.
        # seal() requests cancellation; _finalize still waits for actual drain.
        if (
            deadline is None
            and session.options.bootstrap_query
            and session.options.fallback_on_timeout
            and not self._remote_query_settled(session)
        ):
            deadline = session.created + session.read_budget_s
        reason = get_policy(session.options.policy)("tick", self.clock(), deadline)
        if reason:
            self.seal(session, reason)
            self._finalize(session)
            return False
        try:
            if not session.submitted:
                settled = self._remote_query_settled(session)
                bounds = self.backend.resolve(session.context)
                if bounds is None:
                    return False
                if bounds[0] == bounds[1] and not settled:
                    settled = self._remote_query_settled(session)
                    bounds = self.backend.resolve(session.context)
                    if bounds is None or (bounds[0] == bounds[1] and not settled):
                        return False
                if session.target_cap is not None:
                    start, end = bounds
                    # Preserve the planner's recheck of the live L2 prefix. A
                    # new local hit can move the start beyond the cap, but must
                    # not cause any extra read or a fabricated L3 result.
                    end = max(start, min(end, session.target_cap))
                    if end - start < session.options.min_load_tokens:
                        end = start
                    bounds = (start, end)
                if (session.start, session.target) != bounds:
                    session.start, session.target = bounds
                    session.cursor = session.committed = session.start
                    session.version += 1
            else:
                self._extend_remote_target(session)
            if session.query_latency_s is None and self._remote_query_settled(session):
                elapsed = getattr(session.context, "query_latency_s", None)
                session.query_latency_s = (
                    elapsed if elapsed is not None else max(0.0, self.clock() - session.created)
                )
                session.version += 1
            if session.cursor >= session.target:
                if not self._remote_query_settled(session):
                    return False
                self._extend_remote_target(session)
                if session.cursor >= session.target:
                    self.seal(session, "complete")
                    self._finalize(session)
                    return False
        except PrefetchCapacityExhausted:
            self.seal(session, "capacity")
            self._finalize(session)
            return False
        except Exception as exc:
            session.error = f"{type(exc).__name__}: {exc}"
            self.seal(session, "backend_error")
            self._finalize(session)
            return False
        return True

    def _extend_remote_target(self, session):
        if (
            session.target is None
            or session.reason is not None
            or session.target_cap is not None
        ):
            return
        progress = getattr(self.backend, "remote_match_tokens", None)
        if progress is None:
            return
        end = progress(session.context)
        if (end is not None and end > session.target
                and end - session.start >= session.options.min_load_tokens):
            session.target = end
            session.version += 1

    @staticmethod
    def _remote_query_settled(session):
        future = getattr(session.context, "future", None)
        return future is None or future.done()

    def _plan_and_claim(self, session):
        """Reserve one chunk and record ownership before handing it to IPC."""
        if not self._converge(session):
            return None
        if len(session.chunks) >= session.options.max_inflight_chunks:
            return None
        chunk = self.backend.reserve(
            session.context,
            session.cursor,
            session.target,
            session.options,
            self.max_reserved_bytes - self.reserved_bytes,
        )
        if chunk is None:
            # Inflight graphs hold temporary credits; permanent pin pressure
            # still stops once those graphs have drained.
            if not session.chunks and not self.reserved_bytes:
                self.seal(session, "capacity")
                self._finalize(session)
            return None
        # Planning may have consumed time: check again at CLAIMED.
        reason = get_policy(session.options.policy)(
            "tick", self.clock(), session.deadline
        )
        if reason:
            self.backend.discard(session.context, chunk)
            self.seal(session, reason)
            self._finalize(session)
            return None
        if (
            chunk.begin != session.cursor
            or chunk.end <= chunk.begin
            or chunk.end > session.target
        ):
            self.backend.discard(session.context, chunk)
            raise RuntimeError("invalid prefetch chunk span")
        if chunk.nbytes > self.max_reserved_bytes - self.reserved_bytes:
            self.backend.discard(session.context, chunk)
            raise RuntimeError("prefetch backend exceeded reservation budget")
        session.chunks[chunk.graph.graph_id] = chunk
        self.graphs[chunk.graph.graph_id] = session
        self.reserved_bytes += chunk.nbytes
        session.cursor = chunk.end
        session.submitted += 1
        session.version += 1
        if self._remote_query_settled(session):
            self._converge(session)
        return chunk

    def on_completion(self, completion):
        session = self.graphs.get(completion.graph_id)
        if session is None:
            return False
        chunk = session.chunks[completion.graph_id]
        self.backend.complete(chunk, completion)
        read = self.chunk_reads.get(completion.graph_id)
        if read is not None and chunk.done and read.completed_at is None:
            read.completed_at = self.clock()
            if read.stalled:
                self.stalled_chunks -= 1
        session.version += 1
        return True

    def _commit_ready(self, session):
        if getattr(self, "fatal_error", None) is not None:
            raise self.fatal_error
        while session.chunks:
            graph_id, chunk = next(iter(session.chunks.items()))
            if not chunk.done:
                break
            discard = session.discard_result or chunk.begin != session.committed
            end = chunk.begin
            if discard:
                self.backend.discard(session.context, chunk)
            else:
                try:
                    end = self.backend.commit(session.context, chunk)
                except Exception as exc:
                    # A cache mutation failure has ambiguous ownership; stop the
                    # runtime instead of double-freeing partially inserted data.
                    session.error = f"publication failure: {exc}"
                    self.fatal_error = exc
                    raise
                if not chunk.begin <= end <= chunk.end:
                    raise RuntimeError("invalid published prefetch prefix")
                if end > chunk.begin:
                    self._add_span(session, chunk.begin, end)
                session.committed = end
                if end != chunk.end and session.reason in (None, "complete"):
                    session.reason = "partial_read"
                    session.sealed_seq = session.submitted
                    if session.sealed_at is None:
                        session.sealed_at = self.clock()
                    self.backend.cancel_query(session.context)
            read = self.chunk_reads.pop(graph_id, None)
            if read is not None:
                block_size = getattr(self.backend, "block_size", 0)
                block_bytes = getattr(self.backend, "block_bytes", 0)
                if block_size > 0 and block_bytes > 0:
                    committed_bytes = min(chunk.nbytes, (end - chunk.begin) // block_size * block_bytes)
                    if end == chunk.end:
                        checkpoint = getattr(chunk, "checkpoint_completion", None)
                        outcomes = getattr(checkpoint, "block_results", None)
                        if (getattr(chunk, "checkpoint_op_id", None) is None
                                or (outcomes == (True,) and not getattr(checkpoint, "failed", False))):
                            committed_bytes = chunk.nbytes
                else:
                    committed_bytes = chunk.nbytes * (end - chunk.begin) // (chunk.end - chunk.begin)
                visible_at = self.clock() if committed_bytes else read.completed_at
                if visible_at is None:
                    visible_at = self.clock()
                result = getattr(chunk, "completion", None)
                self.storage.record_chunk(
                    chunk.nbytes, max(0.0, visible_at - read.submitted_at),
                    committed_bytes=committed_bytes, expected_s=read.expected_s,
                    native_bw_bps=getattr(result, "native_bw_bps", 0.0),
                    read_failed=not discard and committed_bytes < chunk.nbytes,
                    timed_out=session.reason == "deadline", stall_observed=read.stalled,
                )
            self.reserved_bytes -= chunk.nbytes
            del session.chunks[graph_id]
            self.graphs.pop(graph_id, None)
            session.version += 1

    @staticmethod
    def _add_span(session, begin, end):
        last = len(session.spans) - 1
        if last >= 0 and session.spans[last][1] == begin:
            session.spans[last] = (session.spans[last][0], end)
        else:
            session.spans.append((begin, end))

    def _finalize(self, session):
        if (session.reason is None or session.chunks or session.terminal_at is not None
                or not self._remote_query_settled(session)):
            return
        session.terminal_at = self.clock()
        if session.read_started_at is not None and session.reason == "complete":
            session.read_latency_s = max(
                0.0, session.terminal_at - session.read_started_at
            )
        session.version += 1
        logging.getLogger(__name__).info(
            "[FlexKV-Prefetch] epoch=%s session_id=%d policy=%s reason=%s "
            "submitted_chunks=%d sealed_submit_seq=%d loaded_tokens=%d "
            "elapsed_ms=%.3f drain_ms=%.3f error=%r",
            session.handle.epoch,
            session.handle.session_id,
            session.options.policy,
            session.reason,
            session.submitted,
            session.sealed_seq,
            self.snapshot(session.handle).loaded_tokens,
            (session.terminal_at - session.created) * 1000,
            (
                session.terminal_at
                - (
                    session.sealed_at
                    if session.sealed_at is not None
                    else session.terminal_at
                )
            )
            * 1000,
            session.error,
        )
        if session.released or session.discard_result:
            self._retire(session)

    def _retire(self, session):
        """Return admission credit, retaining only an unprotected snapshot.

        Claimed graphs must have drained before their context can be released.
        An unconsumed terminal lease stays in sessions until release or TTL;
        tombstones instead have a separate, bounded history budget.
        """
        if session.terminal_at is None or session.chunks:
            raise RuntimeError("cannot retire an undrained prefetch session")
        session.version += 1
        snapshot = replace(self.snapshot(session.handle), lease_valid=False)
        self.backend.release(session.context)
        del self.sessions[session.handle]
        self.expired[session.handle] = snapshot
        while len(self.expired) > self.max_sessions * 4:
            self.expired.popitem(last=False)

    def release(self, handle):
        if handle not in self.sessions:
            return
        session = self._get(handle)
        if session.released:
            return
        session.released = True
        self.seal(session, "request_abort")
        session.version += 1
        if session.terminal_at is not None:
            self._retire(session)
        else:
            # A query-only session has nothing to drain. Inflight sessions
            # remain in the ledger until tick finalizes their last graph.
            self._finalize(session)

    def snapshot(self, handle):
        if handle in self.expired:
            return replace(self.expired[handle], storage_metrics=self._published_storage_metrics())
        session = self._get(handle)
        terminal = session.terminal_at is not None
        state = "terminal" if terminal else ("draining" if session.reason else "active")
        if session.target is None and not session.reason:
            state = "planning"
        reusable_end = self.backend.result_end(session.context, session.committed)
        spans = tuple(
            (begin, min(end, reusable_end))
            for begin, end in session.spans
            if begin < reusable_end
        )
        outcome = None
        if terminal:
            if session.reason in ("request_abort", "reset", "shutdown"):
                outcome = "aborted"
            elif session.error:
                outcome = "partial" if spans else "failed"
            elif session.target is not None and reusable_end == session.target:
                outcome = "complete" if spans else "empty"
            else:
                outcome = "partial" if spans else "empty"
        read_claimed = bool(
            session.target is not None
            and session.target > session.start
            and session.cursor >= session.target
            and self._remote_query_settled(session)
            and session.reason in (None, "complete")
            and session.read_started_at is not None
        )
        return PrefetchSnapshot(
            handle,
            session.version,
            state,
            terminal,
            outcome,
            session.reason,
            session.target,
            reusable_end,
            spans,
            len(session.chunks),
            sum(c.nbytes for c in session.chunks.values()),
            session.submitted,
            session.sealed_seq,
            not session.released and not session.discard_result,
            session.error,
            query_latency_s=session.query_latency_s,
            read_started_at=session.read_started_at,
            read_latency_s=session.read_latency_s,
            planned_start_token=session.start,
            read_complete=read_claimed and all(chunk.done for chunk in session.chunks.values()),
            storage_metrics=self._published_storage_metrics(),
            read_claimed=read_claimed,
            applied_target_cap=(session.target_cap
                                if not session.released and not session.discard_result else None),
        )

    def next_wakeup(self, poll_s):
        """Keep active work moving; retained results only need their TTL timer."""
        now = self.clock()
        delay = None
        for session in self.sessions.values():
            if session.terminal_at is None:
                return poll_s
            expiry = max(0, session.terminal_at + self.result_ttl_s - now)
            delay = expiry if delay is None else min(delay, expiry)
        return delay

    def reap(self):
        now = self.clock()
        for handle, session in list(self.sessions.items()):
            if session.terminal_at is None:
                continue
            if now - session.terminal_at >= self.result_ttl_s:
                self.release(handle)
                self.expired[handle] = replace(
                    self.snapshot(handle),
                    version=session.version + 1,
                    state="expired",
                    outcome="expired",
                    lease_valid=False,
                    reusable_prefix_end_token=0,
                    l3_loaded_spans=(),
                )
                # release() already retired the context and bounded the history.

    def stop_all(self, reason):
        self.accepting = False
        for handle in list(self.sessions):
            self.stop(handle, reason)
        cancel_pending = getattr(self.backend, "cancel_unadopted_queries", None)
        if cancel_pending is not None:
            cancel_pending()

    @property
    def drained(self):
        return (not self.graphs and all(
            self._remote_query_settled(session) for session in self.sessions.values()
        ) and getattr(self.backend, "metadata_drained", True))
