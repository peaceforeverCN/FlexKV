"""Single-node PP prefetch admission for the SGLang scheduler."""

from dataclasses import replace
from queue import Full
from threading import Lock
import logging
import os
import time

from flexkv.common.block import as_immutable_int64_tokens
from flexkv.integration.sglang.comm import FlexKVScatterChannel
from flexkv.prefetch.queued import BootstrapQuery, QueuedPrefetchRequest

logger = logging.getLogger(__name__)


class PPPrefetchMixin:
    _queued_prefetch_enabled = False
    supports_queued_prefetch_error_fail_open = True

    def enable_queued_prefetch(self, *, pp_three_stage=False):
        """Negotiate once. Only the sync leader owns prefetch sessions."""
        ctx = self._sync_ctx
        self._queued_prefetch_enabled = False
        self._pp_owner = None
        self._pp_commands = []
        self._pp_lock = Lock()
        self._pp_releases = set()
        self._pp_job_id = 0
        self._pp_wait_ms = 0
        self._pp_deadlines = {}
        self._pp_waiting = set()
        self._queued_prefetch_pending = {}
        self._queued_prefetch_ready = {}
        # Local lookup/cancel may forget a row between two broadcasts.
        # Keep the previous wire image intact on every rank until the next delta.
        self._pp_synced_ready = {}
        self._pp_visible = {}
        error = None
        if ctx.is_sync_leader:
            try:
                if (not pp_three_stage or ctx.pp_size <= 1 or ctx.is_cross_node_pp
                        or not self._chunked_prefetch or not self._prefetch_enabled
                        or self._chunked_prefetch_options.policy != "timeout"
                        or getattr(self, "_server_client_mode", False)):
                    raise ValueError("PP prefetch requires embedded single-node PP and chunked timeout")
                self._pp_owner = self.kv_manager.enable_queued_prefetch()
            except Exception as exc:
                error = str(exc) or type(exc).__name__
        self.sync_queued_prefetch(error=error)
        self._queued_prefetch_enabled = True

    @property
    def is_queued_prefetch_leader(self):
        return self._sync_ctx.is_sync_leader

    def configure_queued_prefetch_wait(self, wait_ms, throughput):
        if wait_ms < 0 or throughput <= 0:
            raise ValueError("Invalid prefetch wait settings")
        self._pp_wait_ms = wait_ms
        self._pp_throughput = throughput

    def should_wait_for_queued_prefetch(self, rid):
        return rid in self._pp_waiting

    def make_queued_prefetch(self, rid, token_ids, candidate_start_token, namespace=None, *, min_load_tokens=0):
        tokens = as_immutable_int64_tokens(token_ids)
        prefix = self._prepared_prefix_for(rid)
        if prefix is not None and not prefix.covers(tokens, self.page_size, namespace):
            prefix = None
        options = replace(self._chunked_prefetch_options, candidate_start_token=candidate_start_token,
                          min_load_tokens=min_load_tokens, swa_aware=self._swa_kv_pool is not None,
                          mamba_aware=self.has_mamba)
        with self._pp_lock:
            self._pp_job_id += 1
            return QueuedPrefetchRequest(self._pp_job_id, rid, tokens, options,
                                         tuple(namespace) if namespace else None, prefix)

    def prepare_bootstrap_prefetch(self, job, prefix_tokens, *, prepared_prefix=None):
        prefix = prepared_prefix or job.prepared_prefix
        if prefix is None:
            prefix = self.prepare_tokenizer_prefix(prefix_tokens, job.namespace)
            self.bind_tokenizer_prefix(job.rid, prefix)
        if not prefix.covers(job.token_ids, self.page_size, job.namespace):
            raise ValueError("Bootstrap prefix does not cover the queued request")
        return replace(job, prepared_prefix=prefix, options=replace(job.options, bootstrap_query=True),
                       bootstrap_query=BootstrapQuery())

    @property
    def inflight_queued_prefetch_job_ids(self):
        with self._pp_lock:
            return frozenset(key for _, ids in self._pp_commands for key in ids)

    @property
    def can_submit_tokenizer_prefetch(self):
        return self.is_queued_prefetch_leader and not self.inflight_queued_prefetch_job_ids

    def observe_queued_prefetch(self):
        # Tokenizer reads the immutable view without consuming scheduler acks.
        considered = set()
        with self._pp_lock:
            while self._pp_commands and self._pp_commands[0][0].done():
                future, _ = self._pp_commands.pop(0)
                considered.update(future.result())
            return self._pp_owner.state, considered, len(self._pp_commands) < 2, self._pp_owner.batch_limit

    def submit_queued_prefetch(self, candidates, releases):
        with self._pp_lock:
            self._pp_releases.update(releases)
            if len(self._pp_commands) >= 2:
                return False
            if not candidates and not self._pp_releases:
                return True
            try:
                future = self._pp_owner.submit(candidates, frozenset(self._pp_releases))
            except Full:
                return False
            self._pp_releases.clear()
            self._pp_commands.append((future, frozenset(job.job_id for job in candidates)))
            return True

    def _pp_admission(self, state, visible, submitted):
        pending, ready, waiting, deadlines, fallback = {}, {}, set(), {}, {}
        now = time.monotonic()
        for key, rid in visible:
            if key in state.ready:
                ready[rid] = (key, state.ready[key])
            elif key in state.fallback:
                fallback[rid] = key
            elif key in state.pending or key in submitted:
                pending[rid] = key
                if self._pp_wait_ms and key in state.reading:
                    eta, tokens = state.reading[key]
                    budget = min(self._pp_wait_ms / 1000, tokens / self._pp_throughput)
                    deadlines[key] = self._pp_deadlines.get(key, now + budget)
                    if now <= eta <= deadlines[key]:
                        waiting.add(rid)
        self._pp_deadlines = deadlines
        # Retained spans can be large. Transmit them once per change, while
        # keeping the same single collective even on an empty scheduler tick.
        previous = self._pp_synced_ready
        changed = {rid: result for rid, result in ready.items() if previous.get(rid) != result}
        return dict(pending=pending, ready=changed, retired=tuple(previous.keys() - ready.keys()),
                    waiting=waiting, fallback=fallback)

    def sync_queued_prefetch(self, state=None, visible_jobs=(), *, submitted=(), error=None,
                             allow_fail_open=False):
        """All ranks participate once per scheduling tick, including empty ticks."""
        frame = {}
        if self.is_queued_prefetch_leader:
            if state is not None and error is None:
                try:
                    frame = self._pp_admission(state, visible_jobs, submitted)
                except Exception as exc:
                    error = str(exc) or type(exc).__name__
            if error:
                if allow_fail_open and os.getenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1") == "1":
                    logger.warning("Bypassing PP prefetch: %s", error)
                    frame = dict(bypass=True)
                else:
                    frame = dict(error=error)
        if self._sync_ctx.needs_sync:
            frame = self._sync_ctx.scatter(frame, channel=FlexKVScatterChannel.PREFETCH_BATCH)
        if frame.get("error"):
            raise RuntimeError(frame["error"])
        self._queued_prefetch_pending = dict(frame.get("pending", {}))
        if "retired" not in frame:
            self._pp_synced_ready.clear()
        for rid in frame.get("retired", ()):
            self._pp_synced_ready.pop(rid, None)
        self._pp_synced_ready.update(frame.get("ready", {}))
        self._queued_prefetch_ready = self._pp_synced_ready.copy()
        self._pp_waiting = set(frame.get("waiting", ()))
        self._pp_visible = dict(self._queued_prefetch_pending)
        self._pp_visible.update(frame.get("fallback", {}))
        self._pp_visible.update((rid, item[0]) for rid, item in self._queued_prefetch_ready.items())
        return bool(frame.get("bypass"))

    def queued_prefetch_prefix_end(self, rid, query_tokens):
        entry = self._queued_prefetch_ready.get(rid)
        if entry is not None and entry[1].queried_tokens == query_tokens:
            return entry[1].completed_prefix_end
        return 0

    def peek_prefetch_local_batch(self, request_ids):
        """Read completed leases locally, without changing demand or ownership."""
        if not self.is_prefetch_leader or not self._prefetch_enabled:
            return {}
        hints = {}
        for rid in request_ids:
            if self._queued_prefetch_enabled:
                record = self._queued_prefetch_ready.get(rid)
                ready = record[1] if record else None
                hints[rid] = (rid in self._queued_prefetch_pending,
                              max((b for _, b in ready.l3_loaded_spans),
                                  default=ready.completed_prefix_end) if ready else 0)
            else:
                entry = self._prefetch_sessions.get(rid)
                if entry is None:
                    continue
                snapshot = entry.get("progress")
                done = self._queued_prefetch_terminal(snapshot)
                end = (snapshot.reusable_prefix_end_token
                       if done and self._chunked_prefetch and snapshot.lease_valid else 0)
                hints[rid] = (not done, end)
        return hints

    def _pp_forget(self, rid):
        key = self._pp_visible.pop(rid, None)
        self._queued_prefetch_pending.pop(rid, None)
        self._queued_prefetch_ready.pop(rid, None)
        self._pp_waiting.discard(rid)
        if key is not None and self.is_queued_prefetch_leader:
            with self._pp_lock:
                self._pp_releases.add(key)

    def _reset_pp_prefetch(self):
        with self._pp_lock:
            if self._pp_owner is not None:
                self._pp_owner.reset()
            self._pp_commands.clear()
            self._pp_releases.clear()
            self._pp_visible.clear()
            self._pp_waiting.clear()
            self._pp_deadlines.clear()
            self._queued_prefetch_pending.clear()
            self._pp_synced_ready.clear()
            self._queued_prefetch_ready.clear()
