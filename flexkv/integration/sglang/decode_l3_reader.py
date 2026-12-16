"""Stage byte-verified Store pages before Decode commits a prefix to Prefill."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import math
import operator
import os
import tempfile
import threading
import time
from array import array
from collections import Counter, deque
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import torch

from flexkv.transfer.host_buffer import DecodeL3HostBuffer, DecodeL3HostPolicy, DecodeL3HostRetainedError

from .decode_l3_cost_model import DecodeL3CostModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PullSettings:
    wave_pages: int = 16
    get_wave_pages: int | None = None
    get_concurrency: int = 4
    host_slots: int = 2
    slot_bytes: int = 384 << 20
    max_inflight: int = 1
    pod_max_inflight: int = 2
    wait_budget_s: float = 0.0
    bw_limit_mbps: float = 0.0  # Decimal MB/s.
    cooldown_s: float = 30.0
    failure_threshold: int = 3
    window_size: int = 16
    error_rate: float = 0.5
    h2d_timeout_s: float = 30.0
    prefetch_timeout_s: float = 30.0
    pod_lock_dir: str | None = None
    cost_model: bool = False
    min_pull_pages: int = 4
    min_commit_pages: int = 2
    slot_reserve_pages: int = 64
    probe_wave_pages: int = 16
    cold_hit_threshold: float = 0.20
    pd_rdma_bw_mbps: float = 5000.0
    min_net_gain_ms: float = 0.25
    max_decode_load: float = 0.90
    max_wedged_slots: int = 2  # Full-size backups; recovery reserves at most one small wave separately.
    max_wedged_workers: int | None = None  # Defaults to max_wedged_slots.
    scatter_backend: str = "cuda_2d"

    def __post_init__(self):
        if self.scatter_backend not in ("cuda_2d", "torch"):
            raise ValueError("scatter_backend must be 'cuda_2d' or 'torch'")
        if type(self.max_wedged_slots) is not int or self.max_wedged_slots < 0:
            raise ValueError("max_wedged_slots must be a nonnegative integer")
        workers = self.max_wedged_workers
        if workers is not None and (type(workers) is not int or workers < 0):
            raise ValueError("max_wedged_workers must be None or a nonnegative integer")
        for name in (
            "wave_pages",
            "get_wave_pages",
            "get_concurrency",
            "host_slots",
            "slot_bytes",
            "max_inflight",
            "pod_max_inflight",
            "failure_threshold",
            "window_size",
            "min_pull_pages",
            "min_commit_pages",
            "slot_reserve_pages",
            "probe_wave_pages",
        ):
            value = getattr(self, name)
            if name == "get_wave_pages" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.get_concurrency > 8:
            raise ValueError("get_concurrency must be in [1, 8]")
        if not isinstance(self.cost_model, bool):
            raise ValueError("cost_model must be a boolean")
        for name in (
            "wait_budget_s",
            "bw_limit_mbps",
            "cooldown_s",
            "h2d_timeout_s",
            "prefetch_timeout_s",
            "cold_hit_threshold",
            "pd_rdma_bw_mbps",
            "min_net_gain_ms",
            "max_decode_load",
            "error_rate",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not (
            self.cold_hit_threshold <= 1
            and self.pd_rdma_bw_mbps >= 1
            and 0 < self.max_decode_load <= 1
            and 0 < self.error_rate <= 1
            and self.h2d_timeout_s > 0
            and self.prefetch_timeout_s > 0
        ):
            raise ValueError("Invalid Decode L3 reader policy")


class ReaderStatus(str, Enum):
    READY = "READY"
    PENDING = "PENDING"
    FAILED = "FAILED"


class _Bucket:
    def __init__(self, rate_mbps, burst_bytes):
        self.rate = rate_mbps * 1e6
        self.burst = self.credit = burst_bytes
        self.last = time.monotonic()

    def delay(self, size):
        if not self.rate:
            return 0.0
        now = time.monotonic()
        self.credit = min(self.burst, self.credit + self.rate * (now - self.last))
        self.last = now
        if size > self.credit:
            return (size - self.credit) / self.rate
        self.credit -= size
        return 0.0


@dataclass(eq=False)
class _GetWorker:
    job: _Attempt | None = None
    detached: bool = False
    recovery: bool = False


@dataclass(eq=False)
class _Attempt:
    slot: int
    host: torch.Tensor | None
    start: int
    target_end: int
    ready: int
    deadline: float
    decode_load: float
    suffix_tokens: int
    wait_started_at: float | None = None
    stop_get: threading.Event = field(default_factory=threading.Event)
    get_done: bool = False
    worker: _GetWorker | None = None
    in_store: bool = False
    get_fault: bool = False
    wedged: bool = False
    fetched_pages: int = 0
    cancelled: bool = False
    retired: bool = False
    commit_pages: int = 0
    adopted_pages: int = 0
    copy_deadline: float = 0.0
    copy_drained: bool = True  # Remains false until the DMA fence is proved complete.
    copy_fault: bool = False
    pod_slot: int | None = None
    unproven_copy: object = None


class DecodeL3Reader:
    """Bounded registered host storage per rank; scatter and Store use separate daemon lanes.

    Layout provides ``page_size``, ``page_bytes``, ``keys(req, start, end)`` and
    ``scatter(cpu_pages, full_page_ids, *, stream)``. The key request is a snapshot
    of ``origin_input_ids``, ``extra_key`` and ``cache_salt`` only. Each key identifies
    one byte-verified object per page. Scatter enqueues all device writes on the
    supplied stream (or writes synchronously on CPU). The scheduler owns the
    destination allocation: FAILED does not imply that it is safe to reuse.
    """

    def __init__(self, layout, store, settings=PullSettings(), *, device):
        self.layout, self.store, self.settings = layout, store, settings
        self._cancellable_get = getattr(store, "supports_get_cancellation", False) is True
        self.device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        if self.device.type not in ("cuda", "cpu"):
            raise ValueError("Decode L3 reader requires a CUDA or CPU device")
        self._host_policy = DecodeL3HostPolicy.from_env()
        if self._host_policy.page_bytes and self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.page_size, self.page_bytes = layout.page_size, layout.page_bytes
        if self.page_size <= 0 or self.page_bytes <= 0:
            raise ValueError("Decode L3 layout must have a positive page size and byte width")
        self.slot_pages = settings.slot_bytes // self.page_bytes
        if not self.slot_pages:
            raise ValueError("Decode L3 reader host slot cannot hold a page")
        self.pd_capability = getattr(layout, "pd_capability", None)
        self.supports_resident_dsa = getattr(layout, "supports_resident_dsa", False) is True
        self.cost_model = DecodeL3CostModel(settings, self.slot_pages, self.page_size)
        self.get_wave_pages = min(self.slot_pages, settings.get_wave_pages or settings.wave_pages)
        self.copy_wave_pages = min(self.slot_pages, settings.wave_pages)
        self._get_budget = _Bucket(settings.bw_limit_mbps, self.get_wave_pages * self.page_bytes)
        self._copy_budget = _Bucket(settings.bw_limit_mbps, self.copy_wave_pages * self.page_bytes)
        self._condition = threading.Condition()
        self._jobs = set()
        self._free = list(range(settings.host_slots))
        self._host = None
        self._overflow_hosts = {}
        self._recovery_slot = settings.host_slots + settings.max_wedged_slots
        self._recovery_slot_pages = min(self.get_wave_pages, settings.probe_wave_pages)
        self._recovery_slot_retained = False
        self._registration_pending = False
        self._retained_host_bytes = self._retained_overflow_slots = 0
        self._overflow_retry_at = 0.0
        self._closed = self._closed_drained = self._closed_local_drained = False
        self._quarantine_until = 0.0  # Infinity means this reader must not reopen.
        self._get_queue = deque()
        self._recovery_queue = deque()
        self._get_workers = set()
        self._normal_get_workers = min(settings.get_concurrency, settings.host_slots)
        self._max_wedged_workers = (
            settings.max_wedged_slots if settings.max_wedged_workers is None else settings.max_wedged_workers
        )
        self._copy_queue = deque()
        self._active_h2d = 0
        self._pod_fds = []
        self._pod_owned = set()
        self._cooldown_until = {"store": 0.0, "h2d": 0.0}
        self._errors = Counter()
        self._outcomes = {lane: deque(maxlen=settings.window_size) for lane in self._cooldown_until}
        self.stats = Counter()
        with self._condition:
            for _ in range(self._normal_get_workers):
                if not self._start_get_worker():
                    self.close()
                    break
        for index in range(min(settings.max_inflight, settings.host_slots)):
            threading.Thread(target=self._copy_loop, name=f"decode-l3-h2d-{index}", daemon=True).start()
        threading.Thread(target=self._manage, name="decode-l3-control", daemon=True).start()

    def _allocate_host(self, shape, label):
        return DecodeL3HostBuffer.open(
            shape, store=self.store, device=self.device, policy=self._host_policy, label=label,
        )

    def _manage(self):
        host = None
        pod_fds = []
        try:
            root = Path(
                self.settings.pod_lock_dir or ("/dev/shm" if Path("/dev/shm").is_dir() else tempfile.gettempdir())
            )
            pod = hashlib.sha256(os.environ.get("HOSTNAME", os.uname().nodename).encode()).hexdigest()[:16]
            for i in range(self.settings.pod_max_inflight):
                pod_fds.append(
                    os.open(root / f"flexkv-pull-{pod}-{i}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
                )
            with self._condition:
                if self._closed:
                    return
                self._pod_fds, pod_fds = pod_fds, []
            host = self._allocate_host((self.settings.host_slots, self.slot_pages, self.page_bytes), "reader")
            with self._condition:
                self._host = host
                while not self._closed or self._jobs or self._registration_pending:
                    now = time.monotonic()
                    deadline = math.inf
                    for job in tuple(self._jobs):
                        self._expire(job, now)
                        if self._get_deadline_active(job):
                            deadline = min(deadline, job.deadline)
                        if not job.copy_drained and not job.copy_fault:
                            deadline = min(deadline, job.copy_deadline)
                    if self._closed and not (self._jobs or self._registration_pending):
                        break
                    self._condition.wait(None if deadline == math.inf else max(0, deadline - now))
        except BaseException as exc:
            logger.exception("Decode L3 reader initialization or control failed")
            with self._condition:
                if isinstance(exc, DecodeL3HostRetainedError):
                    self._record_retained_host(exc)
                self.stats["control_errors"] += 1
                self.close()
                self._condition.wait_for(lambda: not self._jobs and not self._registration_pending)
        finally:
            for fd in pod_fds:
                os.close(fd)
            # Only enter native teardown after GET and H2D ownership of every
            # arena is proved gone. Pod locks have their own local drain path.
            if host is not None:
                self._unregister_host(host)
            for slot, extra in self._overflow_hosts.items():
                self._unregister_host(extra, slot=slot)
            with self._condition:
                self._host = None
                self._overflow_hosts.clear()
                self._free.clear()
                self._closed_drained = self._retained_host_bytes == 0
                self._condition.notify_all()

    def _record_retained_host(self, error, *, slot=None):
        self.stats["unregister_errors"] += 1
        self._retained_host_bytes += error.nbytes
        if slot == self._recovery_slot:
            self._recovery_slot_retained = True
        elif slot is not None:
            self._retained_overflow_slots += 1

    def _unregister_host(self, host, *, slot=None):
        try:
            host.release()
        except DecodeL3HostRetainedError as exc:
            with self._condition:
                self._record_retained_host(exc, slot=slot)
            logger.exception("Cannot unregister Decode L3 reader arena; retaining storage")

    def _queue_overflow_slot(self, now, *, recovery=False):
        if self._registration_pending or now < self._overflow_retry_at:
            return
        if recovery:
            # Reserve one probe-wave buffer for the all-normal-workers-wedged
            # case. It is not consumed by ordinary admissions or their backups.
            if not self.settings.max_wedged_slots or self._recovery_slot_retained:
                return
            if self._recovery_slot in self._overflow_hosts:
                return
            slot = self._recovery_slot
        else:
            target = min(sum(job.wedged for job in self._jobs), self.settings.max_wedged_slots)
            allocated = len(self._overflow_hosts) - int(self._recovery_slot in self._overflow_hosts)
            used = allocated + self._retained_overflow_slots
            if used >= target:
                return
            slot = self.settings.host_slots + allocated
        self._registration_pending = True
        try:
            threading.Thread(
                target=self._allocate_overflow_slot, args=(slot,), name="decode-l3-overflow", daemon=True
            ).start()
        except RuntimeError:
            self._overflow_failed()
            self._registration_pending = False
            logger.exception("Cannot start Decode L3 overflow allocator")

    def _overflow_failed(self):
        self.stats["overflow_slot_errors"] += 1
        self._overflow_retry_at = time.monotonic() + max(0.05, self.settings.cooldown_s)

    def _allocate_overflow_slot(self, slot):
        host = None
        published = False
        try:
            recovery = slot == self._recovery_slot
            pages = self._recovery_slot_pages if recovery else self.slot_pages
            host = self._allocate_host((pages, self.page_bytes), "reader recovery" if recovery else "reader overflow")
            with self._condition:
                if not self._closed:
                    self._overflow_hosts[slot] = host
                    self._free.append(slot)
                    published = True
                    counter = "recovery_slots_allocated" if slot == self._recovery_slot else "overflow_slots_allocated"
                    self.stats[counter] += 1
                    self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                if isinstance(exc, DecodeL3HostRetainedError):
                    self._record_retained_host(exc, slot=slot)
                self._overflow_failed()
            logger.exception("Cannot initialize Decode L3 overflow slot")
        finally:
            if host is not None and not published:
                self._unregister_host(host, slot=slot)
            with self._condition:
                self._registration_pending = False
                self._condition.notify_all()

    def _outcome(self, lane, ok):
        history = self._outcomes[lane]
        history.append(ok)
        self._errors[lane] = 0 if ok else self._errors[lane] + 1
        if self._errors[lane] >= self.settings.failure_threshold or (
            len(history) == self.settings.window_size
            and history.count(False) >= self.settings.error_rate * len(history)
        ):
            self._cooldown_until[lane] = time.monotonic() + self.settings.cooldown_s
            self._errors[lane] = 0
            history.clear()
            self.stats[f"{lane}_breaker_trips"] += 1

    def _store_error(self, job, *, timeout=False):
        if not job.get_fault:
            job.get_fault = True
            self.stats["store_timeouts" if timeout else "store_errors"] += 1
            self._outcome("store", False)

    def _start_get_worker(self, *, recovery=False):
        worker = _GetWorker(recovery=recovery)
        self._get_workers.add(worker)
        try:
            name = "decode-l3-get-recovery" if recovery else "decode-l3-get"
            threading.Thread(target=self._get_loop, args=(worker,), name=name, daemon=True).start()
            return True
        except RuntimeError:
            self._get_workers.remove(worker)
            self.stats["get_worker_start_errors"] += 1
            logger.exception("Cannot start Decode L3 GET worker")
            return False

    @staticmethod
    def _worker_wedged(worker):
        return worker.job is not None and worker.job.wedged and worker.job.in_store

    def _normal_worker_available(self):
        return any(
            not (worker.detached or worker.recovery or self._worker_wedged(worker))
            for worker in self._get_workers
        )

    def _repair_get_workers(self):
        if self._closed:
            return
        detached = sum(worker.detached for worker in self._get_workers)
        for worker in tuple(self._get_workers):
            if worker.detached or worker.recovery or not self._worker_wedged(worker):
                continue
            if detached == self._max_wedged_workers or not self._start_get_worker():
                break
            # The old daemon retains its job and registration until the SDK
            # returns. It will never dequeue another job or join its replacement.
            worker.detached = True
            detached += 1
            self.stats["escaped_get_workers"] += 1
        if (
            self._max_wedged_workers
            and not self._normal_worker_available()
            and not any(worker.recovery for worker in self._get_workers)
        ):
            # Keep one separate lane for the all-normal-workers-wedged case,
            # even after the ordinary detachment budget is exhausted. This
            # lane itself is never detached or replaced while it is blocked.
            if self._start_get_worker(recovery=True):
                self.stats["get_recovery_workers_started"] += 1

    def _observe_elapsed(self, lane, seconds):
        elapsed_ms = seconds * 1000
        self.stats[f"{lane}_ms_sum"] += elapsed_ms
        self.stats[f"{lane}_ms_max"] = max(elapsed_ms, self.stats[f"{lane}_ms_max"])
        self.stats[f"{lane}_ms_count"] += 1

    def _copy_error(self, job, *, timeout=False):
        if not job.copy_fault:
            job.copy_fault = True
            self.stats["h2d_timeouts" if timeout else "h2d_errors"] += 1
            self._outcome("h2d", False)
        self._condition.notify_all()

    @staticmethod
    def _get_deadline_active(job):
        # A late wave still owns the raw pointer even after commit or cancel.
        return not job.get_done and not job.get_fault and (not job.stop_get.is_set() or job.in_store)

    def _expire(self, job, now, *, store_returned=False):
        if self._get_deadline_active(job) and now >= job.deadline:
            self._store_error(job, timeout=True)
            if job.in_store and not store_returned:
                job.wedged = True
                self.stats["wedged_gets"] += 1
                if not job.worker.recovery and (
                    sum(worker.detached for worker in self._get_workers) >= self._max_wedged_workers
                ):
                    self.stats["wedged_worker_cap_hits"] += 1
                self._repair_get_workers()
            if not job.commit_pages:
                job.retired = True
            self._stop_get(job)
            self._recycle(job)
        if not job.copy_drained and now >= job.copy_deadline:
            self._copy_error(job, timeout=True)

    def _usable(self, job):
        return job in self._jobs and not job.stop_get.is_set() and not self._closed

    def _is_quarantined(self, now):
        if not self._closed and self._quarantine_until and now >= self._quarantine_until:
            self._quarantine_until = 0.0
            self.stats["quarantine_recoveries"] += 1
        return bool(self._quarantine_until)

    def quarantine(self, pages=0, cooldown_s: float | None = None):
        """Disable new pulls after unsafe destinations; never abandon an active copy fence."""
        if cooldown_s is not None and (
            isinstance(cooldown_s, bool)
            or not isinstance(cooldown_s, (int, float))
            or not math.isfinite(cooldown_s)
            or cooldown_s < 0
        ):
            raise ValueError("Invalid Decode L3 quarantine cooldown")
        with self._condition:
            self.stats["quarantines"] += 1
            self.stats["quarantined_private_pages"] += pages
            until = math.inf if cooldown_s is None else time.monotonic() + cooldown_s
            self._quarantine_until = max(self._quarantine_until, until)
            for job in tuple(self._jobs):
                if not job.commit_pages:
                    self.cancel(job)

    def _take_pod(self, *, probe=False):
        busy = 0
        for index, fd in enumerate(self._pod_fds):
            if index in self._pod_owned:
                busy += 1
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                busy += 1
                continue
            except OSError:
                self.stats["pod_lock_errors"] += 1
                return len(self._pod_fds) if probe else None
            if not probe:
                self._pod_owned.add(index)
                return index
            fcntl.flock(fd, fcntl.LOCK_UN)
        return busy if probe else None

    def _drop_pod(self, job):
        index = job.pod_slot
        if index is not None:
            fcntl.flock(self._pod_fds[index], fcntl.LOCK_UN)
            self._pod_owned.remove(index)
            job.pod_slot = None
            self._active_h2d -= 1
            self._finish_local_close()

    def _finish_local_close(self):
        if self._closed and not self._active_h2d and not self._closed_local_drained:
            for fd in self._pod_fds:
                os.close(fd)
            self._pod_fds.clear()
            self._closed_local_drained = True
            self._condition.notify_all()

    def submit(self, req, start_page, end_page, *, decode_load=None):
        """Take a host slot and freeze the hash input; key construction is off-thread."""
        with self._condition:
            now = time.monotonic()
            if (
                self._closed or self._host is None or self._is_quarantined(now)
                or now < max(self._cooldown_until.values())
            ):
                self.stats["skip_unavailable"] += 1
                return None
            self._repair_get_workers()
            recovery = not self._normal_worker_available()
            if recovery and not any(w.recovery and not self._worker_wedged(w) for w in self._get_workers):
                self.stats["skip_get_workers"] += 1
                return None
            # The recovery-only buffer cannot be consumed by ordinary attempts.
            recovery_free = self._recovery_slot in self._free
            regular_free = len(self._free) - int(recovery_free)
            # Prefer the original arena after it recovers instead of keeping
            # optional slots active on the normal path indefinitely.
            slot = min(self._free) if regular_free else None
            if slot is None and recovery and recovery_free:
                slot = self._recovery_slot
            if slot is None:
                self._queue_overflow_slot(now, recovery=recovery)
                self.stats["skip_host_slots"] += 1
                return None
            tokens = req.origin_input_ids
            pages = self._recovery_slot_pages if slot == self._recovery_slot else self.slot_pages
            end = min(end_page, len(tokens) // self.page_size, start_page + pages)
            if not 0 <= start_page < end:
                return None
            load = getattr(req, "decode_load", 0.0) if decode_load is None else decode_load
            suffix = len(tokens) - end * self.page_size
            if self.settings.cost_model:
                admit, reason = self.cost_model.evaluate_admission(
                    end - start_page,
                    self.page_bytes,
                    regular_free if slot != self._recovery_slot else 1,
                    self.settings.host_slots if slot != self._recovery_slot else 1,
                    self._active_h2d,
                    self.settings.max_inflight,
                    decode_load=load,
                    suffix_tokens=suffix,
                    pod_busy=self._take_pod(probe=True),
                )
                if not admit:
                    self.stats[reason] += 1
                    return None
            # SGLang uses an array; slicing it preserves its compact storage.
            tokens = tokens[: end * self.page_size]
            snapshot = SimpleNamespace(
                origin_input_ids=tokens if isinstance(tokens, array) else tuple(tokens),
                extra_key=getattr(req, "extra_key", None),
                cache_salt=getattr(req, "cache_salt", None),
            )
            host = self._host.tensor[slot] if slot < self.settings.host_slots else self._overflow_hosts[slot].tensor
            deadline = now + self.settings.prefetch_timeout_s
            job = _Attempt(slot, host, start_page, end, start_page, deadline, load, suffix)
            self._free.remove(slot)
            self._jobs.add(job)
            queue = self._recovery_queue if recovery else self._get_queue
            queue.append((job, snapshot))
            if recovery:
                self.stats["get_recovery_attempts"] += 1
            self.stats["prefetch_attempts"] += 1
            self.stats["candidate_pages"] += end - start_page
            self._condition.notify_all()
            return job

    def _get_loop(self, worker):
        queue = self._recovery_queue if worker.recovery else self._get_queue
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closed or worker.detached or queue)
                    if self._closed or worker.detached:
                        return
                    job, req = queue.popleft()
                    worker.job = job
                    job.worker = worker
                self._get(job, req)
                with self._condition:
                    worker.job = job.worker = None
        finally:
            with self._condition:
                self._get_workers.remove(worker)
                self._repair_get_workers()
                self._condition.notify_all()

    def _pace(self, job, nbytes, *, store):
        deadline = job.deadline if store else job.copy_deadline
        budget = self._get_budget if store else self._copy_budget
        with self._condition:
            while not (job.stop_get.is_set() if store else job.cancelled or job.copy_fault):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._expire(job, time.monotonic())
                    return False
                delay = budget.delay(nbytes)
                if not delay:
                    if store:
                        job.in_store = True
                    return True
                self.stats["get_bandwidth_waits" if store else "h2d_bandwidth_waits"] += 1
                self._condition.wait(min(delay, remaining))
        return False

    def _get(self, job, req):
        size = self.page_bytes
        observed = 0
        finished_search = False
        try:
            base = job.host.data_ptr()
            keys = self.layout.keys(req, job.start, job.target_end)
            if len(keys) != job.target_end - job.start:
                raise ValueError("Incorrect number of Decode L3 keys")
            while observed < len(keys):
                with self._condition:
                    if job.stop_get.is_set():
                        break
                    wave = self.cost_model.select_get_wave_pages(self.get_wave_pages, observed)
                batch = keys[observed : observed + wave]
                count = len(batch)
                pointers = [base + (observed + i) * size for i in range(count)]
                sizes = [size] * count
                if not self._pace(job, count * size, store=True):
                    break
                started = time.monotonic()
                try:
                    if self._cancellable_get:
                        result = self.store.get_objects(
                            batch, pointers, sizes, deadline=job.deadline, cancel_event=job.stop_get,
                        )
                    else:
                        result = self.store.get_objects(batch, pointers, sizes)
                except (CancelledError, TimeoutError) as exc:
                    with self._condition:
                        if time.monotonic() >= job.deadline:
                            self.stats["discarded_late_waves"] += 1
                        elif isinstance(exc, CancelledError) and job.stop_get.is_set():
                            self.stats["discarded_cancelled_waves"] += 1
                        else:
                            raise
                    break
                finally:
                    returned = time.monotonic()
                    with self._condition:
                        self._observe_elapsed("store_get", returned - started)
                        self._expire(job, returned, store_returned=True)
                        job.in_store = False
                if len(result) != count or any(s not in ("hit", "miss", "short", "error") for s in result):
                    raise ValueError("Invalid Decode L3 Store result")
                hits = next((i for i, status in enumerate(result) if status != "hit"), count)
                with self._condition:
                    now = time.monotonic()
                    self._expire(job, now)
                    transfer_hits = result.count("hit")
                    job.fetched_pages += transfer_hits
                    if job.get_fault:
                        self.stats["discarded_late_waves"] += 1
                        break
                    if job.stop_get.is_set():
                        self.stats["discarded_cancelled_waves"] += 1
                        break
                    shorts, errors = result.count("short"), result.count("error")
                    self.stats["store_short_objects"] += shorts
                    self.stats["store_transport_error_objects"] += errors
                    if errors:
                        self.stats["store_transport_errors"] += 1
                    if shorts or errors:
                        self._store_error(job)
                    else:
                        self.cost_model.observe_store_wave(
                            count * size, hits, count, returned - started, transfer_hit_pages=transfer_hits
                        )
                    observed += hits
                    job.ready += hits
                    self.stats["prefetched_pages"] += hits
                    self.stats["prefetched_bytes"] += hits * size
                    finished_search = not job.get_fault and (hits < count or observed == len(keys))
                    if job.get_fault or finished_search:
                        break
        except BaseException:
            logger.exception("Decode L3 prefetch failed")
            with self._condition:
                self._store_error(job)
        finally:
            with self._condition:
                if not job.get_fault:
                    if observed or finished_search:
                        self.cost_model.observe_attempt_result(observed, job.target_end - job.start)
                    if finished_search:
                        self._outcome("store", True)
                        if observed < job.target_end - job.start:
                            self.stats["store_partial_hits" if observed else "store_misses"] += 1
                job.get_done = True
                job.in_store = False
                self._recycle(job)
                self._condition.notify_all()

    def should_wait(self, attempt, *, decode_load=None):
        """Optional before-allocation waiting across ticks; never sleeps."""
        if not self.settings.wait_budget_s:
            return False
        with self._condition:
            if not self._usable(attempt) or attempt.get_done:
                return False
            now = time.monotonic()
            if attempt.wait_started_at is None:
                attempt.wait_started_at = now
            budget = self.settings.wait_budget_s
            if self.settings.cost_model:
                budget = self.cost_model.compute_wait_budget_s(
                    attempt,
                    self.page_bytes,
                    self._active_h2d,
                    self.settings.max_inflight,
                    decode_load=decode_load,
                )
            return now < min(attempt.deadline, attempt.wait_started_at + budget)

    def ready_end(self, attempt, start_page, end_page):
        """Immediately bound the requested range to its byte-verified prefix."""
        with self._condition:
            if attempt in self._jobs:
                self._expire(attempt, time.monotonic())
            if not self._usable(attempt) or start_page < attempt.start:
                return start_page
            return max(start_page, min(end_page, attempt.ready))

    def commit(self, attempt, start_page, target_full_page_ids, allocation_stream):
        """Return the full accepted count, or zero with no possible destination write.

        Targets are host integers or an integer tensor owned by this submission;
        CUDA tensor entries must remain unchanged until the destination drains.
        """
        count = len(target_full_page_ids)
        with self._condition:
            now = time.monotonic()
            if attempt in self._jobs:
                self._expire(attempt, now)
            if (
                not count
                or not self._usable(attempt)
                or now < self._cooldown_until["h2d"]
                or not attempt.start <= start_page < start_page + count <= attempt.ready
            ):
                return 0
            if self.settings.cost_model and count < self.settings.min_commit_pages:
                self.stats["skip_cost_min_commit_pages"] += 1
                return 0
            if self._active_h2d >= self.settings.max_inflight:
                self.stats["skip_rank_limit"] += 1
                return 0
            pod_slot = self._take_pod()
            if pod_slot is None:
                self.stats["skip_pod_limit"] += 1
                return 0
            attempt.pod_slot = pod_slot
            self._active_h2d += 1
            try:
                if isinstance(target_full_page_ids, torch.Tensor):
                    if target_full_page_ids.ndim != 1 or target_full_page_ids.dtype not in (torch.int32, torch.int64):
                        raise ValueError("Expected a vector of integer FULL page IDs")
                    targets = (
                        tuple(target_full_page_ids.tolist())
                        if target_full_page_ids.device.type == "cpu"
                        else target_full_page_ids
                    )
                else:
                    targets = tuple(target_full_page_ids)
                if isinstance(targets, tuple):
                    targets = self._validate_targets(targets)
                fence = None
                if self.device.type == "cuda":
                    if allocation_stream is None:
                        raise ValueError("A CUDA allocation stream is required")
                    # Place the fence at the exact allocator handoff on the caller's stream.
                    fence = allocation_stream.record_event()
            except Exception:
                self.stats["skip_allocator_fence"] += 1
                self._drop_pod(attempt)
                return 0
            attempt.copy_deadline = now + self.settings.h2d_timeout_s
            attempt.copy_drained = False
            attempt.commit_pages = count
            self._stop_get(attempt)
            offset = start_page - attempt.start
            self._copy_queue.append((attempt, offset, targets, fence))
            self._condition.notify_all()
            return count

    def _copy_loop(self):
        stream = None
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._copy_queue)
                if not self._copy_queue:
                    return
                task = self._copy_queue.popleft()
            stream = self._copy(*task, stream=stream)

    @staticmethod
    def _validate_targets(targets):
        result = tuple(operator.index(target) for target in targets)
        if len(set(result)) != len(result) or any(target <= 0 for target in result):
            raise ValueError("Decode L3 commit requires distinct, positive FULL page IDs")
        return result

    def _scatter(self, job, pages, targets, stream):
        if isinstance(targets, torch.Tensor):
            # A caller may avoid synchronizing CUDA indices on the scheduling
            # thread. This readback runs on the copy stream after its wait_event.
            targets = self._validate_targets(targets.tolist())
        backend = self.settings.scatter_backend
        options = {} if backend == "cuda_2d" else {"backend": backend}
        for offset in range(0, len(targets), self.copy_wave_pages):
            stop = min(offset + self.copy_wave_pages, len(targets))
            if not self._pace(job, (stop - offset) * self.page_bytes, store=False):
                return False
            self.layout.scatter(pages[offset:stop], targets[offset:stop], stream=stream, **options)
        return True

    def _copy(self, job, offset, targets, fence, *, stream):
        started = time.monotonic()
        pages = job.host[offset : offset + len(targets)]
        complete = False
        use_stream = False
        event = None
        try:
            with self._condition:
                self._expire(job, started)
                can_copy = not job.cancelled and not job.copy_fault
            if can_copy:
                if self.device.type == "cuda":
                    if stream is None:
                        stream = torch.cuda.Stream(device=self.device)
                    with torch.cuda.stream(stream):
                        use_stream = True
                        stream.wait_event(fence)
                        complete = self._scatter(job, pages, targets, stream)
                else:
                    complete = self._scatter(job, pages, targets, None)
        except Exception:
            with self._condition:
                self._copy_error(job)
            logger.exception("Decode L3 scatter failed")
        finally:
            if use_stream:
                try:
                    # Even a throwing scatter may have already enqueued writes.
                    event = stream.record_event()
                    while not event.query():
                        with self._condition:
                            self._condition.wait(0.002)
                except BaseException:
                    with self._condition:
                        # The proof failed: keep the scatter inputs, streams and
                        # ownership (including the Pod slot) for process lifetime.
                        job.unproven_copy = (pages, targets, fence, stream, event)
                        self._copy_error(job)
                    stream = None
                    logger.exception("Cannot prove Decode L3 scatter is drained")
            with self._condition:
                if job.unproven_copy is None:
                    self._expire(job, time.monotonic())
                    if not complete and not job.cancelled:
                        self._copy_error(job)
                    elapsed = time.monotonic() - started
                    self._observe_elapsed("h2d", elapsed)
                    if complete and not job.copy_fault and not job.cancelled:
                        self.cost_model.observe_h2d_copy(pages.nbytes, elapsed * 1000)
                        self._outcome("h2d", True)
                    job.copy_drained = True
                    self._drop_pod(job)
                    self._recycle(job)
                    self._condition.notify_all()
        return stream

    def poll(self, attempt):
        with self._condition:
            if attempt not in self._jobs or not attempt.commit_pages or attempt.cancelled:
                return ReaderStatus.FAILED
            self._expire(attempt, time.monotonic())
            if attempt.copy_fault:
                return ReaderStatus.FAILED
            return ReaderStatus.READY if attempt.copy_drained else ReaderStatus.PENDING

    def _stop_get(self, job):
        job.stop_get.set()
        if job.worker is None and not job.get_done:
            # A queued but unstarted job has never handed a pointer to the SDK.
            for queue in (self._get_queue, self._recovery_queue):
                entry = next((entry for entry in queue if entry[0] is job), None)
                if entry is not None:
                    queue.remove(entry)
                    break
            job.get_done = True
        self._condition.notify_all()

    def _recycle(self, job):
        if job in self._jobs and job.retired and job.copy_drained and job.get_done:
            self.cost_model.observe_adoption(job.adopted_pages, job.fetched_pages)
            if job.wedged:
                self.stats["wedged_gets_drained"] += 1
            self._free.append(job.slot)
            self._jobs.remove(job)
            job.host = None
            self._condition.notify_all()

    def cancel(self, attempt):
        """Stop both lanes without waiting, retaining any in-flight ownership."""
        with self._condition:
            if attempt in self._jobs:
                attempt.cancelled = attempt.retired = True
                self._stop_get(attempt)
                self._recycle(attempt)

    def drained(self, attempt):
        """Whether Decode can reclaim its GPU pages, independent of a stuck GET."""
        with self._condition:
            return attempt not in self._jobs or attempt.copy_drained

    def release(self, attempt):
        """Retire an attempt and report actual adoption once after all I/O drains."""
        with self._condition:
            if attempt not in self._jobs or attempt.retired:
                return
            if self.poll(attempt) is not ReaderStatus.READY:
                self.cancel(attempt)
                return
            attempt.retired = True
            attempt.adopted_pages = attempt.commit_pages
            self.stats["adopted_pages"] += attempt.adopted_pages
            self.stats["adopted_bytes"] += attempt.adopted_pages * self.page_bytes
            self._recycle(attempt)
            self._condition.notify_all()

    def snapshot(self):
        with self._condition:
            now = time.monotonic()
            quarantined = self._is_quarantined(now)
            permanent = self._quarantine_until == math.inf
            recovery_slot = self._recovery_slot in self._overflow_hosts
            store_cooldown = max(0.0, self._cooldown_until["store"] - now)
            h2d_cooldown = max(0.0, self._cooldown_until["h2d"] - now)
            stats = dict.fromkeys((
                "wedged_gets", "wedged_gets_drained", "escaped_get_workers", "wedged_worker_cap_hits",
                "discarded_late_waves", "discarded_cancelled_waves",
                "get_recovery_attempts", "get_recovery_workers_started",
                "overflow_slots_allocated", "overflow_slot_errors", "recovery_slots_allocated",
                "quarantines", "quarantined_private_pages", "quarantine_recoveries", "store_timeouts",
                "store_short_objects", "store_transport_errors", "store_misses", "store_partial_hits",
                "store_breaker_trips", "h2d_breaker_trips", "unregister_errors",
                "store_get_ms_sum", "store_get_ms_max", "store_get_ms_count",
                "h2d_ms_sum", "h2d_ms_max", "h2d_ms_count",
            ), 0)
            stats.update(self.stats)
            return dict(
                stats,
                free_slots=len(self._free),
                active_attempts=len(self._jobs),
                wasted_pages=self.cost_model.wasted_prefetched_pages,
                active_h2d=self._active_h2d,
                active_get_workers=len(self._get_workers),
                active_escaped_get_workers=sum(w.detached for w in self._get_workers),
                active_recovery_get_workers=sum(w.recovery for w in self._get_workers),
                wedged_slots=sum(job.wedged for job in self._jobs),
                overflow_slots=len(self._overflow_hosts) - int(recovery_slot),
                retained_overflow_slots=self._retained_overflow_slots,
                recovery_slot=recovery_slot,
                recovery_slot_retained=self._recovery_slot_retained,
                overflow_allocating=self._registration_pending,
                host_bytes=(self._host.nbytes if self._host is not None else 0)
                + sum(host.nbytes for host in self._overflow_hosts.values()),
                retained_host_bytes=self._retained_host_bytes,
                quarantined=quarantined,
                quarantine_permanent=permanent,
                quarantine_remaining_s=0.0 if permanent else max(0.0, self._quarantine_until - now),
                store_cooldown_remaining_s=store_cooldown,
                h2d_cooldown_remaining_s=h2d_cooldown,
                closed=self._closed,
                closed_local_drained=self._closed_local_drained,
                closed_drained=self._closed_drained,
                cost_model=self.cost_model.snapshot(),
            )

    @property
    def closed_local_drained(self):
        with self._condition:
            return self._closed_local_drained

    @property
    def closed_drained(self):
        with self._condition:
            return self._closed_drained

    def close(self):
        """Request shutdown; True only after even registration ownership is gone."""
        with self._condition:
            if not self._closed:
                self._closed = True
                for job in tuple(self._jobs):
                    self.cancel(job)
                self._finish_local_close()
                self._condition.notify_all()
            return self._closed_drained
