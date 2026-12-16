"""Asynchronously publish sealed GLM5.3 decode checkpoints to the P-side L3 format."""

from __future__ import annotations

import logging
import math
import time
from collections import Counter, deque
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from queue import Empty, Queue
from threading import BoundedSemaphore, Event, Lock, Thread

import numpy as np
import torch

from flexkv.common.hash_utils import Hasher, gen_hashes
from flexkv.external.mooncake_store_utils import StoreRpcLane
from flexkv.transfer.host_buffer import DecodeL3HostBuffer, DecodeL3HostPolicy, DecodeL3HostRetainedError

logger = logging.getLogger(__name__)
# Unfenced CUDA streams may reference both source pools and the host arena.
_unsafe_writers: set[DecodeL3Writer] = set()
_writer_startups = BoundedSemaphore(8)


class WriteStartupTimeout(TimeoutError):
    def __init__(self, writer):
        super().__init__("Decode L3 writer host arena startup deadline expired")
        self.writer = writer


class WriteStartupRetained(RuntimeError):
    def __init__(self, writer):
        super().__init__("Decode L3 writer startup failed; retaining its arena and Store owner")
        self.writer = writer


class WriteFenceError(RuntimeError):
    """CUDA source ownership is unresolved; the caller must not recycle it."""


@dataclass(frozen=True)
class WriteSettings:
    pages_per_step: int = 8
    host_slots: int = 16
    batch_pages: int = 8
    close_timeout_s: float = 0.25
    probe_timeout_s: float = 1.0
    dedup_timeout_s: float = 1.0
    put_timeout_s: float = 30.0
    failure_threshold: int = 3
    cooldown_s: float = 5.0
    startup_timeout_s: float = 1.0

    def __post_init__(self):
        for name in ("pages_per_step", "host_slots", "batch_pages", "failure_threshold"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Decode L3 writer {name} must be a positive integer")
        if not math.isfinite(self.close_timeout_s) or self.close_timeout_s < 0:
            raise ValueError("Decode L3 writer close timeout must be finite and nonnegative")
        for name in ("startup_timeout_s", "probe_timeout_s", "dedup_timeout_s", "put_timeout_s", "cooldown_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Decode L3 writer {name} must be finite and positive")


@dataclass(frozen=True)
class WriteCheckpoint:
    """Physical slots for the exact token boundary supplied to checkpoint()."""

    mamba_slot: int
    draft_ring_pages: tuple[int, ...] = ()


@dataclass
class _Prefix:
    writer: object
    prompt: object
    output: object
    namespace: tuple[str, ...] | None
    prompt_pages: int
    queued: int
    published: int = 0
    hasher: Hasher | None = None
    prompt_missing: tuple[str, ...] = ()
    broken: bool = False


@dataclass
class _Capture:
    prefix: _Prefix
    start: int
    stop: int
    slot: int
    tokens: np.ndarray
    has_state: bool
    state_failed: bool = False
    fence: torch.cuda.Event | None = None
    host_fence: torch.cuda.Event | None = None
    staged: bool = False
    valid: bool = False
    trial: bool = False
    d2h_started_ns: int = 0


@dataclass(frozen=True)
class _Object:
    key: str
    ptr: int
    size: int
    capture: _Capture
    pool: str = "full"


_GATHER_TILE_BYTES = 2048


@lru_cache(maxsize=1)
def _device_gather_kernel():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["full_programs"])
    def gather(
        rows, full_tiles, state_tiles, full_dst, state_dst, full_programs,
        FULL_TILES: tl.constexpr, STATE_TILES: tl.constexpr,
        FULL_SIZE: tl.constexpr, STATE_SIZE: tl.constexpr,
        ROW_WIDTH: tl.constexpr, BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0)
        if i < full_programs:
            tile = full_tiles + 6 * (i % FULL_TILES)
            obj = i // FULL_TILES
            dst = full_dst + tl.load(rows + obj * ROW_WIDTH) * FULL_SIZE
        else:
            j = i - full_programs
            tile = state_tiles + 6 * (j % STATE_TILES)
            obj = full_programs // FULL_TILES + j // STATE_TILES
            dst = state_dst + tl.load(rows + obj * ROW_WIDTH) * STATE_SIZE
        row = tl.load(rows + obj * ROW_WIDTH + tl.load(tile + 2))
        src = tl.load(tile).to(tl.pointer_type(tl.uint8)) + row * tl.load(tile + 1)
        src += tl.load(tile + 3)
        dst += tl.load(tile + 4)
        off = tl.arange(0, BLOCK)
        valid = off < tl.load(tile + 5)
        # The unused draft tail is padding, not a read of page zero.
        data = tl.load(src + off, valid & (row != 0), other=0)
        tl.store(dst + off, data, valid)

    return gather


@dataclass(frozen=True)
class _Gather:
    job: _Capture
    rows: tuple[int, ...]
    state: WriteCheckpoint | None
    source_event: torch.cuda.Event | None


class DecodeL3Writer:
    """Scheduler-owned capture with one fixed-size host arena and one PUT lane.

    The bound layout supplies the P-side keys and both gather functions. A
    caller supplies sealed, physical sources and an optional producer event.
    Capture is submitted *before checkpoint returns* on the caller's current
    stream. Before recycling/overwriting any source (including the Mamba slot,
    draft pages and the page-table row), a consumer on another stream must wait
    on the returned event. finish_step only queues host-side work.
    """

    def __init__(self, layout, store, settings: WriteSettings, *, device):
        self.bound = layout
        self.layout = layout.layout
        self.store = store
        self.settings = settings
        self.device = torch.device(device)
        self.page_size = self.layout.page_size
        self.full_size = self.layout.full_size
        self.state_size = self.layout.state_size
        if not layout.supports_state or min(self.page_size, self.full_size, self.state_size) <= 0:
            raise ValueError("Decode L3 writer needs a complete FULL and joint state layout")
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Decode L3 writer only supports CPU and CUDA devices")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if layout.device != self.device:
            raise ValueError("Decode L3 writer and its source pools must use the same device")

        self._identity = object()
        self._capture_lock = Lock()
        self._slot_lock = Lock()
        self._health_lock = Lock()
        self._stats = Counter(dict.fromkeys((
            "captured_pages", "captured_bytes", "put_objects", "put_bytes", "published_objects",
            "probe_timeouts", "dedup_timeouts", "put_timeouts", "breaker_trips", "breaker_drops",
            "capture_failures", "probe_failures", "dedup_failures", "put_failures", "prompt_misses",
            "d2h_ns", "put_ns", "full_put_success", "state_put_success", "full_existing", "state_existing",
            "gather_kernel_submissions", "d2h_copy_submissions",
        ), 0))
        self._failures = dict.fromkeys(("prompt-probe", "put-dedup", "put"), 0)
        self._probe_lanes = {kind: StoreRpcLane(f"decode-l3-{kind}") for kind in ("prompt-probe", "put-dedup")}
        self._put_lane = StoreRpcLane("decode-l3-put")
        self._recovery_at = 0.0
        self._trial = False
        self._worker_trial = False
        self._quarantined: dict[Future, tuple[_Capture, ...]] = {}
        self._timed_out_probes: dict[str, Future] = {}
        self._slots = [False] * settings.host_slots
        self._pending: list[_Capture] = []
        self._remaining: int | None = None
        # Every job owns at least one slot; the extra entry is for shutdown.
        self._jobs: Queue[list[_Capture] | None] = Queue(maxsize=settings.host_slots + 1)
        self._closing = False
        self._close_queued = False
        self._unsafe = False
        self._released = False
        self._host = self._arena = self._full = self._state = None
        self._gpu_full = self._gpu_state = self._d2h_stream = self._gather_tiles = None
        self._retained_bytes = 0
        self._startup_error = None
        self._startup_ready = Event()
        self._startup_decided = Event()
        self._startup_abandoned = True
        policy = DecodeL3HostPolicy.from_env()
        capacity = _writer_startups
        self._thread = Thread(
            target=self._start, args=(policy, capacity), name="decode-l3-writer", daemon=True,
        )
        if not capacity.acquire(blocking=False):
            raise RuntimeError("Decode L3 writer startup capacity exhausted")
        deadline = time.monotonic() + settings.startup_timeout_s
        try:
            try:
                self._thread.start()
            except Exception:
                capacity.release()
                raise
            if not self._startup_ready.wait(max(0, deadline - time.monotonic())) or time.monotonic() >= deadline:
                raise WriteStartupTimeout(self)
            if self._startup_error is not None:
                if self._retained_bytes:
                    raise WriteStartupRetained(self) from self._startup_error
                raise self._startup_error
            self._startup_abandoned = False
        finally:
            self._startup_decided.set()
        logger.info(
            "Decode L3 writer ready: host_slots=%d, pages_per_step=%d, host_MiB=%.1f",
            settings.host_slots,
            settings.pages_per_step,
            self._arena.numel() / (1024 * 1024),
        )

    def _start(self, policy, capacity):
        try:
            try:
                slots = self.settings.host_slots
                full_bytes = slots * self.full_size
                self._host = DecodeL3HostBuffer.open(
                    (full_bytes + slots * self.state_size,),
                    store=self.store, device=self.device, policy=policy, label="writer",
                    cancelled=lambda: self._startup_decided.is_set() and self._startup_abandoned,
                )
                self._arena = self._host.tensor
                self._full = self._arena[:full_bytes].view(slots, self.full_size)
                self._state = self._arena[full_bytes:].view(slots, self.state_size)
                if (
                    not self._startup_decided.is_set()
                    and self.device.type == "cuda"
                    and all(callable(getattr(self.bound, name, None)) for name in (
                        "writer_gather_tiles", "validate_full_pages", "validate_state_sources",
                    ))
                ):
                    self._prepare_staging()
            except BaseException as exc:
                if isinstance(exc, DecodeL3HostRetainedError):
                    self._retained_bytes = exc.mapped_bytes
                elif self._host is not None:
                    self._unregister()
                else:
                    self._released = True
                self._startup_error = exc
                self._startup_ready.set()
                return
            self._startup_ready.set()
            self._startup_decided.wait()
            if self._startup_abandoned:
                self._unregister()
                return
        finally:
            # A wedged call or unresolved rollback keeps its startup credit.
            if not self._retained_bytes:
                capacity.release()
        self._run()

    def _prepare_staging(self):
        # Compile the real kernel before advertising support. Use only padded
        # rows so warmup never reads a live cache page or Mamba slot.
        with torch.cuda.device(self.device):
            ready = False
            try:
                self._d2h_stream = torch.cuda.Stream(self.device)
                self._gpu_full = torch.empty_like(self._full, device=self.device)
                self._gpu_state = torch.empty_like(self._state, device=self.device)
                self._gather_tiles = tuple(
                    torch.from_numpy(tiles).to(self.device)
                    for tiles in self.bound.writer_gather_tiles(_GATHER_TILE_BYTES)
                )
                self._launch_gather(
                    np.zeros((2, 2 + self.layout.draft_tail_pages), dtype=np.int64), 1
                )
                ready = True
            except Exception:
                logger.warning("Decode L3 batched gather unavailable; using direct capture", exc_info=True)
            finally:
                # Even if submission raised, the temporary staging may be live.
                try:
                    torch.cuda.current_stream(self.device).synchronize()
                except BaseException:
                    self._disable_unsafe()
                    raise
            if not ready:
                self._gpu_full = self._gpu_state = self._d2h_stream = self._gather_tiles = None

    def _launch_gather(self, rows, full_count):
        full, state = self._gather_tiles
        full_programs = full_count * len(full)
        grid = (full_programs + (len(rows) - full_count) * len(state),)
        # Pin with the Torch allocator, which tracks the async H2D lifetime.
        host = torch.empty(rows.shape, dtype=torch.int64, pin_memory=True)
        host.copy_(torch.from_numpy(rows))
        table = host.to(self.device, non_blocking=True)
        _device_gather_kernel()[grid](
            table, full, state, self._gpu_full, self._gpu_state, full_programs,
            len(full), len(state), self.full_size, self.state_size, rows.shape[1], _GATHER_TILE_BYTES,
        )

    @property
    def supports_checkpoint_batch(self):
        return self._gather_tiles is not None and not (self._unsafe or self._closing)

    @property
    def closed_drained(self):
        return not self._thread.is_alive() and self._released

    def begin_step(self):
        with self._capture_lock:
            if self._closing or self._unsafe:
                return
            # Do not replenish an unfinished step.
            if self._remaining is None:
                self._remaining = self.settings.pages_per_step

    def _flush_step(self):
        if self._pending:
            self._jobs.put_nowait(self._pending)
            self._pending = []
        self._remaining = None

    def finish_step(self):
        with self._capture_lock:
            self._flush_step()

    def close(self) -> bool:
        """Bounded shutdown. False means the shared store must remain alive."""
        deadline = time.monotonic() + self.settings.close_timeout_s
        # Mark closing even if a concurrent capture takes longer than the
        # caller's budget. A later close can retry the sentinel submission.
        self._closing = True
        if self._startup_abandoned:
            self._thread.join(max(0, deadline - time.monotonic()))
            return self.closed_drained
        if not self._capture_lock.acquire(timeout=max(0, deadline - time.monotonic())):
            return False
        try:
            if self._remaining is not None or self._pending:
                self._flush_step()
            if not self._close_queued:
                self._jobs.put_nowait(None)
                self._close_queued = True
        finally:
            self._capture_lock.release()
        self._thread.join(max(0, deadline - time.monotonic()))
        return not self._thread.is_alive() and self._released

    def snapshot(self):
        """Counters and gauges; published_objects includes observed dedup hits.

        d2h_ns is host submission-to-fence observation (CPU capture latency on
        CPU); put_ns is caller-observed RPC wait, capped at its deadline. Neither
        is a device timer or a measure of time after an RPC timed out.
        """
        with self._health_lock, self._slot_lock:
            return dict(
                self._stats,
                slots_used=sum(self._slots),
                quarantined_slots=sum(job.stop - job.start for jobs in self._quarantined.values() for job in jobs),
                breaker_open=bool(self._recovery_at),
                breaker_trial=self._trial,
                closed=self._closing,
                unsafe=self._unsafe,
            )

    def _count(self, key, amount=1):
        with self._health_lock:
            self._stats[key] += amount

    def _trial_blocked_locked(self):
        return (
            self._trial or self._quarantined or time.monotonic() < self._recovery_at
            or any(not future.done() for future in self._timed_out_probes.values())
        )

    def _can_capture(self):
        with self._health_lock:
            if self._recovery_at and self._trial_blocked_locked():
                self._stats["breaker_drops"] += 1
                return False
            return True

    def _record_outcome(self, lane, *, failed=False, timeout=False):
        counter = {"prompt-probe": "probe", "put-dedup": "dedup", "put": "put"}[lane]
        with self._health_lock:
            if not failed:
                self._failures[lane] = 0
                return
            self._failures[lane] += 1
            self._stats[f"{counter}_failures"] += 1
            if timeout:
                self._stats[f"{counter}_timeouts"] += 1
            if timeout or self._recovery_at or self._failures[lane] >= self.settings.failure_threshold:
                if not self._recovery_at:
                    self._stats["breaker_trips"] += 1
                self._recovery_at = time.monotonic() + self.settings.cooldown_s

    def _reserve(self, count: int) -> tuple[int, int] | None:
        run = best = first = 0
        with self._slot_lock:
            for slot, busy in enumerate(self._slots):
                run = 0 if busy else run + 1
                if run > best:
                    best, first = run, slot + 1 - run
                    if best == count:
                        break
            if best:
                self._slots[first : first + best] = [True] * best
                return first, best
        return None

    def _release(self, slot: int, count: int):
        with self._slot_lock:
            self._slots[slot : slot + count] = [False] * count

    @staticmethod
    def _compatible(req) -> bool:
        # Multimodal, rotated or editable sequences do not yet have a D/P
        # identity contract. A causal hash of token IDs alone is not enough.
        return not (
            getattr(req, "skip_radix_cache_insert", False)
            or getattr(req, "bypass_local_cache", False)
            or getattr(req, "is_retracted", False)
            or getattr(req, "retraction_count", 0)
            or any(getattr(req, name, None) is not None for name in (
                "multimodal_inputs", "mm_features", "lora_id", "input_embeds",
                "positional_embed_overrides", "token_type_ids", "beam_group",
                "session", "kv_rotation_base", "dllm_config", "discard_output_reason",
            ))
        )

    def checkpoint(
        self,
        req,
        *,
        end=None,
        state: WriteCheckpoint | None = None,
        page_indices=None,
        source_event=None,
        namespace=None,
    ) -> torch.cuda.Event | None:
        """Capture an exact checkpoint, never a live state sampled at a different depth.

        end is the count of tokens whose KV is actually complete; page_indices
        is a host sequence of physical pages or a callable taking [start, stop)
        logical pages and returning their host page IDs. The writer does not
        implicitly synchronize CUDA page tables. No exact descriptor means no write.
        """
        with self._capture_lock:
            return self._checkpoint(req, end, state, page_indices, source_event, namespace)

    def checkpoint_batch(self, checkpoints) -> tuple[torch.cuda.Event, ...]:
        """Gather admitted (request, kwargs) pairs on the current source stream.

        Same-stream reuse is ordered by submission; any other reuse stream
        must wait for the shared event. An unfenced submission raises instead.
        """
        with self._capture_lock:
            if self._closing or self._unsafe:
                return ()
            if self._gather_tiles is None:
                raise RuntimeError("Decode L3 batched gather is unavailable")
            gathers = []
            try:
                for req, kwargs in checkpoints:
                    self._checkpoint(req, **kwargs, gathers=gathers)
            except BaseException:
                # No gather was launched. Do not launch in a finally block:
                # the exception would hide its source fence from the caller.
                with self._health_lock:
                    for item in gathers:
                        job = item.job
                        job.prefix.broken = True
                        self._release(job.slot, job.stop - job.start)
                        if job.trial:
                            self._trial = False
                raise
            fence = self._submit_gather_batch(gathers) if gathers else None
            return (fence,) if fence is not None else ()

    def _checkpoint(
        self, req, end=None, state=None, page_indices=None, source_event=None, namespace=None, *, gathers=None,
    ):
        if self._closing or self._unsafe:
            return None
        if getattr(req, "_decode_l3_rejected_writer", None) is self._identity:
            return None
        if not self._compatible(req):
            req._decode_l3_rejected_writer = self._identity
            return None
        if self._remaining in (None, 0):
            return None
        origin, output = req.origin_input_ids, req.output_ids
        prompt = len(origin)
        available = prompt + len(output) - 1  # newest sampled token has no KV
        prefix = getattr(req, "_decode_l3_write_prefix", None)
        if prefix is not None and prefix.writer is not self._identity:
            prefix = None
        start = prefix.queued if prefix is not None else prompt // self.page_size
        # O(1) on the common step that does not complete a new page. Avoid any
        # token copy, namespace construction, page-table lookup or CUDA launch.
        if available < (start + 1) * self.page_size:
            return None
        if (
            type(end) is not int
            or end % self.page_size
            or end > available
            or state is None
            or page_indices is None
        ):
            return None
        visible = getattr(req, "finished_len", None)
        if visible is not None and end > prompt + visible:
            return None
        wanted = end // self.page_size - start
        if wanted <= 0:
            return None
        if type(state.mamba_slot) is not int or state.mamba_slot <= 0:
            return None
        if any(type(page) is not int or page <= 0 for page in state.draft_ring_pages):
            return None
        if isinstance(namespace, str):
            return None
        scope = tuple(namespace) if namespace else None
        if scope is None and (
            getattr(req, "extra_key", None) is not None or getattr(req, "cache_salt", None) is not None
        ):
            return None
        if prefix is None:
            prefix = _Prefix(self._identity, origin, output, scope, start, start)
            req._decode_l3_write_prefix = prefix
        if (
            prefix.broken
            or prefix.prompt is not origin
            or prefix.output is not output
            or prefix.prompt_pages != prompt // self.page_size
            or prefix.namespace != scope
        ):
            prefix.broken = True
            return None
        if not self._can_capture():
            return None
        reservation = self._reserve(min(wanted, self._remaining))
        if reservation is None:
            self._count("backpressure_pages", wanted)
            return None
        slot, count = reservation
        stop = start + count
        if count < wanted:
            self._count("backpressure_pages", wanted - count)
            end = stop * self.page_size
            state = None
        try:
            lo = start * self.page_size
            tokens = np.asarray(
                list(origin[lo:end]) + list(output[max(0, lo - prompt) : max(0, end - prompt)]),
                dtype=np.int64,
            )
            if tokens.size != count * self.page_size:
                raise ValueError("Decode L3 token input no longer matches the checkpoint")
            job = _Capture(prefix, start, stop, slot, tokens, has_state=state is not None)
            rows = page_indices(start, stop) if callable(page_indices) else page_indices[start:stop]
            if isinstance(rows, torch.Tensor):
                if rows.device.type != "cpu" or rows.ndim != 1:
                    raise ValueError("Decode L3 physical page IDs must be a host sequence")
                rows = rows.tolist()
            rows = tuple(rows)
            if len(rows) != count or any(
                isinstance(page, (bool, np.bool_)) or not isinstance(page, (int, np.integer)) or page <= 0
                for page in rows
            ) or len(set(rows)) != count:
                raise ValueError("Decode L3 page table does not cover the captured range")
            if gathers is not None:
                rows = self.bound.validate_full_pages(rows)
                if state is not None:
                    slot_id, tail = self.bound.validate_state_sources(
                        state.mamba_slot, state.draft_ring_pages, stop
                    )
                    state = WriteCheckpoint(slot_id, tail)
        except Exception:
            # Token/address translation has not submitted any operation using
            # the arena. No fence or delayed worker cleanup is needed here.
            self._release(slot, count)
            prefix.broken = True
            self._count("capture_failures")
            logger.exception("Decode L3 writer could not translate the checkpoint")
            return None

        with self._health_lock:
            if self._recovery_at:
                if self._trial_blocked_locked():
                    self._stats["breaker_drops"] += 1
                    self._release(slot, count)
                    return None
                self._trial = job.trial = True
        self._remaining -= count
        if gathers is not None:
            gathers.append(_Gather(job, rows, state, source_event))
            prefix.queued = stop  # Reserve the boundary for any later descriptor.
            return None
        cuda = self.device.type == "cuda"
        stream = None
        job.d2h_started_ns = time.monotonic_ns()
        try:
            if cuda:
                stream = torch.cuda.current_stream(self.device)
                if source_event is not None:
                    stream.wait_event(source_event)
            self.bound.gather_full(rows, self._full[slot : slot + count], non_blocking=cuda)
            if state is not None:
                self.bound.gather_state(
                    state.mamba_slot,
                    state.draft_ring_pages,
                    self._state[slot],
                    checkpoint_pages=stop,
                    non_blocking=cuda,
                )
            job.valid = True
            prefix.queued = stop
            self._count("captured_pages", count)
            self._count("captured_bytes", count * self.full_size + (self.state_size if job.has_state else 0))
        except Exception:
            prefix.broken = True
            self._count("capture_failures")
            logger.exception("Decode L3 checkpoint capture failed; abandoning this chain")
        finally:
            # Even a failed gather may have enqueued reads/writes to the slot.
            # Never release it or let the caller reuse sources until fenced.
            if stream is not None:
                try:
                    job.fence = stream.record_event()
                except Exception:
                    self._disable_unsafe()
                    raise WriteFenceError("Decode L3 source capture could not be fenced")
            else:
                self._count("d2h_ns", time.monotonic_ns() - job.d2h_started_ns)
            self._pending.append(job)
        return job.fence

    def _submit_gather_batch(self, gathers):
        stream = None
        started = time.monotonic_ns()
        try:
            stream = torch.cuda.current_stream(self.device)
            full_count = sum(len(item.rows) for item in gathers)
            state_count = sum(item.state is not None for item in gathers)
            rows = np.zeros((full_count + state_count, 2 + self.layout.draft_tail_pages), dtype=np.int64)
            full_row, state_row = 0, full_count
            waited = set()
            for item in gathers:
                if item.source_event is not None and id(item.source_event) not in waited:
                    stream.wait_event(item.source_event)
                    waited.add(id(item.source_event))
                slot, count = item.job.slot, len(item.rows)
                rows[full_row : full_row + count, 0] = np.arange(slot, slot + count)
                rows[full_row : full_row + count, 1] = item.rows
                full_row += count
                if item.state is not None:
                    tail = item.state.draft_ring_pages
                    rows[state_row, : 2 + len(tail)] = (slot, item.state.mamba_slot, *tail)
                    state_row += 1
            self._launch_gather(rows, full_count)
            self._count("gather_kernel_submissions")
            for item in gathers:
                item.job.staged = item.job.valid = True
                self._count("captured_pages", len(item.rows))
                self._count("captured_bytes", len(item.rows) * self.full_size + (
                    self.state_size if item.job.has_state else 0
                ))
        except Exception:
            for item in gathers:
                item.job.valid = False
                item.job.prefix.broken = True
            self._count("capture_failures", len(gathers))
            logger.exception("Decode L3 batched checkpoint capture failed")
        finally:
            fence = None
            if stream is not None:
                try:
                    fence = stream.record_event()
                except BaseException as exc:
                    self._disable_unsafe()
                    raise WriteFenceError("Decode L3 batched source capture could not be fenced") from exc
            for item in gathers:
                item.job.fence = fence
                item.job.d2h_started_ns = started
                self._pending.append(item.job)
        return fence

    @staticmethod
    def _runs(slots):
        start = prev = None
        for slot in sorted(slots):
            if start is None:
                start = slot
            elif slot != prev + 1:
                yield slice(start, prev + 1)
                start = slot
            prev = slot
        if start is not None:
            yield slice(start, prev + 1)

    def _copy_step_to_host(self, jobs):
        staged = [job for job in jobs if job.valid and job.staged]
        if not staged:
            return
        stream = self._d2h_stream
        with torch.cuda.stream(stream):
            try:
                waited = set()
                for job in staged:
                    if id(job.fence) not in waited:
                        stream.wait_event(job.fence)
                        waited.add(id(job.fence))
                for span in self._runs(slot for job in staged for slot in range(job.slot, job.slot + job.stop - job.start)):
                    self._full[span].copy_(self._gpu_full[span], non_blocking=True)
                    self._count("d2h_copy_submissions")
                for span in self._runs(job.slot for job in staged if job.has_state):
                    self._state[span].copy_(self._gpu_state[span], non_blocking=True)
                    self._count("d2h_copy_submissions")
            except Exception:
                for job in staged:
                    job.valid = False
                    job.prefix.broken = True
                self._count("capture_failures", len(staged))
                logger.exception("Decode L3 batched D2H submission failed")
            finally:
                host_fence = stream.record_event()
                for job in staged:
                    job.host_fence = host_fence

    def _disable_unsafe(self):
        self._unsafe = True
        if self._host is not None:
            self._retained_bytes = self._host.mapped_bytes
        _unsafe_writers.add(self)
        logger.error("Decode L3 writer could not fence its copies; retaining source pools and staging until exit")

    def _unregister(self):
        if self._unsafe:
            return
        try:
            self._host.release()
        except DecodeL3HostRetainedError as exc:
            self._retained_bytes = exc.mapped_bytes
            logger.exception("Decode L3 writer is retaining its host arena")
        else:
            self._arena = self._full = self._state = self._host = None
            self._gpu_full = self._gpu_state = self._d2h_stream = self._gather_tiles = None
            self._released = True

    def _reap(self):
        with self._health_lock:
            for future, jobs in tuple(self._quarantined.items()):
                if future.done():
                    # A late result is only used as a drain proof, never as
                    # a publication result and never to revive a broken chain.
                    for job in jobs:
                        self._release(job.slot, job.stop - job.start)
                    del self._quarantined[future]
            for lane, future in tuple(self._timed_out_probes.items()):
                if future.done():
                    del self._timed_out_probes[lane]

    def _run(self):
        try:
            while True:
                self._reap()
                try:
                    jobs = self._jobs.get(timeout=0.01 if self._quarantined else None)
                except Empty:
                    continue
                if jobs is None:
                    # Accepted PUTs still own raw pointers after their deadline.
                    # Only this daemon waits for them, never the close caller.
                    for future in tuple(self._quarantined):
                        with suppress(BaseException):
                            future.result()
                    self._reap()
                    return
                # Even dropped jobs may have submitted work. A failed D2H
                # could have failed at wait_event, so its host fence alone is
                # not sufficient to prove the source writes have drained.
                try:
                    if self._d2h_stream is not None and not self._unsafe:
                        self._copy_step_to_host(jobs)
                    waited = set()
                    for job in jobs:
                        fences = (job.host_fence,) if job.valid and job.host_fence is not None else (
                            job.fence, job.host_fence,
                        )
                        for fence in fences:
                            if fence is not None and id(fence) not in waited:
                                fence.synchronize()
                                waited.add(id(fence))
                        if job.fence is not None:
                            self._count("d2h_ns", time.monotonic_ns() - job.d2h_started_ns)
                except Exception:
                    self._disable_unsafe()
                    return
                trial = next((job for job in jobs if job.trial), None)
                try:
                    with self._health_lock:
                        open_ = bool(self._recovery_at)
                    if not self._unsafe:
                        if open_:
                            for job in jobs:
                                if job is not trial:
                                    job.prefix.broken = True
                            if trial is not None:
                                self._worker_trial = True
                                self._publish([trial])
                        else:
                            self._publish(jobs)
                except TimeoutError:
                    for job in jobs:
                        job.prefix.broken = True
                except Exception:
                    for job in jobs:
                        job.prefix.broken = True
                    logger.exception("Decode L3 writer rejected a failed publication batch")
                finally:
                    self._worker_trial = False
                    with self._health_lock:
                        if trial is not None:
                            self._trial = False
                            if (
                                trial.valid and not trial.state_failed and not trial.prefix.broken
                                and trial.prefix.published == trial.stop
                            ):
                                self._recovery_at = 0.0
                                self._failures = dict.fromkeys(self._failures, 0)
                            else:
                                self._recovery_at = time.monotonic() + self.settings.cooldown_s
                        retained = {id(job) for batch in self._quarantined.values() for job in batch}
                        for job in jobs:
                            if id(job) not in retained:
                                self._release(job.slot, job.stop - job.start)
        except BaseException:
            self._disable_unsafe()
            raise
        finally:
            self._unregister()

    def _probe(self, kind, keys, deadline):
        future = None
        try:
            submit = getattr(self.store, "submit_probe", None)
            if submit is None:
                future = self._probe_lanes[kind].submit(deadline, self.store.probe_objects, keys)
            else:
                future = submit(kind, keys, deadline)
            statuses = StoreRpcLane.wait(future, deadline)
            if len(statuses) != len(keys) or any(status not in ("hit", "miss", "error") for status in statuses):
                raise ValueError("Invalid Decode L3 metadata result")
        except TimeoutError:
            if future is not None:
                with self._health_lock:
                    self._timed_out_probes[kind] = future
            self._record_outcome(kind, failed=True, timeout=True)
            raise
        except Exception:
            self._record_outcome(kind, failed=True)
            return ["error"] * len(keys)
        self._record_outcome(kind, failed="error" in statuses)
        return statuses

    def _seed_prompt(self, prefix: _Prefix) -> bool:
        # P owns the prompt. A definite miss permits a suffix FULL write, but
        # the joint STATE is not published until the missing prompt is visible.
        prefix.hasher = self.layout.new_hasher(prefix.namespace)
        deadline = time.monotonic() + self.settings.probe_timeout_s
        width = self.settings.batch_pages
        missing = []
        for start in range(0, prefix.prompt_pages, width):
            stop = min(start + width, prefix.prompt_pages)
            tokens = np.asarray(prefix.prompt[start * self.page_size : stop * self.page_size], dtype=np.int64)
            if tokens.size != (stop - start) * self.page_size:
                return False
            hashes = gen_hashes(tokens, self.page_size, prefix.hasher)
            keys = [self.layout.objects_for_hash(int(h)).full.key for h in hashes]
            statuses = self._probe("prompt-probe", keys, deadline)
            if "error" in statuses:
                return False
            missing.extend(key for key, status in zip(keys, statuses, strict=True) if status == "miss")
        if missing:
            self._count("prompt_misses")
        prefix.prompt_missing = tuple(missing)
        prefix.published = prefix.prompt_pages
        return True

    def _recheck_prompt(self, prefix: _Prefix) -> bool:
        keys = prefix.prompt_missing
        deadline = time.monotonic() + self.settings.probe_timeout_s
        width = self.settings.batch_pages
        missing = []
        for start in range(0, len(keys), width):
            batch = list(keys[start : start + width])
            statuses = self._probe("prompt-probe", batch, deadline)
            missing.extend(key for key, status in zip(batch, statuses, strict=True) if status != "hit")
        prefix.prompt_missing = tuple(missing)
        return not missing

    def _write_wave(self, objects: list[_Object]) -> set[str]:
        """Probe/deduplicate and write missing objects from independent chains."""
        ok = set()
        by_key = {obj.key: obj for obj in objects}
        unique = list(by_key.values())
        width = self.settings.batch_pages
        for start in range(0, len(unique), width):
            if self._publication_blocked():
                break
            batch = unique[start : start + width]
            keys = [obj.key for obj in batch]
            statuses = self._probe("put-dedup", keys, time.monotonic() + self.settings.dedup_timeout_s)
            existing = [obj for obj, status in zip(batch, statuses, strict=True) if status == "hit"]
            self._count_publication(existing, "existing")
            ok.update(obj.key for obj in existing)
            missing = [obj for obj, status in zip(batch, statuses, strict=True) if status == "miss"]
            if missing and not self._publication_blocked():
                ok.update(self._put(missing))
        return ok

    def _count_publication(self, objects, suffix):
        with self._health_lock:
            self._stats["published_objects"] += len(objects)
            for obj in objects:
                self._stats[f"{obj.pool}_{suffix}"] += 1

    def _publication_blocked(self):
        with self._health_lock:
            return bool(self._recovery_at) and (not self._worker_trial or time.monotonic() < self._recovery_at)

    def _put(self, objects):
        started_ns = time.monotonic_ns()
        deadline = time.monotonic() + self.settings.put_timeout_s
        future = None
        try:
            keys = [obj.key for obj in objects]
            pointers = [obj.ptr for obj in objects]
            sizes = [obj.size for obj in objects]
            submit = getattr(self.store, "submit_put", None)
            if submit is None:
                future = self._put_lane.submit(deadline, self.store.put_objects, keys, pointers, sizes)
            else:
                future = submit(keys, pointers, sizes, deadline)
            self._count("put_objects", len(objects))
            self._count("put_bytes", sum(obj.size for obj in objects))
            results = StoreRpcLane.wait(future, deadline)
            if len(results) != len(objects) or any(type(value) is not bool for value in results):
                raise ValueError("Invalid Decode L3 PUT result")
        except TimeoutError:
            if future is not None:
                captures = {id(obj.capture): obj.capture for obj in objects}
                with self._health_lock:
                    self._quarantined[future] = tuple(captures.values())
            self._record_outcome("put", failed=True, timeout=True)
            raise
        except Exception:
            self._record_outcome("put", failed=True)
            return set()
        finally:
            if future is not None:
                self._count("put_ns", time.monotonic_ns() - started_ns)
        self._record_outcome("put", failed=not all(results))
        succeeded = [obj for obj, success in zip(objects, results, strict=True) if success]
        self._count_publication(succeeded, "put_success")
        return {obj.key for obj in succeeded}

    def _publish(self, jobs: list[_Capture]):
        # Admit only the head capture of each request. Each batch contains at
        # most one FULL page per chain, so a failed page cannot leave a later
        # page in the same PUT call. The state is a separate commit wave after
        # the exact prefix of FULL pages is confirmed; no old/live state guess.
        chains: dict[int, deque[_Capture]] = {}
        for job in jobs:
            if job.valid and not job.prefix.broken:
                chains.setdefault(id(job.prefix), deque()).append(job)
        while chains:
            active = []
            for chain_id, chain in list(chains.items()):
                job = chain.popleft()
                if not chain:
                    del chains[chain_id]
                prefix = job.prefix
                if prefix.broken or self._publication_blocked():
                    prefix.broken = True
                    continue
                if prefix.hasher is None and not self._seed_prompt(prefix):
                    prefix.broken = True
                    continue
                if prefix.published != job.start:
                    prefix.broken = True
                    continue
                hashes = gen_hashes(job.tokens, self.page_size, prefix.hasher)
                active.append((job, [self.layout.objects_for_hash(int(h)) for h in hashes]))
            while active:
                wave = []
                for job, objects in active:
                    offset = job.prefix.published - job.start
                    obj = objects[offset].full
                    wave.append(_Object(obj.key, self._full[job.slot + offset].data_ptr(), obj.size, job))
                ok = self._write_wave(wave)
                tails = []
                remaining = []
                for (job, objects), obj in zip(active, wave, strict=True):
                    prefix = job.prefix
                    if obj.key not in ok:
                        prefix.broken = True
                        continue
                    prefix.published += 1
                    if prefix.published < job.stop:
                        remaining.append((job, objects))
                    elif job.has_state:
                        if prefix.prompt_missing and not self._recheck_prompt(prefix):
                            self._count("state_skipped_unverified")
                            continue
                        state = objects[-1].state
                        tails.append(_Object(state.key, self._state[job.slot].data_ptr(), state.size, job, "state"))
                ok = self._write_wave(tails)
                for obj in tails:
                    obj.capture.state_failed = obj.key not in ok
                active = remaining
