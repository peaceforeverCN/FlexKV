"""Asynchronously publish sealed GLM5.3 decode checkpoints to the P-side L3 format."""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from queue import Queue
from threading import Lock, Thread

import numpy as np
import torch

from flexkv.common.hash_utils import Hasher, gen_hashes

logger = logging.getLogger(__name__)
# An unregister failure can leave the store holding a raw pointer indefinitely.
_retained_arenas: list[tuple[object, torch.Tensor]] = []
# Unfenced CUDA streams may reference both source pools and the host arena.
_unsafe_writers: set[DecodeL3Writer] = set()


class WriteFenceError(RuntimeError):
    """CUDA source ownership is unresolved; the caller must not recycle it."""


@dataclass(frozen=True)
class WriteSettings:
    pages_per_step: int = 8
    host_slots: int = 16
    batch_pages: int = 8
    close_timeout_s: float = 0.25

    def __post_init__(self):
        for value in (self.pages_per_step, self.host_slots, self.batch_pages):
            if type(value) is not int or value <= 0:
                raise ValueError("Decode L3 writer page and slot limits must be positive integers")
        if not math.isfinite(self.close_timeout_s) or self.close_timeout_s < 0:
            raise ValueError("Decode L3 writer close timeout must be finite and nonnegative")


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
    broken: bool = False


@dataclass
class _Capture:
    prefix: _Prefix
    start: int
    stop: int
    slot: int
    tokens: np.ndarray
    fence: torch.cuda.Event | None = None
    valid: bool = False


@dataclass(frozen=True)
class _Object:
    key: str
    ptr: int
    size: int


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
        self._slot_lock = Lock()
        self._slots = [False] * settings.host_slots
        self._pending: list[_Capture] = []
        self._remaining: int | None = None
        # Every job owns at least one slot; the extra entry is for shutdown.
        self._jobs: Queue[list[_Capture] | None] = Queue(maxsize=settings.host_slots + 1)
        self._closing = False
        self._unsafe = False
        self._released = False
        full_bytes = settings.host_slots * self.full_size
        self._arena = torch.empty(
            full_bytes + settings.host_slots * self.state_size,
            dtype=torch.uint8,
            pin_memory=self.device.type == "cuda",
        )
        self._full = self._arena[:full_bytes].view(settings.host_slots, self.full_size)
        self._state = self._arena[full_bytes:].view(settings.host_slots, self.state_size)
        self._thread = Thread(target=self._run, name="decode-l3-writer", daemon=True)
        if self.store.register_buffer(self._arena) is False:
            raise RuntimeError("Decode L3 host arena registration failed")
        try:
            self._thread.start()
        except Exception:
            self._unregister()
            raise
        logger.info(
            "Decode L3 writer ready: host_slots=%d, pages_per_step=%d, host_MiB=%.1f",
            settings.host_slots,
            settings.pages_per_step,
            self._arena.numel() / (1024 * 1024),
        )

    def begin_step(self):
        if self._closing or self._unsafe:
            return
        # A caller that missed finish_step must not strand previously captured
        # slots or silently get an extra budget in the middle of the step.
        if self._remaining is not None:
            return
        self._remaining = self.settings.pages_per_step

    def finish_step(self):
        if self._pending:
            self._jobs.put_nowait(self._pending)
            self._pending = []
        self._remaining = None

    def close(self) -> bool:
        """Bounded shutdown. False means the shared store must remain alive."""
        if not self._closing:
            self._closing = True
            self.finish_step()
            self._jobs.put_nowait(None)
        self._thread.join(self.settings.close_timeout_s)
        return not self._thread.is_alive() and self._released

    def _reserve(self, count: int) -> int | None:
        # Contiguous slots give each request a single FULL gather. This runs
        # at a checkpoint only, over the fixed-size host arena.
        run = 0
        with self._slot_lock:
            for slot, busy in enumerate(self._slots):
                run = 0 if busy else run + 1
                if run == count:
                    start = slot + 1 - count
                    self._slots[start : slot + 1] = [True] * count
                    return start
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
            or getattr(req, "multimodal_inputs", None) is not None
            or getattr(req, "mm_features", None) is not None
            or getattr(req, "input_embeds", None) is not None
            or getattr(req, "positional_embed_overrides", None) is not None
            or getattr(req, "beam_group", None) is not None
            or getattr(req, "session", None) is not None
            or getattr(req, "kv_rotation_base", None)
            or getattr(req, "is_retracted", False)
            or getattr(req, "retraction_count", 0)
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
        if self._closing or self._unsafe or self._remaining in (None, 0):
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
            or not self._compatible(req)
        ):
            return None
        visible = getattr(req, "finished_len", None)
        if visible is not None and end > prompt + visible:
            return None
        stop = end // self.page_size
        count = stop - start
        if count <= 0 or count > self._remaining or count > self.settings.host_slots:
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
        slot = self._reserve(count)
        if slot is None:
            return None
        try:
            lo = start * self.page_size
            tokens = np.asarray(
                list(origin[lo:end]) + list(output[max(0, lo - prompt) : max(0, end - prompt)]),
                dtype=np.int64,
            )
            if tokens.size != count * self.page_size:
                raise ValueError("Decode L3 token input no longer matches the checkpoint")
            job = _Capture(prefix, start, stop, slot, tokens)
        except Exception:
            self._release(slot, count)
            prefix.broken = True
            logger.exception("Decode L3 writer could not record checkpoint tokens")
            return None

        self._remaining -= count
        cuda = self.device.type == "cuda"
        stream = None
        try:
            if cuda:
                stream = torch.cuda.current_stream(self.device)
                if source_event is not None:
                    stream.wait_event(source_event)
            rows = page_indices(start, stop) if callable(page_indices) else page_indices[start:stop]
            if isinstance(rows, torch.Tensor):
                if rows.device.type != "cpu" or rows.ndim != 1:
                    raise ValueError("Decode L3 physical page IDs must be a host sequence")
                rows = rows.tolist()
            if len(rows) != count:
                raise ValueError("Decode L3 page table does not cover the captured range")
            self.bound.gather_full(rows, self._full[slot : slot + count], non_blocking=cuda)
            self.bound.gather_state(
                state.mamba_slot,
                state.draft_ring_pages,
                self._state[slot],
                checkpoint_pages=stop,
                non_blocking=cuda,
            )
            job.valid = True
            prefix.queued = stop
        except Exception:
            prefix.broken = True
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
            self._pending.append(job)
        return job.fence

    def _disable_unsafe(self):
        self._unsafe = True
        _unsafe_writers.add(self)
        logger.error("Decode L3 writer could not fence its copies; retaining source pools and arena until exit")

    def _unregister(self):
        if self._unsafe:
            return
        try:
            if self.store.unregister_buffer(self._arena) is False:
                raise RuntimeError("Decode L3 host arena was not unregistered")
            self._arena = self._full = self._state = self._arena.new_empty(0)
            self._released = True
        except Exception:
            _retained_arenas.append((self.store, self._arena))
            logger.exception("Decode L3 writer is retaining its still-registered host arena")

    def _run(self):
        try:
            while (jobs := self._jobs.get()) is not None:
                # Always drain fences before freeing their slots, including
                # for requests whose earlier publication already failed.
                try:
                    for job in jobs:
                        if job.fence is not None:
                            job.fence.synchronize()
                except Exception:
                    self._disable_unsafe()
                    return
                try:
                    if not self._unsafe:
                        self._publish(jobs)
                except Exception:
                    for job in jobs:
                        job.prefix.broken = True
                    logger.exception("Decode L3 writer rejected a failed publication batch")
                finally:
                    for job in jobs:
                        self._release(job.slot, job.stop - job.start)
        finally:
            self._unregister()

    def _verify_prompt(self, prefix: _Prefix) -> bool:
        # A owns this part of the chain on P. Decode never fills a hole in
        # those pages and never assumes that P has already published them.
        # Non-session origin_input_ids are fixed once admitted in SGLang.
        prefix.hasher = self.layout.new_hasher(prefix.namespace)
        width = self.settings.batch_pages
        for start in range(0, prefix.prompt_pages, width):
            stop = min(start + width, prefix.prompt_pages)
            tokens = np.asarray(prefix.prompt[start * self.page_size : stop * self.page_size], dtype=np.int64)
            if tokens.size != (stop - start) * self.page_size:
                return False
            hashes = gen_hashes(tokens, self.page_size, prefix.hasher)
            keys = [self.layout.objects_for_hash(int(h)).full.key for h in hashes]
            if self.store.probe_objects(keys) != ["hit"] * len(keys):
                return False
        prefix.published = prefix.prompt_pages
        return True

    def _write_wave(self, objects: list[_Object]) -> set[str]:
        """Probe/deduplicate and write missing objects from independent chains."""
        ok = set()
        by_key = {obj.key: obj for obj in objects}
        unique = list(by_key.values())
        width = self.settings.batch_pages
        for start in range(0, len(unique), width):
            batch = unique[start : start + width]
            keys = [obj.key for obj in batch]
            statuses = self.store.probe_objects(keys)
            if len(statuses) != len(keys):
                continue
            ok.update(key for key, status in zip(keys, statuses, strict=True) if status == "hit")
            missing = [obj for obj, status in zip(batch, statuses, strict=True) if status == "miss"]
            if not missing:
                continue
            results = self.store.put_objects(
                [obj.key for obj in missing], [obj.ptr for obj in missing], [obj.size for obj in missing]
            )
            if len(results) == len(missing):
                ok.update(obj.key for obj, success in zip(missing, results, strict=True) if success is True)
        return ok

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
                if prefix.broken:
                    continue
                if prefix.hasher is None and not self._verify_prompt(prefix):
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
                    wave.append(_Object(obj.key, self._full[job.slot + offset].data_ptr(), obj.size))
                ok = self._write_wave(wave)
                tails = []
                remaining = []
                for (job, objects), obj in zip(active, wave, strict=True):
                    prefix = job.prefix
                    if obj.key not in ok:
                        prefix.broken = True
                    elif prefix.published + 1 == job.stop:
                        state = objects[-1].state
                        tails.append((job, _Object(state.key, self._state[job.slot].data_ptr(), state.size)))
                    else:
                        prefix.published += 1
                        remaining.append((job, objects))
                ok = self._write_wave([obj for _, obj in tails])
                for job, obj in tails:
                    if obj.key in ok:
                        job.prefix.published = job.stop
                    else:
                        job.prefix.broken = True
                active = remaining
