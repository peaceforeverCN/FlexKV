import ctypes
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flexkv.common.hash_utils import Hasher, gen_hashes
from flexkv.integration.sglang.decode_l3_writer import (
    DecodeL3Writer,
    WriteCheckpoint,
    WriteFenceError,
    WriteSettings,
)


class _Layout:
    layout = property(lambda self: self)
    page_size = 4
    full_size = 3
    state_size = 2
    supports_state = True

    def __init__(self, device="cpu"):
        self.captures = []
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())

    def new_hasher(self, namespace):
        hasher = Hasher()
        if namespace:
            hasher.update(np.frombuffer(":".join(namespace).encode(), dtype=np.uint8))
        return hasher

    def objects_for_hash(self, page_hash):
        return SimpleNamespace(
            full=SimpleNamespace(key=f"full-{page_hash}", size=self.full_size),
            state=SimpleNamespace(key=f"state-{page_hash}", size=self.state_size),
        )

    def gather_full(self, pages, host, *, non_blocking):
        self.captures.append(("full", host.shape[0]))
        data = torch.tensor(pages, dtype=torch.uint8).view(-1, 1).expand(-1, self.full_size)
        host.copy_(data, non_blocking=non_blocking)

    def gather_state(self, slot, pages, host, *, checkpoint_pages, non_blocking):
        self.captures.append(("state", slot, pages, checkpoint_pages))
        host.copy_(torch.tensor([slot, pages[-1]], dtype=torch.uint8), non_blocking=non_blocking)

    def keys(self, seq, pool, namespace=None):
        hashes = gen_hashes(np.asarray(seq, dtype=np.int64), self.page_size, self.new_hasher(namespace))
        return [getattr(self.objects_for_hash(int(h)), pool).key for h in hashes]


class _Store:
    def __init__(self):
        self.data = {}
        self.probes = []
        self.puts = []
        self.probe_errors = set()
        self.put_errors = set()
        self.arena = None
        self.release_put = threading.Event()
        self.release_put.set()
        self.entered_put = threading.Event()

    def register_buffer(self, arena, *, backing=None):
        assert self.arena is None
        if backing is not None:
            assert backing.data_ptr() == arena.data_ptr()
            assert backing.nbytes > arena.nbytes
        self.arena = arena

    def unregister_buffer(self, arena):
        assert self.arena is arena
        self.arena = None

    def probe_objects(self, keys):
        self.probes.append(keys)
        return ["error" if key in self.probe_errors else "hit" if key in self.data else "miss" for key in keys]

    def put_objects(self, keys, pointers, sizes):
        self.entered_put.set()
        assert self.release_put.wait(2)
        self.puts.append(keys)
        for key, pointer, size in zip(keys, pointers, sizes, strict=True):
            assert self.arena.data_ptr() <= pointer < pointer + size <= self.arena.data_ptr() + self.arena.numel()
            if key not in self.put_errors:
                self.data[key] = ctypes.string_at(pointer, size)
        return [key not in self.put_errors for key in keys]


def _req(prompt=(), first=10, generated=13, **kwargs):
    return SimpleNamespace(origin_input_ids=list(prompt), output_ids=list(range(first, first + generated)), **kwargs)


def _capture(writer, req, end=4, pages=None, *, state=WriteCheckpoint(7, (8,)), namespace=None):
    if pages is None:
        pages = torch.arange(1, end // 4 + 1, dtype=torch.int64)
    return writer.checkpoint(req, end=end, state=state, page_indices=pages, namespace=namespace)


@pytest.fixture
def writer_factory():
    writers = []

    def make(layout=None, store=None, device="cpu", **settings):
        layout = layout or _Layout(device)
        store = store or _Store()
        writer = DecodeL3Writer(layout, store, WriteSettings(**settings), device=device)
        writers.append((writer, store))
        return writer, layout, store

    yield make
    for writer, store in writers:
        store.release_put.set()
        assert writer.close()


@pytest.mark.parametrize("cleanup_ok", [False, True])
def test_writer_constructor_handles_partial_store_registration(monkeypatch, cleanup_ok):
    from flexkv.integration.sglang import decode_l3_writer
    from flexkv.transfer import host_buffer

    monkeypatch.setattr(decode_l3_writer, "_writer_startups", threading.BoundedSemaphore(1))
    retained = []
    monkeypatch.setattr(host_buffer, "_retained_decode_arenas", retained)

    class FailingStore(_Store):
        def register_buffer(self, arena):
            super().register_buffer(arena)
            raise RuntimeError("injected registration failure")

        def unregister_buffer(self, arena):
            if not cleanup_ok:
                return False
            super().unregister_buffer(arena)

    store = FailingStore()
    if cleanup_ok:
        with pytest.raises(RuntimeError, match="injected registration failure"):
            DecodeL3Writer(_Layout(), store, WriteSettings(), device="cpu")
        assert store.arena is None and not retained
    else:
        with pytest.raises(decode_l3_writer.WriteStartupRetained) as caught:
            DecodeL3Writer(_Layout(), store, WriteSettings(), device="cpu")
        assert len(retained) == 1 and retained[0].tensor is store.arena
        assert not caught.value.writer.close()
        with pytest.raises(RuntimeError, match="capacity exhausted"):
            DecodeL3Writer(_Layout(), _Store(), WriteSettings(), device="cpu")


@pytest.mark.parametrize("phase", ["register", "rollback"])
def test_stalled_startup_retains_arena_until_native_call_returns(monkeypatch, phase):
    from flexkv.integration.sglang import decode_l3_writer

    monkeypatch.setattr(decode_l3_writer, "_writer_startups", threading.BoundedSemaphore(1))
    entered, release = threading.Event(), threading.Event()

    class SlowStore(_Store):
        def register_buffer(self, arena):
            super().register_buffer(arena)
            if phase == "rollback":
                raise RuntimeError("partial registration")
            entered.set()
            assert release.wait(3)

        def unregister_buffer(self, arena):
            if phase == "rollback":
                entered.set()
                assert release.wait(3)
            super().unregister_buffer(arena)

    store = SlowStore()
    started = time.monotonic()
    try:
        with pytest.raises(decode_l3_writer.WriteStartupTimeout) as caught:
            DecodeL3Writer(_Layout(), store, WriteSettings(startup_timeout_s=0.1), device="cpu")
        assert time.monotonic() - started < 1
        assert entered.is_set() and store.arena is not None
        assert not caught.value.writer.close()
        with pytest.raises(RuntimeError, match="capacity exhausted"):
            DecodeL3Writer(_Layout(), _Store(), WriteSettings(), device="cpu")
    finally:
        release.set()
    _wait_for(lambda: caught.value.writer.closed_drained)
    assert store.arena is None
    replacement = DecodeL3Writer(_Layout(), _Store(), WriteSettings(), device="cpu")
    assert replacement.close()


def test_full_only_layout_is_rejected_before_registration():
    layout = _Layout()
    layout.supports_state = False
    store = _Store()
    with pytest.raises(ValueError, match="complete FULL and joint state"):
        DecodeL3Writer(layout, store, WriteSettings(), device="cpu")
    assert store.arena is None


def test_writer_uses_actual_glm53_bound_layout_and_legacy_keys(monkeypatch):
    from test_glm53_decode_l3_layout_cpu import ID, d_fixture, p_fixture

    from flexkv.integration.sglang.glm53_decode_l3_layout import GLM53DecodeL3Layout

    layout = GLM53DecodeL3Layout.from_description(p_fixture(monkeypatch)[3](), identity=ID)
    target, draft, _, _ = d_fixture()
    bound = layout.bind_sglang(target, draft)
    store = _Store()
    writer = DecodeL3Writer(bound, store, WriteSettings(), device="cpu")
    try:
        req = _req(prompt=(1, 2, 3, 4, 5), cache_salt="shard")
        ns = ('["sglang-cache-v1",null,"shard"]',)
        first, second = layout.page_objects(req.origin_input_ids + req.output_ids[:3], ns)
        store.data[first.full.key] = b"old-full"
        expected_full = torch.empty((1, layout.full_size), dtype=torch.uint8)
        expected_state = torch.empty(layout.state_size, dtype=torch.uint8)
        bound.gather_full((1,), expected_full)
        bound.gather_state(2, (6, 2), expected_state, checkpoint_pages=2)
        writer.begin_step()

        def get_pages(start, stop):
            assert (start, stop) == (1, 2)
            return (1,)

        writer.checkpoint(
            req,
            end=8,
            state=WriteCheckpoint(2, (6, 2)),
            page_indices=get_pages,
            namespace=ns,
        )
        writer.finish_step()
        assert writer.close()
        assert store.puts == [[second.full.key], [second.state.key]]
        assert store.data[second.full.key] == expected_full[0].numpy().tobytes()
        assert store.data[second.state.key] == expected_state.numpy().tobytes()
    finally:
        assert writer.close()


def test_checkpoint_only_touches_complete_supported_pages(writer_factory):
    class _NoSlice(list):
        def __getitem__(self, key):
            raise AssertionError("must not inspect IDs during the non-boundary fast path")

    writer, layout, store = writer_factory()
    writer.begin_step()
    req = _req(generated=4)
    req.output_ids = _NoSlice(req.output_ids)
    _capture(writer, req)
    _capture(writer, _req(), end=5)
    _capture(writer, _req(finished_len=3))
    _capture(writer, _req(), state=None)
    _capture(writer, _req(multimodal_inputs=object()))
    _capture(writer, _req(extra_key="adapter"))
    _capture(writer, _req(retraction_count=1))
    writer.finish_step()
    assert writer.close()
    assert layout.captures == store.puts == store.probes == []


def test_publish_order_de_dupe_and_incremental_hash(writer_factory):
    writer, layout, store = writer_factory()
    first = _req(extra_key="adapter")
    duplicate = _req(extra_key="adapter")
    other = _req(first=20, extra_key="adapter")
    ns = ("adapter",)
    writer.begin_step()
    _capture(writer, first, namespace=ns)
    _capture(writer, duplicate, namespace=ns)
    _capture(writer, other, namespace=ns)
    writer.finish_step()
    writer.begin_step()
    _capture(writer, first, end=8, namespace=ns)
    writer.finish_step()
    assert writer.close()
    full = layout.keys(first.output_ids[:8], "full", ns)
    state = layout.keys(first.output_ids[:8], "state", ns)
    other_full = layout.keys(other.output_ids[:4], "full", ns)[0]
    other_state = layout.keys(other.output_ids[:4], "state", ns)[0]
    assert store.puts == [[full[0], other_full], [state[0], other_state], [full[1]], [state[1]]]
    assert store.data[full[0]] == b"\x01" * 3
    assert store.data[full[1]] == b"\x02" * 3
    assert store.data[state[1]] == b"\x07\x08"


@pytest.mark.parametrize("status", ["hit", "miss", "error"])
def test_prompt_is_verified_and_never_backfilled(writer_factory, status):
    writer, layout, store = writer_factory(batch_pages=1)
    req = _req(prompt=[1, 2, 3, 4, 5, 6, 7, 8, 9])
    seq = req.origin_input_ids + req.output_ids[:3]
    k0, k1, k2 = layout.keys(seq, "full")
    store.data[k0] = b"old"
    if status == "hit":
        store.data[k1] = b"old"
    if status == "error":
        store.probe_errors.add(k1)
    writer.begin_step()
    _capture(writer, req, end=12)
    writer.finish_step()
    assert writer.close()
    if status == "hit":
        assert store.puts == [[k2], [layout.keys(seq, "state")[-1]]]
    elif status == "miss":
        assert store.probes == [[k0], [k1], [k2], [k1]]
        assert store.puts == [[k2]]
        assert writer.snapshot()["state_skipped_unverified"] == 1
    else:
        assert store.probes == [[k0], [k1]]
        assert store.puts == []


def test_late_prompt_publication_enables_only_a_new_real_state(writer_factory):
    writer, layout, store = writer_factory()
    req = _req(prompt=(1, 2, 3, 4))
    seq = req.origin_input_ids + req.output_ids[:8]
    old, full1, full2 = layout.keys(seq, "full")
    _, state1, state2 = layout.keys(seq, "state")
    writer.begin_step()
    _capture(writer, req, end=8)
    writer.finish_step()
    _wait_for(lambda: writer.snapshot()["slots_used"] == 0)
    assert store.puts == [[full1]] and state1 not in store.data
    store.data[old] = b"late P"
    writer.begin_step()
    _capture(writer, req, end=12, state=WriteCheckpoint(5, (6,)))
    writer.finish_step()
    assert writer.close()
    assert store.puts == [[full1], [full2], [state2]]
    assert store.data[state2] == b"\x05\x06" and state1 not in store.data


@pytest.mark.parametrize("failed_pool", ["full", "state", "probe"])
def test_no_later_write_after_failed_dependency(writer_factory, failed_pool):
    writer, layout, store = writer_factory()
    broken, other = _req(), _req(first=40)
    full = layout.keys(broken.output_ids[:12], "full")
    state = layout.keys(broken.output_ids[:12], "state")
    if failed_pool == "full":
        store.put_errors.add(full[1])
    elif failed_pool == "probe":
        store.probe_errors.add(full[1])
    else:
        store.put_errors.add(state[1])
    writer.begin_step()
    _capture(writer, broken, end=8)
    _capture(writer, other, end=8)
    writer.finish_step()
    writer.begin_step()
    _capture(writer, broken, end=12)
    writer.finish_step()
    assert writer.close()
    assert full[0] in store.data
    assert state[0] not in store.data and state[1] not in store.data
    if failed_pool == "state":
        assert all(key in store.data for key in full) and state[2] in store.data
    else:
        assert all(key not in store.data for key in (full[1], full[2], state[2]))
    assert layout.keys(other.output_ids[:8], "state")[-1] in store.data


def test_budget_and_stalled_put_do_not_reuse_slots_or_restart_worker(writer_factory):
    writer, layout, store = writer_factory(host_slots=2, pages_per_step=1, close_timeout_s=0.02)
    store.release_put.clear()
    writer.begin_step()
    _capture(writer, _req(), end=8)  # cannot retain the terminal state for this step's partial capture
    _capture(writer, _req(first=20))
    _capture(writer, _req(first=30))  # page budget exhausted
    writer.finish_step()
    assert store.entered_put.wait(1)

    writer.begin_step()
    _capture(writer, _req(first=40))
    writer.finish_step()
    writer.begin_step()
    _capture(writer, _req(first=50))  # both slots pinned by the backlog
    writer.finish_step()
    assert [item for item in layout.captures if item[0] == "full"] == [("full", 1)] * 2
    assert writer.close() is False
    assert writer.close() is False
    assert writer._thread.is_alive() and store.arena is not None
    store.release_put.set()
    writer._thread.join(2)
    assert writer.close() is True
    assert store.arena is None and len(store.puts) == 3


def test_over_budget_progresses_without_inventing_state(writer_factory):
    writer, layout, store = writer_factory(host_slots=1, pages_per_step=2)
    req = _req()
    keys = layout.keys(req.output_ids[:12], "full")
    for i in range(3):
        writer.begin_step()
        _capture(writer, req, end=12, state=WriteCheckpoint(4, (5,)))
        writer.finish_step()
        _wait_for(lambda: writer.snapshot()["slots_used"] == 0)
        assert writer.snapshot()["captured_pages"] == i + 1
    assert writer.close()
    state = layout.keys(req.output_ids[:12], "state")[-1]
    assert store.puts == [[key] for key in (*keys, state)]
    assert writer.snapshot()["backpressure_pages"] == 3
    assert store.data[state] == b"\x04\x05"


@pytest.mark.parametrize("field,value", [("lora_id", "adapter"), ("kv_rotation_base", 0)])
def test_rejected_identity_stays_rejected_after_field_is_cleared(writer_factory, field, value):
    writer, layout, store = writer_factory()
    req = _req(**{field: value})
    writer.begin_step()
    _capture(writer, req)
    delattr(req, field)
    _capture(writer, req, end=8)
    writer.finish_step()
    assert writer.close()
    assert layout.captures == store.puts == store.probes == []


def _wait_for(predicate, timeout=1):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        threading.Event().wait(0.002)
    assert predicate()


@pytest.mark.parametrize("hugepage", [False, True])
def test_timed_out_put_quarantines_only_touched_capture_and_has_no_late_state(writer_factory, monkeypatch, hugepage):
    from flexkv.transfer import host_buffer

    freed = []
    if hugepage:
        monkeypatch.setenv("FLEXKV_DECODE_L3_USE_HUGEPAGE_HOST_BUFFER", "1")
        monkeypatch.setattr(host_buffer, "alloc_hugepage_tensor", lambda n, dtype, **kw: torch.empty(n, dtype=dtype))
        monkeypatch.setattr(host_buffer, "free_hugepage_tensor", lambda tensor: freed.append(tensor.nbytes))
    writer, layout, store = writer_factory(
        host_slots=2, put_timeout_s=0.03, cooldown_s=0.03, close_timeout_s=0.02, batch_pages=1,
    )
    store.release_put.clear()
    stuck, queued = _req(), _req(first=30)
    writer.begin_step()
    _capture(writer, stuck)
    _capture(writer, queued)
    writer.finish_step()
    assert store.entered_put.wait(1)
    _wait_for(lambda: writer.snapshot()["quarantined_slots"] == 1 and writer.snapshot()["slots_used"] == 1)
    assert stuck._decode_l3_write_prefix.broken and queued._decode_l3_write_prefix.broken
    writer.begin_step()
    _capture(writer, _req(first=40))
    writer.finish_step()
    assert writer.snapshot()["captured_pages"] == 2
    assert writer.snapshot()["put_timeouts"] == writer.snapshot()["breaker_trips"] == 1
    assert not writer.close() and store.arena is not None and not freed
    store.release_put.set()
    writer._thread.join(1)
    assert writer.close()
    assert len(freed) == int(hugepage)
    assert not freed or freed[0] > 2 * (layout.full_size + layout.state_size)
    assert len(store.puts) == 1 and all(key.startswith("full-") for key in store.data)


def test_late_put_drains_then_new_chain_recovers_without_retry(writer_factory):
    writer, layout, store = writer_factory(host_slots=1, put_timeout_s=0.06, cooldown_s=0.02)
    old, new = _req(), _req(first=30)
    store.release_put.clear()
    writer.begin_step()
    _capture(writer, old)
    writer.finish_step()
    assert store.entered_put.wait(1)
    _wait_for(lambda: writer.snapshot()["put_timeouts"] == 1)
    _wait_for(lambda: time.monotonic() >= writer._recovery_at)
    writer.begin_step()
    _capture(writer, new)
    writer.finish_step()
    assert writer.snapshot()["captured_pages"] == 1
    store.release_put.set()
    _wait_for(lambda: writer.snapshot()["slots_used"] == 0)
    writer.begin_step()
    _capture(writer, new)
    writer.finish_step()
    _wait_for(lambda: not writer.snapshot()["breaker_open"])
    writer.begin_step()
    _capture(writer, old, end=8)
    writer.finish_step()
    assert writer.close()
    assert store.puts == [
        layout.keys(old.output_ids[:4], "full"),
        layout.keys(new.output_ids[:4], "full"),
        layout.keys(new.output_ids[:4], "state"),
    ]


def test_stalled_prompt_probe_releases_slots_without_cold_backfill(writer_factory, monkeypatch):
    writer, layout, store = writer_factory(host_slots=1, probe_timeout_s=0.03, cooldown_s=0.03)
    gate, entered = threading.Event(), threading.Event()
    original = store.probe_objects

    def blocked(keys):
        if threading.current_thread().name == "decode-l3-prompt-probe":
            entered.set()
            assert gate.wait(2)
        return original(keys)

    monkeypatch.setattr(store, "probe_objects", blocked)
    try:
        req = _req(prompt=(1, 2, 3, 4))
        writer.begin_step()
        _capture(writer, req, end=8)
        writer.finish_step()
        assert entered.wait(1)
        _wait_for(lambda: writer.snapshot()["probe_timeouts"] == 1 and writer.snapshot()["slots_used"] == 0)
        assert writer.snapshot()["quarantined_slots"] == 0
        writer.begin_step()
        _capture(writer, _req(first=30))
        writer.finish_step()
        assert writer.snapshot()["captured_pages"] == 1
        assert req._decode_l3_write_prefix.broken and store.puts == []
    finally:
        gate.set()


def test_rapid_dedup_failure_cools_down_before_capture_then_recovers(writer_factory):
    writer, layout, store = writer_factory(failure_threshold=1, cooldown_s=0.06)
    failed, healthy = _req(), _req(first=30)
    store.probe_errors.update(layout.keys(failed.output_ids[:4], "full"))
    writer.begin_step()
    _capture(writer, failed)
    writer.finish_step()
    _wait_for(lambda: writer.snapshot()["breaker_open"] and writer.snapshot()["slots_used"] == 0)
    writer.begin_step()
    _capture(writer, healthy)
    writer.finish_step()
    assert writer.snapshot()["captured_pages"] == 1
    assert writer.snapshot()["breaker_drops"] == 1
    _wait_for(lambda: time.monotonic() >= writer._recovery_at)
    writer.begin_step()
    _capture(writer, healthy)
    _capture(writer, _req(first=40))  # a single half-open capture
    writer.finish_step()
    _wait_for(lambda: not writer.snapshot()["breaker_open"])
    writer.begin_step()
    _capture(writer, failed, end=8)
    writer.finish_step()
    assert writer.close()
    assert store.puts == [[layout.keys(healthy.output_ids[:4], pool)[0]] for pool in ("full", "state")]
    assert writer.snapshot()["captured_pages"] == 2


def test_snapshot_distinguishes_existing_and_new_objects(writer_factory):
    writer, layout, store = writer_factory()
    old, new = _req(), _req(first=30)
    for pool in ("full", "state"):
        store.data[layout.keys(old.output_ids[:4], pool)[0]] = b"existing"
    writer.begin_step()
    _capture(writer, old)
    _capture(writer, new)
    writer.finish_step()
    assert writer.close()
    stats = writer.snapshot()
    assert stats["published_objects"] == 4 and stats["put_objects"] == 2
    assert stats["full_existing"] == stats["state_existing"] == 1
    assert stats["full_put_success"] == stats["state_put_success"] == 1
    assert stats["d2h_ns"] > 0 and stats["put_ns"] > 0


def test_translation_failure_releases_safe_slot_within_same_step(writer_factory):
    writer, layout, store = writer_factory(host_slots=1, pages_per_step=1)
    failed, healthy = _req(), _req(first=30)

    def translate(*args):
        raise ValueError("bad physical page mapping")

    writer.begin_step()
    _capture(writer, failed, pages=translate)
    assert writer.snapshot()["slots_used"] == 0
    assert failed._decode_l3_write_prefix.broken
    _capture(writer, healthy)
    writer.finish_step()
    assert writer.close()
    assert store.puts == [[layout.keys(healthy.output_ids[:4], pool)[0]] for pool in ("full", "state")]


def test_missing_intermediate_state_does_not_skip_full_or_invent_state(writer_factory):
    writer, layout, store = writer_factory()
    req = _req()
    writer.begin_step()
    _capture(writer, req, state=None)
    writer.finish_step()
    writer.begin_step()
    _capture(writer, req, end=8)
    writer.finish_step()
    assert writer.close()
    full = layout.keys(req.output_ids[:8], "full")
    state = layout.keys(req.output_ids[:8], "state")
    assert store.puts == [[full[0]], [full[1]], [state[1]]]
    assert state[0] not in store.data


def test_concurrent_close_cannot_unregister_during_capture(writer_factory):
    writer, layout, store = writer_factory(close_timeout_s=0.03)
    entered, release = threading.Event(), threading.Event()

    def mapping(*args):
        entered.set()
        assert release.wait(2)
        return (1,)

    writer.begin_step()
    thread = threading.Thread(target=_capture, args=(writer, _req()), kwargs={"pages": mapping})
    thread.start()
    try:
        assert entered.wait(1)
        assert writer.close() is False and store.arena is not None
    finally:
        release.set()
        thread.join(1)
    assert writer.close() is True and store.arena is None


def test_invalid_state_does_not_publish_full_after_partial_capture(writer_factory, monkeypatch):
    writer, layout, store = writer_factory()

    def fail(*args, **kwargs):
        raise ValueError("invalid draft page geometry")

    monkeypatch.setattr(layout, "gather_state", fail)
    writer.begin_step()
    _capture(writer, _req())
    writer.finish_step()
    assert writer.close()
    assert layout.captures == [("full", 1)]
    assert store.probes == store.puts == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA pinned memory")
def test_event_submission_failure_retains_arena_and_reports_unfenced_source(monkeypatch):
    from flexkv.integration.sglang import decode_l3_writer

    class _BrokenStream:
        def record_event(self):
            raise RuntimeError("unable to submit CUDA event")

    layout, store = _Layout("cuda"), _Store()
    writer = DecodeL3Writer(layout, store, WriteSettings(), device="cuda")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: _BrokenStream())
    try:
        writer.begin_step()
        with pytest.raises(WriteFenceError, match="could not be fenced"):
            _capture(writer, _req())
        assert writer.close() is False
        assert writer in decode_l3_writer._unsafe_writers
        assert store.arena is not None and store.puts == []
    finally:
        # The fake stream did no GPU work and the fake Store retained no pointer.
        writer.close()
        decode_l3_writer._unsafe_writers.discard(writer)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA source/capture streams")
def test_capture_fence_protects_full_and_state_slots_before_reuse(writer_factory):
    writer, layout, store = writer_factory(device="cuda")
    producer, capture, reuse = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    pages = torch.zeros(1, device="cuda", dtype=torch.int64)
    state_src = torch.zeros(2, device="cuda", dtype=torch.uint8)

    def read_full(page_ids, host, *, non_blocking):
        assert page_ids == (1,)
        data = pages.to(torch.uint8).view(-1, 1).expand(-1, layout.full_size)
        host.copy_(data, non_blocking=non_blocking)

    def read_state(slot, draft, host, *, checkpoint_pages, non_blocking):
        host.copy_(state_src, non_blocking=non_blocking)

    layout.gather_full = read_full
    layout.gather_state = read_state
    with torch.cuda.stream(producer):
        pages.fill_(91)
        state_src.fill_(92)
        ready = producer.record_event()
    with torch.cuda.stream(capture):
        writer.begin_step()
        fence = writer.checkpoint(
            _req(),
            end=4,
            state=WriteCheckpoint(7, (8,)),
            page_indices=lambda start, stop: (1,),
            source_event=ready,
        )
    assert fence is not None
    with torch.cuda.stream(reuse):
        reuse.wait_event(fence)
        pages.fill_(100)
        state_src.fill_(101)
    writer.finish_step()
    reuse.synchronize()
    assert writer.close()
    assert list(store.data.values()) == [bytes([91]) * 3, bytes([92]) * 2]


class _DeferredStream:
    def __init__(self):
        self.ops = []
        self.waits = []

    def wait_event(self, event):
        self.waits.append(event)
        self.ops.append(event.synchronize)

    def record_event(self):
        ops, self.ops = self.ops, []
        complete = False

        def synchronize():
            nonlocal complete
            if not complete:
                for op in ops:
                    op()
                complete = True

        return SimpleNamespace(synchronize=synchronize)


def _mock_staging(writer, monkeypatch):
    capture, d2h = _DeferredStream(), _DeferredStream()
    writer._gpu_full = torch.empty_like(writer._full)
    writer._gpu_state = torch.empty_like(writer._state)
    writer._d2h_stream = d2h
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: capture)
    # CPU copies are synchronous, so complete stream dependencies on entry to
    # each actual copy below by draining the mocked wait immediately.
    def wait(event):
        d2h.waits.append(event)
        event.synchronize()

    d2h.wait_event = wait
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    return capture, d2h


def test_batch_gather_preserves_glm_bytes_after_source_reuse(writer_factory, monkeypatch):
    from test_glm53_decode_l3_layout_cpu import ID, d_fixture, p_fixture

    from flexkv.integration.sglang.decode_l3_writer import _GATHER_TILE_BYTES, _device_gather_kernel
    from flexkv.integration.sglang.glm53_decode_l3_layout import GLM53DecodeL3Layout

    pytest.importorskip("triton")
    from triton.runtime.interpreter import InterpretedFunction

    layout = GLM53DecodeL3Layout.from_description(p_fixture(monkeypatch)[3](), identity=ID)
    target, draft, _, _ = d_fixture()
    bound = layout.bind_sglang(target, draft)
    writer, _, store = writer_factory(layout=bound, pages_per_step=4)
    assert not writer.supports_checkpoint_batch
    capture, d2h = _mock_staging(writer, monkeypatch)
    writer._gather_tiles = tuple(torch.from_numpy(t) for t in bound.writer_gather_tiles(_GATHER_TILE_BYTES))
    interpreted = InterpretedFunction(_device_gather_kernel().fn)
    launches = []

    def launch(rows, full_count):
        launches.append(rows.tolist())
        full, state = writer._gather_tiles
        full_programs = full_count * len(full)
        grid = (full_programs + (len(rows) - full_count) * len(state),)
        capture.ops.append(lambda: interpreted[grid](
            torch.from_numpy(rows), full, state, writer._gpu_full, writer._gpu_state, full_programs,
            len(full), len(state), writer.full_size, writer.state_size, rows.shape[1], _GATHER_TILE_BYTES,
        ))

    monkeypatch.setattr(writer, "_launch_gather", launch)
    a, b, truncated, invalid = _req(), _req(), _req(first=20), _req(first=50)
    ready = capture.record_event()
    checkpoints, expected = [], {}
    for req, pages, slot, tail, scope, admitted in (
        (a, (3,), 2, (4,), ("a",), 1),
        (invalid, (2,), 2, (99,), ("bad",), 0),
        (b, (3, 1), 3, (6, 5), ("b",), 2),
        (truncated, (2, 3), 1, (5, 6), ("bounded",), 1),
    ):
        checkpoints.append((req, dict(
            end=4 * len(pages), state=WriteCheckpoint(slot, tail), page_indices=pages,
            source_event=ready, namespace=scope,
        )))
        if not admitted:
            continue
        objects = layout.page_objects(req.output_ids[:4 * admitted], namespace=scope)
        full = torch.empty((admitted, layout.full_size), dtype=torch.uint8)
        bound.gather_full(pages[:admitted], full)
        expected.update((obj.full.key, row.numpy().tobytes()) for obj, row in zip(objects, full))
        if admitted == len(pages):
            state = torch.empty(layout.state_size, dtype=torch.uint8)
            bound.gather_state(slot, tail, state, checkpoint_pages=admitted)
            expected[objects[-1].state.key] = state.numpy().tobytes()

    writer.begin_step()
    fences = writer.checkpoint_batch(checkpoints)
    assert len(fences) == len(launches) == 1
    assert capture.waits == [ready]
    assert launches[0] == [
        [0, 3, 0, 0], [1, 3, 0, 0], [2, 1, 0, 0], [3, 2, 0, 0], [0, 2, 4, 0], [1, 3, 6, 5],
    ]
    assert not store.data

    # Reuse on a different stream is legal after waiting for the shared fence,
    # even though the worker has not started D2H and the Store has not read it.
    reuse = _DeferredStream()
    reuse.wait_event(fences[0])
    sources = [rows for _, rows in (*bound._full, *bound._draft)] + [rows for rows, _ in bound._state]
    reuse.ops.extend(rows.zero_ for rows in sources)
    reuse.record_event().synchronize()
    writer.finish_step()
    assert writer.close()
    assert d2h.waits == list(fences)
    assert store.data == expected
    stats = writer.snapshot()
    assert stats["gather_kernel_submissions"] == 1
    assert stats["d2h_copy_submissions"] == 2
    assert stats["capture_failures"] == 1
    assert stats["slots_used"] == 0


def test_bad_batch_descriptor_iterator_never_launches_gather(writer_factory, monkeypatch):
    writer, layout, store = writer_factory()
    layout.validate_full_pages = lambda pages: pages
    layout.validate_state_sources = lambda slot, pages, count: (slot, pages)
    writer._gather_tiles = object()

    def checkpoints():
        yield _req(), dict(end=4, state=WriteCheckpoint(2, (3,)), page_indices=(1,))
        raise ValueError("description failed")

    def unexpected_launch(*args):
        pytest.fail("an exception would hide the source fence")

    monkeypatch.setattr(writer, "_launch_gather", unexpected_launch)
    writer.begin_step()
    with pytest.raises(ValueError, match="description failed"):
        writer.checkpoint_batch(checkpoints())
    writer.finish_step()
    assert writer.close()
    assert writer.snapshot()["slots_used"] == 0
    assert not store.puts


@pytest.mark.parametrize("phase", ["source", "host", "wait"])
def test_batch_missing_fence_keeps_reserved_slots_and_store_owner(monkeypatch, phase):
    from flexkv.integration.sglang import decode_l3_writer

    layout, store = _Layout(), _Store()
    layout.draft_tail_pages = 1
    layout.validate_full_pages = lambda pages: pages
    layout.validate_state_sources = lambda slot, pages, count: (slot, pages)
    writer = DecodeL3Writer(layout, store, WriteSettings(), device="cpu")
    capture, d2h = _mock_staging(writer, monkeypatch)
    writer._gather_tiles = object()
    submissions = []

    def launch(*args):
        submissions.append(args)
        if phase == "source":
            raise RuntimeError("submission status unknown")

    def fail_record():
        raise RuntimeError("no fence")

    monkeypatch.setattr(writer, "_launch_gather", launch)
    if phase == "wait":
        def wait_event(event):
            raise RuntimeError("could not establish the source wait")

        monkeypatch.setattr(d2h, "wait_event", wait_event)
        monkeypatch.setattr(capture, "record_event", lambda: SimpleNamespace(synchronize=fail_record))
    else:
        monkeypatch.setattr(capture if phase == "source" else d2h, "record_event", fail_record)
    try:
        writer.begin_step()
        checkpoints = [(_req(first=i), dict(
            end=4, state=WriteCheckpoint(2, (3,)), page_indices=(i,),
        )) for i in (1, 2)]
        if phase == "source":
            with pytest.raises(WriteFenceError, match="source capture could not be fenced"):
                writer.checkpoint_batch(checkpoints)
        else:
            assert len(writer.checkpoint_batch(checkpoints)) == 1
        writer.finish_step()
        assert not writer.close()
        assert len(submissions) == 1
        assert writer in decode_l3_writer._unsafe_writers
        assert writer.snapshot()["slots_used"] == 2
        assert writer.bound is layout and writer._gpu_full is not None and writer._gpu_state is not None
        assert store.arena is not None and not store.puts
    finally:
        # No device operations or native Store pointers exist in this fixture.
        writer.close()
        decode_l3_writer._unsafe_writers.discard(writer)
