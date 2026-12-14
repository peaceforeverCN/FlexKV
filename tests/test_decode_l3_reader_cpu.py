import ctypes
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from flexkv.integration.sglang.decode_l3_reader import DecodeL3Reader, PullSettings, ReaderStatus


def eventually(check):
    deadline = time.monotonic() + 3
    while True:
        result = check()
        if result:
            return result
        assert time.monotonic() < deadline, "Decode L3 asynchronous operation never completed"
        time.sleep(0.001)


def request(start=0):
    return SimpleNamespace(origin_input_ids=list(range(start, start + 16)))


class Store:
    def __init__(self, read=None):
        self.read = read or (lambda keys: ["hit"] * len(keys))
        self.calls = []
        self.host = None

    def register_buffer(self, host):
        assert threading.current_thread().daemon
        self.host = host

    def unregister_buffer(self, host):
        assert threading.current_thread().daemon
        assert host is self.host
        self.host = None

    def get_objects(self, keys, pointers, sizes):
        assert threading.current_thread().daemon
        self.calls.append(keys)
        result = self.read(keys)
        for key, pointer, size, status in zip(keys, pointers, sizes, result):
            if status == "hit":
                ctypes.memset(pointer, int(key), size)
            elif status == "short":
                ctypes.memset(pointer, 255, size - 1)
        return result


class Layout:
    page_size = 2
    page_bytes = 16
    pd_capability = "cpu-test"
    supports_resident_dsa = True

    def __init__(self):
        self.values = {}
        self.waves = []

    def keys(self, req, start, end):
        assert threading.current_thread().daemon
        return [str(req.origin_input_ids[p * self.page_size]) for p in range(start, end)]

    def scatter(self, pages, targets, *, stream):
        assert threading.current_thread().daemon
        self.waves.append(tuple(targets))
        self.values.update((dst, bytes(page.tolist())) for page, dst in zip(pages, targets, strict=True))


@pytest.fixture
def make_reader(tmp_path):
    readers = []
    gates = []

    def build(layout=None, store=None, *, device="cpu", **overrides):
        options = {"slot_bytes": 16 * 8, "wave_pages": 2, "pod_lock_dir": str(tmp_path), **overrides}
        reader = DecodeL3Reader(layout or Layout(), store or Store(), PullSettings(**options), device=device)
        readers.append(reader)
        return reader

    def gate():
        event = threading.Event()
        gates.append(event)
        return event

    yield build, gate
    for event in gates:
        event.set()
    for reader in readers:
        eventually(reader.close)


def submit(reader, start=0, end=8, req=None):
    return eventually(lambda: reader.submit(req or request(), start, end))


@pytest.mark.parametrize("hole", ["miss", "short", "error"])
def test_only_exact_contiguous_bytes_are_committable(make_reader, hole):
    build, _ = make_reader
    store = Store(lambda keys: ["hit", "hit", hole, "hit"])
    reader = build(store=store, get_wave_pages=4)
    job = submit(reader, 1, 7)
    eventually(lambda: job.get_done)
    assert not reader.should_wait(job)
    assert reader.ready_end(job, 1, 7) == 3
    assert reader.commit(job, 1, [40, 42, 44], None) == 0
    assert reader.commit(job, 1, [40, 40], None) == 0
    assert reader.commit(job, 1, [40, 42], None) == 2
    assert reader.commit(job, 1, [40, 42], None) == 0
    eventually(lambda: reader.poll(job) is ReaderStatus.READY)
    assert reader.drained(job)
    assert reader.layout.values == {40: bytes([2] * 16), 42: bytes([4] * 16)}
    reader.release(job)
    reader.release(job)
    assert reader.snapshot()["adopted_pages"] == 2
    assert reader.snapshot()["cost_model"]["settled_prefetched_pages"] == 3
    assert reader.snapshot()["cost_model"]["wasted_prefetched_pages"] == 1
    assert reader.pd_capability == "cpu-test"
    assert reader.supports_resident_dsa


def test_zero_wait_during_wedged_get_and_feedback_only_after_late_wave(make_reader):
    build, gate = make_reader
    unblock = gate()
    entered = threading.Event()

    def read(keys):
        if keys[0] == "4":
            entered.set()
            assert unblock.wait(3)
        return ["hit"] * len(keys)

    reader = build(store=Store(read), host_slots=1, prefetch_timeout_s=0.2)
    job = submit(reader)
    assert entered.wait(3)
    assert reader.ready_end(job, 0, 8) == 2
    assert not reader.should_wait(job)
    assert reader.commit(job, 0, [5, 6], None) == 2
    eventually(lambda: reader.poll(job) is ReaderStatus.READY)
    reader.release(job)
    assert reader.drained(job)
    eventually(lambda: reader.snapshot().get("wedged_gets") == 1)
    assert reader.submit(request(), 0, 4) is None
    assert reader.snapshot()["cost_model"]["settled_prefetched_pages"] == 0
    assert reader.close() is False
    assert reader.store.host is not None
    unblock.set()
    eventually(reader.close)
    assert reader.store.host is None
    assert reader.snapshot()["cost_model"]["settled_prefetched_pages"] == 4
    assert reader.snapshot()["cost_model"]["wasted_prefetched_pages"] == 2


def test_fixed_workers_isolate_a_stuck_get_without_poisoning_other_slot(make_reader):
    build, gate = make_reader
    unblock = gate()
    entered = threading.Event()

    def read(keys):
        if keys[0] == "0":
            entered.set()
            assert unblock.wait(3)
        return ["hit"] * len(keys)

    reader = build(store=Store(read), prefetch_timeout_s=0.15)
    stuck = submit(reader, end=2)
    assert entered.wait(3)
    eventually(lambda: reader.snapshot().get("wedged_gets") == 1)
    assert reader.ready_end(stuck, 0, 2) == 0
    assert reader.drained(stuck)
    reader.cancel(stuck)
    assert reader.snapshot()["free_slots"] == 1
    ok = submit(reader, req=request(20), end=2)
    eventually(lambda: reader.ready_end(ok, 0, 2) == 2)
    assert reader.commit(ok, 0, torch.tensor([31, 32]), None) == 2
    eventually(lambda: reader.poll(ok) is ReaderStatus.READY)
    reader.release(ok)
    assert reader.snapshot()["free_slots"] == 1
    unblock.set()
    eventually(lambda: reader.snapshot()["free_slots"] == 2)


def test_rank_pod_limits_and_copy_timeout_do_not_recycle_live_destinations(make_reader):
    build, gate = make_reader
    entered = threading.Event()
    unblock = gate()

    class SlowLayout(Layout):
        def scatter(self, pages, targets, *, stream):
            entered.set()
            assert unblock.wait(3)
            super().scatter(pages, targets, stream=stream)

    reader = build(layout=SlowLayout(), h2d_timeout_s=0.15, pod_max_inflight=1)
    peer = build(pod_max_inflight=1)
    job, same_rank, other_rank = submit(reader), submit(reader), submit(peer)
    for owner, attempt in [(reader, job), (reader, same_rank), (peer, other_rank)]:
        eventually(lambda: owner.ready_end(attempt, 0, 2) == 2)
    assert reader.commit(job, 0, [1, 2], None) == 2
    assert entered.wait(3)
    assert reader.poll(job) is ReaderStatus.PENDING
    assert reader.commit(same_rank, 0, [3, 4], None) == 0
    assert peer.commit(other_rank, 0, [3, 4], None) == 0
    assert reader.snapshot()["skip_rank_limit"] == 1
    assert peer.snapshot()["skip_pod_limit"] == 1
    eventually(lambda: reader.poll(job) is ReaderStatus.FAILED)
    reader.cancel(job)
    assert not reader.drained(job)
    assert reader.close() is False
    assert peer.commit(other_rank, 0, [3, 4], None) == 0
    unblock.set()
    eventually(lambda: reader.drained(job))
    assert reader.snapshot()["cost_model"]["wasted_prefetched_pages"] > 0
    assert peer.commit(other_rank, 0, [3, 4], None) == 2
    eventually(lambda: peer.poll(other_rank) is ReaderStatus.READY)
    peer.release(other_rank)


def test_hash_input_is_frozen_and_copy_is_split_into_waves(make_reader):
    build, gate = make_reader
    unblock = gate()

    class DelayedLayout(Layout):
        def keys(self, req, start, end):
            assert unblock.wait(3)
            return super().keys(req, start, end)

    reader = build(layout=DelayedLayout(), get_wave_pages=3, wait_budget_s=0.5)
    req = request()
    job = submit(reader, start=2, end=9, req=req)
    req.origin_input_ids[:] = [255] * 16
    assert reader.should_wait(job)
    assert reader.ready_end(job, 2, 8) == 2
    unblock.set()
    eventually(lambda: job.get_done)
    assert not reader.should_wait(job)
    assert reader.ready_end(job, 2, 9) == 8
    assert reader.store.calls == [["4", "6", "8"], ["10", "12", "14"]]
    assert reader.commit(job, 3, [20, 21, 22, 23, 24], None) == 5
    eventually(lambda: reader.poll(job) is ReaderStatus.READY)
    assert reader.layout.waves == [(20, 21), (22, 23), (24,)]
    assert reader.layout.values[20] == bytes([6] * 16)
    assert reader.layout.values[24] == bytes([14] * 16)
    reader.release(job)


def test_cuda_event_is_placed_on_allocation_stream_and_gate_completion(make_reader, monkeypatch):
    build, gate = make_reader
    completion = gate()
    queued = threading.Event()
    allocation_fence = object()
    wrappers = []
    unpatched_empty = torch.empty

    class CopyStream:
        def wait_event(self, event):
            assert event is allocation_fence
            wrappers.append("wait")

        def record_event(self):
            wrappers.append("completion")
            queued.set()
            return SimpleNamespace(query=completion.is_set)

    class AllocationStream:
        def record_event(self):
            assert not threading.current_thread().daemon
            wrappers.append("allocation")
            return allocation_fence

    def scatter(pages, targets, *, stream):
        assert isinstance(stream, CopyStream)
        wrappers.append("scatter")

    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory, **kw: unpatched_empty(*a, **kw))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: CopyStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    reader = build(
        device="cuda", layout=SimpleNamespace(page_size=2, page_bytes=16, keys=Layout().keys, scatter=scatter)
    )
    job = submit(reader)
    eventually(lambda: reader.ready_end(job, 0, 2) == 2)
    assert reader.commit(job, 0, [4, 5], None) == 0
    assert reader.commit(job, 0, [4, 5], AllocationStream()) == 2
    assert queued.wait(3)
    assert wrappers == ["allocation", "wait", "scatter", "completion"]
    assert reader.poll(job) is ReaderStatus.PENDING
    assert not reader.drained(job)
    completion.set()
    eventually(lambda: reader.poll(job) is ReaderStatus.READY)
    reader.release(job)


def test_gpu_query_failure_never_recycles_unproven_destination(tmp_path, monkeypatch):
    fence_failed = threading.Event()
    unpatched_empty = torch.empty

    class CopyStream:
        def wait_event(self, event):
            pass

        def record_event(self):
            def query():
                fence_failed.set()
                raise RuntimeError("injected query failure")

            return SimpleNamespace(query=query)

    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory, **kw: unpatched_empty(*a, **kw))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: CopyStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    reader = DecodeL3Reader(
        Layout(), Store(), PullSettings(slot_bytes=128, host_slots=1, pod_lock_dir=str(tmp_path)), device="cuda"
    )
    job = submit(reader)
    eventually(lambda: reader.ready_end(job, 0, 2) == 2)
    assert reader.commit(job, 0, [4, 5], SimpleNamespace(record_event=lambda: object())) == 2
    assert fence_failed.wait(3)
    eventually(lambda: reader.poll(job) is ReaderStatus.FAILED)
    reader.cancel(job)
    assert not reader.drained(job)
    assert reader.close() is False
    assert reader.store.host is not None
    assert reader.snapshot()["free_slots"] == 0
    # The reader intentionally retains the unprovable transfer for process lifetime.


def test_cost_model_store_waves_and_reserve_use_layout_geometry():
    settings = PullSettings(cost_model=True, probe_wave_pages=4)
    from flexkv.integration.sglang.decode_l3_cost_model import DecodeL3CostModel

    model = DecodeL3CostModel(settings, slot_pages=128, page_size=16)
    model.ewma_hit_rate = 0.2
    model.zero_hit_streak = 4
    assert model.select_get_wave_pages(32, 0) == 4
    assert model.select_get_wave_pages(32, 4) == 8
    assert model.select_get_wave_pages(32, 16) == 32
    # With a 16-token page, 64 candidate tokens meet the reserve exception.
    args = (4, 4 << 20, 1, 2, 0, 1)
    assert model.evaluate_admission(*args, mm_candidate_tokens=63)[1] == "skip_cost_slot_reserve"
    assert model.evaluate_admission(*args, mm_candidate_tokens=64)[1] != "skip_cost_slot_reserve"
    assert model.snapshot()["cost_probe_waves"] == 1
    assert model.snapshot()["cost_ramp_waves"] == 1
    assert model.snapshot()["cost_full_waves"] == 1
