import ctypes
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from flexkv.external.mooncake_store_utils import DecodeL3Store, MooncakeStoreClient, MooncakeStoreConfig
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
        self.hosts = {}

    @property
    def host(self):
        return next(iter(self.hosts.values()), None)

    def register_buffer(self, host, *, backing=None):
        assert threading.current_thread().daemon
        if backing is not None:
            assert host.data_ptr() == backing.data_ptr()
            assert host.nbytes <= backing.nbytes
        self.hosts[host.data_ptr()] = host

    def unregister_buffer(self, host):
        assert threading.current_thread().daemon
        assert self.hosts.pop(host.data_ptr()) is host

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


@pytest.mark.parametrize("backend", [None, "torch"])
def test_scatter_backend_configuration_reaches_copy_lane(make_reader, backend):
    assert PullSettings().scatter_backend == "cuda_2d"
    assert PullSettings().wait_budget_s == 0
    with pytest.raises(ValueError, match="scatter_backend"):
        PullSettings(scatter_backend="invalid")

    class TorchLayout(Layout):
        def scatter(self, pages, targets, *, stream, backend):
            assert backend == "torch"
            super().scatter(pages, targets, stream=stream)

    build, _ = make_reader
    reader = build(layout=TorchLayout(), scatter_backend=backend) if backend else build()
    job = submit(reader, 1, 4)
    eventually(lambda: job.get_done)
    assert reader.commit(job, 1, [7, 3, 5], None) == 3
    eventually(lambda: reader.poll(job) is ReaderStatus.READY)
    assert reader.drained(job)
    assert reader.layout.waves == [(7, 3), (5,)]
    assert reader.layout.values == {7: bytes([2] * 16), 3: bytes([4] * 16), 5: bytes([6] * 16)}
    reader.release(job)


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

    reader = build(store=Store(read), host_slots=1, prefetch_timeout_s=0.2, max_wedged_slots=0)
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
    before = reader.snapshot()["cost_model"]
    assert reader.close() is False
    assert reader.closed_local_drained
    assert reader.store.host is not None
    unblock.set()
    eventually(reader.close)
    assert reader.store.host is None
    snap = reader.snapshot()
    assert snap["discarded_late_waves"] == 1
    assert snap["wasted_pages"] == 2
    assert snap["store_get_ms_count"] == 2 and snap["store_get_ms_max"] > 0
    assert snap["h2d_ms_count"] == 1 and snap["h2d_ms_max"] > 0
    feedback = snap["cost_model"]
    assert feedback["settled_prefetched_pages"] == 4
    assert feedback["wasted_prefetched_pages"] == 2
    assert feedback["ewma_store_rpc_ms"] == before["ewma_store_rpc_ms"]
    assert feedback["ewma_hit_rate"] == before["ewma_hit_rate"]


@pytest.mark.parametrize("stop", ["deadline", "cancel"])
def test_decode_store_stops_native_batches_without_recycling_inflight_arena(
    make_reader, monkeypatch, stop,
):
    build, gate = make_reader
    release, entered = gate(), threading.Event()
    calls, registered = [], set()

    def get(keys, pointers, sizes):
        calls.extend(keys)
        if keys == ["0"]:
            entered.set()
            assert release.wait(3)
        for pointer, size in zip(pointers, sizes, strict=True):
            ctypes.memset(pointer, 7, size)
        return sizes

    def setup(client):
        client._store = SimpleNamespace(
            batch_get_into=get,
            register_buffer=lambda ptr, size: registered.add(ptr) or 0,
            unregister_buffer=lambda ptr: registered.remove(ptr) or 0,
            close=lambda: None,
        )
        client._is_setup = True

    monkeypatch.setattr(MooncakeStoreClient, "setup", setup)
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self, deadline: None)
    store = DecodeL3Store(MooncakeStoreConfig(global_segment_size=0, max_get_batch_bytes=16))
    reader = build(store=store, host_slots=1, get_wave_pages=4, max_wedged_slots=0,
                   prefetch_timeout_s=0.25 if stop == "deadline" else 3, cooldown_s=0)
    job = submit(reader, end=4)
    try:
        assert entered.wait(2)
        if stop == "deadline":
            eventually(lambda: reader.snapshot()["store_timeouts"] == 1)
        else:
            reader.cancel(job)
        assert reader.ready_end(job, 0, 4) == 0
        assert not job.get_done and registered
        assert reader.snapshot()["free_slots"] == 0
        assert reader.submit(request(), 0, 4) is None
    finally:
        release.set()
    eventually(lambda: job.get_done and reader.snapshot()["free_slots"] == 1)
    assert calls == ["0"]
    dropped = "discarded_late_waves" if stop == "deadline" else "discarded_cancelled_waves"
    assert reader.snapshot()[dropped] == 1
    eventually(reader.close)
    assert not registered and store.close()


def test_unwedged_worker_continues_without_allocating_another_slot(make_reader):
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


@pytest.mark.parametrize("hugepage", [False, True])
def test_wedged_workers_replace_then_use_bounded_recovery_lane(make_reader, monkeypatch, hugepage):
    from flexkv.transfer import host_buffer

    mapped, freed = [], []
    if hugepage:
        monkeypatch.setenv("FLEXKV_DECODE_L3_USE_HUGEPAGE_HOST_BUFFER", "1")
        monkeypatch.setenv("FLEXKV_HUGEPAGE_SIZE_BYTES", str(2 << 20))

        def allocate(n, dtype, *, page_size_bytes, unmap_at_exit):
            assert not unmap_at_exit
            mapped.append((n, page_size_bytes))
            return torch.empty(n, dtype=dtype)

        monkeypatch.setattr(host_buffer, "alloc_hugepage_tensor", allocate)
        monkeypatch.setattr(host_buffer, "free_hugepage_tensor", lambda tensor: freed.append(tensor.nbytes))
    build, gate = make_reader
    gates = {str(key): (threading.Event(), gate()) for key in (0, 20, 40)}

    def read(keys):
        if keys[0] in gates:
            entered, unblock = gates[keys[0]]
            entered.set()
            assert unblock.wait(3)
        return ["hit"] * len(keys)

    store = Store(read)
    reader = build(store=store, host_slots=1, max_wedged_slots=1, get_concurrency=1,
                   prefetch_timeout_s=0.1, failure_threshold=4)
    first = submit(reader, end=2)
    assert gates["0"][0].wait(3)
    assert len(store.hosts) == 1  # Backups are not allocated on launch or on healthy use.
    eventually(lambda: reader.snapshot()["escaped_get_workers"] == 1)
    replacement = submit(reader, req=request(20), end=2)
    assert replacement.host.data_ptr() != first.host.data_ptr()
    assert gates["20"][0].wait(3)
    eventually(lambda: reader.snapshot()["wedged_worker_cap_hits"] == 1)

    recovery = submit(reader, req=request(40), end=8)
    assert gates["40"][0].wait(3)
    assert recovery.target_end == 2  # The additional slot is only a probe wave.
    assert len({job.host.data_ptr() for job in (first, replacement, recovery)}) == 3
    eventually(lambda: reader.snapshot()["wedged_gets"] == 3)
    snap = reader.snapshot()
    assert snap["active_escaped_get_workers"] == 1
    assert snap["active_get_workers"] == 3
    assert snap["active_recovery_get_workers"] == 1
    assert snap["overflow_slots"] == 1 and snap["recovery_slot"]
    assert snap["host_bytes"] == (8 + 8 + 2) * 16
    for _ in range(5):
        assert reader.submit(request(60), 0, 2) is None
    assert len(store.hosts) == 3

    gates["40"][1].set()
    eventually(lambda: recovery.get_done)
    good = submit(reader, req=request(60), end=8)
    assert good.slot == recovery.slot and good.target_end == 2
    eventually(lambda: reader.ready_end(good, 0, 2) == 2)
    assert reader.commit(good, 0, [10, 11], None) == 2
    eventually(lambda: reader.poll(good) is ReaderStatus.READY)
    assert reader.layout.values == {10: bytes([60] * 16), 11: bytes([62] * 16)}
    reader.release(good)
    assert reader.ready_end(first, 0, 2) == reader.ready_end(replacement, 0, 2) == 0

    gates["0"][1].set()
    eventually(lambda: reader.snapshot()["escaped_get_workers"] == 2)
    assert reader.snapshot()["active_escaped_get_workers"] == 1
    gates["20"][1].set()
    eventually(lambda: reader.snapshot()["wedged_slots"] == 0)
    assert reader.snapshot()["discarded_late_waves"] == 3
    assert mapped == [(2 << 20, 2 << 20)] * (3 if hugepage else 0)
    assert not freed
    eventually(reader.close)
    assert freed == [2 << 20] * (3 if hugepage else 0)


def test_failed_spare_registration_is_retained_and_bounded(tmp_path):
    entered, unblock = threading.Event(), threading.Event()

    def read(keys):
        entered.set()
        assert unblock.wait(3)
        return ["hit"] * len(keys)

    class FailingStore(Store):
        def register_buffer(self, host):
            super().register_buffer(host)
            if host.ndim == 2:
                raise RuntimeError("registration may have partially succeeded")

        def unregister_buffer(self, host):
            if host.ndim == 2:
                raise RuntimeError("unregistration unproven")
            super().unregister_buffer(host)

    store = FailingStore(read)
    reader = DecodeL3Reader(
        Layout(), store,
        PullSettings(host_slots=1, slot_bytes=128, prefetch_timeout_s=0.1, max_wedged_slots=1,
                     cooldown_s=0, pod_lock_dir=str(tmp_path)),
        device="cpu",
    )
    try:
        job = submit(reader, end=2)
        assert entered.wait(3)
        eventually(lambda: reader.snapshot()["wedged_gets"] == 1)
        assert reader.submit(request(20), 0, 2) is None
        eventually(lambda: reader.snapshot()["retained_overflow_slots"] == 1)
        assert reader.submit(request(20), 0, 2) is None
        assert reader.snapshot()["overflow_slot_errors"] == 1
        assert len(store.hosts) == 2
        assert reader.close() is False
        assert reader.closed_local_drained and job.host is not None
    finally:
        unblock.set()
        reader.close()
    eventually(lambda: reader.snapshot()["host_bytes"] == 0)
    assert reader.snapshot()["retained_host_bytes"] == 128
    assert len(store.hosts) == 1 and not reader.closed_drained


def test_short_trips_health_but_normal_miss_does_not(make_reader):
    build, _ = make_reader
    responses = {"0": "miss", "20": "short", "40": "error"}
    reader = build(store=Store(lambda keys: [responses.get(keys[0], "hit")] * len(keys)),
                   cooldown_s=0.1, failure_threshold=1)
    for key, expected_trip in ((0, 0), (20, 1), (40, 2)):
        job = submit(reader, req=request(key), end=2)
        eventually(lambda: job.get_done)
        reader.cancel(job)
        assert reader.snapshot()["store_breaker_trips"] == expected_trip
    snap = reader.snapshot()
    assert snap["store_misses"] == 1 and snap["store_short_objects"] == 2
    assert snap["store_transport_errors"] == 1 and snap["store_errors"] == 2
    assert reader.submit(request(60), 0, 2) is None
    healthy = submit(reader, req=request(60), end=2)
    eventually(lambda: healthy.get_done)
    assert reader.ready_end(healthy, 0, 2) == 2
    reader.cancel(healthy)


def test_quarantine_cools_without_releasing_an_active_copy(make_reader):
    build, gate = make_reader
    entered, unblock = threading.Event(), gate()

    class SlowLayout(Layout):
        def scatter(self, pages, targets, *, stream):
            entered.set()
            assert unblock.wait(3)
            super().scatter(pages, targets, stream=stream)

    reader = build(layout=SlowLayout())
    copying, unused = submit(reader, end=2), submit(reader, end=2)
    eventually(lambda: copying.get_done and unused.get_done)
    assert reader.commit(copying, 0, [4, 5], None) == 2
    assert entered.wait(3)
    with pytest.raises(ValueError, match="quarantine cooldown"):
        reader.quarantine(1, cooldown_s=True)
    reader.quarantine(8, cooldown_s=0.1)
    assert reader.ready_end(unused, 0, 2) == 0
    assert reader.submit(request(), 0, 2) is None
    assert reader.snapshot()["quarantined_private_pages"] == 8
    assert not reader.drained(copying)
    recovered = submit(reader, end=2)
    assert reader.snapshot()["quarantine_recoveries"] == 1
    assert not reader.drained(copying)
    reader.quarantine(2)
    reader.quarantine(3, cooldown_s=0)
    assert reader.snapshot()["quarantine_permanent"] and reader.snapshot()["quarantined_private_pages"] == 13
    assert reader.ready_end(recovered, 0, 2) == 0
    assert reader.submit(request(), 0, 2) is None
    unblock.set()
    eventually(lambda: reader.poll(copying) is ReaderStatus.READY)
    reader.release(copying)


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


def test_close_drains_local_copy_and_unlocks_pod_before_blocked_get(make_reader):
    build, gate = make_reader
    get_entered, copy_entered = threading.Event(), threading.Event()
    get_unblock, copy_unblock = gate(), gate()

    def read(keys):
        if keys[0] == "4":
            get_entered.set()
            assert get_unblock.wait(3)
        return ["hit"] * len(keys)

    class SlowLayout(Layout):
        def scatter(self, pages, targets, *, stream):
            copy_entered.set()
            assert copy_unblock.wait(3)
            super().scatter(pages, targets, stream=stream)

    reader = build(layout=SlowLayout(), store=Store(read), pod_max_inflight=1)
    peer = build(pod_max_inflight=1)
    job, other = submit(reader), submit(peer, end=2)
    assert get_entered.wait(3)
    eventually(lambda: other.get_done)
    assert reader.commit(job, 0, [4, 5], None) == 2 and copy_entered.wait(3)
    assert not reader.close() and not reader.closed_local_drained
    assert peer.commit(other, 0, [6, 7], None) == 0
    copy_unblock.set()
    eventually(lambda: reader.closed_local_drained)
    assert reader.drained(job) and not reader.closed_drained
    assert reader.store.host is not None and not job.get_done
    assert peer.commit(other, 0, [6, 7], None) == 2
    eventually(lambda: peer.poll(other) is ReaderStatus.READY)
    peer.release(other)
    get_unblock.set()
    eventually(reader.close)
    assert reader.store.host is None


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


@pytest.mark.parametrize("hugepage", [False, True])
def test_cuda_event_is_placed_on_allocation_stream_and_gate_completion(make_reader, monkeypatch, hugepage):
    from flexkv.transfer import host_buffer

    native = []
    if hugepage:
        from flexkv.integration.sglang import comm

        empty = torch.empty
        monkeypatch.setenv("FLEXKV_DECODE_L3_USE_HUGEPAGE_HOST_BUFFER", "1")
        monkeypatch.setenv("FLEXKV_HUGEPAGE_SIZE_BYTES", str(2 << 20))
        monkeypatch.setattr(host_buffer, "alloc_hugepage_tensor", lambda n, dtype, **kw: empty(n, dtype=dtype))
        monkeypatch.setattr(host_buffer, "free_hugepage_tensor", lambda tensor: native.append("unmap"))
        monkeypatch.setattr(comm, "_load_cudart", lambda: SimpleNamespace(
            cudaHostRegister=lambda *args: native.append("pin") or 0,
            cudaHostUnregister=lambda ptr: native.append("unpin") or 0,
        ))
        monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
        monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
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
        device="cuda:0", layout=SimpleNamespace(page_size=2, page_bytes=16, keys=Layout().keys, scatter=scatter)
    )
    job = submit(reader)
    eventually(lambda: reader.ready_end(job, 0, 2) == 2)
    assert reader.commit(job, 0, [4, 5], None) == 0
    assert reader.commit(job, 0, [4, 5], AllocationStream()) == 2
    assert queued.wait(3)
    assert wrappers == ["allocation", "wait", "scatter", "completion"]
    assert reader.poll(job) is ReaderStatus.PENDING
    assert not reader.drained(job)
    if hugepage:
        assert reader.close() is False
        assert native == ["pin"] and reader.store.host is not None
        completion.set()
        eventually(reader.close)
        assert reader.store.host is None and native == ["pin", "unpin", "unmap"]
    else:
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
    assert not reader.closed_local_drained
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
