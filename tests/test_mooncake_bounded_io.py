"""SDK contract tests; no Mooncake server or device transfer is started."""

import threading
import time
from types import SimpleNamespace

import pytest
import torch

from flexkv.external import mooncake_store_utils as mc
from flexkv.external.mooncake_store_utils import (
    DecodeL3Store,
    MooncakeStoreClient,
    MooncakeStoreConfig,
    StoreRpcLane,
)

pytestmark = pytest.mark.unit


def client(get_results=None, put_results=None, limit=8, exists=None):
    calls = []

    def batch_get_into(keys, pointers, sizes):
        calls.append(("get", list(keys), list(pointers), list(sizes)))
        return [get_results[k] for k in keys] if get_results is not None else list(sizes)

    def batch_put_from(keys, pointers, sizes):
        calls.append(("put", list(keys), list(pointers), list(sizes)))
        return [put_results[k] for k in keys] if put_results is not None else [0] * len(keys)

    config = MooncakeStoreConfig(max_get_batch_bytes=limit, max_put_batch_bytes=limit)
    c = MooncakeStoreClient(config, defer_setup=True)
    c._is_setup = True
    c._store = SimpleNamespace(
        batch_get_into=batch_get_into,
        batch_put_from=batch_put_from,
        batch_is_exist=lambda keys: [int(k in (exists or [])) for k in keys],
    )
    return c, calls


@pytest.mark.parametrize("actual", [-1, 0, 3, 5])
def test_single_get_rejects_non_exact_read(actual):
    c, calls = client(get_results={"a": actual})
    assert c.get("a", 100, 4) is False
    assert len(calls) == 1  # no retry


@pytest.mark.parametrize("limit,groups", [(8, [["a", "b"], ["c"], ["d"]]), (0, [["a", "b", "c", "d"]])])
def test_get_batches_preserve_order_and_partial_results(limit, groups):
    c, calls = client(get_results={"a": 4, "b": -1, "c": 4, "d": 5}, limit=limit)
    assert c.batch_get(list("abcd"), [10, 20, 30, 40], [4, 4, 4, 5]) == [True, False, True, True]
    assert [call[1] for call in calls] == groups
    assert [p for call in calls for p in call[2]] == [10, 20, 30, 40]
    assert all(sum(call[3]) <= limit for call in calls) if limit else True


def test_put_batches_keep_existing_keys_and_per_key_status():
    c, calls = client(put_results={"a": 0, "c": -1, "d": 0}, exists=["b"])
    assert c.batch_put(list("abcd"), [10, 20, 30, 40], [4, 4, 5, 4]) == [True, True, False, True]
    assert [call[1] for call in calls] == [["a"], ["c"], ["d"]]
    assert c.put("a", 10, 4) is True


def test_put_dedup_unknown_is_not_a_miss(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_METADATA_COOLDOWN_S", "60")
    c, calls = client()
    c._store.batch_is_exist = lambda keys: [1, -1, 0, False, 0.0, -704]
    assert c.batch_put(list("abcdef"), [10, 20, 30, 40, 50, 60], [4] * 6) == [
        True, False, True, False, False, False,
    ]
    assert calls == [("put", ["c"], [30], [4])]
    assert c.batch_put(["b"], [20], [4]) == [False]
    assert len(calls) == 1


def test_dedup_timeout_never_consumes_late_missing_result(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_METADATA_TIMEOUT_MS", "100")
    monkeypatch.setenv("FLEXKV_MOONCAKE_METADATA_COOLDOWN_S", "0")
    c, calls = client()
    started, release = threading.Event(), threading.Event()
    probes = []

    def query(keys):
        probes.append(keys)
        started.set()
        assert release.wait(5)
        return [0]

    c._store.batch_is_exist = query
    try:
        assert c.batch_put(["a"], [10], [4]) == [False]
        assert started.is_set()
        assert c.batch_put(["b"], [20], [4]) == [False]
        assert probes == [["a"]]
    finally:
        release.set()
    c._metadata._pending.result(timeout=2)
    assert calls == []
    c._store.batch_is_exist = lambda keys: [1]
    assert c.batch_put(["a"], [10], [4]) == [True]
    assert calls == []


@pytest.mark.parametrize("pool", ["full", "swa", "mamba"])
def test_ordinary_match_bypasses_blocked_setup_and_resumes(monkeypatch, pool):
    monkeypatch.setattr(MooncakeStoreConfig, "from_file", lambda cfg: MooncakeStoreConfig())
    started, release = threading.Event(), threading.Event()
    setups = []

    def setup(c):
        setups.append(c)
        started.set()
        assert release.wait(5)
        c._store = SimpleNamespace(batch_is_exist=lambda keys: [1] * len(keys))
        c._is_setup = True

    monkeypatch.setattr(MooncakeStoreClient, "setup", setup)
    engine = mc.MooncakeStoreCacheEngine(SimpleNamespace(
        tokens_per_block=4,
        swa=SimpleNamespace(enabled=pool == "swa"),
        mamba=SimpleNamespace(enabled=pool == "mamba"),
    ))
    sequence = SimpleNamespace(num_blocks=2, block_hashes=[1, 2])
    try:
        assert started.wait(2)
        assert engine.match(sequence).kv_matched_blocks == 0
        assert engine.match(sequence).kv_matched_blocks == 0
        assert len(setups) == 1
        if pool == "swa":
            assert engine.swa_tail_key_exists("1") is None
    finally:
        release.set()
    engine.mooncake_store_client._query_setup.result(timeout=2)
    match = engine.match(sequence)
    assert match.kv_matched_blocks == 2
    if pool == "swa":
        assert match.swa_hit_blocks == 2
    if pool == "mamba":
        assert match.mamba_hit_blocks == 2


@pytest.mark.parametrize("close_status,retry", [(0, True), (-1, False)])
def test_query_setup_does_not_replace_an_undrained_watcher(monkeypatch, close_status, retry):
    monkeypatch.setenv("FLEXKV_MOONCAKE_METADATA_COOLDOWN_S", "0")
    setups = []

    def setup(c):
        setups.append(c)
        if len(setups) == 1:
            c._store = SimpleNamespace(close=lambda: close_status)
            raise RuntimeError("setup failed after native allocation")
        c._store = SimpleNamespace(batch_is_exist=lambda keys: [1])
        c._is_setup = True

    monkeypatch.setattr(MooncakeStoreClient, "setup", setup)
    c = MooncakeStoreClient(MooncakeStoreConfig(), query_only=True, background_query_setup=True)
    c._query_setup.result(timeout=2)
    assert c.batch_exists_bounded(["a"], wait_for_setup=True) == ([1] if retry else None)
    assert len(setups) == (2 if retry else 1)


@pytest.mark.parametrize("operation", ["batch_get", "batch_put"])
@pytest.mark.parametrize("sizes", [[4], [4, 0], [4, -1], [4, 9]])
def test_invalid_buffers_fail_before_io(operation, sizes):
    c, calls = client()
    with pytest.raises(ValueError):
        getattr(c, operation)(["a", "b"], [10, 20], sizes)
    assert calls == []


@pytest.mark.parametrize(
    "operation,sdk", [("batch_get", "batch_get_into"), ("batch_put", "batch_put_from"), ("batch_put", "batch_is_exist")]
)
@pytest.mark.parametrize("results", [None, [], [0, 0]])
def test_malformed_result_count_raises(operation, sdk, results):
    c, _ = client()

    def malformed(*args):
        return results

    setattr(c._store, sdk, malformed)
    if sdk == "batch_is_exist":
        assert c.batch_put(["a"], [10], [4]) == [False]
    else:
        with pytest.raises(RuntimeError, match="results for 1 keys"):
            getattr(c, operation)(["a"], [10], [4])


@pytest.mark.parametrize("operation", ["batch_get", "batch_put"])
def test_empty_batch_does_not_call_sdk(operation):
    c, calls = client()
    assert getattr(c, operation)([], [], []) == []
    assert calls == []


@pytest.mark.parametrize("limit", [-1, 1.5, True, "8"])
def test_invalid_budget_rejected(limit):
    with pytest.raises(ValueError, match="nonnegative integer"):
        MooncakeStoreConfig(max_get_batch_bytes=limit)


@pytest.fixture
def decode_sdk(monkeypatch):
    legacy, calls = client()
    sdk = legacy._store
    sdk.register_buffer = lambda ptr, size: 0
    sdk.unregister_buffer = lambda ptr: 0
    closed, setup = [], []
    sdk.close = lambda: closed.append(True)

    def fake_setup(store):
        setup.append(threading.current_thread())
        store._store = sdk
        store._is_setup = True

    monkeypatch.setattr(MooncakeStoreClient, "setup", fake_setup)
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda store, deadline: None)
    monkeypatch.delenv("MC_STORE_CLUSTER_ID", raising=False)
    cfg = MooncakeStoreConfig(global_segment_size=0, max_get_batch_bytes=8, max_put_batch_bytes=8)
    return cfg, sdk, calls, setup, closed


def test_decode_store_classifies_each_object_without_retry(decode_sdk):
    cfg, sdk, calls, _, _ = decode_sdk
    result = {"hit": 4, "miss": -704, "short": 3, "fault": -1}

    def get(keys, pointers, sizes):
        calls.append(list(keys))
        return [result[key] for key in keys]

    sdk.batch_get_into = get
    c = DecodeL3Store(cfg)
    host = torch.empty(16, dtype=torch.uint8)
    c.register_buffer(host)
    assert c.get_objects(list(result), [host.data_ptr() + i for i in range(0, 16, 4)], [4] * 4) == [
        "hit", "miss", "short", "error"
    ]
    assert calls == [["hit", "miss"], ["short", "fault"]]
    c.unregister_buffer(host)
    assert c.close()


def test_decode_store_registers_padding_but_denies_data_access_and_overlap(decode_sdk):
    cfg, sdk, _, _, _ = decode_sdk
    registered, unregistered = [], []
    sdk.register_buffer = lambda ptr, size: registered.append((ptr, size)) or 0
    sdk.unregister_buffer = lambda ptr: unregistered.append(ptr) or 0
    sdk.batch_get_into = lambda keys, ptrs, sizes: sizes
    sdk.batch_put_from = lambda keys, ptrs, sizes: [0] * len(keys)
    reader, writer = DecodeL3Store(cfg), DecodeL3Store(cfg)
    backing = torch.empty(16, dtype=torch.uint8)
    host = backing[:10]
    base = host.data_ptr()
    reader.register_buffer(host, backing=backing)
    try:
        assert registered == [(base, 16)]
        assert reader.get_objects(["a"], [base + 9], [1]) == ["hit"]
        assert reader.put_objects(["b"], [base + 9], [1]) == [True]
        for transfer in (reader.get_objects, reader.put_objects):
            for offset, size in ((9, 2), (10, 1), (15, 1), (16, -1)):
                with pytest.raises(ValueError, match="outside"):
                    transfer(["c"], [base + offset], [size])
        with pytest.raises(RuntimeError, match="overlapping"):
            writer.register_buffer(backing[10:])
        writer.unregister_buffer(backing[10:])
        assert not unregistered and registered == [(base, 16)]
    finally:
        reader.unregister_buffer(host)
        assert reader.close() and writer.close()
    assert unregistered == [base]


def test_decode_store_failed_native_registration_is_not_usable_until_unregistered(decode_sdk):
    cfg, sdk, _, _, _ = decode_sdk
    events = []
    sdk.register_buffer = lambda ptr, size: events.append(("register", size)) or -1
    sdk.unregister_buffer = lambda ptr: events.append(("unregister", ptr)) or 0
    store = DecodeL3Store(cfg)
    backing = torch.empty(32, dtype=torch.uint8)
    host = backing[:8]
    with pytest.raises(RuntimeError, match="register_buffer failed"):
        store.register_buffer(host, backing=backing)
    with pytest.raises(ValueError, match="outside"):
        store.get_objects(["a"], [host.data_ptr()], [1])
    assert not store.close()
    store.unregister_buffer(host)
    assert store.close()
    assert events == [("register", 32), ("unregister", host.data_ptr())]


def test_decode_store_keeps_metadata_probe_out_of_put(decode_sdk):
    cfg, sdk, _, _, _ = decode_sdk
    c = DecodeL3Store(cfg)
    sdk.batch_is_exist = lambda keys: [1, 0, -1]
    assert c.probe_objects(["a", "b", "c"]) == ["hit", "miss", "error"]
    sdk.batch_is_exist = None
    sdk.batch_put_from = lambda keys, ptrs, sizes: [0, -1]
    host = torch.empty(8, dtype=torch.uint8)
    c.register_buffer(host)
    assert c.put_objects(["a", "b"], [host.data_ptr(), host.data_ptr() + 4], [4, 4]) == [True, False]
    c.unregister_buffer(host)
    assert c.close()


def test_decode_store_shares_setup_and_closes_only_last_lease(decode_sdk):
    cfg, _, _, calls, closed = decode_sdk
    a = DecodeL3Store(cfg)
    b = DecodeL3Store(cfg)
    assert not calls
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor() as pool:
        assert list(pool.map(lambda store: store.probe_objects(["k"]), [a, b] * 4)) == [["miss"]] * 8
    assert len(calls) == 1
    assert a.close() and a.close() and not closed
    with pytest.raises(RuntimeError, match="closing"):
        a.probe_objects(["k"])
    assert b.probe_objects(["k"]) == ["miss"]
    assert b.close() and b.close() and closed == [True]


def test_decode_store_close_cannot_unbind_accepted_get(decode_sdk):
    cfg, sdk, _, _, closed = decode_sdk
    store = DecodeL3Store(cfg)
    host = torch.empty(4, dtype=torch.uint8)
    store.register_buffer(host)
    entered, release = threading.Event(), threading.Event()

    def get(keys, ptrs, sizes):
        entered.set()
        assert release.wait(2)
        return [4]

    sdk.batch_get_into = get
    results = []
    thread = threading.Thread(target=lambda: results.extend(store.get_objects(["key"], [host.data_ptr()], [4])))
    thread.start()
    try:
        assert entered.wait(1)
        assert not store.close() and not closed
        with pytest.raises(RuntimeError, match="still in use"):
            store.unregister_buffer(host)
        with pytest.raises(RuntimeError, match="closing"):
            store.get_objects(["key"], [host.data_ptr()], [4])
    finally:
        release.set()
        thread.join(2)
    assert results == ["hit"]
    store.unregister_buffer(host)
    assert store.close() and closed == [True]


def test_decode_store_concurrent_native_close_is_bounded_and_single_call(decode_sdk):
    cfg, sdk, _, _, closed = decode_sdk
    entered, release = threading.Event(), threading.Event()

    def close():
        closed.append(True)
        entered.set()
        assert release.wait(2)

    sdk.close = close
    store = DecodeL3Store(cfg)
    assert store.probe_objects(["key"]) == ["miss"]
    try:
        assert not store.close() and entered.is_set()
        assert not store.close() and closed == [True]
        with pytest.raises(RuntimeError, match="still closing"):
            DecodeL3Store(cfg)
    finally:
        release.set()
    assert store.close() and closed == [True]


def test_metadata_lanes_are_independent_and_single_flight(decode_sdk):
    cfg, sdk, _, _, _ = decode_sdk
    store = DecodeL3Store(cfg)
    entered, release = threading.Event(), threading.Event()

    def probe(keys):
        if keys == ("prompt",):
            entered.set()
            assert release.wait(2)
        return [1]

    sdk.batch_is_exist = probe
    try:
        deadline = time.monotonic() + 0.05
        blocked = store.submit_probe("prompt-probe", ["prompt"], deadline)
        assert entered.wait(1)
        with pytest.raises(TimeoutError):
            StoreRpcLane.wait(blocked, deadline)
        assert not blocked.done() and not blocked.cancel()
        deadline = time.monotonic() + 1
        with pytest.raises(TimeoutError, match="outstanding"):
            store.submit_probe("prompt-probe", ["other"], deadline)
        healthy = store.submit_probe("put-dedup", ["write"], deadline)
        assert StoreRpcLane.wait(healthy, deadline) == ["hit"]
        assert not store.close()
    finally:
        release.set()
    assert blocked.result(1) == ["hit"]
    assert store.close()


def test_timed_out_split_put_does_not_issue_next_native_batch(decode_sdk):
    cfg, sdk, calls, _, _ = decode_sdk
    first, second = DecodeL3Store(cfg), DecodeL3Store(cfg)
    host = torch.empty(10, dtype=torch.uint8)
    first.register_buffer(host)
    entered, release = threading.Event(), threading.Event()

    def put(keys, ptrs, sizes):
        calls.append(list(keys))
        entered.set()
        assert release.wait(2)
        return [0]

    sdk.batch_put_from = put
    deadline = time.monotonic() + 0.05
    try:
        future = first.submit_put(["a", "b"], [host.data_ptr(), host.data_ptr() + 5], [5, 5], deadline)
        assert entered.wait(1)
        with pytest.raises(TimeoutError):
            StoreRpcLane.wait(future, deadline)
        with pytest.raises(TimeoutError, match="outstanding"):
            second.submit_put(["c"], [host.data_ptr()], [5], time.monotonic() + 1)
        with pytest.raises(RuntimeError, match="still in use"):
            first.unregister_buffer(host)
    finally:
        release.set()
    with pytest.raises(TimeoutError):
        future.result(1)
    assert calls == [["a"]]
    first.unregister_buffer(host)
    assert first.close() and second.close()


def test_decode_setup_deadline_is_shared_and_late_native_setup_is_not_reused(decode_sdk, monkeypatch):
    cfg, sdk, _, _, closed = decode_sdk
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setenv("FLEXKV_MOONCAKE_SETUP_TIMEOUT_S", "0.05")

    def setup(client):
        client._store = sdk
        entered.set()
        assert release.wait(2)
        client._is_setup = True

    monkeypatch.setattr(MooncakeStoreClient, "setup", setup)
    a, b = DecodeL3Store(cfg), DecodeL3Store(cfg)
    try:
        with pytest.raises(TimeoutError):
            a.probe_objects(["a"])
        assert entered.is_set()
        with pytest.raises(TimeoutError):
            b.probe_objects(["b"])
        assert a.close() and not b.close() and not closed
        with pytest.raises(RuntimeError, match="still closing"):
            DecodeL3Store(cfg)
    finally:
        release.set()
    with pytest.raises(TimeoutError):
        b._owner.startup.result(1)
    assert b.close() and closed == [True]


def test_absolute_readiness_deadline_bounds_slow_http_body(monkeypatch):
    store = MooncakeStoreClient(MooncakeStoreConfig(master_addr="host:15152"), defer_setup=True)
    entered, release = threading.Event(), threading.Event()

    def slow_get(url, *, timeout):
        assert 0 < timeout <= 0.05
        entered.set()
        assert release.wait(2)
        return SimpleNamespace(status_code=200, text="segment")

    monkeypatch.setattr(mc.requests, "get", slow_get)
    before = time.monotonic()
    try:
        with pytest.raises(ValueError, match="timeout"):
            store.check_server(deadline=before + 0.05)
        assert entered.is_set() and time.monotonic() - before < 0.5
    finally:
        release.set()
