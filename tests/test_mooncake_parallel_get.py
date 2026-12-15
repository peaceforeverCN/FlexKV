"""Bounded completion-driven reads without a live Store or GPU allocation."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig
from flexkv.transfer.backends import MooncakeStoreBackend

pytestmark = pytest.mark.unit


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "2")
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES", str(2 * 12288))
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)
    instance = MooncakeStoreClient(MooncakeStoreConfig(max_get_batch_bytes=1))
    yield instance
    instance.shutdown_get_workers()


def test_fast_read_refills_worker_without_releasing_slow_destination(client):
    entered, release, third = Event(), Event(), Event()

    def get(keys, pointers, sizes):
        if keys == ["a"]:
            entered.set()
            assert release.wait(5)
        elif keys == ["b"]:
            assert entered.wait(5)
        elif keys == ["c"]:
            third.set()
        return [0] if keys == ["b"] else sizes

    client.zero_copy_get_impl = get
    with ThreadPoolExecutor(max_workers=1) as caller:
        result = caller.submit(client.batch_get, list("abc"), [1, 2, 3], [1, 1, 1])
        try:
            assert third.wait(5)
            assert not result.done()
        finally:
            release.set()
        assert result.result(timeout=5) == [True, False, True]


@pytest.mark.parametrize("failure", ["sdk", "result_count", "submit"])
def test_failure_drains_all_accepted_writers(client, failure):
    entered, release, failed = Event(), Event(), Event()
    executor = client._get_executor

    def get(keys, pointers, sizes):
        if keys == ["a"] and failure != "submit":
            assert entered.wait(5)
            failed.set()
            if failure == "sdk":
                raise RuntimeError("injected SDK failure")
            return []
        entered.set()
        assert release.wait(5)
        return sizes

    class RejectSecond:
        count = 0

        def submit(self, *args):
            self.count += 1
            if self.count == 2:
                assert entered.wait(5)
                failed.set()
                raise RuntimeError("injected submission failure")
            return executor.submit(*args)

        def shutdown(self, **kwargs):
            executor.shutdown(**kwargs)

    if failure == "submit":
        client._get_executor = RejectSecond()
    client.zero_copy_get_impl = get
    with ThreadPoolExecutor(max_workers=1) as caller:
        result = caller.submit(client.batch_get, list("ab"), [1, 2], [1, 1])
        try:
            assert failed.wait(5)
            assert not result.done()
        finally:
            release.set()
        with pytest.raises(RuntimeError):
            result.result(timeout=5)


def test_raw_call_limit_and_padded_aggregate_are_independent(client):
    client._config.max_get_batch_bytes = 2
    client.zero_copy_get_impl = lambda keys, pointers, sizes: sizes
    assert client.batch_get(["a", "b"], [1, 2], [1, 1]) == [True, True]
    client._config.max_get_batch_bytes = 0
    with pytest.raises(ValueError, match="aggregate"):
        client.batch_get(["large"], [1], [24577])


def test_closed_client_cannot_restart_setup(client, monkeypatch):
    client.shutdown_get_workers()
    monkeypatch.setattr(client, "_ensure_setup", lambda: pytest.fail("setup after close"))
    with pytest.raises(RuntimeError, match="closed"):
        client.batch_get(["a"], [1], [1])


def test_query_only_client_has_no_get_executor(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "4")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    instance = MooncakeStoreClient(MooncakeStoreConfig(), query_only=True)
    try:
        assert instance._get_concurrency == 1
        assert instance._get_executor is None
    finally:
        instance.shutdown_get_workers()


@pytest.mark.parametrize("segment", [0, 1 << 30])
@pytest.mark.parametrize("read_only", [False, True])
def test_worker_setup_uses_segment_only_for_writers(monkeypatch, segment, read_only):
    events = []
    sdk = SimpleNamespace(setup=lambda *args: events.append(("setup", args[2], args[4])) or 0)
    monkeypatch.setitem(sys.modules, "mooncake.store", SimpleNamespace(MooncakeDistributedStore=lambda: sdk))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: events.append(("check",)))
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: events.append(("warmup",)))
    config = MooncakeStoreConfig(global_segment_size=segment)
    c = MooncakeStoreClient(config, read_only=read_only)
    try:
        assert events == [("setup", 0 if read_only else segment, config.protocol)] + (
            [] if read_only else [("check",), ("warmup",)]
        )
        if read_only:
            assert c.batch_put(["k"], [10], [4]) == [False]
            with pytest.raises(RuntimeError, match="read-only"):
                c.zero_copy_put_impl(["k"], [10], [4])
            with pytest.raises(RuntimeError, match="read-only"):
                c.clear()
    finally:
        c.shutdown_get_workers()


def test_independent_read_budget_counts_wedged_batch_until_native_return(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "2")
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES", str(2 * 12288))
    client = MooncakeStoreClient(MooncakeStoreConfig(), read_only=True, defer_setup=True)
    client._is_setup = True
    release, entered = Event(), Event()
    calls = []

    def get(keys, pointers, sizes):
        calls.append(keys)
        entered.set()
        assert release.wait(5)
        return sizes

    client._store = SimpleNamespace(batch_get_into=get)
    try:
        first = client.submit_get(["a", "b"], [100, 200], [4, 4])
        assert entered.wait(2)
        assert client.batch_get(["c"], [300], [4]) == [False]
        assert calls == [["a", "b"]]
        assert not first.done()
        release.set()
        assert first.result(timeout=2)[0] == [True, True]
        assert client.batch_get(["c"], [300], [4]) == [True]
    finally:
        release.set()
        client.shutdown_get_workers()
    with pytest.raises(RuntimeError, match="closed"):
        client.submit_get(["d"], [400], [4])


def test_backend_drains_before_unregister(monkeypatch):
    calls = []
    backend = MooncakeStoreBackend.__new__(MooncakeStoreBackend)
    backend.mooncake_client = SimpleNamespace(shutdown_get_workers=lambda: calls.append("drain"))
    backend._registered_regions = [(1, 4096)]
    monkeypatch.setattr("flexkv.transfer.backends._unregister_mooncake_regions",
                        lambda client, regions: calls.append("unregister"))
    backend.shutdown()
    assert calls == ["drain", "unregister"]
    assert backend._registered_regions == []
