"""Focused unit tests for Mooncake per-block transfer completion results.

Upstream wrote these against ``MooncakeStoreTransferWorker.launch_transfer``.
That class is gone: mooncake-store is a ``StorageBackend`` now, and the
CPU<->Remote *edge* it plugs into is ``CPURemoteTransferWorker``.  The
behaviour under test did not move, though -- it just spans two objects instead
of one, so each case drives the same pair the runtime does:
``TransferWorkerBase._run_backend`` -> ``MooncakeStoreBackend.transfer_blocks``.

The contract these pin down is the reason the split is safe:

* a partial result stays partial (non-contiguous misses are preserved),
* every failure -- in key building, in the store call, in the result count,
  even in perf logging -- still *completes* the op with all-False rather than
  raising, because an op that never reports hangs its graph and leaks every
  cache block the plan holds.
"""

from queue import Empty, Queue
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("flexkv.c_ext")

from flexkv.common.transfer import TransferType
from flexkv.external.mooncake_store_keys import PoolKind
from flexkv.transfer.backends import MooncakeStoreBackend
from flexkv.transfer.workers import CPURemoteTransferWorker
from flexkv.transfer.workers.runtime import TransferWorkerBase
from flexkv.transfer.worker_op import WorkerTransferResult


pytestmark = pytest.mark.unit


def _backend(block_results=None, error=None):
    """A backend with the store client and key building stubbed out.

    ``object.__new__`` skips ``__init__`` deliberately: constructing the real
    thing dials a mooncake master and registers RDMA memory regions, neither of
    which says anything about how a result is reported.
    """
    backend = object.__new__(MooncakeStoreBackend)
    backend.pool_kind = PoolKind.KV
    backend._keys_and_ptrs = lambda _op, _src, _dst: (
        [100, 200, 300],
        [16, 16, 16],
        ["k0", "k1", "k2"],
    )

    def batch_get(_keys, _ptrs, _sizes):
        if error is not None:
            raise error
        return block_results

    backend.mooncake_client = SimpleNamespace(batch_get=batch_get)
    return backend


def _worker(backend):
    """A worker shell holding just what ``_run_backend`` reads."""
    worker = object.__new__(CPURemoteTransferWorker)
    worker.worker_id = 0
    worker._backend = backend
    worker._log_transfer_performance = lambda *_args, **_kwargs: None
    return worker


def _remote2h_op(op_id=17):
    block_ids = np.array([0, 1, 2], dtype=np.int64)
    return SimpleNamespace(
        transfer_op_id=op_id,
        transfer_graph_id=0,
        transfer_type=TransferType.REMOTE2H,
        # -1 slots: block ids ride on the op itself rather than the shared op
        # buffer, which is what every mooncake op does (see WorkerTransferOp).
        src_slot_id=-1,
        dst_slot_id=-1,
        valid_block_num=3,
        src_block_ids=block_ids,
        dst_block_ids=block_ids,
    )


def _launch(backend, op):
    return TransferWorkerBase._run_backend(_worker(backend), op)


def test_mooncake_preserves_non_contiguous_block_results():
    result = _launch(_backend([True, False, True]), _remote2h_op())

    assert result == WorkerTransferResult(
        transfer_op_id=17,
        block_results=(True, False, True),
    )


def test_mooncake_exception_still_returns_completed_failure():
    backend = _backend(error=RuntimeError("injected get failure"))

    result = _launch(backend, _remote2h_op(op_id=23))

    assert result == WorkerTransferResult(
        transfer_op_id=23,
        block_results=(False, False, False),
    )


def test_mooncake_preprocess_exception_still_returns_completed_failure():
    backend = _backend()

    def fail_preprocess(_op, _src, _dst):
        raise RuntimeError("injected preprocess failure")

    backend._keys_and_ptrs = fail_preprocess

    result = _launch(backend, _remote2h_op(op_id=29))

    assert result == WorkerTransferResult(
        transfer_op_id=29,
        block_results=(False, False, False),
    )


@pytest.mark.parametrize("block_results", [None, [True, False]])
def test_mooncake_invalid_result_count_fails_closed(block_results):
    result = _launch(_backend(block_results), _remote2h_op(op_id=31))

    assert result.block_results == (False, False, False)


def test_mooncake_perf_logging_exception_still_completes():
    backend = _backend([True, True, True])
    worker = _worker(backend)
    worker._log_transfer_performance = Mock(side_effect=RuntimeError("log failure"))

    result = TransferWorkerBase._run_backend(worker, _remote2h_op(op_id=37))

    # Completed, not raised -- and failed closed, because a worker that cannot
    # record what it did is not one whose success we should believe.
    assert result == WorkerTransferResult(
        transfer_op_id=37,
        block_results=(False, False, False),
    )


class _BatchPipe:
    def __init__(self, ops, events):
        self.items = list(ops) + [None]
        self.events = events

    def poll(self, timeout=0):
        return bool(self.items)

    def recv(self):
        return self.items.pop(0)

    def send(self, reply):
        self.events.append(("control", reply["request_id"]))


def _kv_op(op_id, count, direction=TransferType.REMOTE2H):
    from flexkv.common.pool import PoolId

    op = _remote2h_op(op_id)
    op.transfer_graph_id = op_id * 10
    op.transfer_type = direction
    op.valid_block_num = count
    op.src_block_ids = np.arange(count, dtype=np.int64) + op_id * 10
    op.dst_block_ids = op.src_block_ids.copy()
    op.mooncake_store_block_hashes = np.array(
        [f"{op_id}-{i}" for i in range(count)])
    op.mooncake_store_swa_block_hashes = None
    op.pool_id = PoolId.FULL_KV
    op.is_swa = False
    return op


def _batch_worker(monkeypatch, ops, raw=None):
    import torch
    from flexkv.transfer.workers import runtime

    def no_cuda(*_args, **_kwargs):
        raise AssertionError("Mooncake worker must not initialize or pin CUDA")

    monkeypatch.setattr(torch.cuda, "init", no_cuda)
    monkeypatch.setattr(torch.cuda, "_lazy_init", no_cuda)
    monkeypatch.setattr(torch.Tensor, "pin_memory", no_cuda)
    monkeypatch.setattr(runtime.nvtx, "push_range", Mock())
    monkeypatch.setattr(runtime.nvtx, "pop_range", Mock())
    monkeypatch.setattr(runtime.trace, "build_worker_metrics", lambda op, *_: {
        "op_id": op.transfer_op_id, "graph_id": op.transfer_graph_id})
    backend = object.__new__(MooncakeStoreBackend)
    backend.pool_kind = PoolKind.KV
    backend.block_size_bytes = 16
    backend.bytes_per_block = 16
    backend._cpu_buffer = SimpleNamespace(data_ptr=lambda: 4096)
    backend.pp_rank = backend.node_layer_start = backend.node_layer_end = 0
    backend.pp_size = 1
    backend.total_layers = 0
    backend.layout_version = backend.mamba_draft_tail_tag = ""
    calls = []
    events = []

    def transfer(direction, keys, ptrs, sizes):
        calls.append((direction, list(keys), list(ptrs), list(sizes)))
        events.append(("sdk", direction))
        return np.ones(len(keys), dtype=bool) if raw is None else raw

    backend.mooncake_client = SimpleNamespace(
        batch_get=lambda *args: transfer("get", *args),
        batch_put=lambda *args: transfer("put", *args),
    )
    worker = _worker(backend)
    worker.transfer_conn = _BatchPipe(ops, events)
    completed = []

    def report(item):
        completed.append(item)
        events.append(("op", item[0].transfer_op_id))

    worker.finished_ops_queue = SimpleNamespace(put=report)
    worker._handle_control = Mock(return_value="ok")
    return worker, calls, completed, events


def test_read_only_worker_completes_an_independent_batch_before_a_stuck_read(monkeypatch):
    from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig

    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "2")
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES", str(2 * 12288))
    worker, _, _, _ = _batch_worker(monkeypatch, [])
    client = MooncakeStoreClient(MooncakeStoreConfig(), read_only=True, defer_setup=True)
    worker._backend.mooncake_client = client
    client._is_setup = True
    stuck, release = Event(), Event()
    reads, completed = Queue(), Queue()
    inbox = Queue()

    class Pipe:
        def poll(self, timeout=0):
            try:
                self.item = inbox.get(timeout=timeout)
            except Empty:
                return False
            return True

        def recv(self):
            return self.item

    def get(keys, pointers, sizes):
        reads.put(pointers[0])
        if not stuck.is_set():
            stuck.set()
            assert release.wait(5)
        return sizes

    client._store = SimpleNamespace(batch_get_into=get)
    worker.transfer_conn = Pipe()
    worker.finished_ops_queue = completed
    thread = Thread(target=worker.run, daemon=True)
    old, healthy, overlap, after = [_kv_op(i, 1) for i in range(1, 5)]
    overlap.dst_block_ids = after.dst_block_ids = old.dst_block_ids.copy()
    thread.start()
    try:
        inbox.put(old)
        assert stuck.wait(2)
        old_ptr = reads.get(timeout=2)
        inbox.put(healthy)
        result = completed.get(timeout=2)[0]
        assert (result.transfer_op_id, result.block_results) == (2, (True,))
        assert reads.get(timeout=2) != old_ptr
        inbox.put(overlap)
        result = completed.get(timeout=2)[0]
        assert (result.transfer_op_id, result.block_results) == (3, (False,))
        assert completed.empty() and reads.empty()
        release.set()
        result = completed.get(timeout=2)[0]
        assert (result.transfer_op_id, result.block_results) == (1, (True,))
        inbox.put(after)
        result = completed.get(timeout=2)[0]
        assert (result.transfer_op_id, result.block_results) == (4, (True,))
        assert reads.get(timeout=2) == old_ptr
    finally:
        release.set()
        inbox.put(None)
        thread.join(timeout=5)
        assert not thread.is_alive()
        worker.drain_deferred_completions()
        client.shutdown_get_workers()


class TestMooncakeWorkerCoalesce:
    def test_adjacent_reads_keep_per_graph_results_and_acks(self, monkeypatch):
        ops = [_kv_op(1, 2), _kv_op(2, 3)]
        worker, calls, completed, _ = _batch_worker(
            monkeypatch, ops, np.array([True, False, True, True, False]))

        worker.run()

        assert len(calls) == 1
        assert calls[0][0] == "get"
        assert calls[0][2] == [4256, 4272, 4416, 4432, 4448]
        assert calls[0][3] == [16] * 5
        assert [item[0] for item in completed] == [
            WorkerTransferResult(1, (True, False)),
            WorkerTransferResult(2, (True, True, False)),
        ]
        assert [item[1] for item in completed] == [True, True]
        assert [item[2] for item in completed] == [
            {"op_id": 1, "graph_id": 10},
            {"op_id": 2, "graph_id": 20},
        ]

    def test_direction_and_control_split_reads(self, monkeypatch):
        ops = [
            _kv_op(1, 1), _kv_op(2, 1),
            _kv_op(3, 1, TransferType.H2REMOTE),
            _kv_op(4, 1), _kv_op(5, 1),
            {"type": "control", "request_id": 9, "command": "flush"},
            _kv_op(6, 1), _kv_op(7, 1),
        ]
        worker, calls, completed, events = _batch_worker(monkeypatch, ops)

        worker.run()

        assert [(call[0], len(call[1])) for call in calls] == [
            ("get", 2), ("put", 1), ("get", 2), ("get", 2)]
        assert [item[0].transfer_op_id for item in completed] == list(range(1, 8))
        assert events.index(("op", 5)) < events.index(("control", 9))
        assert events.index(("control", 9)) < events.index(("op", 6))

    def test_adjacent_puts_remain_independent_and_split_read_groups(self, monkeypatch):
        ops = [
            _kv_op(1, 1),
            _kv_op(2, 1),
            _kv_op(3, 1, TransferType.H2REMOTE),
            _kv_op(4, 1, TransferType.H2REMOTE),
            _kv_op(5, 1),
            _kv_op(6, 1),
        ]
        worker, calls, completed, _ = _batch_worker(monkeypatch, ops)
        worker.run()
        assert [(call[0], len(call[1])) for call in calls] == [
            ("get", 2),
            ("put", 1),
            ("put", 1),
            ("get", 2),
        ]
        assert [item[0].transfer_op_id for item in completed] == list(range(1, 7))

    def test_swa_and_non_mooncake_ops_split_numpy_kv_hashes(self):
        from flexkv.common.pool import PoolId
        from flexkv.transfer.worker import iter_mooncake_transfer_items

        a, b = _kv_op(1, 2), _kv_op(2, 2)
        swa = _kv_op(3, 2)
        swa.pool_id = PoolId.SWA
        swa.is_swa = True
        swa.mooncake_store_swa_block_hashes = np.array(["tail-a", "tail-b"])
        no_hash = _kv_op(4, 2)
        no_hash.mooncake_store_block_hashes = None
        control = {"type": "control"}
        batch = [a, b, swa, a, no_hash, b, control, a, b]

        items = iter_mooncake_transfer_items(batch, merge_kv=True)

        assert items[0] == [a, b]
        assert items[1] is swa
        assert items[2] is a
        assert items[3] is no_hash
        assert items[4] is b
        assert items[5] is control
        assert items[6] == [a, b]
        assert iter_mooncake_transfer_items(batch, merge_kv=False) == batch

    @pytest.mark.parametrize("failure_index", [0, 1, 2])
    def test_preprocess_failure_completes_every_dequeued_numpy_op(
            self, monkeypatch, failure_index):
        ops = [_kv_op(i + 1, 2) for i in range(3)]
        worker, calls, completed, _ = _batch_worker(monkeypatch, ops)
        preprocess = worker._backend._keys_and_ptrs

        def fail_one(op, src, dst):
            if op is ops[failure_index]:
                raise ValueError("injected preprocess failure")
            return preprocess(op, src, dst)

        worker._backend._keys_and_ptrs = fail_one
        worker.run()

        assert calls == []
        assert [item[0] for item in completed] == [
            WorkerTransferResult(op.transfer_op_id, (False, False)) for op in ops]
        assert all(item[1] is True for item in completed)

    @pytest.mark.parametrize("raw", [[], [True], [True] * 5])
    def test_bad_sdk_result_count_fails_closed_per_op(self, monkeypatch, raw):
        worker, calls, completed, _ = _batch_worker(
            monkeypatch, [_kv_op(1, 2), _kv_op(2, 2)], raw)

        worker.run()

        assert len(calls) == 1
        assert [item[0] for item in completed] == [
            WorkerTransferResult(1, (False, False)),
            WorkerTransferResult(2, (False, False)),
        ]

    @pytest.mark.parametrize("bad", [
        WorkerTransferResult(1, (True,)),
        WorkerTransferResult(999, (True, True)),
        WorkerTransferResult(1, None),
    ])
    def test_bad_typed_result_completes_original_op(self, monkeypatch, bad):
        worker, _, completed, _ = _batch_worker(monkeypatch, [_kv_op(1, 2)])
        worker.launch_transfer = lambda _op: bad

        worker.run()

        assert completed[0][0] == WorkerTransferResult(1, (False, False))
        assert completed[0][1] is True

    def test_metrics_failure_does_not_drop_later_ack(self, monkeypatch):
        from flexkv.transfer.workers import runtime

        worker, _, completed, _ = _batch_worker(
            monkeypatch, [_kv_op(1, 2), _kv_op(2, 2)])
        monkeypatch.setattr(runtime.trace, "build_worker_metrics", Mock(
            side_effect=RuntimeError("injected metrics failure")))

        worker.run()

        assert [item[0].transfer_op_id for item in completed] == [1, 2]
        assert [item[2] for item in completed] == [None, None]

    def test_block_id_failure_completes_all_dequeued_ops(self, monkeypatch):
        ops = [_kv_op(1, 2), _kv_op(2, 2), _kv_op(3, 2)]
        worker, calls, completed, _ = _batch_worker(monkeypatch, ops)
        get_ids = worker.get_transfer_block_ids

        def fail_middle(op, **kwargs):
            if op is ops[1]:
                raise ValueError("injected block-id buffer failure")
            return get_ids(op, **kwargs)

        worker.get_transfer_block_ids = fail_middle
        worker.run()

        assert calls == []
        assert [item[0] for item in completed] == [
            WorkerTransferResult(op.transfer_op_id, (False, False)) for op in ops]

    @pytest.mark.parametrize("component", [0, 1, 2])
    def test_preprocess_count_mismatch_fails_closed(self, monkeypatch, component):
        ops = [_kv_op(1, 2), _kv_op(2, 2)]
        worker, calls, completed, _ = _batch_worker(monkeypatch, ops)
        preprocess = worker._backend._keys_and_ptrs

        def malformed(op, src, dst):
            parts = list(preprocess(op, src, dst))
            if op is ops[1]:
                parts[component] = parts[component][:-1]
            return tuple(parts)

        worker._backend._keys_and_ptrs = malformed
        worker.run()

        assert calls == []
        assert [item[0].block_results for item in completed] == [(False, False)] * 2

    def test_merged_perf_failure_does_not_fail_other_graph(self, monkeypatch):
        worker, _, completed, _ = _batch_worker(
            monkeypatch, [_kv_op(1, 2), _kv_op(2, 2)])

        def log(op, *_):
            if op.transfer_op_id == 1:
                raise RuntimeError("injected first-graph perf failure")

        worker._log_transfer_performance = log
        worker.run()

        assert [item[0].transfer_op_id for item in completed] == [1, 2]
        assert [item[0].block_results for item in completed] == [
            (False, False), (True, True),
        ]
        assert completed[0][0].native_bw_bps == 0
        assert completed[1][0].native_bw_bps > 0

    def test_native_read_bandwidth_is_split_once_across_merged_ops(self, monkeypatch):
        ops = [_kv_op(1, 2), _kv_op(2, 3)]
        worker, _, completed, _ = _batch_worker(monkeypatch, ops)
        worker._backend.mooncake_client.batch_get = Mock(return_value=[True] * 5)
        clock = iter([0, 1000000000, 2000000000])
        monkeypatch.setattr(
            "flexkv.transfer.backends.time.perf_counter_ns",
            lambda: next(clock, 3000000000),
        )
        worker._run_merged_mooncake_kv(ops)
        assert [item[0].native_bw_bps for item in completed] == [32.0, 48.0]
        assert sum(item[0].native_bw_bps for item in completed) == 80.0

    def test_swa_and_non_mooncake_backends_disable_merge(self, monkeypatch):
        ops = [_kv_op(1, 2), _kv_op(2, 2)]
        worker, _, _, _ = _batch_worker(monkeypatch, ops)
        worker._backend.pool_kind = PoolKind.SWA
        assert worker._iter_transfer_items(ops) == ops
        worker._backend = SimpleNamespace(name="pcfs")
        assert worker._iter_transfer_items(ops) == ops

    @pytest.mark.parametrize("failure", [None, RuntimeError("injected SDK failure")])
    def test_sdk_failure_completes_every_original_op(self, monkeypatch, failure):
        worker, _, completed, _ = _batch_worker(
            monkeypatch, [_kv_op(1, 2), _kv_op(2, 2)])
        sdk = Mock(side_effect=failure, return_value=None)
        worker._backend.mooncake_client.batch_get = sdk

        worker.run()

        sdk.assert_called_once()
        assert [item[0] for item in completed] == [
            WorkerTransferResult(1, (False, False)),
            WorkerTransferResult(2, (False, False)),
        ]
