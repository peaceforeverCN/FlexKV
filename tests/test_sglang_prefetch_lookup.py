"""Scheduler-side prefetch/held-GET handoff and late-admission ownership."""

from array import array
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from flexkv.common.request import KVResponseStatus
from flexkv.integration.sglang.comm import FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.prefetch.types import PrefetchHandle, PrefetchOptions

pytestmark = pytest.mark.unit


def _resolved(value=None):
    future = Future()
    future.set_result(value)
    return future


class _Manager:
    """Controllable admissions with observable source leases and held-GET pins."""

    def __init__(self, *, chunked=True, delay_admission=False, delay_progress=False):
        self.chunked = chunked
        self.delay_admission = delay_admission
        self.delay_progress = delay_progress
        self.progress_batches = []
        self.admissions = []
        self.lookups = []
        self.cancellations = []
        self.leases = set()
        self.pins = set()
        self.events = []
        self.prefetch_control_async = Mock(side_effect=self._control)
        self.get_match_async = Mock(side_effect=self._get_async)
        self.cancel_async = Mock(side_effect=self._cancel_async)
        self.get_match = Mock(return_value=(91, np.array([False, False, True, True])))
        self.cancel = Mock(side_effect=self._cancel)

    def _control(self, action, **kwargs):
        self.events.append((action, get_ident()))
        if action in {"start", "legacy_start"}:
            handle = len(self.admissions) + 1
            future = Future()
            self.admissions.append((handle, future))
            if not self.delay_admission:
                self.admit(handle)
            return future
        if action in {"progress", "legacy_progress"}:
            handles = kwargs["handles"] if self.chunked else kwargs["task_ids"]
            if self.chunked:
                snapshot = SimpleNamespace(
                    terminal=True, lease_valid=True, loaded_tokens=2,
                    l3_loaded_spans=((2, 4),),
                )
            else:
                snapshot = SimpleNamespace(
                    status=KVResponseStatus.SUCCESS,
                    return_mask=np.array([False, False, True, True]),
                )
            future = Future()
            self.progress_batches.append(({handle: snapshot for handle in handles}, future))
            if not self.delay_progress:
                self.complete_progress(len(self.progress_batches) - 1)
            return future
        if action in {"release", "legacy_release"}:
            handle = kwargs["handle"] if self.chunked else kwargs["task_ids"][0]
            self.leases.remove(handle)
            return _resolved()
        assert action == "drained"
        return _resolved(not self.leases)

    def admit(self, handle):
        self.leases.add(handle)
        self.admissions[handle - 1][1].set_result(handle)

    def complete_progress(self, index=0, *, terminal=True):
        snapshots, future = self.progress_batches[index]
        if not terminal:
            assert self.chunked
            for snapshot in snapshots.values():
                snapshot.terminal = False
        future.set_result(snapshots)

    def _get_async(self, **kwargs):
        future = Future()
        self.lookups.append(future)
        return future

    def complete_lookup(self, index=0, *, task_id=41, hit=True):
        mask = np.array([False, False, hit, hit])
        if hit and task_id >= 0:
            self.pins.add(task_id)
        self.lookups[index].set_result((task_id, mask))

    def _cancel_async(self, task_ids):
        self.events.append(("cancel_async", get_ident()))
        future = Future()
        self.cancellations.append((task_ids, future))
        return future

    def complete_cancel(self, index=0):
        task_ids, future = self.cancellations[index]
        self.pins.difference_update(task_ids)
        self.events.append(("cancel_complete", get_ident()))
        future.set_result(None)

    def _cancel(self, task_ids):
        self.pins.difference_update(task_ids)


def _connector(manager, *, leader=True, scatter=None):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.model_config = SimpleNamespace(pp_size=1, nnodes=1)
    connector.page_size = 2
    connector._prefetch_enabled = connector._queued_prefetch = True
    connector._chunked_prefetch = manager.chunked
    connector._chunked_prefetch_options = PrefetchOptions(policy="timeout")
    connector._swa_kv_pool = object()
    connector.kv_manager = manager
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=leader, needs_sync=scatter is not None, scatter=scatter,
    )
    for name in (
        "_prefetch_sessions", "_prefetch_result_sessions", "_prepared_lookups",
        "_prefetch_loaded_tokens", "_prefetch_loaded_spans", "_pending_lookups",
        "_pending_lookup_contexts", "_prefetch_contexts", "_ongoing_prefetches",
        "_prefetch_planned_tokens", "_inflight_loads", "_launched_load_contexts",
        "_inflight_stores", "_inflight_store_contexts",
        "_queued_prefetch_l3_targets", "_prefetch_storage_metrics",
    ):
        setattr(connector, name, {})
    connector._pending_layerwise_launch = []
    connector._pending_retrieves = []
    connector._completed_layerwise = []
    connector._launched_load_tids = []
    connector.layer_done_counter = None
    connector._new_op_context = Mock(side_effect=lambda *a, **kw: SimpleNamespace(
        task_id=-1, operation="lookup",
    ))
    connector._log_cache_op = Mock()
    return connector


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("layerwise", [False, True])
@pytest.mark.parametrize("mooncake", [False, True])
def test_mamba_prefetch_routing(queued, layerwise, mooncake):
    manager = _Manager(chunked=False)
    connector = _connector(manager)
    connector._queued_prefetch = queued
    connector.enable_layerwise = layerwise
    connector.cache_config = SimpleNamespace(use_mooncake_store_backend=mooncake)
    connector._mamba_state_groups = [object()]
    connector._swa_kv_pool = None
    connector._ongoing_prefetches = {}
    connector._prefetch_contexts = {}
    connector._prefetch_planned_tokens = {}
    manager.prefetch_async = Mock(return_value=17)
    connector.prefetch_async("r", np.arange(4))
    call = manager.prefetch_control_async.call_args if queued else manager.prefetch_async.call_args
    if queued:
        assert call.args == ("legacy_start",)
    assert call.kwargs.get("mamba_aware", False) is mooncake


def _prepare(connector, rid="r", *, tokens=None, namespace=None):
    tokens = array("q", [1, 2, 3, 4]) if tokens is None else tokens
    connector.prefetch_async(
        rid, tokens, namespace=namespace, candidate_start_token=2,
    )
    assert connector.check_prefetch_progress(rid) is False
    connector._poll_queued_prefetch()
    return tokens


@pytest.mark.parametrize("chunked", [True, False])
def test_pending_match_does_not_gate_prefetch_ready_or_become_a_miss(chunked):
    manager = _Manager(chunked=chunked)
    connector = _connector(manager)
    tokens = _prepare(connector, namespace=["tenant", "salt"])
    assert connector.check_prefetch_progress("r") is True
    assert connector.pop_prefetch_loaded_tokens("r") == 2
    assert manager.leases == {1}
    connector.release_pending("r")
    assert "r" in connector._prepared_lookups

    entered = Event()
    original_result = connector._prepared_lookups["r"].future.result

    def wait_for_match(*args, **kwargs):
        entered.set()
        return original_result(*args, **kwargs)

    connector._prepared_lookups["r"].future.result = wait_for_match
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(
            connector.lookup_kv, tokens, torch.tensor([False, False, True, True]),
            rid="r", namespace=["tenant", "salt"],
        )
        try:
            assert entered.wait(2)
            assert not result.done()
            assert manager.leases == {1} and not manager.pins
        finally:
            manager.complete_lookup()
        assert result.result(timeout=2) == (41, 2)
    assert connector._pending_lookups == {"r": 41}
    assert not connector._prepared_lookups and not manager.leases
    connector.release_pending("r")
    assert not manager.pins


@pytest.mark.parametrize("changed", ["prefix", "mask_hole", "tokens", "salt", "empty_namespace"])
def test_changed_complete_query_retires_old_held_get_and_uses_normal_lookup(changed):
    manager = _Manager()
    connector = _connector(manager)
    namespace = None if changed == "empty_namespace" else ["tenant", "salt"]
    tokens = _prepare(connector, namespace=namespace)
    manager.complete_lookup()
    assert connector.check_prefetch_progress("r")
    mask = np.array([False, False, True, True])
    if changed == "prefix":
        mask[2] = False
    elif changed == "mask_hole":
        mask[:] = [False, True, False, True]  # Same count, different query.
    elif changed == "tokens":
        tokens[0] = 1001  # Same length, different multimodal/retraction identity.
    elif changed == "salt":
        namespace[1] = "other-salt"
    else:
        namespace = []

    assert connector.lookup_kv(tokens, mask, rid="r", namespace=namespace) == (91, 2)
    manager.get_match.assert_called_once()
    manager.cancel_async.assert_called_once_with([41])
    assert not connector._prepared_lookups
    assert manager.leases == {1} and manager.pins == {41}
    manager.complete_cancel()
    assert not manager.pins and not manager.leases
    assert connector._pending_lookups == {"r": 91}
    assert [event[0] for event in manager.events][-3:] == [
        "cancel_async", "cancel_complete", "release",
    ]


def test_query_snapshot_is_immutable_and_reused_without_another_token_copy():
    manager = _Manager()
    connector = _connector(manager)
    tokens = array("q", [1, 2, 3, 4])
    namespace = ["tenant", "salt"]
    connector.prefetch_async("r", tokens, namespace=namespace, candidate_start_token=2)
    start_kwargs = manager.prefetch_control_async.call_args.kwargs
    snapshot = start_kwargs["token_ids"]
    assert snapshot.dtype == np.int64 and snapshot.flags.c_contiguous
    assert not snapshot.flags.writeable
    assert not np.shares_memory(snapshot, np.asarray(tokens))
    tokens[0] = 999
    namespace[1] = "changed"
    assert connector.check_prefetch_progress("r") is False
    assert connector.check_prefetch_progress("r") is True
    query = manager.get_match_async.call_args.kwargs
    assert query["token_ids"] is snapshot
    assert not query["token_mask"].flags.writeable
    np.testing.assert_array_equal(snapshot, [1, 2, 3, 4])
    assert query["namespace"] == start_kwargs["namespace"] == ["tenant", "salt"]
    manager.complete_lookup()
    assert connector.check_prefetch_progress("r")
    assert connector.lookup_kv(
        array("q", [1, 2, 3, 4]), query["token_mask"], rid="r",
        namespace=["tenant", "salt"],
    ) == (41, 2)
    manager.get_match.assert_not_called()
    connector.release_pending("r")


def test_one_progress_pass_prepares_every_terminal_prefetch():
    manager = _Manager()
    connector = _connector(manager)
    connector.prefetch_async("a", np.arange(4), candidate_start_token=2)
    connector.prefetch_async("b", np.arange(4) + 10, candidate_start_token=2)
    assert connector.check_prefetch_progress("a") is False
    assert connector.check_prefetch_progress("a") is True
    assert manager.get_match_async.call_count == 2
    assert len(manager.lookups) == 2 and manager.leases == {1, 2}
    for index, rid in enumerate(("a", "b")):
        manager.complete_lookup(index, task_id=41 + index)
        assert connector.check_prefetch_progress(rid)
        connector.cancel_prefetch(rid)
        manager.complete_cancel(index)
    assert not manager.leases and not manager.pins


@pytest.mark.parametrize("stage", ["pending", "completed", "published", "published_pending"])
@pytest.mark.parametrize("reset", [False, True], ids=["abort", "reset"])
def test_abort_and_reset_wait_for_late_get_cleanup_before_releasing_source(stage, reset):
    manager = _Manager()
    connector = _connector(manager)
    _prepare(connector)
    if stage not in ("pending", "published_pending"):
        manager.complete_lookup()
    if stage.startswith("published"):
        assert connector.check_prefetch_progress("r")
    retired = Event()
    retire = connector._retire_prefetch_admission

    def observe_retirement(*args):
        retire(*args)
        retired.set()

    connector._retire_prefetch_admission = observe_retirement
    with ThreadPoolExecutor(max_workers=1) as pool:
        reset_result = pool.submit(connector.reset) if reset else None
        if not reset:
            connector.cancel_prefetch("r")
        assert retired.wait(2)
        assert manager.leases == {1}
        assert not manager.lookups[0].cancelled()
        if reset:
            assert not reset_result.done()
        if stage in ("pending", "published_pending"):
            manager.cancel_async.assert_not_called()
            # This completion runs outside the scheduler/reset thread.
            manager.complete_lookup()
        manager.cancel_async.assert_called_once_with([41])
        assert manager.leases == {1} and manager.pins == {41}
        manager.complete_cancel()
        if reset:
            reset_result.result(timeout=2)
        else:
            connector._drain_queued_prefetch()
    assert not manager.leases and not manager.pins
    assert not connector._prefetch_sessions and not connector._prepared_lookups
    assert not connector._prefetch_result_sessions
    manager.cancel.assert_not_called()
    assert [name for name, _ in manager.events].index("cancel_complete") < [
        name for name, _ in manager.events
    ].index("release")


def test_abort_before_prefetch_admission_retires_the_late_source_without_get():
    manager = _Manager(delay_admission=True)
    connector = _connector(manager)
    connector.prefetch_async("r", np.arange(4), candidate_start_token=2)
    assert connector.check_prefetch_progress("r") is False
    connector.cancel_prefetch("r")
    assert not manager.admissions[0][1].cancelled()
    manager.admit(1)
    connector._drain_queued_prefetch()
    manager.get_match_async.assert_not_called()
    manager.cancel_async.assert_not_called()
    assert not manager.leases


@pytest.mark.parametrize("failed", [False, True], ids=["zero_hit", "failed_admission"])
def test_aborted_empty_or_failed_get_releases_source_without_cancelling_completed_task(failed):
    manager = _Manager()
    connector = _connector(manager)
    _prepare(connector)
    connector.cancel_prefetch("r")
    if failed:
        manager.lookups[0].set_exception(RuntimeError("GET admission failed"))
    else:
        manager.complete_lookup(hit=False)
    connector._drain_queued_prefetch()
    manager.cancel_async.assert_not_called()
    assert not manager.leases and not manager.pins


def test_failed_get_cancellation_keeps_source_and_fails_reset_closed():
    manager = _Manager()
    connector = _connector(manager)
    _prepare(connector)
    manager.complete_lookup()
    assert connector.check_prefetch_progress("r")
    connector.cancel_prefetch("r")
    manager.cancellations[0][1].set_exception(RuntimeError("cancel failed"))
    with pytest.raises(RuntimeError, match="FlexKV prefetch reset failed: cancel failed"):
        connector.reset()
    assert manager.leases == {1} and manager.pins == {41}
    assert "release" not in [name for name, _ in manager.events]


class _Mailbox:
    def __init__(self):
        self.messages = deque()
        self.scheduler = get_ident()
        self.channels = []

    def leader(self, payload, *, channel, **kwargs):
        assert get_ident() == self.scheduler
        self.messages.append((channel, payload.copy()))
        self.channels.append(channel)
        return payload

    def follower(self, payload, *, channel, **kwargs):
        assert get_ident() == self.scheduler
        expected, result = self.messages.popleft()
        assert channel == expected
        return result


@pytest.mark.parametrize("submission_error", [False, True])
def test_get_failure_keeps_lookup_error_behavior_and_follower_collective_order(submission_error):
    mailbox = _Mailbox()
    manager = _Manager()
    leader = _connector(manager, scatter=mailbox.leader)
    follower_manager = _Manager()
    follower = _connector(follower_manager, leader=False, scatter=mailbox.follower)
    if submission_error:
        manager.get_match_async.side_effect = RuntimeError("GET admission failed")
    for connector in (leader, follower):
        connector.prefetch_async("r", np.arange(4), candidate_start_token=2)
    for connector in (leader, follower):
        assert connector.check_prefetch_progress("r") is False
    if not submission_error:
        for connector in (leader, follower):
            assert connector.check_prefetch_progress("r") is True
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(
                manager.lookups[0].set_exception, RuntimeError("GET admission failed"),
            ).result(timeout=2)
        assert not mailbox.messages  # Future completion performed no collective.
    for connector in (leader, follower):
        assert connector.check_prefetch_progress("r") is True
        connector.release_pending("r")
    assert manager.leases == {1}
    for connector in (leader, follower):
        assert connector.lookup_kv(
            np.arange(4), np.array([False, False, True, True]), rid="r",
        ) == (-1, 0)
    manager.get_match.assert_not_called()
    manager.cancel_async.assert_not_called()
    assert leader._log_cache_op.call_args.args[1:3] == ("complete", "failed")
    assert leader._log_cache_op.call_args.kwargs["error"] == "GET admission failed"
    assert not mailbox.messages and not manager.leases
    assert mailbox.channels[0] == FlexKVScatterChannel.PREFETCH_START
    assert mailbox.channels[-1] == FlexKVScatterChannel.LOOKUP
    assert not follower_manager.prefetch_control_async.mock_calls
    assert not follower_manager.get_match_async.mock_calls
    assert not follower_manager.get_match.mock_calls


@pytest.mark.parametrize("chunked", [True, False])
def test_progress_completion_prepares_get_while_scheduler_is_paused(chunked):
    manager = _Manager(chunked=chunked, delay_progress=True)
    connector = _connector(manager)
    tokens = array("q", [1, 2, 3, 4])
    connector.prefetch_async("r", tokens, candidate_start_token=2)
    assert connector.check_prefetch_progress("r") is False
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(manager.complete_progress).result(timeout=2)
        # No scheduler poll between progress completion and GET completion.
        pool.submit(manager.complete_lookup).result(timeout=2)
    assert manager.leases == {1} and manager.pins == {41}
    assert connector.check_prefetch_progress("r") is True
    assert connector.lookup_kv(
        tokens, np.array([False, False, True, True]), rid="r",
    ) == (41, 2)
    assert not manager.leases
    connector.release_pending("r")
    assert not manager.pins


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("reset", [False, True], ids=["abort", "reset"])
def test_retirement_waits_for_inflight_progress_and_its_possible_get(terminal, reset):
    manager = _Manager(delay_progress=True)
    connector = _connector(manager)
    connector.prefetch_async("r", np.arange(4), candidate_start_token=2)
    assert connector.check_prefetch_progress("r") is False
    retired = Event()
    retire = connector._retire_prefetch_admission

    def observe_retirement(*args):
        retire(*args)
        retired.set()

    connector._retire_prefetch_admission = observe_retirement
    with ThreadPoolExecutor(max_workers=1) as pool:
        reset_result = pool.submit(connector.reset) if reset else None
        if not reset:
            connector.cancel_prefetch("r")
        assert retired.wait(2)
        assert manager.leases == {1} and not manager.pins
        manager.complete_progress(terminal=terminal)
        if terminal:
            assert manager.leases == {1}
            manager.complete_lookup()
            assert manager.pins == {41} and manager.leases == {1}
            manager.complete_cancel()
        if reset:
            reset_result.result(timeout=2)
        else:
            connector._drain_queued_prefetch()
    assert not manager.leases and not manager.pins


def test_nonterminal_progress_does_not_publish_a_miss_or_lose_later_get():
    manager = _Manager(delay_progress=True)
    connector = _connector(manager)
    tokens = np.arange(4)
    connector.prefetch_async("r", tokens, candidate_start_token=2)
    assert connector.check_prefetch_progress("r") is False
    manager.complete_progress(terminal=False)
    assert connector.check_prefetch_progress("r") is False
    assert manager.leases == {1} and not manager.pins
    manager.complete_progress(1)
    manager.complete_lookup()
    assert connector.check_prefetch_progress("r") is True
    assert connector.lookup_kv(
        tokens, np.array([False, False, True, True]), rid="r",
    ) == (41, 2)
    assert not manager.leases
    connector.release_pending("r")
    assert not manager.pins


def test_prepared_get_timeout_is_a_miss_and_late_get_releases_its_source(monkeypatch):
    import flexkv.integration.sglang.connector as connector_module

    monkeypatch.setattr(connector_module, "_ARRIVAL_LOOKUP_WAIT_S", 0.05)
    manager = _Manager()
    connector = _connector(manager)
    tokens = _prepare(connector)
    assert connector.check_prefetch_progress("r")
    # The prepared GET never answers within the bound: lookup must not block.
    assert connector.lookup_kv(
        tokens, np.array([False, False, True, True]), rid="r",
    ) == (-1, 0)
    assert not connector._prepared_lookups
    assert not connector._prefetch_result_sessions
    assert manager.leases == {1}  # Late GET may still pin: keep the source.
    manager.complete_lookup()
    manager.cancel_async.assert_called_once_with([41])
    manager.complete_cancel()
    assert not manager.pins and not manager.leases


@pytest.mark.parametrize("env, prefetch_enabled, expected", [
    (None, False, False), ("0", False, False), ("1", False, True), ("1", True, False),
])
def test_arrival_lookup_is_opt_in(monkeypatch, env, prefetch_enabled, expected):
    from flexkv.integration.sglang.connector import _arrival_lookup_opt_in

    if env is None:
        monkeypatch.delenv("FLEXKV_ARRIVAL_LOOKUP", raising=False)
    else:
        monkeypatch.setenv("FLEXKV_ARRIVAL_LOOKUP", env)
    assert _arrival_lookup_opt_in(prefetch_enabled) is expected


def test_default_l2_only_prefetch_issues_no_arrival_get(monkeypatch):
    from flexkv.integration.sglang.connector import _arrival_lookup_opt_in

    monkeypatch.delenv("FLEXKV_ARRIVAL_LOOKUP", raising=False)
    manager = _Manager()
    connector = _connector(manager)
    connector._prefetch_enabled = False
    connector._arrival_lookup_enabled = _arrival_lookup_opt_in(False)
    assert connector.prefetch_async(
        "r", array("q", [1, 2, 3, 4]), candidate_start_token=2,
    ) == -1
    manager.get_match_async.assert_not_called()
    assert not manager.pins


def test_store_guard_prunes_finished_stores_when_recording_new_ones():
    connector = _connector(_Manager())
    connector._arrival_lookups = {}
    connector._arrival_store_guard = {
        "done": (None, np.arange(4), 4), "live": (None, np.arange(4), 4),
    }
    connector._inflight_stores = {"live": 7}
    connector._guard_arrival_lookups(
        [dict(rid="new", token_ids=np.arange(4), namespace=None)], [(None, None, 4)],
    )
    assert set(connector._arrival_store_guard) == {"live", "new"}


def test_control_owner_fails_queued_futures_when_reply_is_lost(monkeypatch):
    import uuid

    import zmq

    import flexkv.server.control as control

    monkeypatch.setattr(control, "_REPLY_TIMEOUT_MS", 100)
    context = zmq.Context()
    port = f"ipc:///tmp/flexkv-test-{uuid.uuid4().hex}"
    server = context.socket(zmq.PULL)  # Receives, never replies.
    server.bind(port)
    client = control.ControlClient(port, client_id=0)
    try:
        future = client.submit("progress", handles=[])
        with pytest.raises(control.ControlTransportError, match="timed out"):
            future.result(timeout=5)
        assert server.poll(1000)  # The request did reach the server.
        with pytest.raises(RuntimeError, match="closed or failed"):
            client.submit("progress", handles=[])
        client.thread.join(timeout=5)
        assert not client.thread.is_alive()
    finally:
        server.close(linger=0)
        context.term()


@pytest.mark.parametrize("decision", ["admitted", "capacity_rejected", "other_rejected", "transport_unknown"])
def test_typed_admission_observation_is_nonblocking_and_not_progress(decision):
    from flexkv.prefetch.types import PrefetchAdmissionResult

    manager = _Manager(delay_admission=True)
    manager.prefetch_control_async = Mock(side_effect=lambda action, **kw: manager._control(
        "start" if action == "start_report" else action, **kw))
    connector = _connector(manager)
    connector._admission_observation = True
    ticket = connector.prefetch_async("r", np.arange(4))
    snapshot = connector.observe_prefetch_admissions(["r"])["r"]
    assert snapshot.ticket == ticket and snapshot.state == "pending"
    assert not manager.lookups and not manager.progress_batches
    future = manager.admissions[0][1]
    if decision == "transport_unknown":
        future.set_exception(RuntimeError("lost reply"))
    else:
        if decision == "admitted":
            manager.leases.add(1)
        future.set_result(PrefetchAdmissionResult(decision, 1 if decision == "admitted" else None))
    snapshot = connector.observe_prefetch_admissions(["r"])["r"]
    assert snapshot.ticket == ticket and snapshot.state == decision
    assert not manager.lookups and not manager.progress_batches
    connector.cancel_prefetch("r")
    assert connector.observe_prefetch_admissions(["r"]) == {}
    assert not manager.leases


def test_capacity_survives_uncached_fallback_and_does_not_pollute_new_ticket():
    from flexkv.prefetch.types import PrefetchAdmissionResult

    manager = _Manager(delay_admission=True)
    connector = _connector(manager)
    old = connector.prefetch_async("r", np.arange(4))
    manager.admissions[0][1].set_result(PrefetchAdmissionResult("capacity_rejected"))
    assert connector.check_prefetch_progress("r")
    assert connector.observe_prefetch_admissions(["r"])["r"].state == "capacity_rejected"
    new = connector.prefetch_async("r", np.arange(4))
    assert new != old
    assert connector.observe_prefetch_admissions(["r"])["r"].state == "pending"
    connector.cancel_prefetch("r")
    manager.leases.add(2)
    manager.admissions[1][1].set_result(PrefetchAdmissionResult("admitted", 2))
    assert connector.observe_prefetch_admissions(["r"]) == {}
    assert not manager.leases


def test_typed_late_admission_releases_actual_handle_after_cancel():
    from flexkv.prefetch.types import PrefetchAdmissionResult

    manager = _Manager(delay_admission=True)
    connector = _connector(manager)
    connector.prefetch_async("r", np.arange(4))
    connector.cancel_prefetch("r")
    manager.leases.add(1)
    manager.admissions[0][1].set_result(PrefetchAdmissionResult("admitted", 1))
    assert not manager.leases
    assert manager.prefetch_control_async.call_args.kwargs == {"handle": 1}


def test_admission_observer_followers_only_receive_one_owner_snapshot():
    from flexkv.prefetch.types import PrefetchTicketAdmission

    manager = _Manager()
    expected = {"r": PrefetchTicketAdmission(3, "capacity_rejected")}
    scatter = Mock(return_value=expected)
    connector = _connector(manager, leader=False, scatter=scatter)
    assert connector.observe_prefetch_admissions(["different-local-queue"]) == expected
    manager.prefetch_control_async.assert_not_called()
    scatter.assert_called_once_with({}, channel=FlexKVScatterChannel.PREFETCH_ADMISSION)


def test_prepared_prefix_owns_ids_and_shares_one_lazy_hash(monkeypatch):
    from flexkv.common import block
    original = block.gen_hashes
    calls = []

    def counted(*args):
        calls.append(len(args[0]))
        return original(*args)

    monkeypatch.setattr(block, "gen_hashes", counted)
    ids = np.arange(16, dtype=np.int64)
    prepared = block.PreparedPrefix(ids, 4, ["salt"])
    ids[:] = -1
    assert prepared._sequence is None
    assert not prepared.tokens.flags.writeable
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(prepared.sequence)
        b = pool.submit(prepared.match, np.arange(10), 4, ["salt"])
        entire, short = a.result(), b.result()
    assert calls == [16]
    assert short.num_blocks == 2
    assert np.shares_memory(short.block_hashes, entire.block_hashes)
    assert prepared.match(np.arange(16), 4, ["other"]) is None


def test_early_local_offer_does_not_scatter_and_formal_request_reuses_ticket():
    manager = _Manager(delay_admission=True)
    scatter = Mock(side_effect=AssertionError("local offer must not scatter"))
    connector = _connector(manager, scatter=scatter)
    ids = np.arange(4, dtype=np.int64)
    prefix = connector.prepare_tokenizer_prefix(ids, ["salt"])
    connector.bind_tokenizer_prefix("r", prefix)
    ticket = connector.start_prefetch_local(
        "r", ids, ["salt"], prepared_prefix=prefix, bootstrap_query=True,
    )
    assert connector.prefetch_async("r", ids, namespace=["salt"]) == ticket
    assert len(manager.admissions) == 1
    assert manager.prefetch_control_async.call_args.kwargs["prepared_prefix"] is prefix
    assert manager.prefetch_control_async.call_args.kwargs["options"].bootstrap_query is True
    assert connector.local_prefetch_snapshot("r")["admission_state"] == "pending"
    scatter.assert_not_called()
    with pytest.raises(ValueError, match="identity"):
        connector.start_prefetch_local("r", ids + 1, ["salt"])
    connector.cancel_prefetch("r")


@pytest.mark.parametrize("namespace", [None, [], (), ["salt"], [""]])
def test_early_prefetch_promotion_preserves_namespace_and_ticket(namespace):
    frames = []
    manager = _Manager(delay_admission=True)
    leader = _connector(manager, scatter=Mock(side_effect=lambda payload, **kw: frames.append(payload) or payload))
    follower_manager = _Manager()
    follower = _connector(follower_manager, leader=False, scatter=Mock(side_effect=lambda *a, **kw: frames[-1]))
    ids = np.arange(4, dtype=np.int64)
    prefix = leader.prepare_tokenizer_prefix(ids, namespace)
    ticket = leader.start_prefetch_local("r", ids, namespace, prepared_prefix=prefix, bootstrap_query=True)
    payload = {"entries": {"r": dict(ticket=ticket, token_ids=ids, namespace=namespace, candidate_start_token=0)}}
    leader.sync_early_prefetch(payload)
    first = follower.sync_early_prefetch({})
    owned_ids = first["entries"]["r"]["token_ids"]
    payload["entries"]["r"]["namespace"] = prefix.namespace
    leader.sync_early_prefetch(payload)
    second = follower.sync_early_prefetch({})
    assert "token_ids" not in frames[-1]["entries"]["r"]
    assert second["entries"]["r"]["token_ids"] is owned_ids
    leader.bind_tokenizer_prefix("r", prefix)
    assert leader.prefetch_async("r", ids, namespace=prefix.namespace) == ticket
    assert follower.prefetch_async("r", ids, namespace=prefix.namespace) == ticket
    leader.sync_early_prefetch(payload)
    follower.sync_early_prefetch({})
    assert len(manager.admissions) == 1
    assert manager.prefetch_control_async.call_args.kwargs["prepared_prefix"] is prefix
    follower_manager.prefetch_control_async.assert_not_called()
    assert follower._prefetch_sessions["r"]["namespace"] == leader._prefetch_sessions["r"]["namespace"]


@pytest.mark.parametrize("changed", ["namespace", "candidate", "tokens"])
def test_early_sync_still_rejects_real_identity_changes(changed):
    payload = {"entries": {"r": dict(ticket=7, token_ids=[1, 2, 3, 4], namespace=None, candidate_start_token=0)}}
    manager = _Manager()
    follower = _connector(manager, leader=False, scatter=Mock(return_value=payload))
    follower.sync_early_prefetch({})
    record = payload["entries"]["r"]
    record["namespace"] = ()
    if changed == "namespace":
        record["namespace"] = ["different-salt"]
    elif changed == "candidate":
        record["candidate_start_token"] = 2
    else:
        record["token_ids"] = [9, 2, 3, 4]
    with pytest.raises(ValueError, match="early ticket identity changed"):
        follower.sync_early_prefetch({})
    manager.prefetch_control_async.assert_not_called()


def test_early_shared_sync_creates_follower_identity_without_rpc():
    payload = {"entries": {"r": dict(ticket=7, token_ids=[1, 2, 3, 4],
                                    namespace=["salt"], candidate_start_token=0)},
               "ready": {"r": 0}, "states": {}}
    manager = _Manager()
    scatter = Mock(return_value=payload)
    connector = _connector(manager, leader=False, scatter=scatter)
    synced = connector.sync_early_prefetch({})
    assert synced["entries"]["r"]["ticket"] == 7
    assert synced["ready"] == {"r": 0}
    assert connector.prefetch_async("r", [1, 2, 3, 4], namespace=["salt"]) == 7
    manager.prefetch_control_async.assert_not_called()
    assert scatter.call_count == 1
    assert scatter.call_args.kwargs["channel"] == FlexKVScatterChannel.EARLY_PREFETCH


def test_unavailable_prefix_probe_is_unknown_not_miss_and_empty_is_free():
    connector = _connector(_Manager())
    connector.kv_manager.supports_queued_cpu_prefix_probe = False
    prefix = connector.prepare_tokenizer_prefix([1, 2, 3, 4], None)
    hits, errors = connector.probe_tokenizer_prefix(prefix).result()
    assert hits == [None] and errors[0]
    assert connector.probe_tokenizer_prefixes([]).result() == ([], [])
    connector.bind_tokenizer_prefix("r", prefix)
    connector.release_prepared_cpu_prefix("r")
    assert connector._prepared_prefix_for("r") is None


def test_cpu_batch_probe_uses_a_resident_result_without_touch_or_pinning():
    from threading import RLock
    from flexkv.cache.cache_engine import GlobalCacheEngine
    from flexkv.server.request import CpuPrefixProbeSpec

    index = SimpleNamespace(match_prefix=Mock(return_value=SimpleNamespace(num_matched_blocks=3)))
    engine = SimpleNamespace(
        _cache_tree_lock=RLock(), index_accel=True, tokens_per_block=2,
        cache_config=SimpleNamespace(enable_p2p_cpu=False, enable_cpu=True),
        cpu_cache_engine=SimpleNamespace(index=index),
    )
    hashes = np.arange(4, dtype=np.int64)
    valid = CpuPrefixProbeSpec(hashes, 1, 4, 2)
    invalid = CpuPrefixProbeSpec(hashes, True, 4, 2)
    empty = CpuPrefixProbeSpec(hashes, 2, 2, 2)
    hits, errors = GlobalCacheEngine.peek_cpu_prefix_batch(engine, [valid, invalid, empty])
    assert hits == [4, None, 0]
    assert errors[0] is None and errors[1] and errors[2] is None
    assert index.match_prefix.call_count == 1
    assert index.match_prefix.call_args.args[-1] is False


def test_formal_identity_change_retires_early_ticket_and_uses_real_path():
    manager = _Manager(delay_admission=True)
    connector = _connector(manager)
    connector.start_prefetch_local("r", [1, 2, 3, 4], ["old"])
    old_ticket = connector.local_prefetch_snapshot("r")["ticket"]
    ticket = connector.prefetch_async("r", [1, 2, 3, 4], namespace=["new"])
    assert ticket != old_ticket
    assert len(manager.admissions) == 2
    assert connector._prefetch_sessions["r"]["namespace"] == ("new",)


@pytest.mark.parametrize("adopt", [False, True])
def test_early_sync_sends_ids_once_and_does_not_resurrect_cancelled_ticket(adopt):
    frames = []

    def publish(payload, **kwargs):
        frames.append(payload)
        return payload

    leader = _connector(_Manager(delay_admission=True), scatter=Mock(side_effect=publish))
    follower_manager = _Manager()
    follower = _connector(follower_manager, leader=False, scatter=Mock(side_effect=lambda *a, **kw: frames[-1]))
    ids = np.arange(16, dtype=np.int64)
    ticket = leader.start_prefetch_local("r", ids, ["salt"])
    payload = {"entries": {"r": dict(ticket=ticket, token_ids=ids, namespace=("salt",),
                                    candidate_start_token=0, tokens=16, nbytes=128)},
               "ready": {"r": 8}, "states": {}, "wait": {"r": True}}
    leader.sync_early_prefetch(payload)
    first = follower.sync_early_prefetch({})
    assert "token_ids" in frames[-1]["entries"]["r"]
    owned_ids = first["entries"]["r"]["token_ids"]
    leader.sync_early_prefetch(payload)
    second = follower.sync_early_prefetch({})
    assert "token_ids" not in frames[-1]["entries"]["r"]
    assert second["entries"]["r"]["token_ids"] is owned_ids
    assert second["entries"]["r"]["tokens"] == 16
    if adopt:
        assert follower.prefetch_async("r", ids, namespace=["salt"]) == ticket
        follower._pending_lookups["r"] = 99
    leader.cancel_prefetch("r")
    leader.sync_early_prefetch(payload)
    result = follower.sync_early_prefetch({})
    assert result["entries"] == {} and result["ready"] == {} and result["wait"] == {}
    assert "r" not in follower._prefetch_sessions
    if adopt:
        assert follower._pending_lookups["r"] == 99
    follower_manager.prefetch_control_async.assert_not_called()


@pytest.mark.parametrize("remove_from_window_first", [False, True])
def test_retired_adopted_ticket_keeps_next_progress_phase_aligned(remove_from_window_first):
    mailbox = _Mailbox()
    manager = _Manager(delay_admission=True)
    leader = _connector(manager, scatter=Mock(side_effect=mailbox.leader))
    follower_manager = _Manager()
    follower = _connector(follower_manager, leader=False, scatter=Mock(side_effect=mailbox.follower))
    ids = np.arange(16, dtype=np.int64)
    ticket = leader.start_prefetch_local("r", ids, ["salt"])
    payload = {"entries": {"r": dict(ticket=ticket, token_ids=ids, namespace=("salt",),
                                    candidate_start_token=0)}}
    leader.sync_early_prefetch(payload)
    follower.sync_early_prefetch({})
    for connector in (leader, follower):
        assert connector.prefetch_async("r", ids, namespace=["salt"]) == ticket
        connector._pending_lookups["r"] = 99
    if remove_from_window_first:
        leader.sync_early_prefetch({"entries": {}})
        follower.sync_early_prefetch({})
        assert "r" in follower._prefetch_sessions
    leader.cancel_prefetch("r", ticket=ticket)
    leader.sync_early_prefetch({}, retire_only=True)
    follower.sync_early_prefetch({}, retire_only=True)
    assert "r" not in leader._prefetch_sessions
    assert "r" not in follower._prefetch_sessions
    assert follower._pending_lookups["r"] == 99
    before = follower._sync_ctx.scatter.call_count
    assert leader.check_prefetch_progress("r") is True
    assert follower.check_prefetch_progress("r") is True
    assert follower._sync_ctx.scatter.call_count == before
    assert not mailbox.messages
    manager.admit(1)
    assert not manager.leases
    follower_manager.prefetch_control_async.assert_not_called()
    follower_manager.cancel.assert_not_called()


def test_retired_ticket_is_not_lost_when_scatter_fails():
    manager = _Manager(delay_admission=True)
    connector = _connector(manager, scatter=Mock(side_effect=lambda payload, **kwargs: payload))
    ids = np.arange(16, dtype=np.int64)
    ticket = connector.start_prefetch_local("r", ids)
    connector.sync_early_prefetch({"entries": {"r": dict(ticket=ticket, token_ids=ids)}})
    connector.cancel_prefetch("r", ticket=ticket)
    connector._sync_ctx.scatter.side_effect = RuntimeError("injected send failure")
    with pytest.raises(RuntimeError, match="injected send failure"):
        connector.sync_early_prefetch({"entries": {}})
    assert connector._early_prefetch_retired == {("r", ticket)}
    connector._sync_ctx.scatter.side_effect = None
    connector._sync_ctx.scatter.return_value = {"entries": {}, "retired": (("r", ticket),)}
    connector.sync_early_prefetch({"entries": {}})
    assert not connector._early_prefetch_retired
    manager.admit(1)
    assert not manager.leases


def test_retirement_only_sync_preserves_live_bootstrap_without_token_resend():
    mailbox = _Mailbox()
    manager = _Manager(delay_admission=True)
    leader = _connector(manager, scatter=Mock(side_effect=mailbox.leader))
    follower = _connector(_Manager(), leader=False, scatter=Mock(side_effect=mailbox.follower))
    ids = np.arange(16, dtype=np.int64)
    ticket = leader.start_prefetch_local("r", ids)
    leader.sync_early_prefetch({"entries": {"r": dict(ticket=ticket, token_ids=ids)}})
    follower.sync_early_prefetch({})
    original = follower._prefetch_sessions["r"]
    for _ in range(3):
        leader.sync_early_prefetch({}, retire_only=True)
        frame = mailbox.messages[-1][1]
        assert frame["entries"]["r"]["ticket"] == ticket
        assert "token_ids" not in frame["entries"]["r"]
        follower.sync_early_prefetch({}, retire_only=True)
        assert follower._prefetch_sessions["r"] is original
    leader.cancel_prefetch("r", ticket=ticket)
    leader.sync_early_prefetch({}, retire_only=True)
    follower.sync_early_prefetch({}, retire_only=True)
    assert "r" not in follower._prefetch_sessions
    manager.admit(1)
    assert not manager.leases


@pytest.mark.parametrize("use_sync", [False, True])
def test_unpublished_ticket_cancellation_does_not_queue_retirement(use_sync):
    manager = _Manager(delay_admission=True)
    connector = _connector(manager, scatter=Mock() if use_sync else None)
    ticket = connector.start_prefetch_local("r", np.arange(16, dtype=np.int64))
    connector.cancel_prefetch("r", ticket=ticket)
    assert not getattr(connector, "_early_prefetch_retired", ())
    manager.admit(1)
    assert not manager.leases


def test_stale_retirement_does_not_remove_reused_rid_ticket_or_held_get():
    mailbox = _Mailbox()
    leader = _connector(_Manager(delay_admission=True), scatter=Mock(side_effect=mailbox.leader))
    follower = _connector(_Manager(), leader=False, scatter=Mock(side_effect=mailbox.follower))
    ids = np.arange(16, dtype=np.int64)
    ticket = leader.start_prefetch_local("r", ids)
    leader.sync_early_prefetch({"entries": {"r": dict(ticket=ticket, token_ids=ids)}})
    follower.sync_early_prefetch({})
    follower.prefetch_async("r", ids)
    follower._pending_lookups["r"] = 99
    entry = follower._prefetch_sessions["r"]
    admission = follower._prefetch_admissions["r"]
    mailbox.leader({"entries": {}, "retired": (("r", ticket + 1),)},
                   channel=FlexKVScatterChannel.EARLY_PREFETCH)
    follower.sync_early_prefetch({})
    assert follower._prefetch_sessions["r"] is entry
    assert follower._prefetch_admissions["r"] is admission
    assert follower._pending_lookups["r"] == 99
    mailbox.leader({"entries": {}, "retired": (("r", ticket),)},
                   channel=FlexKVScatterChannel.EARLY_PREFETCH)
    follower.sync_early_prefetch({})
    assert "r" not in follower._prefetch_sessions
    assert "r" not in follower._prefetch_admissions
    assert follower._pending_lookups["r"] == 99


@pytest.mark.parametrize("identity", [("r", True), ("r", -1), ("", 0), ("r",), 0])
def test_invalid_retired_identity_does_not_change_sessions(identity):
    follower = _connector(_Manager(), leader=False, scatter=Mock())
    entry = {"ticket": 0}
    follower._prefetch_sessions["r"] = entry
    follower._sync_ctx.scatter.return_value = {"entries": {}, "retired": (identity,)}
    with pytest.raises(ValueError, match="invalid retired prefetch identity"):
        follower.sync_early_prefetch({})
    assert follower._prefetch_sessions["r"] is entry


def _retired_ticket_gloo_worker(rank, path, world_size, use_shm):
    from datetime import timedelta
    import torch.distributed as dist
    from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank,
                            world_size=world_size, timeout=timedelta(seconds=30))
    comm = None
    try:
        with patch.dict("os.environ", {"FLEXKV_LOCAL_LOOKUP": str(int(use_shm))}):
            info = SimpleNamespace(
                model_config=SimpleNamespace(pp_size=1, attn_tp_size=1, attn_cp_size=world_size),
                pp_rank=0, attn_tp_rank=0, attn_cp_rank=rank, pp_size_per_node=1)
            comm = FlexKVComm(info, rank, attn_cp_group=dist.group.WORLD,
                             world_group=dist.group.WORLD)
        assert (comm._lookup_channel is not None) == use_shm
        manager = _Manager(delay_admission=True)
        connector = _connector(manager, leader=rank == 0)
        connector._sync_ctx = comm
        connector._device_prefix_agreement = True
        ids = np.arange(16, dtype=np.int64)
        for _ in range(4):
            ticket = connector.start_prefetch_local("r", ids) if rank == 0 else None
            payload = ({"entries": {"r": dict(ticket=ticket, token_ids=ids)}}
                       if rank == 0 else {})
            result = connector.sync_early_prefetch(payload)
            ticket = result["entries"]["r"]["ticket"]
            assert connector.prefetch_async("r", ids) == ticket
            comm.scatter({"task_id": 99, "hit": 0}, channel=FlexKVScatterChannel.LOOKUP)
            connector.sync_early_prefetch({"entries": {}})
            assert "r" in connector._prefetch_sessions
            if rank == 0:
                connector.cancel_prefetch("r", ticket=ticket)
            connector.sync_early_prefetch({}, retire_only=True)
            assert "r" not in connector._prefetch_sessions
            assert connector.check_prefetch_progress("r") is True
            assert connector.agree_device_prefix_match(4, None, 4, rid="r") == (4, None, 4)
            if rank == 0:
                manager.admit(len(manager.admissions))
                assert not manager.leases
        comm.barrier()
    finally:
        if comm is not None and comm._lookup_channel is not None:
            comm._lookup_channel.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size,use_shm", [(2, False), (8, True)])
def test_retired_ticket_progress_then_prefix_collective_real_gloo(tmp_path, world_size, use_shm):
    torch.multiprocessing.spawn(_retired_ticket_gloo_worker,
        args=(str(tmp_path / "retirement"), world_size, use_shm), nprocs=world_size, join=True)


def test_tokenizer_object_release_never_clears_a_new_binding_or_source_lease():
    manager = _Manager()
    connector = _connector(manager)
    old = connector.prepare_tokenizer_prefix([1, 2, 3, 4], ["old"])
    new = connector.prepare_tokenizer_prefix([1, 2, 3, 4], ["new"])
    connector.bind_tokenizer_prefix("r", old)
    connector.bind_tokenizer_prefix("r", new)
    manager.leases.add(9)
    connector.release_tokenizer_prefix(old)
    assert connector._prepared_prefix_for("r") is new
    connector.release_tokenizer_prefix(new)
    assert connector._prepared_prefix_for("r") is None
    assert manager.leases == {9}
    manager.prefetch_control_async.assert_not_called()


def test_prefetch_attribution_peek_preserves_actual_partial_spans_until_pop():
    connector = _connector(_Manager())
    connector._prefetch_loaded_tokens["r"] = 6
    connector._prefetch_loaded_spans["r"] = ((2, 8),)
    assert connector.peek_prefetch_loaded_span("r") == (6, 2)
    assert connector.peek_prefetch_loaded_span("r") == (6, 2)
    assert connector.pop_prefetch_loaded_span("r") == (6, 2)
    assert connector.peek_prefetch_loaded_span("r") == (0, None)


def test_server_cpu_probe_negotiates_once_and_hashes_only_on_control_owner():
    from flexkv.kvmanager import KVManager
    from flexkv.server.control import ControlClient

    submitted = Future()
    client = SimpleNamespace(
        control=Mock(return_value={"protocol_version": 1, "supported": True}),
        probe_control_async=Mock(return_value=submitted),
    )
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = True
    manager.dp_client = client
    assert manager.submit_cpu_prefix_probe([]).result() == ([], [])
    client.control.assert_not_called()
    prefix = _connector(_Manager()).prepare_tokenizer_prefix([1, 2, 3, 4], ["salt"])
    result = manager.submit_cpu_prefix_probe([prefix])
    assert prefix._sequence is None
    assert manager.supports_queued_cpu_prefix_probe
    client.control.assert_called_once_with("cpu_prefix_probe_capabilities")
    action = client.probe_control_async.call_args.args[0]
    payload = client.probe_control_async.call_args.kwargs
    commands = ControlClient._prepare_commands([(submitted, action, payload)])
    assert commands[0][1] == "cpu_prefix_probe"
    assert "prefixes" not in commands[0][2]
    assert commands[0][2]["specs"][0].block_end == 2
    assert prefix._sequence is not None
    submitted.set_result(([4], [None]))
    assert result.result() == ([4], [None])


def test_old_server_cpu_probe_is_unknown_without_sending_prepared_object():
    from flexkv.kvmanager import KVManager

    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = True
    manager.dp_client = SimpleNamespace(control=Mock(side_effect=RuntimeError("unknown action")),
                                        control_async=Mock())
    prefix = _connector(_Manager()).prepare_tokenizer_prefix([1, 2], None)
    assert manager.submit_cpu_prefix_probe([prefix]) is None
    assert manager.submit_cpu_prefix_probe([prefix]) is None
    manager.dp_client.control.assert_called_once()
    manager.dp_client.control_async.assert_not_called()
    assert prefix._sequence is None


@pytest.mark.parametrize("value", [True, -1, 3, 6])
def test_server_cpu_probe_rejects_bad_hit_geometry(value):
    from flexkv.kvmanager import KVManager

    with pytest.raises(RuntimeError, match="range"):
        KVManager._validate_cpu_probe_result(([value], [None]), [(4, 2)])


def test_control_owner_bounds_readonly_prepared_probe_backlog():
    import queue
    from threading import Lock
    from flexkv.server.control import ControlClient

    owner = ControlClient.__new__(ControlClient)
    owner.lock, owner.commands = Lock(), queue.Queue()
    owner.closed, owner.error = False, None
    futures = [owner.submit("_prepared_cpu_prefix_probe", prefixes=(), swa_aware=False)
               for _ in range(16)]
    with pytest.raises(queue.Full):
        owner.submit("_prepared_cpu_prefix_probe", prefixes=(), swa_aware=False)
    futures[0].set_result(([], []))
    owner.submit("_prepared_cpu_prefix_probe", prefixes=(), swa_aware=False)
    assert owner._cpu_probe_inflight == 16


def test_budget_truncated_early_job_keeps_partial_lease_for_full_formal_lookup():
    manager = _Manager()
    connector = _connector(manager)
    full_ids = np.arange(8, dtype=np.int64)
    canonical = connector.prepare_tokenizer_prefix(full_ids, None)
    ticket = connector.start_prefetch_local("r", full_ids[:4], prepared_prefix=canonical)
    assert connector.prefetch_async("r", full_ids) == ticket
    assert len(manager.admissions) == 1
    assert connector.check_prefetch_progress("r") is False
    manager.complete_lookup()
    assert connector.check_prefetch_progress("r") is True
    assert connector.peek_prefetch_loaded_span("r") == (2, 2)

    def accept_full_get(**kwargs):
        assert manager.leases == {1} and manager.pins == {41}
        assert kwargs["prepared_prefix"] is canonical
        assert np.array_equal(kwargs["token_ids"], full_ids)
        manager.pins.add(91)
        return 91, np.array([True, True, True, True, False, False, False, False])

    manager.get_match.side_effect = accept_full_get
    assert connector.lookup_kv(full_ids, np.ones(8, dtype=np.bool_), rid="r") == (91, 4)
    assert connector.peek_prefetch_loaded_span("r") == (2, 2)
    manager.cancel_async.assert_called_once_with([41])
    assert manager.leases == {1}
    manager.complete_cancel()
    assert manager.pins == {91} and not manager.leases
    assert connector.pop_prefetch_loaded_span("r") == (2, 2)
    connector.release_pending("r")
    assert not manager.pins


@pytest.mark.parametrize("late_terminal", [False, True])
def test_soft_lookup_transfers_active_partial_and_drains_possible_late_get(late_terminal):
    mailbox = _Mailbox()
    manager = _Manager(delay_progress=True)
    leader = _connector(manager, scatter=mailbox.leader)
    follower_manager = _Manager()
    follower_manager.get_match_with_prefetch = Mock(side_effect=AssertionError("follower RPC"))
    follower = _connector(follower_manager, leader=False, scatter=mailbox.follower)

    def accept_partial(**kwargs):
        assert kwargs["handle"] == 1 and manager.leases == {1}
        manager.pins.add(91)
        return 91, np.array([True, True, True, True, False, False, False, False]), ((2, 4),)

    manager.get_match_with_prefetch = Mock(side_effect=accept_partial)
    for connector in (leader, follower):
        connector.prefetch_async("r", np.arange(8))
    for connector in (leader, follower):
        assert connector.check_prefetch_progress("r") is False
    for connector in (leader, follower):
        assert connector.lookup_kv(np.arange(8), np.ones(8, dtype=np.bool_), rid="r") == (91, 4)
        assert connector.peek_prefetch_loaded_span("r") == (2, 2)
        assert "r" not in connector._prefetch_sessions
    assert manager.leases == {1} and manager.pins == {91}
    manager.complete_progress(terminal=late_terminal)
    if late_terminal:
        assert manager.leases == {1}
        manager.complete_lookup()
        manager.cancel_async.assert_called_once_with([41])
        assert manager.pins == {41, 91} and manager.leases == {1}
        manager.complete_cancel()
    else:
        manager.get_match_async.assert_not_called()
    assert manager.pins == {91} and not manager.leases
    follower_manager.get_match_with_prefetch.assert_not_called()
    assert not mailbox.messages
    assert mailbox.channels == [FlexKVScatterChannel.PREFETCH_START,
                                FlexKVScatterChannel.PREFETCH_PROGRESS, FlexKVScatterChannel.LOOKUP]
    for connector in (leader, follower):
        connector.release_pending("r")
    assert not manager.pins


@pytest.mark.parametrize("namespace,leased,expected", [
    (["tenant"], True, ((2, 4), (6, 8))),
    (["other"], True, ()),
    (["tenant"], False, ()),
])
def test_owner_soft_get_counts_only_real_masked_committed_pages(namespace, leased, expected):
    from flexkv.kvtask import KVTaskEngine

    handle = "owned"
    context = SimpleNamespace(tokens=np.arange(8), namespace=["tenant"], client_id=0)
    snapshot = SimpleNamespace(lease_valid=leased, l3_loaded_spans=((2, 8),))
    coordinator = SimpleNamespace(sessions={handle: SimpleNamespace(context=context)},
                                  stop=Mock(return_value=snapshot), snapshot=Mock(return_value=snapshot),
                                  release=Mock())
    mask = np.array([False, False, True, True, False, False, True, True])
    engine = SimpleNamespace(_runtime=None, _prefetch=coordinator,
                             cache_config=SimpleNamespace(tokens_per_block=2),
                             get_match=Mock(return_value=(17, mask)))
    task_id, matched, spans = KVTaskEngine.get_match_with_prefetch(
        engine, np.arange(8), handle, namespace=namespace,
    )
    assert task_id == 17 and matched is mask and spans == expected
    coordinator.stop.assert_called_once_with(handle, "lookup")
    assert engine.get_match.call_args.kwargs["cpu_only"] is True
    coordinator.release.assert_not_called()


def test_owner_soft_get_rejects_other_client_before_mutation():
    from flexkv.kvtask import KVTaskEngine

    coordinator = SimpleNamespace(sessions={"h": SimpleNamespace(context=SimpleNamespace(client_id=7))},
                                  stop=Mock(), release=Mock())
    engine = SimpleNamespace(_runtime=None, _prefetch=coordinator, get_match=Mock())
    with pytest.raises(ValueError, match="another client"):
        KVTaskEngine.get_match_with_prefetch(engine, np.arange(4), "h", dp_client_id=0)
    coordinator.stop.assert_not_called()
    engine.get_match.assert_not_called()


def test_old_ticket_cancel_cannot_remove_new_rid_binding_or_held_get():
    manager = _Manager(delay_admission=True)
    connector = _connector(manager)
    old_ticket = connector.start_prefetch_local("r", np.arange(4), ["old"])
    connector.cancel_prefetch("r", ticket=old_ticket)
    new = connector.prepare_tokenizer_prefix(np.arange(4) + 10, ["new"])
    connector.bind_tokenizer_prefix("r", new)
    ticket = connector.start_prefetch_local("r", new.tokens, ["new"], prepared_prefix=new)
    connector._pending_lookups["r"] = 91
    manager.pins.add(91)
    assert connector.cancel_prefetch("r", ticket=old_ticket) is False
    assert connector._prefetch_sessions["r"]["ticket"] == ticket
    assert connector._prepared_prefix_for("r") is new
    assert connector._pending_lookups["r"] == 91 and manager.pins == {91}
    manager.cancel.assert_not_called()
    manager.admit(1)
    connector.cancel_prefetch("r", ticket=ticket)
    manager.admit(2)
    assert not manager.leases and not manager.pins


def test_server_manager_preserves_prepared_prefix_in_all_foreground_paths():
    from flexkv.common.block import PreparedPrefix
    from flexkv.kvmanager import KVManager
    from flexkv.server.client import KVDPClient
    from flexkv.server.server import KVServer

    ids = np.arange(8, dtype=np.int64)
    prefix = PreparedPrefix(ids, 2, ["tenant"])
    mask = np.ones(8, dtype=np.bool_)
    peer = KVDPClient.__new__(KVDPClient)
    peer.dp_client_id = 0
    peer._get_task_id = Mock(return_value=17)
    peer.send_to_server = Mock()
    peer.recv_from_server = Mock()
    peer.recv_from_server.recv_pyobj.return_value = SimpleNamespace(error_msg=None, mask=mask)
    peer.control_async = Mock(return_value=_resolved((17, mask)))
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = True
    manager.dp_client = peer
    common = dict(token_ids=ids, namespace=["tenant"], prepared_prefix=prefix)

    manager.get_match(**common)
    request = peer.send_to_server.send_pyobj.call_args.args[0]
    assert request.prepared_prefix is prefix
    server = KVServer.__new__(KVServer)
    server.kv_task_engine = SimpleNamespace(get_match=Mock(return_value=(17, mask)), shutdown=Mock())
    server.client_manager = SimpleNamespace(get_zmq=Mock(return_value=Mock()))
    server._handle_get_match_request(request)
    assert server.kv_task_engine.get_match.call_args.kwargs["prepared_prefix"] is prefix

    manager.get_match_async(**common).result()
    assert peer.control_async.call_args.args == ("get_match",)
    assert peer.control_async.call_args.kwargs["prepared_prefix"] is prefix
    manager.get_match_with_prefetch(handle="source", **common)
    assert peer.control_async.call_args.args == ("get_match_with_prefetch",)
    assert peer.control_async.call_args.kwargs["prepared_prefix"] is prefix
    manager.prefetch_control_async("start_report", **common).result()
    assert peer.control_async.call_args.kwargs["prepared_prefix"] is prefix


def test_prefetch_latency_samples_are_bounded_validated_and_recorded_once():
    connector = _connector(_Manager())
    assert connector.queued_prefetch_query_p90() is None
    for index in range(70):
        entry = dict(
            progress=SimpleNamespace(
                query_latency_s=index / 1000, read_latency_s=index / 100
            )
        )
        connector._record_prefetch_latencies(entry)
        connector._record_prefetch_latencies(entry)
        if index == 2:
            assert connector.queued_prefetch_query_p90() is None
    assert len(connector._prefetch_query_latency) == 64
    assert len(connector._prefetch_read_latency) == 64
    assert connector.queued_prefetch_query_p90() == 0.063
    assert connector.queued_prefetch_read_p90() == 0.63
    for value in (None, True, -1, float("nan"), float("inf")):
        connector._record_prefetch_latencies(
            dict(progress=SimpleNamespace(query_latency_s=value, read_latency_s=value))
        )
    assert len(connector._prefetch_query_latency) == 64


def test_local_snapshot_distinguishes_partial_metadata_and_final_read_prediction():
    connector = _connector(_Manager())
    connector.prefetch_async("r", np.arange(8))
    entry = connector._prefetch_sessions["r"]
    entry["progress"] = SimpleNamespace(
        terminal=False,
        lease_valid=True,
        reusable_prefix_end_token=4,
        l3_loaded_spans=(),
        planned_end_token=8,
        planned_start_token=4,
        query_latency_s=None,
        read_started_at=10,
        stop_reason=None,
    )
    snapshot = connector.local_prefetch_snapshot("r")
    assert snapshot["metadata_complete"] and not snapshot["metadata_done"]
    assert snapshot["read_started_at"] == 10
    assert snapshot["benefit_tokens"] == 4
    entry["progress"].query_latency_s = 0.01
    entry["progress"].read_complete = True
    snapshot = connector.local_prefetch_snapshot("r")
    assert snapshot["metadata_done"] and not snapshot["read_complete"]
    assert snapshot["read_claimed"] is None
    entry["progress"].read_claimed = True
    snapshot = connector.local_prefetch_snapshot("r")
    assert snapshot["read_claimed"] and snapshot["read_complete"]
    entry["progress"].error = "backend read failed"
    assert connector.local_prefetch_snapshot("r")["error"] == "backend read failed"


def test_l3_target_tracks_confirmed_metadata_and_actual_partial_spans():
    manager = _Manager(delay_admission=True)
    connector = _connector(manager)
    connector.prefetch_async("r", np.arange(16))
    entry = connector._prefetch_sessions["r"]
    assert connector.observed_l3_prefix_end("r") == 0
    snapshot = SimpleNamespace(
        terminal=False, lease_valid=True, planned_start_token=4,
        planned_end_token=8, stop_reason=None, l3_loaded_spans=(),
    )
    entry["progress"] = snapshot
    calls = len(manager.prefetch_control_async.mock_calls)
    assert connector.observed_l3_prefix_end("r") == 8
    snapshot.planned_end_token = 12
    snapshot.stop_reason = "complete"
    snapshot.l3_loaded_spans = ((4, 6),)
    assert connector.observed_l3_prefix_end("r") == 12
    snapshot.stop_reason = "deadline"
    assert connector.observed_l3_prefix_end("r") == 6
    snapshot.terminal = True
    snapshot.stop_reason = "complete"
    assert connector.observed_l3_prefix_end("r") == 6
    snapshot.lease_valid = False
    assert connector.observed_l3_prefix_end("r") == 0
    snapshot.terminal = False
    snapshot.lease_valid = True
    snapshot.planned_end_token = snapshot.planned_start_token
    snapshot.l3_loaded_spans = ()
    assert connector.observed_l3_prefix_end("r") == 0
    assert len(manager.prefetch_control_async.mock_calls) == calls
    connector.cancel_prefetch("r")


def test_l3_formal_frame_replicates_target_and_owner_metrics_without_extra_rpc():
    mailbox = _Mailbox()
    manager = _Manager(delay_progress=True)
    leader = _connector(manager, scatter=mailbox.leader)
    follower_manager = _Manager()
    follower = _connector(follower_manager, leader=False, scatter=mailbox.follower)
    for connector in (leader, follower):
        connector.prefetch_async("r", np.arange(8), candidate_start_token=2)
        assert not connector.check_prefetch_progress("r")
    snapshot = manager.progress_batches[0][0][1]
    snapshot.planned_start_token = 2
    snapshot.planned_end_token = 8
    snapshot.stop_reason = None
    snapshot.storage_metrics = dict(
        scheduler_visible_bw_bps=2e9, native_bw_bps=0,
        reserved_bytes=123, stall_ewma=0.2,
    )
    manager.complete_progress(0, terminal=False)
    for connector in (leader, follower):
        assert not connector.check_prefetch_progress("r")
        if connector is leader:
            assert mailbox.messages[-1][1]["storage_metrics"] == snapshot.storage_metrics
        assert connector.observed_l3_prefix_end("r") == 8
        assert connector.get_recs_metrics() == snapshot.storage_metrics
    calls = len(manager.prefetch_control_async.mock_calls)
    copied = follower.get_recs_metrics()
    copied["reserved_bytes"] = 0
    assert follower.get_recs_metrics()["reserved_bytes"] == 123
    assert leader.observed_l3_prefix_end("r") == 8
    assert len(manager.prefetch_control_async.mock_calls) == calls
    manager.complete_progress(1)
    for connector in (leader, follower):
        assert connector.check_prefetch_progress("r")
        if connector is leader:
            assert "storage_metrics" not in mailbox.messages[-1][1]
        assert connector.get_recs_metrics() == snapshot.storage_metrics
        assert connector.observed_l3_prefix_end("r") == 4
        assert connector.peek_prefetch_loaded_span("r") == (2, 2)
    follower_manager.prefetch_control_async.assert_not_called()
    assert not mailbox.messages


def test_l3_early_frame_preserves_promoted_formal_target_without_rpc():
    frames = []
    leader = _connector(_Manager(delay_admission=True),
                        scatter=Mock(side_effect=lambda payload, **kw: frames.append(payload) or payload))
    follower_manager = _Manager()
    follower = _connector(follower_manager, leader=False,
                          scatter=Mock(side_effect=lambda *a, **kw: frames[-1]))
    ids = np.arange(8, dtype=np.int64)
    ticket = leader.start_prefetch_local("r", ids)
    leader._prefetch_sessions["r"]["progress"] = SimpleNamespace(
        terminal=False, lease_valid=True, planned_start_token=0,
        planned_end_token=8, stop_reason="complete", l3_loaded_spans=(),
    )
    leader._cache_prefetch_storage_metrics(dict(
        scheduler_visible_bw_bps=4e9, native_bw_bps=0, reserved_bytes=64, stall_ewma=0,
    ))
    payload = {"entries": {"r": dict(ticket=ticket, token_ids=ids,
                                      namespace=None, candidate_start_token=0)}}
    leader.sync_early_prefetch(payload)
    assert "storage_metrics" in frames[-1]
    follower.sync_early_prefetch({})
    assert follower.observed_l3_prefix_end("r") == 8
    assert follower.get_recs_metrics() == leader.get_recs_metrics()
    leader.sync_early_prefetch(payload)
    assert "storage_metrics" not in frames[-1]
    assert "token_ids" not in frames[-1]["entries"]["r"]
    follower.sync_early_prefetch({})
    assert follower.get_recs_metrics() == leader.get_recs_metrics()
    assert follower.prefetch_async("r", ids) == ticket
    leader._cache_prefetch_storage_metrics(dict(leader.get_recs_metrics(), reserved_bytes=0))
    leader.sync_early_prefetch({"entries": {}})
    assert frames[-1]["storage_metrics"]["reserved_bytes"] == 0
    follower.sync_early_prefetch({})
    assert follower.get_recs_metrics()["reserved_bytes"] == 0
    assert follower.observed_l3_prefix_end("r") == 8
    assert not follower._prefetch_sessions["r"]["early"]
    follower_manager.prefetch_control_async.assert_not_called()
    follower.cancel_prefetch("r", ticket=ticket)
    assert follower.observed_l3_prefix_end("r") == 0


def test_l3_old_progress_cannot_restore_target_after_ticket_replacement():
    manager = _Manager(delay_progress=True)
    connector = _connector(manager)
    old_ticket = connector.prefetch_async("r", np.arange(8))
    assert not connector.check_prefetch_progress("r")
    old_snapshot = manager.progress_batches[0][0][1]
    old_snapshot.planned_start_token = 0
    old_snapshot.planned_end_token = 8
    connector.cancel_prefetch("r", ticket=old_ticket)
    new_ticket = connector.prefetch_async("r", np.arange(8) + 1)
    assert new_ticket != old_ticket
    manager.complete_progress(0, terminal=False)
    connector._poll_queued_prefetch()
    assert connector.observed_l3_prefix_end("r") == 0
    connector._queued_prefetch_l3_targets["r"] = 8
    assert connector.cancel_prefetch("r", ticket=old_ticket) is False
    assert connector._queued_prefetch_l3_targets["r"] == 8
    connector.cancel_prefetch("r", ticket=new_ticket)
    assert connector.observed_l3_prefix_end("r") == 0
    assert "r" not in connector._queued_prefetch_l3_targets


def test_l3_metrics_cache_is_optional_validated_and_pure_read():
    manager = _Manager()
    connector = _connector(manager)
    assert connector.get_recs_metrics() == {}
    assert connector._prefetch_storage_metrics_delta() is None
    connector._cache_prefetch_storage_metrics(None)
    connector._cache_prefetch_storage_metrics(dict(
        scheduler_visible_bw_bps=2e9, native_bw_bps=0,
        reserved_bytes=4, stall_ewma=0.1, bad=True, negative=-1,
        nan=float("nan"), infinity=float("inf"), text="invalid",
    ))
    assert connector.get_recs_metrics() == dict(
        scheduler_visible_bw_bps=2e9, native_bw_bps=0,
        reserved_bytes=4, stall_ewma=0.1,
    )
    manager.prefetch_control_async.assert_not_called()


def test_l3_cancel_and_reset_retire_replication_and_metrics_cache():
    connector = _connector(_Manager(), leader=False)
    connector._queued_prefetch_l3_targets = {"r": 8}
    connector._prefetch_storage_metrics = {"scheduler_visible_bw_bps": 4e9}
    connector._prefetch_loaded_tokens["r"] = 6
    connector._prefetch_loaded_spans["r"] = ((2, 8),)
    assert connector.observed_l3_prefix_end("r") == 8
    connector.cancel_prefetch("r")
    assert connector.observed_l3_prefix_end("r") == 0
    connector._queued_prefetch_l3_targets["other"] = 8
    connector._last_synced_prefetch_storage_metrics = dict(connector._prefetch_storage_metrics)
    connector.reset()
    assert connector._queued_prefetch_l3_targets == {}
    assert connector.get_recs_metrics() == {}
    assert connector._last_synced_prefetch_storage_metrics is None


def test_global_progress_report_updates_pressure_even_when_snapshot_is_missing():
    from unittest.mock import Mock

    manager = _Manager(delay_admission=True, delay_progress=True)
    control = Mock(wraps=manager.prefetch_control_async)
    manager.prefetch_control_async = control
    connector = _connector(manager)
    connector._storage_metrics_observation = True
    ids = np.arange(8, dtype=np.int64)
    connector.prefetch_async("r", ids)
    manager.admit(1)
    connector._poll_queued_prefetch()
    assert control.call_args.kwargs["include_storage_metrics"] is True
    entry = connector._prefetch_sessions["r"]
    entry["error"] = "retired"
    manager.progress_batches[0][1].set_result(({}, {"scheduler_visible_bw_bps": 4e9, "reserved_bytes": 0, "stall_ewma": 0}))
    connector._poll_queued_prefetch()
    assert connector.get_recs_metrics()["reserved_bytes"] == 0
    assert entry["progress"] is None
    connector._poll_queued_prefetch()
    assert len([c for c in control.call_args_list if c.args[0] == "progress"]) == 1


def test_storage_metrics_delta_reuses_state_and_does_not_lose_follower_values():
    methods = {
        name: getattr(FlexKVConnector, name) for name in (
            "_cache_prefetch_storage_metrics", "get_recs_metrics",
            "_prefetch_storage_metrics_delta",
        )
    }
    observer = type("Observer", (), methods)
    leader, follower = observer(), observer()
    values = dict(scheduler_visible_bw_bps=4e9, reserved_bytes=24, stall_ewma=0.1)
    leader._cache_prefetch_storage_metrics(values)
    retained = leader._prefetch_storage_metrics
    leader._cache_prefetch_storage_metrics(dict(values))
    assert leader._prefetch_storage_metrics is retained
    first = leader._prefetch_storage_metrics_delta()
    follower._cache_prefetch_storage_metrics(first)
    assert follower.get_recs_metrics() == values
    assert leader._prefetch_storage_metrics_delta() is None
    follower._cache_prefetch_storage_metrics(None)
    assert follower.get_recs_metrics() == values
    leader._cache_prefetch_storage_metrics(dict(values, reserved_bytes=0))
    second = leader._prefetch_storage_metrics_delta()
    follower._cache_prefetch_storage_metrics(second)
    assert first["reserved_bytes"] == 24
    assert follower.get_recs_metrics()["reserved_bytes"] == 0
    leader._last_synced_prefetch_storage_metrics = None
    assert leader._prefetch_storage_metrics_delta() == second


def test_recs_owner_samples_keep_last_known_metrics_but_expire_on_silence(monkeypatch):
    from flexkv.integration.sglang import connector as mod

    now = [1_000_000_000]
    monkeypatch.setattr(mod.time, "monotonic_ns", lambda: now[0])
    monkeypatch.setattr(mod.time, "monotonic", lambda: now[0] / 1e9)
    manager = _Manager(delay_progress=True)
    connector = _connector(manager)
    connector._storage_metrics_observation = connector._recs_owner_samples = True
    metrics = dict(bw_eff_bps=1e9, reserved_bytes=0, capacity_bytes=100, tail_excess_s=0, stalled_chunks=0)

    connector.poll_prefetch_progress()
    assert manager.prefetch_control_async.call_args.kwargs == dict(
        handles=[], demand_handles=[], include_storage_metrics=True, include_recs_owner_sample=True,
    )
    first = ("epoch", 1, 1, now[0])
    manager.progress_batches[0][1].set_result(({}, metrics, first))
    now[0] += 10_000_000
    connector.poll_prefetch_progress()
    assert connector.get_recs_owner_sample() == metrics
    assert len(manager.progress_batches) == 1  # Do not spam an idle owner.

    now[0] += 100_000_000
    connector.poll_prefetch_progress()
    manager.progress_batches[1][1].set_result(({}, metrics, first))  # replay on new RPC
    now[0] += 10_000_000
    connector.poll_prefetch_progress()
    assert connector._recs_owner_sample_stamp == first
    now[0] = first[-1] + mod._RECS_OWNER_SAMPLE_MAX_AGE_NS
    assert connector.get_recs_owner_sample() is None
    assert connector.get_recs_metrics() == metrics

    connector.poll_prefetch_progress()
    second = ("epoch", 1, 2, now[0])
    manager.progress_batches[2][1].set_result(({}, metrics, second))
    now[0] += 10_000_000
    connector.poll_prefetch_progress()
    assert connector.get_recs_owner_sample() == metrics  # unchanged but freshly sampled
    now[0] += 100_000_000
    connector.poll_prefetch_progress()
    manager.progress_batches[3][1].set_result(({}, metrics, None))  # Owner is draining.
    now[0] += 10_000_000
    connector.poll_prefetch_progress()
    assert connector.get_recs_owner_sample() is None
    now[0] += 100_000_000
    connector.poll_prefetch_progress()
    manager.progress_batches[4][1].set_result(({}, metrics, ("epoch", 1, 3, now[0])))
    now[0] += 10_000_000
    connector.poll_prefetch_progress()
    assert connector.get_recs_owner_sample() == metrics
    now[0] += 100_000_000
    connector.poll_prefetch_progress()
    manager.progress_batches[5][1].set_exception(TimeoutError("owner disconnected"))
    now[0] += 10_000_000
    connector.poll_prefetch_progress()
    assert connector.get_recs_owner_sample() is None
    assert connector.get_recs_metrics() == metrics


def test_recs_owner_sample_rejects_old_generation_wrong_endpoint_and_delayed_replies(monkeypatch):
    from flexkv.integration.sglang import connector as mod

    now = [1_000_000_000]
    monkeypatch.setattr(mod.time, "monotonic_ns", lambda: now[0])
    manager = _Manager()
    manager.server_client_mode = True
    client = manager.dp_client = SimpleNamespace(server_recv_port="ipc:///test", _control_owner=object())
    connector = _connector(manager)
    connector._recs_owner_samples = True
    metrics = dict(bw_eff_bps=1e9, reserved_bytes=1, capacity_bytes=100, tail_excess_s=0, stalled_chunks=0)

    def receive(epoch, started, seq, *, request=None, sampled=None, snapshots=None, handles=(), **updates):
        connector._accept_recs_owner_sample(
            request or (connector._recs_owner_source(), now[0]),
            [{"handle": handle} for handle in handles], snapshots or {}, dict(metrics, **updates),
            (epoch, started, seq, now[0] if sampled is None else sampled),
        )

    receive("old", 10, 3)
    assert connector.get_recs_owner_sample()["reserved_bytes"] == 1
    receive("old", 10, 2, reserved_bytes=2)
    assert connector.get_recs_owner_sample()["reserved_bytes"] == 1
    receive("new", 20, 1, reserved_bytes=3)
    assert connector.get_recs_owner_sample()["reserved_bytes"] == 3
    receive("old", 10, 999, reserved_bytes=4)
    foreign = PrefetchHandle("foreign", 1)
    receive("new", 20, 2, handles=[foreign],
            snapshots={foreign: SimpleNamespace(handle=foreign, lease_valid=True)}, reserved_bytes=5)
    local = PrefetchHandle("new", 1)
    receive("new", 20, 2, handles=[local], reserved_bytes=5)  # Missing expected row.
    assert connector.get_recs_owner_sample()["reserved_bytes"] == 3
    request = connector._recs_owner_source(), now[0]
    now[0] += mod._RECS_OWNER_SAMPLE_MAX_AGE_NS
    receive("new", 20, 2, request=request, sampled=request[1], reserved_bytes=6)
    assert connector.get_recs_owner_sample() is None and connector._recs_owner_sample_stamp[2] == 2
    # A long queue wait followed by sampling live state is different from a
    # sample that has itself spent too long waiting to be delivered.
    receive("new", 20, 3, request=request, reserved_bytes=7)
    assert connector.get_recs_owner_sample()["reserved_bytes"] == 7
    request = connector._recs_owner_source(), now[0]
    client._control_owner = object()
    receive("new", 20, 4, request=request, reserved_bytes=8)
    assert connector.get_recs_owner_sample() is None and connector._recs_owner_sample_stamp[2] == 3
    receive("new", 20, 4, reserved_bytes=9)
    assert connector.get_recs_owner_sample()["reserved_bytes"] == 9
    client.server_recv_port = "ipc:///different-endpoint"
    assert connector.get_recs_owner_sample() is None
    client.server_recv_port = "tcp://other-host:1234"
    assert connector.get_recs_owner_sample() is None


@pytest.mark.parametrize("advertised", [None, False, 1, True])
def test_recs_owner_samples_are_negotiated_only_with_explicit_boolean(advertised):
    manager = _Manager(delay_progress=True)
    connector = _connector(manager)
    caps = SimpleNamespace(protocol_version=1, stop_and_drain=True,
                           storage_metrics_observation=True, partial_swa_checkpoints=True)
    if advertised is not None:
        caps.recs_owner_samples = advertised
    manager.prefetch_capabilities = Mock(return_value=caps)
    connector._negotiate_prefetch_capabilities()
    connector.poll_prefetch_progress()
    assert bool(manager.progress_batches) is (advertised is True)
    ticket = connector.prefetch_async("r", np.arange(16))
    if advertised is True:
        manager.progress_batches[0][1].set_result(({}, {}))
    connector._poll_queued_prefetch()
    assert ("include_recs_owner_sample" in manager.prefetch_control_async.call_args.kwargs) is (advertised is True)
    assert connector.local_prefetch_snapshot("r")["ticket"] == ticket
    legacy = dict(bw_eff_bps=1e9, reserved_bytes=0, capacity_bytes=100, tail_excess_s=0, stalled_chunks=0)
    manager.progress_batches[-1][1].set_result(({}, legacy))
    connector._poll_queued_prefetch()
    assert connector.get_recs_metrics() == legacy
    assert connector.get_recs_owner_sample() is None


@pytest.mark.parametrize("advertised", [None, False, 1, True])
def test_prefetch_target_cap_negotiates_explicit_opt_in_on_existing_scatter(advertised):
    mailbox = _Mailbox()
    manager = _Manager(delay_progress=True)
    leader = _connector(manager, scatter=mailbox.leader)
    follower = _connector(_Manager(), leader=False, scatter=mailbox.follower)
    caps = SimpleNamespace(protocol_version=1, stop_and_drain=True, partial_swa_checkpoints=True)
    if advertised is not None:
        caps.recs_target_cap = advertised
    manager.prefetch_capabilities = Mock(return_value=caps)
    handle = PrefetchHandle("epoch", 1)
    leader._negotiate_prefetch_capabilities()
    follower._negotiate_prefetch_capabilities()
    assert mailbox.channels == [FlexKVScatterChannel.PREFETCH_START]
    assert leader.supports_prefetch_target_cap is follower.supports_prefetch_target_cap is (advertised is True)
    for connector in (leader, follower):
        ticket = connector.prefetch_async("r", np.arange(16))
        if connector is leader:
            connector._prefetch_sessions["r"]["admission"] = _resolved(handle)
        assert connector.propose_prefetch_target_cap("r", ticket, 6) is (advertised is True and connector is leader)
    leader._poll_queued_prefetch()
    action = manager.prefetch_control_async.call_args
    assert action.args == ("progress",)
    if advertised is True:
        assert action.kwargs["cap_targets"] == ((handle, 6),)
    else:
        assert "cap_targets" not in action.kwargs


def test_prefetch_cap_only_sends_for_current_admitted_ticket_and_never_implies_ready():
    manager = _Manager(delay_admission=True, delay_progress=True)
    connector = _connector(manager)
    connector._recs_target_cap = True
    old_ticket = connector.prefetch_async("r", np.arange(16))
    other_ticket = connector.prefetch_async("other", np.arange(16))
    old_handle, new_handle = [PrefetchHandle("epoch", i) for i in range(2)]
    assert not connector.propose_prefetch_target_cap("r", old_ticket, 8)
    connector._poll_queued_prefetch()
    assert not manager.progress_batches

    old_entry = connector._prefetch_sessions["r"]
    old_entry["admission"].set_result(old_handle)
    manager.leases.add(old_handle)
    assert connector.propose_prefetch_target_cap("r", old_ticket, 8)
    assert connector.propose_prefetch_target_cap("r", old_ticket, 4)
    assert connector.propose_prefetch_target_cap("r", old_ticket, 10)
    assert not connector.propose_prefetch_target_cap("other", other_ticket, 6)
    assert connector.local_prefetch_snapshot("r")["applied_target_cap"] is None
    connector._poll_queued_prefetch()
    assert manager.prefetch_control_async.call_args.kwargs["cap_targets"] == ((old_handle, 4),)
    assert manager.prefetch_control_async.call_args.kwargs["handles"] == [old_handle]

    # A newer proposal waiting behind the current progress request must not
    # cross a replacement, even when the retired request's reply arrives late.
    assert connector.propose_prefetch_target_cap("r", old_ticket, 2)
    connector.cancel_prefetch("r")
    new_ticket = connector.prefetch_async("r", np.arange(16))
    assert new_ticket != old_ticket
    connector._prefetch_sessions["r"]["admission"].set_result(new_handle)
    assert not connector.propose_prefetch_target_cap("r", old_ticket, 2)
    old_snapshots, _ = manager.progress_batches[0]
    old_snapshots[old_handle].applied_target_cap = 4
    manager.complete_progress(terminal=False)
    connector._poll_queued_prefetch()
    action = manager.prefetch_control_async.call_args
    assert action.kwargs["handles"] == [new_handle] and "cap_targets" not in action.kwargs
    assert connector.local_prefetch_snapshot("r")["applied_target_cap"] is None
    assert old_handle not in manager.leases

    assert connector.propose_prefetch_target_cap("r", new_ticket, 6)
    first_new, _ = manager.progress_batches[1]
    first_new[new_handle] = SimpleNamespace(
        terminal=False, lease_valid=True, planned_end_token=16,
        reusable_prefix_end_token=0, l3_loaded_spans=(),
    )
    manager.complete_progress(1, terminal=False)
    connector._poll_queued_prefetch()
    assert manager.prefetch_control_async.call_args.kwargs["cap_targets"] == ((new_handle, 6),)
    assert connector.local_prefetch_snapshot("r")["applied_target_cap"] is None
    capped, future = manager.progress_batches[2]
    capped[new_handle] = SimpleNamespace(
        handle=new_handle, terminal=False, lease_valid=True, planned_end_token=6,
        applied_target_cap=6, read_complete=False, reusable_prefix_end_token=0, l3_loaded_spans=(),
    )
    future.set_result(capped)
    assert not connector.check_prefetch_progress("r")
    snapshot = connector.local_prefetch_snapshot("r")
    assert snapshot["applied_target_cap"] == 6 and snapshot["metadata_complete"]
    assert not snapshot["read_complete"] and snapshot["reusable_end"] == 0
    assert snapshot["spans"] == () and not manager.lookups
    assert "cap_targets" not in manager.prefetch_control_async.call_args.kwargs


@pytest.mark.parametrize("selected", ["another-handle", "expired", "unsolicited", "invalid-value"])
def test_prefetch_cap_ignores_untrusted_acknowledgements(selected):
    manager = _Manager(delay_progress=True)
    connector = _connector(manager)
    connector._recs_target_cap = True
    ticket = connector.prefetch_async("r", np.arange(16))
    handle = PrefetchHandle("epoch", 1)
    connector._prefetch_sessions["r"]["admission"] = _resolved(handle)
    if selected != "unsolicited":
        assert connector.propose_prefetch_target_cap("r", ticket, 6)
    connector._poll_queued_prefetch()
    snapshots, future = manager.progress_batches[0]
    snapshots[handle] = SimpleNamespace(
        handle=PrefetchHandle("old-epoch", 1) if selected == "another-handle" else handle,
        terminal=False, lease_valid=selected != "expired", planned_end_token=6,
        applied_target_cap=True if selected == "invalid-value" else 6,
        read_complete=False, reusable_prefix_end_token=0, l3_loaded_spans=(),
    )
    future.set_result(snapshots)
    connector._poll_queued_prefetch()
    assert connector.local_prefetch_snapshot("r")["applied_target_cap"] is None
    assert not manager.lookups


def test_prefetch_cap_transport_timeout_is_not_an_acknowledgement():
    manager = _Manager(delay_progress=True)
    connector = _connector(manager)
    connector._recs_target_cap = True
    ticket = connector.prefetch_async("r", np.arange(16))
    connector._prefetch_sessions["r"]["admission"] = _resolved(PrefetchHandle("epoch", 1))
    assert connector.propose_prefetch_target_cap("r", ticket, 6)
    connector._poll_queued_prefetch()
    manager.progress_batches[0][1].set_exception(TimeoutError("reply lost"))
    connector._poll_queued_prefetch()
    snapshot = connector.local_prefetch_snapshot("r")
    assert snapshot["applied_target_cap"] is None and snapshot["error"] == "reply lost"
    assert not snapshot["terminal"] and not snapshot["read_complete"]


def test_queued_pp_uses_one_frame_and_get_owns_lease_until_settlement():
    from flexkv.prefetch.queued import QueuedPrefetchState

    mailbox = _Mailbox()
    owner = Mock(batch_limit=4)
    owner.state = QueuedPrefetchState(("worker", 0), 4, frozenset({1}), {}, handles={1: 41})
    manager = _Manager()
    manager.enable_queued_prefetch = Mock(return_value=owner)
    leader = _connector(manager, scatter=mailbox.leader)
    follower = _connector(_Manager(), leader=False, scatter=mailbox.follower)
    follower.kv_manager = None
    for conn in (leader, follower):
        conn._sync_ctx.pp_size = 4
        conn._sync_ctx.is_cross_node_pp = False
        conn._swa_kv_pool = None
        conn._mamba_state_groups = [object()]
        conn.enable_queued_prefetch(pp_three_stage=True)
    job = leader.make_queued_prefetch("r", np.arange(8), 0, ["salt"])
    assert job.options.mamba_aware and not job.options.swa_aware
    job = leader.prepare_bootstrap_prefetch(job, np.arange(8))
    f = Future()
    owner.submit.return_value = f
    assert leader.submit_queued_prefetch([job], set())
    assert leader.inflight_queued_prefetch_job_ids == {1}
    f.set_result({1})
    assert leader.tokenizer_prefetch_state.pending == {1}
    state, considered, *_ = leader.observe_queued_prefetch()
    assert considered == {1}
    assert not leader.observe_queued_prefetch()[1]
    leader.sync_queued_prefetch(state, [(1, "r")])
    follower.sync_queued_prefetch()
    assert mailbox.channels == [FlexKVScatterChannel.PREFETCH_BATCH] * 2
    manager.get_match_with_prefetch = Mock(return_value=(
        91, np.array([True] * 4 + [False] * 4), ((2, 4),),
    ))
    for conn in (leader, follower):
        for _ in range(20):
            assert not conn.check_prefetch_progress("r")
        assert conn.lookup_kv(np.arange(8), np.ones(8, dtype=np.bool_), rid="r",
                              namespace=["salt"]) == (91, 4)
        assert conn.peek_prefetch_loaded_span("r") == (2, 2)
        assert conn.check_prefetch_progress("r")
    assert mailbox.channels == [FlexKVScatterChannel.PREFETCH_BATCH] * 2 + [FlexKVScatterChannel.LOOKUP]
    assert manager.get_match_with_prefetch.call_args.kwargs["handle"] == 41
    assert manager.get_match_with_prefetch.call_args.kwargs["mamba_aware"]
    assert owner.submit.call_count == 1
    leader.submit_queued_prefetch([], set())
    owner.submit.assert_called_with([], frozenset({1}))


@pytest.mark.parametrize("slot,expected", [(7, 8), (0, 8), (-1, 0)])
def test_pp_mamba_probe_requires_exact_live_checkpoint(slot, expected):
    from threading import Lock
    from flexkv.cache.cache_engine import GlobalCacheEngine
    from flexkv.server.request import CpuPrefixProbeSpec

    index = Mock()
    index.match_prefix.return_value = SimpleNamespace(
        num_matched_blocks=3, mamba_hit_blocks=2, last_mamba_node=SimpleNamespace(mamba_host_slot=slot),
    )
    engine = SimpleNamespace(
        index_accel=True, tokens_per_block=4, _cache_tree_lock=Lock(),
        cache_config=SimpleNamespace(enable_p2p_cpu=False, enable_cpu=True, enable_mamba_transfer=True),
        cpu_cache_engine=SimpleNamespace(index=index, mamba_enabled=True),
    )
    spec = CpuPrefixProbeSpec(np.arange(5, dtype=np.int64), 0, 3, 4, mamba_aware=True)
    assert GlobalCacheEngine.peek_cpu_prefix_batch(engine, [spec]) == ([expected], [None])
    assert index.match_prefix.call_args.args[1:] == (3, False)
    index.match_prefix.return_value.mamba_hit_blocks = 4
    assert GlobalCacheEngine.peek_cpu_prefix_batch(engine, [spec]) == ([0], [None])


def test_queued_pp_failed_enable_and_independent_cancellation():
    from flexkv.prefetch.queued import QueuedPrefetchResult, QueuedPrefetchState

    wire = _Mailbox()
    owner = Mock()
    owner.state = QueuedPrefetchState(
        ("owner", 0), 1, frozenset(),
        {7: QueuedPrefetchResult(8, 8, ((2, 8),))}, query_p90_s=0.005,
    )
    manager = _Manager()
    manager.enable_queued_prefetch = Mock(return_value=owner)
    leader = _connector(manager, scatter=wire.leader)
    peer = _connector(_Manager(), leader=False, scatter=wire.follower)
    for conn in (leader, peer):
        conn._sync_ctx.pp_size = 4
        conn._sync_ctx.is_cross_node_pp = False
        with pytest.raises(RuntimeError, match="PP prefetch requires"):
            conn.enable_queued_prefetch(pp_three_stage=False)
        assert not conn._queued_prefetch_enabled
    for conn in (leader, peer):
        conn.enable_queued_prefetch(pp_three_stage=True)
    assert leader.queued_prefetch_query_p90() == 0.005
    assert peer.queued_prefetch_query_p90() is None

    def tick(visible):
        leader.sync_queued_prefetch(owner.state, visible)
        peer.sync_queued_prefetch()
        return [c.queued_prefetch_prefix_end("r", 8) for c in (leader, peer)]

    assert tick([(7, "r")]) == [8, 8]
    peer.cancel_prefetch("r")
    assert tick([(7, "r")]) == [8, 8]
    leader.cancel_prefetch("r")
    assert leader.has_queued_prefetch_commands
    assert tick([]) == [0, 0]
    assert leader.submit_queued_prefetch([], ())
    owner.submit.assert_called_once_with([], frozenset({7}))
    assert not wire.messages
