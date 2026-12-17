"""Deterministic policy/ownership tests; no GPU, native extension, or sleeps."""

import random
from types import SimpleNamespace as NS

import pytest

from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.types import PrefetchOptions, PrefetchHandle


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class Backend:
    def __init__(self, start=0, target=20):
        self.start, self.target = start, target
        self.sent = []
        self.commits = []
        self.discards = []
        self.releases = []
        self.allocations = set()
        self.next_graph = 0
        self.metadata_ready = True
        self.reserve_hook = lambda: None
        self.capacity = True

    def begin(self, tokens, namespace, client_id, options):
        return object()

    def cancel_query(self, context):
        pass

    def result_end(self, context, committed):
        return committed

    def resolve(self, context):
        return (self.start, self.target) if self.metadata_ready else None

    def reserve(self, context, begin, target, options, available_bytes):
        self.reserve_hook()
        if not self.capacity or available_bytes < 1:
            return None
        end = min(target, begin + options.chunk_max_blocks, begin + available_bytes)
        chunk = NS(
            begin=begin,
            end=end,
            nbytes=end - begin,
            graph=NS(graph_id=self.next_graph),
            done=False,
            success=end - begin,
        )
        self.next_graph += 1
        self.allocations.add(chunk.graph.graph_id)
        return chunk

    def submit_batch(self, chunks):
        self.sent.extend(chunks)

    def complete(self, chunk, completion):
        chunk.done = completion.op_id == -1
        if hasattr(completion, "success"):
            chunk.success = completion.success

    def commit(self, context, chunk):
        self.allocations.remove(chunk.graph.graph_id)
        self.commits.append(chunk)
        return chunk.begin + chunk.success

    def discard(self, context, chunk):
        self.allocations.remove(chunk.graph.graph_id)
        self.discards.append(chunk)

    def release(self, context):
        assert context not in self.releases
        self.releases.append(context)


def setup(policy="wait_complete", **kwargs):
    clock, backend = Clock(), Backend()
    coordinator = PrefetchCoordinator(backend, clock=clock, max_reserved_bytes=20)
    options = PrefetchOptions(
        policy=policy, chunk_max_blocks=4, timeout_budget_s=5, **kwargs
    )
    handle = coordinator.start(list(range(20)), options)
    return coordinator, backend, clock, handle


def finish(coordinator, chunk, success=None):
    completion = NS(graph_id=chunk.graph.graph_id, op_id=-1)
    if success is not None:
        completion.success = success
    coordinator.on_completion(completion)


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("capacity", [False, True])
def test_foreground_pressure_bounds_plan_attempts_and_preserves_rotation(queued, capacity):
    from queue import Queue
    from unittest.mock import Mock

    c, b, clock, first = setup()
    handles = [first, c.start(list(range(20))), c.start(list(range(20)))]
    runtime = NS(_callers_waiting=0 if queued else 1, commands=Queue())
    if queued:
        runtime.commands.put(object())
    b.engine = NS(_runtime=runtime)
    b.capacity = capacity
    reserve = Mock(wraps=b.reserve)
    b.reserve = reserve
    c.tick()
    assert c._yielded_to_caller
    assert reserve.call_count == 1
    assert list(c.sessions) == handles[1:] + handles[:1]
    c.tick()
    assert reserve.call_count == 2
    assert list(c.sessions) == handles[2:] + handles[:2]
    runtime._callers_waiting = 0
    if queued:
        runtime.commands.get_nowait()
    b.capacity = True
    c.start(list(range(20)))
    c.start(list(range(20)))
    c.tick()
    assert not c._yielded_to_caller
    assert reserve.call_count > 3


def test_wakeup_tracks_active_work_then_result_expiry():
    c, b, clock, h = setup()
    assert c.next_wakeup(0.002) == 0.002
    for _ in range(10):
        c.tick()
        for chunk in list(b.sent):
            finish(c, chunk)
    assert c.snapshot(h).terminal
    assert c.next_wakeup(0.002) == c.result_ttl_s
    clock.now = c.result_ttl_s
    assert c.next_wakeup(0.002) == 0
    c.tick()
    assert c.snapshot(h).state == "expired"
    assert c.next_wakeup(0.002) is None
    assert len(b.releases) == 1


def test_stopped_session_keeps_polling_until_inflight_drains():
    c, b, clock, h = setup("timeout")
    c.tick()
    clock.now = 5
    c.tick()
    assert c.snapshot(h).stop_reason == "deadline"
    assert c.next_wakeup(0.002) == 0.002
    finish(c, b.sent[0])
    c.tick()
    assert c.snapshot(h).terminal
    assert c.next_wakeup(0.002) == c.result_ttl_s


@pytest.mark.parametrize("policy", ["wait_complete", "timeout", "best_effort"])
def test_no_poll_needed_to_finish_all_chunks(policy):
    c, b, clock, h = setup(policy)
    for _ in range(10):
        c.tick()
        for chunk in list(b.sent):
            finish(c, chunk)
    s = c.snapshot(h)
    assert s.terminal and s.outcome == "complete"
    assert s.loaded_tokens == 20 and s.l3_loaded_spans == ((0, 20),)
    assert not b.allocations and not c.graphs and c.reserved_bytes == 0


@pytest.mark.parametrize(
    "policy,stops",
    [("wait_complete", False), ("timeout", False), ("best_effort", True)],
)
def test_demand_policy_and_drain(policy, stops):
    c, b, clock, h = setup(policy)
    c.tick()
    c.demand([h])
    c.tick()
    assert (c.snapshot(h).stop_reason == "demand") is stops
    assert not c.snapshot(h).terminal
    for chunk in b.sent:
        finish(c, chunk)
    c.tick()
    if stops:
        assert c.snapshot(h).terminal and c.snapshot(h).loaded_tokens == 4
        assert len(b.sent) == 1


def test_timeout_freezes_all_claimed_chunks_including_worker_queue():
    c, b, clock, h = setup("timeout")
    c.tick()
    c.tick()
    assert len(b.sent) == 2
    clock.now = 5
    c.tick()
    assert c.snapshot(h).sealed_submit_seq == 2
    finish(c, b.sent[1])
    c.tick()
    assert not c.snapshot(h).terminal and not b.commits
    finish(c, b.sent[0])
    c.tick()
    assert c.snapshot(h).terminal
    assert c.snapshot(h).loaded_tokens == 8
    assert len(b.sent) == 2


def test_cap_never_reopens_target_or_reclaims_unknown_writes():
    c, b, _, handle = setup()
    b.block_size = 1
    b.remote_match_tokens = lambda _: 40
    c.tick()
    c.tick()
    assert [chunk.end for chunk in b.sent] == [4, 8]
    initial_target = c.snapshot(handle).planned_end_token
    assert initial_target == 40
    assert c.cap_target(handle, 13) == 13
    assert c.cap_target(handle, 11) == 11
    assert c.cap_target(handle, 5) == 8  # Both submitted chunks retain ownership.
    assert c.cap_target(handle, 20) == 8  # A delayed/looser command changes nothing.
    snapshot = c.snapshot(handle)
    assert snapshot.applied_target_cap == snapshot.planned_end_token == 8
    assert snapshot.inflight_bytes == 8
    assert not snapshot.read_complete and snapshot.reusable_prefix_end_token == 0
    assert c.storage_metrics()["partial_fetch_sessions"] == 1
    assert c.storage_metrics()["partial_fetch_saved_tokens"] == initial_target - 8
    assert not b.discards and not b.releases
    finish(c, b.sent[1])
    c.tick()
    assert not c.snapshot(handle).terminal and not b.commits and c.reserved_bytes == 8
    finish(c, b.sent[0])
    c.tick()
    snapshot = c.snapshot(handle)
    assert snapshot.terminal and snapshot.l3_loaded_spans == ((0, 8),)
    assert snapshot.planned_end_token == 8 and len(b.sent) == 2
    c.release(handle)
    assert c.cap_target(handle, 2) is None
    assert len(b.releases) == 1
    assert c.cap_target(PrefetchHandle("old-epoch", handle.session_id), 1) is None


@pytest.mark.parametrize("apply_cap", [False, True])
def test_read_complete_requires_real_completions_before_publication(apply_cap):
    c, b, _, handle = setup()
    b.block_size = 1
    if not apply_cap:
        b.target = 8
    c.tick()
    c.tick()
    if apply_cap:
        assert c.cap_target(handle, 8) == 8
    assert not c.snapshot(handle).read_complete
    finish(c, b.sent[1])
    assert not c.snapshot(handle).read_complete
    finish(c, b.sent[0])
    snapshot = c.snapshot(handle)
    assert snapshot.read_complete and not snapshot.terminal and snapshot.l3_loaded_spans == ()
    c.tick()
    snapshot = c.snapshot(handle)
    assert snapshot.terminal and snapshot.reusable_prefix_end_token == 8
    assert snapshot.l3_loaded_spans == ((0, 8),)


def test_cap_applies_before_first_claim_and_respects_dense_alignment():
    c, b, _, handle = setup(min_load_tokens=5)
    b.block_size = 4
    session = c.sessions[handle]
    assert c.cap_target(handle, 3) is None  # Pending metadata is not a cap target.
    assert c._converge(session)
    assert c.cap_target(handle, 3) == 8  # Preserve the aligned minimum, not 3 or 4.
    b.target = 24
    b.remote_match_tokens = lambda _: 24
    c.tick()
    assert b.sent[0].end == 4
    finish(c, b.sent[0])
    c.tick()
    assert b.sent[-1].end == 8
    finish(c, b.sent[-1])
    c.tick()
    assert c.snapshot(handle).terminal
    assert len(b.sent) == 2
    for invalid in (-1, True, 4.0):
        with pytest.raises(ValueError, match="nonnegative integer"):
            c.cap_target(handle, invalid)


def test_cap_rechecks_local_prefix_before_first_claim():
    c, b, _, handle = setup()
    b.block_size = 4
    assert c._converge(c.sessions[handle])
    assert c.cap_target(handle, 9) == 8
    b.start = 12  # A newer local result invalidates the old reserve interval.
    c.tick()
    snapshot = c.snapshot(handle)
    assert snapshot.terminal and snapshot.planned_end_token == 12
    assert snapshot.l3_loaded_spans == () and not b.sent


@pytest.mark.parametrize("pool", ["swa_aware", "mamba_aware"])
def test_cap_only_chooses_verified_checkpoint_for_stateful_prefetch(pool):
    from threading import Lock

    c, b, _, handle = setup(**{pool: True})
    b.block_size = 4
    session = c.sessions[handle]
    session.context = NS(query_lock=Lock(), checkpoints=())
    assert c._converge(session)
    assert c.cap_target(handle, 5) is None
    session.context.checkpoints = (4, 12, 20)
    assert c.cap_target(handle, 5) == 12  # 8 aligns but has no checkpoint.
    c.tick()
    c.tick()
    assert session.cursor == 8
    assert c.cap_target(handle, 4) == 12  # Never move behind a claimed page.
    finish(c, b.sent[1])
    finish(c, b.sent[0])
    c.tick()
    assert b.sent[-1].end == 12
    finish(c, b.sent[-1])
    c.tick()
    assert c.snapshot(handle).terminal and c.snapshot(handle).planned_end_token == 12


def test_timeout_between_reserve_and_claim_rolls_back():
    c, b, clock, h = setup("timeout")
    b.reserve_hook = lambda: setattr(clock, "now", 6)
    c.tick()
    assert not b.sent and not b.allocations
    assert c.snapshot(h).terminal and c.snapshot(h).stop_reason == "deadline"


@pytest.mark.parametrize("policy", ["timeout", "best_effort"])
def test_stop_during_metadata_has_no_buffer_to_drain(policy):
    c, b, clock, h = setup(policy)
    b.metadata_ready = False
    c.tick()
    clock.now = 6
    c.demand([h])
    c.tick()
    assert c.snapshot(h).terminal and c.snapshot(h).loaded_tokens == 0
    b.metadata_ready = True
    c.tick()
    assert not b.sent


def test_partial_second_chunk_does_not_count_success_after_hole():
    c, b, clock, h = setup(max_inflight_chunks=3)
    c.tick()
    c.tick()
    c.tick()
    finish(c, b.sent[2])
    c.tick()
    finish(c, b.sent[1], success=1)
    c.tick()
    assert not b.commits
    finish(c, b.sent[0])
    c.tick()
    assert c.snapshot(h).terminal and c.snapshot(h).loaded_tokens == 5
    assert [x.begin for x in b.commits] == [0, 4]
    assert [x.begin for x in b.discards] == [8]
    assert not b.allocations


def test_partial_read_reports_time_spent_draining_inflight(caplog):
    c, b, clock, h = setup()
    c.tick()
    c.tick()
    clock.now = 1
    finish(c, b.sent[0], success=1)
    c.tick()
    assert not c.snapshot(h).terminal
    clock.now = 3
    with caplog.at_level("INFO", logger="flexkv.prefetch.coordinator"):
        finish(c, b.sent[1])
        c.tick()
    assert c.snapshot(h).terminal and c.snapshot(h).loaded_tokens == 1
    assert "reason=partial_read" in caplog.text
    assert "drain_ms=2000.000" in caplog.text
    assert len(b.sent) == 2 and not b.allocations


def test_abort_release_does_not_recycle_inflight():
    c, b, clock, h = setup()
    c.tick()
    c.tick()
    c.release(h)
    c.release(h)
    assert len(b.allocations) == 2 and not b.releases
    for chunk in b.sent:
        finish(c, chunk)
    c.tick()
    assert c.snapshot(h).terminal and not c.snapshot(h).lease_valid
    assert len(b.releases) == 1 and not b.allocations


def test_reset_discards_old_epoch_data_after_drain():
    c, b, clock, h = setup()
    c.tick()
    c.tick()
    c.stop_all("reset")
    with pytest.raises(RuntimeError, match="closed"):
        c.start([1])
    for chunk in b.sent:
        finish(c, chunk)
    c.tick()
    assert not b.commits and len(b.discards) == 2
    assert c.snapshot(h).outcome == "aborted"
    assert c.snapshot(h).loaded_tokens == 0


def test_active_resource_records_never_expire():
    c, b, clock, h = setup()
    c.tick()
    clock.now = 100000
    c.reap()
    assert h in c.sessions and b.allocations
    c.stop(h)
    finish(c, b.sent[0])
    c.tick()
    clock.now += 61
    c.reap()
    assert h not in c.sessions and len(b.releases) == 1


def test_global_credit_and_fairness():
    clock, backend = Clock(), Backend(target=12)
    c = PrefetchCoordinator(backend, clock=clock, max_reserved_bytes=8)
    hs = [c.start([1] * 12, PrefetchOptions(chunk_max_blocks=4)) for _ in range(2)]
    c.tick()
    c.tick()
    assert c.reserved_bytes == 8
    assert [c.snapshot(h).submitted_chunks for h in hs] == [1, 1]
    assert len(backend.sent) == 2


def test_capacity_terminal_no_deadlock():
    c, b, clock, h = setup()
    b.capacity = False
    c.tick()
    assert c.snapshot(h).terminal and c.snapshot(h).stop_reason == "capacity"


def test_converge_publishes_a_decided_outcome_without_waiting_for_a_tick():
    """A control poll resolves what it can, so no caller pays a tick to learn
    an outcome that is already known."""
    c = PrefetchCoordinator(Backend(target=0), clock=Clock(), max_reserved_bytes=20)
    h = c.start([1])
    assert c.snapshot(h).state == "planning"
    c.converge()
    assert c.snapshot(h).terminal and c.snapshot(h).stop_reason == "complete"


def test_decided_sessions_are_not_starved_by_the_graph_budget():
    """Sealing claims no graph budget, so a session with nothing to transfer
    must report immediately instead of queuing behind this tick's claimants."""
    clock, backend = Clock(), Backend()
    bounds = {}
    backend.resolve = lambda context: bounds[id(context)]
    c = PrefetchCoordinator(
        backend, clock=clock, max_batch_graphs=1, max_reserved_bytes=20
    )
    busy = c.start([1] * 20, PrefetchOptions(chunk_max_blocks=4))
    idle = c.start([2] * 20, PrefetchOptions(chunk_max_blocks=4))
    bounds[id(c.sessions[busy].context)] = (0, 20)
    bounds[id(c.sessions[idle].context)] = (8, 8)
    c.tick()
    assert len(backend.sent) == 1  # the whole budget went to the first session
    assert c.snapshot(idle).terminal and c.snapshot(idle).stop_reason == "complete"


def test_released_terminal_sessions_return_admission_without_waiting_for_ttl():
    clock, backend = Clock(), Backend(target=0)
    c = PrefetchCoordinator(backend, clock=clock, max_sessions=2)
    handles = []
    for _ in range(1000):
        h = c.start([1])
        handles.append(h)
        c.tick()
        assert c.snapshot(h).terminal
        c.release(h)
        c.release(h)
        assert h not in c.sessions
        assert not c.snapshot(h).lease_valid
        assert c.snapshot(h).terminal
        c.demand([h])
        assert c.stop(h).terminal
    assert clock.now == 0  # No TTL advancement hides a leaked admission slot.
    assert len(backend.releases) == 1000
    assert len(c.expired) == 8 and not c.sessions
    assert c.next_wakeup(0.002) is None
    with pytest.raises(KeyError):
        c.snapshot(handles[0])


def test_unreleased_terminal_lease_still_counts_against_admission():
    c = PrefetchCoordinator(Backend(target=0), clock=Clock(), max_sessions=1)
    h = c.start([1])
    c.tick()
    assert c.snapshot(h).terminal and c.snapshot(h).lease_valid
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        c.start([1])
    c.release(h)
    assert c.start([1]) != h


def test_release_during_drain_keeps_credit_until_last_graph_completes():
    c, b, clock, h = setup()
    c.max_sessions = 1
    c.tick()
    c.tick()
    c.release(h)
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        c.start([1])
    finish(c, b.sent[1])  # Out-of-order completion cannot retire the session.
    c.tick()
    assert h in c.sessions and not b.releases
    finish(c, b.sent[0])
    c.tick()
    assert h not in c.sessions
    assert c.snapshot(h).terminal and not c.snapshot(h).lease_valid
    assert not c.graphs and c.reserved_bytes == 0 and not b.allocations
    assert len(b.releases) == 1
    assert c.start([1]) != h


def test_release_while_query_is_pending_can_retire_without_allocations():
    c, b, clock, h = setup()
    b.metadata_ready = False
    c.tick()
    c.release(h)
    assert h not in c.sessions
    assert c.snapshot(h).terminal and not c.snapshot(h).lease_valid
    assert len(b.releases) == 1 and not b.allocations
    c.tick()
    c.release(h)
    assert len(b.releases) == 1


@pytest.mark.parametrize("terminal_first", [False, True])
def test_reset_retires_results_once_after_drain(terminal_first):
    c, b, clock, h = setup()
    c.tick()
    c.stop(h)
    if terminal_first:
        finish(c, b.sent[0])
        c.tick()
    c.stop_all("reset")
    if not terminal_first:
        assert h in c.sessions and not b.releases
        finish(c, b.sent[0])
        c.tick()
    assert h not in c.sessions
    assert c.snapshot(h).terminal and not c.snapshot(h).lease_valid
    c.release(h)
    clock.now += 61
    c.reap()
    assert len(b.releases) == 1


def test_stale_handle_and_late_completion():
    c, b, clock, h = setup()
    with pytest.raises(KeyError):
        c.snapshot(PrefetchHandle("old", h.session_id))
    c.tick()
    c.stop(h)
    finish(c, b.sent[0])
    c.tick()
    assert not c.on_completion(NS(graph_id=b.sent[0].graph.graph_id, op_id=-1))


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "1"])
def test_invalid_timeout(value):
    with pytest.raises(ValueError):
        PrefetchOptions(timeout_budget_s=value).validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(policy="waite_complete"),
        dict(chunk_max_blocks=0),
        dict(max_inflight_chunks=-1),
        dict(chunk_max_blocks=True),
        dict(candidate_start_token=-2),
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        PrefetchOptions(**kwargs).validate()


@pytest.mark.parametrize("seed", range(50))
def test_randomized_completion_stop_schedules(seed):
    randomizer = random.Random(seed)
    c, b, clock, h = setup(max_inflight_chunks=3)
    stopped = False
    for _ in range(100):
        c.tick()
        if not stopped and randomizer.random() < 0.08:
            c.stop(h)
            stopped = True
            frozen = len(b.sent)
        pending = [x for x in b.sent if not x.done]
        if pending:
            chunk = randomizer.choice(pending)
            finish(c, chunk, randomizer.randint(0, chunk.end - chunk.begin))
        if stopped:
            assert len(b.sent) == frozen
        assert c.reserved_bytes <= 20
        if c.snapshot(h).terminal:
            break
    c.tick()
    s = c.snapshot(h)
    assert s.terminal and not b.allocations and c.reserved_bytes == 0
    cursor = 0
    for chunk in b.commits:
        assert chunk.begin == cursor
        cursor += chunk.success
    assert s.loaded_tokens == cursor


def test_expired_result_is_safe_empty_terminal_and_tombstones_are_bounded():
    clock, backend = Clock(), Backend(target=0)
    c = PrefetchCoordinator(backend, clock=clock, max_sessions=2, result_ttl_s=1)
    handles = []
    for _ in range(20):
        h = c.start([1])
        handles.append(h)
        c.tick()
        clock.now += 2
        c.reap()
        snapshot = c.snapshot(h)
        assert snapshot.terminal and snapshot.outcome == "expired"
        assert not snapshot.lease_valid and snapshot.loaded_tokens == 0
        c.demand([h])
        c.release(h)
    assert len(c.expired) == 8 and not c.sessions
    with pytest.raises(KeyError):
        c.snapshot(handles[0])


def test_confirmed_final_query_race_is_resampled_by_converge():
    from concurrent.futures import Future

    c, b, clock, h = setup(max_inflight_chunks=1)
    future = Future()
    future.set_running_or_notify_cancel()
    c.sessions[h].context = NS(future=future)
    b.target = 4
    b.remote_match_tokens = lambda context: b.target
    c.tick()
    assert c.snapshot(h).stop_reason is None
    finish(c, b.sent[0])
    c.tick()
    assert c.snapshot(h).loaded_tokens == 4 and not c.snapshot(h).terminal

    calls = []

    def final_race(context):
        calls.append(True)
        if len(calls) == 1:
            b.target = 8
            future.set_result(None)
            return 4
        return b.target

    b.remote_match_tokens = final_race
    c.converge()
    assert c.snapshot(h).planned_end_token == 8
    assert not c.snapshot(h).terminal and len(b.sent) == 1
    c.tick()
    finish(c, b.sent[1])
    c.tick()
    assert c.snapshot(h).terminal and c.snapshot(h).loaded_tokens == 8


def test_confirmed_empty_resolve_race_samples_before_waiting():
    from concurrent.futures import Future

    c, b, clock, h = setup()
    future = Future()
    future.set_running_or_notify_cancel()
    c.sessions[h].context = NS(future=future)
    bounds = iter([(0, 0), (0, 4)])
    b.resolve = lambda context: next(bounds, (0, 4))
    b.remote_match_tokens = lambda context: 4
    c.tick()
    assert len(b.sent) == 1 and c.snapshot(h).stop_reason is None
    future.set_result(None)
    finish(c, b.sent[0])
    c.tick()
    assert c.snapshot(h).terminal and c.snapshot(h).loaded_tokens == 4


@pytest.mark.parametrize("reason", ["request_abort", "reset", "shutdown"])
def test_confirmed_running_query_keeps_context_until_drain(reason):
    from concurrent.futures import Future

    c, b, clock, h = setup()
    future = Future()
    future.set_running_or_notify_cancel()
    c.sessions[h].context = NS(future=future)
    b.metadata_ready = False
    b.cancel_query = lambda context: context.future.cancel()
    c.stop(h, reason)
    c.release(h)
    assert not c.drained and not c.snapshot(h).terminal and not b.releases
    future.set_result(None)
    c.converge()
    assert c.drained and c.snapshot(h).terminal and len(b.releases) == 1


def test_bootstrap_timeout_budget_starts_at_first_claim_not_query_queue():
    from concurrent.futures import Future

    clock, b = Clock(), Backend(target=4)
    c = PrefetchCoordinator(b, clock=clock)
    h = c.start([1] * 20, PrefetchOptions(
        policy="timeout", bootstrap_query=True, timeout_budget_s=5,
        chunk_max_blocks=4,
    ))
    future = Future()
    future.set_running_or_notify_cancel()
    c.sessions[h].context = NS(future=future)
    b.metadata_ready = False
    clock.now = 100
    c.tick()
    assert c.sessions[h].deadline is None and not c.snapshot(h).terminal
    future.set_result(None)
    b.metadata_ready = True
    c.converge()
    assert c.sessions[h].deadline is None
    submit = b.submit_batch

    def delayed_submit(chunks):
        assert c.sessions[h].deadline is None
        clock.now = 150
        submit(chunks)

    b.submit_batch = delayed_submit
    clock.now = 110
    c.tick()
    assert c.sessions[h].deadline == 155 and len(b.sent) == 1
    finish(c, b.sent[0])
    c.tick()
    assert c.snapshot(h).terminal and c.snapshot(h).loaded_tokens == 4


def test_bootstrap_timeout_budget_excludes_reserved_graph_queue():
    clock, b = Clock(), Backend(target=4)
    c = PrefetchCoordinator(b, clock=clock, max_reserved_bytes=4)
    foreground = c.start([1] * 20, PrefetchOptions(chunk_max_blocks=4))
    early = c.start([2] * 20, PrefetchOptions(
        policy="timeout", bootstrap_query=True, timeout_budget_s=5,
        chunk_max_blocks=4,
    ))
    c.tick()
    assert c.snapshot(foreground).submitted_chunks == 1
    assert c.snapshot(early).submitted_chunks == 0
    assert c.snapshot(early).stop_reason is None and c.sessions[early].deadline is None
    clock.now = 100
    finish(c, b.sent[0])
    c.tick()
    assert c.snapshot(foreground).terminal
    assert c.snapshot(early).submitted_chunks == 1 and c.sessions[early].deadline == 105
    finish(c, b.sent[1])
    c.tick()
    assert c.snapshot(early).terminal and c.snapshot(early).loaded_tokens == 4


def test_latency_snapshot_distinguishes_confirmed_window_from_final_query():
    from concurrent.futures import Future

    c, b, clock, h = setup()
    future = Future()
    c.sessions[h].context = NS(future=future)
    b.target = 4
    b.remote_match_tokens = lambda context: b.target
    clock.now = 2
    c.tick()
    snapshot = c.snapshot(h)
    assert snapshot.planned_end_token == 4
    assert snapshot.query_latency_s is None
    assert snapshot.read_started_at == 2
    assert not snapshot.read_complete
    clock.now = 3
    future.set_result(None)
    c.converge()
    snapshot = c.snapshot(h)
    assert snapshot.query_latency_s == 3
    assert snapshot.read_claimed
    assert not snapshot.read_complete
    assert not snapshot.terminal
    assert snapshot.reusable_prefix_end_token == 0
    clock.now = 4
    c.converge()
    assert c.snapshot(h).query_latency_s == 3
    finish(c, b.sent[0])
    snapshot = c.snapshot(h)
    assert snapshot.read_complete
    assert snapshot.reusable_prefix_end_token == 0
    assert snapshot.inflight_bytes > 0
    clock.now = 5
    c.tick()
    snapshot = c.snapshot(h)
    assert snapshot.read_latency_s == 3
    assert snapshot.planned_start_token == 0
    assert snapshot.read_complete and snapshot.terminal
    assert snapshot.reusable_prefix_end_token == 4
    assert snapshot.inflight_bytes == 0


def test_latency_snapshot_does_not_learn_partial_or_aborted_reads():
    for aborted in (False, True):
        c, b, clock, h = setup()
        c.tick()
        clock.now = 2
        if aborted:
            c.stop(h)
        for chunk in list(b.sent):
            finish(c, chunk, success=0 if not aborted else None)
        c.tick()
        snapshot = c.snapshot(h)
        assert snapshot.terminal
        assert snapshot.read_started_at == 0
        assert snapshot.read_latency_s is None


def test_query_latency_preserves_early_executor_measurement_across_owner_queue():
    c, b, clock, h = setup()
    c.sessions[h].context = NS(query_latency_s=0.03)
    clock.now = 10
    c.converge()
    assert c.snapshot(h).query_latency_s == 0.03
    clock.now = 20
    c.converge()
    assert c.snapshot(h).query_latency_s == 0.03


def test_storage_snapshot_reports_global_credit_without_policy_changes():
    c, b, clock, first = setup()
    second = c.start(list(range(20)), c.sessions[first].options)
    assert c.snapshot(first).storage_metrics["reserved_bytes"] == 0
    c.tick()
    assert c.snapshot(first).storage_metrics["reserved_bytes"] == 8
    assert c.snapshot(second).storage_metrics["reserved_bytes"] == 8
    clock.now = 2
    c.converge()
    assert c.snapshot(first).storage_metrics["stall_ewma"] > 0
    assert c.snapshot(first).storage_metrics["native_bw_bps"] == 0
    assert c.snapshot(first).stop_reason is None
    assert c.snapshot(second).stop_reason is None
    assert c.storage_metrics()["stalled_chunks"] == 2
    c.converge()
    assert c.storage_metrics()["stalled_chunks"] == 2
    assert len(b.sent) == 2


def test_storage_samples_include_commit_delay_and_are_counted_once():
    from math import isclose

    c, b, clock, h = setup()
    b.target = 4
    c.tick()
    clock.now = 0.1
    finish(c, b.sent[0])
    clock.now = 0.3
    c.tick()
    metrics = c.snapshot(h).storage_metrics
    assert metrics["completed_bytes"] == 4
    assert metrics["reserved_bytes"] == 0
    assert isclose(metrics["tail_excess_s"], 0.3 - 4 / 4e9)
    c.tick()
    assert c.storage_metrics()["completed_bytes"] == 4
    assert not c.chunk_reads


def test_storage_partial_sample_and_expired_snapshot_use_current_metrics():
    c, b, clock, h = setup()
    b.target = 4
    c.tick()
    clock.now = 0.1
    finish(c, b.sent[0], success=2)
    c.tick()
    snapshot = c.snapshot(h)
    assert snapshot.storage_metrics["completed_bytes"] == 2
    assert snapshot.storage_metrics["wasted_bytes"] == 2
    assert snapshot.storage_metrics["stall_ewma"] > 0
    c.release(h)
    c.reserved_bytes = 7
    expired = c.snapshot(h)
    assert not expired.lease_valid
    assert expired.storage_metrics["reserved_bytes"] == 7
    assert snapshot.storage_metrics["reserved_bytes"] == 0


def test_storage_read_completion_stops_active_stall_observation():
    c, b, clock, h = setup()
    b.target = 4
    c.tick()
    clock.now = 0.1
    finish(c, b.sent[0])
    clock.now = 2
    c.converge()
    assert c.storage_metrics()["stalled_chunks"] == 0
    c.tick()
    assert c.storage_metrics()["stall_ewma"] > 0
    assert c.snapshot(h).outcome == "complete"


def test_active_stall_counter_decreases_once_at_completion():
    c, b, clock, h = setup()
    b.target = 4
    c.tick()
    clock.now = 2
    c.converge()
    assert c.storage_metrics()["stalled_chunks"] == 1
    finish(c, b.sent[0])
    assert c.storage_metrics()["stalled_chunks"] == 0
    c.converge()
    assert c.storage_metrics()["stalled_chunks"] == 0
    c.tick()
    assert c.storage_metrics()["stalled_chunks"] == 0
    assert c.storage_metrics()["stall_ewma"] > 0


def test_progress_report_has_fresh_global_metrics_without_live_handles():
    c, b, clock, h = setup()
    c.reserved_bytes = 42
    snapshots, metrics = c.progress_report([h])
    assert snapshots[h].storage_metrics is metrics
    assert metrics["reserved_bytes"] == 42
    assert metrics["capacity_bytes"] == c.max_reserved_bytes
    c.max_reserved_bytes = 42
    updated = c.storage_metrics()
    assert updated["reserved_bytes"] == updated["capacity_bytes"] == 42
    assert metrics["capacity_bytes"] != updated["capacity_bytes"]
    c.release(h)
    c.reserved_bytes = 0
    snapshots, metrics = c.progress_report([])
    assert snapshots == {}
    assert metrics["reserved_bytes"] == 0
    snapshots, metrics = c.progress_report([h])
    assert not snapshots[h].lease_valid
    assert metrics["reserved_bytes"] == 0


def test_owner_sample_is_new_even_for_identical_idle_metrics_and_rotates_generation(monkeypatch):
    owner_ns = iter((10, 11, 12, 13))
    monkeypatch.setattr("flexkv.prefetch.coordinator.time.monotonic_ns", lambda: next(owner_ns))
    c, _, _, h = setup()
    snapshots, legacy = c.progress_report([h])
    assert snapshots[h].storage_metrics is legacy
    _, first, first_stamp = c.progress_report([], include_recs_owner_sample=True)
    snapshots, second, second_stamp = c.progress_report([h], include_recs_owner_sample=True)
    assert first is second is legacy is snapshots[h].storage_metrics
    assert first_stamp == (h.epoch, 10, 1, 11)
    assert second_stamp == (h.epoch, 10, 2, 12)
    c.stop_all("reset")
    assert c.progress_report([], include_recs_owner_sample=True) == ({}, legacy, None)
    c.epoch = "after-reset"
    c.accepting = True
    snapshots, third, third_stamp = c.progress_report([], include_recs_owner_sample=True)
    assert snapshots == {} and third is first
    assert third_stamp == ("after-reset", 13, 1, 13) and c.epoch != h.epoch


def test_shared_storage_metrics_reject_mutation_and_pickle_as_legacy_dict():
    import pickle

    c, _, _, handle = setup()
    c.reserved_bytes = 42
    snapshots, metrics = c.progress_report([handle])
    for mutate in (
        lambda: metrics.__setitem__("reserved_bytes", 12345),
        lambda: metrics.__delitem__("reserved_bytes"),
        lambda: metrics.update(reserved_bytes=12345),
        lambda: metrics.clear(),
        lambda: metrics.pop("reserved_bytes"),
        lambda: metrics.popitem(),
        lambda: metrics.setdefault("unknown", 1),
        lambda: metrics.__ior__({"reserved_bytes": 12345}),
    ):
        with pytest.raises(TypeError, match="read-only"):
            mutate()
        assert c.progress_report([])[1] is metrics
        assert metrics["reserved_bytes"] == 42
    restored_snapshots, restored_metrics = pickle.loads(pickle.dumps((snapshots, metrics)))
    assert type(restored_metrics) is dict
    assert restored_snapshots[handle].storage_metrics is restored_metrics
    restored_metrics["reserved_bytes"] = 12345
    independent = c.storage_metrics()
    independent["reserved_bytes"] = 12345
    assert c.progress_report([])[1]["reserved_bytes"] == 42


def test_storage_partial_bytes_do_not_prorate_fixed_swa_snapshot():
    for published, expected_bytes, swa_results in (
        (2, 16, None), (4, 42, None), (4, 32, (False,)), (4, 42, (True,)),
    ):
        c, b, clock, h = setup()
        b.target = 4
        b.block_size = 2
        b.block_bytes = 16
        c.max_reserved_bytes = 100
        reserve = b.reserve

        def reserve_with_snapshot(*args):
            chunk = reserve(*args)
            chunk.nbytes = 42
            chunk.completion = NS(native_bw_bps=8e9)
            if swa_results is not None:
                chunk.checkpoint_op_id = 999
                chunk.checkpoint_completion = NS(block_results=swa_results)
            return chunk

        b.reserve = reserve_with_snapshot
        c.tick()
        clock.now = 0.01
        finish(c, b.sent[0], success=published)
        c.tick()
        metrics = c.snapshot(h).storage_metrics
        assert metrics["completed_bytes"] == expected_bytes
        assert metrics["wasted_bytes"] == 42 - expected_bytes
        assert metrics["native_bw_bps"] == (8e9 if expected_bytes == 42 else 0)


def test_storage_snapshots_reuse_one_published_state_until_values_change():
    import pickle
    from unittest.mock import Mock

    c, b, clock, h = setup()
    c.storage.metrics = Mock(wraps=c.storage.metrics)
    first = c.snapshot(h)
    other = c.start(list(range(8)))
    second = c.snapshot(other)
    assert first.storage_metrics is second.storage_metrics
    c.storage.metrics.assert_called_once()
    restored = pickle.loads(pickle.dumps({h: first, other: second}))
    assert restored[h].storage_metrics is restored[other].storage_metrics
    c.storage.note_stall()
    updated = c.snapshot(h)
    assert updated.storage_metrics is not first.storage_metrics
    assert first.storage_metrics["stall_ewma"] == 0
    assert updated.storage_metrics["stall_ewma"] > 0
    c.reserved_bytes = 42
    assert c.snapshot(h).storage_metrics["reserved_bytes"] == 42
    external = c.storage_metrics()
    external["reserved_bytes"] = 99
    assert c.snapshot(h).storage_metrics["reserved_bytes"] == 42


def test_owner_progress_protocol_preserves_legacy_and_exposes_global_report():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    path = root / "flexkv/kvtask.py"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and any(isinstance(m, ast.FunctionDef) and m.name == "progress_prefetch" for m in n.body))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "progress_prefetch")
    method.decorator_list = []
    namespace = {}
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    c, b, clock, h = setup()
    owner = NS(_prefetch=c, prefetch_capabilities=lambda: None)
    legacy = namespace["progress_prefetch"](owner, [h])
    assert isinstance(legacy, dict) and h in legacy
    report = namespace["progress_prefetch"](owner, [h], include_storage_metrics=True)
    assert isinstance(report, tuple) and report[0][h].storage_metrics is report[1]
    c.reserved_bytes = 0
    assert namespace["progress_prefetch"](owner, [], include_storage_metrics=True)[1]["reserved_bytes"] == 0


def test_server_global_report_keeps_handle_ownership_and_stale_tombstones():
    import ast
    from pathlib import Path
    from unittest.mock import Mock

    path = Path(__file__).resolve().parents[2] / "flexkv/server/server.py"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and any(isinstance(m, ast.FunctionDef) and m.name == "_dispatch_control" for m in n.body))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_dispatch_control")
    assignment = next(n for n in method.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "stale" for t in n.targets))
    start = method.body.index(assignment)
    end = next(i for i, n in enumerate(method.body[start:], start) if isinstance(n, ast.If) and any(isinstance(x, ast.Attribute) and x.attr == "progress_prefetch" for x in ast.walk(n)))
    body = method.body[start:end + 1]
    args = ast.arguments(posonlyargs=[], args=[ast.arg(arg=n) for n in ("self", "req", "action", "payload", "engine")], kwonlyargs=[], kw_defaults=[], defaults=[])
    wrapper = ast.FunctionDef(name="dispatch", args=args, body=body, decorator_list=[])
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), str(path), "exec"), namespace)
    owner = NS(_prefetch_clients={"live": 1, "other": 2}, _log_stale_prefetch_handle=Mock(), _expired_prefetch_snapshot=lambda h: NS(lease_valid=False))
    engine = NS(progress_prefetch=Mock(return_value=({"live": NS(lease_valid=True)}, {"reserved_bytes": 0})))
    payload = {"handles": ["live", "expired"], "include_storage_metrics": True}
    result = namespace["dispatch"](owner, NS(dp_client_id=1), "progress", payload, engine)
    assert result[1]["reserved_bytes"] == 0
    assert not result[0]["expired"].lease_valid
    assert engine.progress_prefetch.call_args.kwargs["handles"] == ["live"]
    with pytest.raises(ValueError, match="another client"):
        namespace["dispatch"](owner, NS(dp_client_id=1), "progress", {"handles": ["other"], "include_storage_metrics": True}, engine)
    assert engine.progress_prefetch.call_count == 1


def test_pp_queue_partial_checkpoint_and_lease_lifecycle():
    """A full transfer cursor is not sufficient for a Mamba prefix hit."""
    from flexkv.prefetch.queued import BootstrapQuery, QueuedPrefetch, QueuedPrefetchRequest

    class MambaBackend(Backend):
        def begin(self, tokens, namespace, client_id, options, *, prepared_prefix=None):
            assert options.mamba_aware and options.bootstrap_query
            assert prepared_prefix is prefix
            return object()

        def result_end(self, context, committed):
            return min(4, committed)

    clock, backend, prefix = Clock(), MambaBackend(target=8), object()
    c = PrefetchCoordinator(backend, clock=clock, result_ttl_s=2)
    runtime = NS(stopping=False, error=None, call=lambda f: f())
    owner = QueuedPrefetch(runtime, c)
    job = QueuedPrefetchRequest(
        7, "r", tuple(range(8)), PrefetchOptions(
            policy="timeout", mamba_aware=True, bootstrap_query=True,
        ), prepared_prefix=prefix, bootstrap_query=BootstrapQuery(),
    )
    assert owner._apply(0, (job,), ()) == {7}
    assert owner.state.pending == {7}
    c.tick()
    owner.publish()
    assert job.bootstrap_query.matched_tokens == 8
    assert len(backend.sent) == 1
    finish(c, backend.sent[0])
    c.tick()
    owner.publish()
    assert not owner.state.pending
    assert owner.state.ready[7].completed_prefix_end == 0
    assert owner.state.ready[7].l3_loaded_spans == ((0, 4),)
    assert not backend.releases
    clock.now += 3
    c.reap()
    owner.publish()
    assert not owner.state.ready and not owner.state.handles
    assert len(backend.releases) == 1
    owner.reset()
    assert not owner._apply(0, (job,), ())
    assert not c.sessions


def test_pp_queue_owner_thread_and_release_without_polling():
    import time
    from flexkv.prefetch.queued import QueuedPrefetch, QueuedPrefetchRequest
    from flexkv.prefetch.runtime import TaskRuntime

    class Store(Backend):
        def begin(self, tokens, namespace, client_id, options, *, prepared_prefix=None):
            return object()

    backend = Store(target=8)
    c = PrefetchCoordinator(backend)
    engine = NS(transfer_handles=[], _prefetch=c, _update_tasks=lambda timeout: None,
                _reap_completed_tasks=lambda: None, _next_runtime_wakeup=lambda poll: poll)
    runtime = TaskRuntime(engine)
    owner = engine._queued_prefetch = QueuedPrefetch(runtime, c)
    runtime.start()
    try:
        job = QueuedPrefetchRequest(3, "a", tuple(range(8)), PrefetchOptions(policy="timeout"))
        assert owner.submit([job], set()).result(timeout=3) == {3}
        runtime.call(lambda: finish(c, backend.sent[0]))
        end = time.monotonic() + 3
        while 3 not in owner.state.ready and time.monotonic() < end:
            time.sleep(0.005)
        assert owner.state.ready[3].completed_prefix_end == 8
        assert not backend.releases
        owner.submit([], {3}).result(timeout=3)
        assert len(backend.releases) == 1
        assert not owner.state.handles
    finally:
        runtime.stop()


def test_pp_queue_bootstrap_timeout_does_not_release_a_running_query():
    from concurrent.futures import Future
    from flexkv.prefetch.queued import BootstrapQuery, QueuedPrefetch, QueuedPrefetchRequest

    future = Future()
    future.set_running_or_notify_cancel()
    clock, b = Clock(), Backend(target=8)
    b.begin = lambda *args, **kwargs: NS(future=future)
    b.cancel_query = lambda ctx: ctx.future.cancel()
    b.metadata_ready = False
    c = PrefetchCoordinator(b, clock=clock)
    owner = QueuedPrefetch(NS(stopping=False, error=None), c)
    job = QueuedPrefetchRequest(
        3, "r", tuple(range(8)), PrefetchOptions(
            policy="timeout", bootstrap_query=True, timeout_budget_s=5, fallback_on_timeout=True,
        ), bootstrap_query=BootstrapQuery(),
    )
    assert owner._apply(0, [job], []) == {3}
    c.tick()
    owner.publish()
    assert owner.state.pending == {3} and not owner.state.fallback
    clock.now = 6
    c.tick()
    owner.publish()
    assert owner.state.fallback == {3} and not b.sent and not b.releases
    # A delayed submission cannot revive a cancelled job in the same command.
    assert owner._apply(0, [job], [3]) == {3}
    assert not owner.jobs and not b.releases and not c.drained
    future.set_result(None)
    c.tick()
    assert len(b.releases) == 1 and c.drained and not b.sent
