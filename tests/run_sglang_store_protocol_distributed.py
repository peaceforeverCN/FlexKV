"""Multi-rank Gloo smoke test for SGLang store ownership and control frames.

Run manually with::

    torchrun --standalone --nproc-per-node=3 \
        tests/run_sglang_store_protocol_distributed.py
"""

import json
from concurrent.futures import Future
from datetime import timedelta
import os
import pickle
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector


class _FakeKVManager:
    def put_match_batch(self, requests, *, validate_slots=None):
        if validate_slots is not None:
            validate_slots()
        return [(17 + i, np.ones(len(req["token_ids"]), dtype=np.bool_), True)
                for i, req in enumerate(requests)]

    def put_match_batch_async(self, requests, *, validate_slots=None):
        if validate_slots is not None:
            validate_slots()
        self.pending = Future()
        self.requests = requests
        return self.pending

    def launch(self, **kwargs):
        return kwargs["task_ids"]

    def launch_async(self, **kwargs):
        self.pending_launch = Future()
        return self.pending_launch

    def wait(self, task_ids, timeout, completely):
        assert completely and timeout == 0
        return {tid: SimpleNamespace(status=SimpleNamespace(value="success")) for tid in task_ids}

    def try_wait(self, task_ids):
        return {tid: SimpleNamespace(status=SimpleNamespace(value="success")) for tid in task_ids}


def _make_comm(rank: int, world_size: int, axis: str) -> FlexKVComm:
    rank_info = SimpleNamespace(
        model_config=SimpleNamespace(
            pp_size=world_size if axis == "pp" else 1,
            attn_tp_size=world_size if axis == "tp" else 1,
            attn_cp_size=world_size if axis == "cp" else 1,
        ),
        pp_rank=rank if axis == "pp" else 0,
        attn_tp_rank=rank if axis == "tp" else 0,
        attn_cp_rank=rank if axis == "cp" else 0,
        pp_size_per_node=world_size if axis == "pp" else 1,
    )
    return FlexKVComm(
        rank_info,
        rank,
        pp_group=dist.group.WORLD if axis == "pp" else None,
        attn_tp_group=dist.group.WORLD if axis == "tp" else None,
        attn_cp_group=dist.group.WORLD if axis == "cp" else None,
        world_group=dist.group.WORLD,
    )


def _check_control_frames(comm: FlexKVComm) -> None:
    inline_size = 4096 - 8
    boundary = {"blob": b"b" * inline_size}
    overhead = len(pickle.dumps(boundary)) - inline_size
    boundary["blob"] = boundary["blob"][:inline_size - overhead]
    overflow = {"blob": boundary["blob"] + b"x"}
    payloads = [
        {"tasks": [17, 18], "error": None},
        boundary,
        overflow,
        {"blob": bytes(range(256)) * 257, "tasks": [17, 18]},
    ]
    assert len(pickle.dumps(payloads[0])) < inline_size
    assert len(pickle.dumps(boundary)) == inline_size
    assert len(pickle.dumps(overflow)) == inline_size + 1
    assert len(pickle.dumps(payloads[3])) > 16 * inline_size

    for blocking in (False, True):
        if not blocking and comm.is_sync_leader:
            for payload in payloads:
                outgoing = dict(payload)
                assert comm.scatter(
                    outgoing, channel=FlexKVScatterChannel.LOOKUP,
                ) == payload
                # Queued transfers own the serialized snapshot, not this dict.
                outgoing.clear()
        if not blocking:
            # No receiver has entered scatter yet: submission must not wait
            # for a receive, including when the frame has an overflow tail.
            dist.barrier()
        if blocking or not comm.is_sync_leader:
            for payload in payloads:
                assert comm.scatter(
                    payload if comm.is_sync_leader else {},
                    channel=FlexKVScatterChannel.LOOKUP,
                    blocking=blocking,
                ) == payload
        dist.barrier()

    channels = [
        FlexKVScatterChannel.LOOKUP,
        FlexKVScatterChannel.STORE_START,
        FlexKVScatterChannel.PREFETCH_START,
        FlexKVScatterChannel.RESET,
    ]
    messages = list(zip(channels, payloads))
    if comm.is_sync_leader:
        for channel, payload in messages:
            comm.scatter(payload, channel=channel)
    dist.barrier()
    if not comm.is_sync_leader:
        # With three ranks, the followers consume in opposite orders. Rank 1
        # also receives opposite to the sender when run with only two ranks.
        ordered = reversed(messages) if comm.world_rank % 2 else messages
        for channel, payload in ordered:
            assert comm.scatter({}, channel=channel) == payload
    dist.barrier()

    if comm.pp_size > 1:
        # The PP-only sideband is untyped and uses its own existing P2P tag.
        sideband = ("pp-sideband", payloads, {1, 3}, None)
        if comm.is_sync_leader:
            assert comm.scatter_pp(sideband) == sideband
        dist.barrier()
        if not comm.is_sync_leader:
            assert comm.scatter_pp(None) == sideband
        dist.barrier()


def _check_admission_observation(comm):
    from flexkv.prefetch.types import PrefetchAdmissionResult

    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = comm
    connector._prefetch_sessions = {}
    connector._prefetch_admissions = {}
    if comm.is_sync_leader:
        future = Future()
        connector._prefetch_sessions["head"] = dict(
            ticket=7, admission=future, handle=None, error=None, admission_state="pending")
    for state in ("pending", "capacity_rejected", "other_rejected", "transport_unknown"):
        if comm.is_sync_leader and state != "pending":
            future = Future()
            if state == "transport_unknown":
                future.set_exception(RuntimeError("lost reply"))
            else:
                future.set_result(PrefetchAdmissionResult(state))
            connector._prefetch_sessions["head"] = dict(
                ticket=7, admission=future, handle=None, error=None, admission_state="pending")
        local_queue = ["head"] if comm.is_sync_leader else [str(comm.world_rank)] * comm.world_rank
        result = connector.observe_prefetch_admissions(local_queue)
        assert result["head"].state == state and result["head"].ticket == 7
    assert connector._prefetch_admissions["head"].state == "transport_unknown"
    comm.barrier()


def _check_prefix_and_early_frames(comm):
    from flexkv.prefetch.types import PrefetchAdmissionResult, PrefetchHandle, PrefetchOptions

    class RecordingSync:
        def __init__(self):
            self.is_sync_leader = comm.is_sync_leader
            self.needs_sync = comm.needs_sync
            self.frames = []

        def scatter(self, payload, **kwargs):
            if self.is_sync_leader:
                self.frames.append((kwargs["channel"], pickle.dumps(payload)))
            return comm.scatter(payload, **kwargs)

    class ForbiddenManager:
        def __getattr__(self, name):
            raise AssertionError("a follower accessed its KV manager: " + name)

    class PrefetchManager:
        supports_queued_cpu_prefix_probe = True

        def __init__(self):
            self.counter = 0
            self.released = []
            self.late = None

        def submit_cpu_prefix_probe(self, prefixes, **kwargs):
            future = Future()
            hits = [prefix.sequence().num_blocks * prefix.tokens_per_block for prefix in prefixes]
            future.set_result((hits, [None] * len(hits)))
            return future

        def prefetch_control_async(self, action, **payload):
            future = Future()
            if action == "release":
                self.released.append(payload["handle"])
                future.set_result(None)
                return future
            assert action == "start_report"
            handle = PrefetchHandle("early-smoke", self.counter)
            self.counter += 1
            if payload.get("namespace") == ["late"]:
                self.late = (future, handle)
            else:
                future.set_result(PrefetchAdmissionResult("admitted", handle))
            return future

    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 2
    connector._sync_ctx = RecordingSync()
    connector._prefetch_enabled = connector._queued_prefetch = connector._chunked_prefetch = True
    connector._admission_observation = True
    connector._chunked_prefetch_options = PrefetchOptions(policy="timeout")
    connector._swa_kv_pool = None
    connector.kv_manager = PrefetchManager() if comm.is_sync_leader else ForbiddenManager()
    for name in ("_prefetch_sessions", "_prefetch_admissions", "_prefetch_result_sessions",
                 "_prepared_lookups", "_prefetch_loaded_tokens", "_prefetch_loaded_spans",
                 "_pending_lookups", "_pending_lookup_contexts"):
        setattr(connector, name, {})
    connector._log_cache_op = lambda *args, **kwargs: None
    full_ids = np.arange(8, dtype=np.int64)
    local_queue = ["r"] if comm.is_sync_leader else [str(comm.world_rank)] * (comm.world_rank + 1)
    local_probe = None
    if comm.is_sync_leader:
        local_probe = connector.submit_cpu_prefix_probe([("r", full_ids, None)]).result()
        prefix = connector._prepared_prefix_for("r")
        ticket = connector.start_prefetch_local("r", full_ids[:4], prepared_prefix=prefix)
        assert ticket == 0 and not connector._sync_ctx.frames
        connector._prefetch_sessions["r"]["progress"] = SimpleNamespace(
            terminal=True, lease_valid=True, reusable_prefix_end_token=4,
            l3_loaded_spans=((0, 4),), planned_end_token=4,
        )
    else:
        assert connector.submit_cpu_prefix_probe([(key, full_ids, None) for key in local_queue]) is None
    probe = connector.sync_cpu_prefix_probe(
        {"hits": local_probe[0], "errors": local_probe[1]} if comm.is_sync_leader else {"local_queue": local_queue}
    )
    assert probe == {"hits": [8], "errors": [None]}
    payload = {"entries": {}, "ready": {}, "states": {}}
    if comm.is_sync_leader:
        payload["entries"]["r"] = dict(ticket=0, token_ids=full_ids[:4], namespace=None,
                                         candidate_start_token=0, tokens=4, nbytes=32)
        payload["ready"]["r"] = 4
        payload["states"]["r"] = connector.local_prefetch_snapshot("r")
    for namespace in (None, (), []):
        if comm.is_sync_leader:
            payload["entries"]["r"]["namespace"] = namespace
        result = connector.sync_early_prefetch(payload)
        assert result["entries"]["r"]["ticket"] == 0
        assert len(result["entries"]["r"]["token_ids"]) == 4
        assert result["ready"] == {"r": 4}
        assert result["states"]["r"]["metadata_done"]
        assert connector._prefetch_sessions["r"]["namespace"] is None
    if comm.is_sync_leader:
        frames = [data for channel, data in connector._sync_ctx.frames if channel == FlexKVScatterChannel.EARLY_PREFETCH]
        assert "token_ids" in pickle.loads(frames[0])["entries"]["r"]
        assert "token_ids" not in pickle.loads(frames[1])["entries"]["r"]
        assert len(frames[1]) < len(frames[0])
    assert connector.prefetch_async("r", full_ids, namespace=()) == 0
    connector._pending_lookups["r"] = 77
    late = {"entries": {}, "ready": {}, "states": {}}
    if comm.is_sync_leader:
        ticket = connector.start_prefetch_local("late", full_ids[:4], namespace=["late"])
        late["entries"]["late"] = dict(ticket=ticket, token_ids=full_ids[:4], namespace=("late",),
                                            candidate_start_token=0, tokens=4, nbytes=32)
        late["ready"]["late"] = 0
    assert "late" in connector.sync_early_prefetch(late)["entries"]
    assert connector._pending_lookups["r"] == 77
    if comm.is_sync_leader:
        frame_count = len(connector._sync_ctx.frames)
        connector.cancel_prefetch("late")
        future, handle = connector.kv_manager.late
        future.set_result(PrefetchAdmissionResult("admitted", handle))
        assert connector.kv_manager.released == [handle]
        assert len(connector._sync_ctx.frames) == frame_count
    removed = connector.sync_early_prefetch(late)
    assert removed["entries"] == {} and removed["ready"] == {}
    assert "late" not in connector._prefetch_sessions
    assert connector._prefetch_sessions["r"]["early"] is False
    assert connector._pending_lookups["r"] == 77
    comm.barrier()


def main() -> None:
    dist.init_process_group(backend="gloo", timeout=timedelta(seconds=60))
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size >= 2, "Run this smoke test with at least two ranks"
    for axis in ("pp", "cp"):
        _check_control_frames(_make_comm(rank, world_size, axis))
    comm = _make_comm(rank, world_size, "tp")
    _check_control_frames(comm)
    _check_admission_observation(comm)
    _check_admission_observation(_make_comm(rank, world_size, "cp"))
    _check_prefix_and_early_frames(comm)
    _check_prefix_and_early_frames(_make_comm(rank, world_size, "cp"))

    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 1
    connector.model_config = SimpleNamespace(pp_size=1, nnodes=1)
    connector._sync_ctx = comm
    connector.kv_manager = _FakeKVManager() if rank == 0 else None
    connector._inflight_stores = {}
    connector._inflight_store_contexts = {}
    connector._build_swa_slot_mapping = lambda _indices: None
    connector._log_cache_op = lambda *_args, **_kwargs: None

    task_id = connector.store_kv(
        "request",
        [1, 2, 3, 4],
        torch.arange(4, dtype=torch.int64),
    )
    assert task_id == 17
    assert connector._inflight_stores == {"request": 17}

    completed = connector.check_completed_stores()
    assert completed == ["request"]
    assert connector._inflight_stores == {}
    ready = ["one", "two"] if rank == 0 else ["one"]
    assert connector.sync_ready_store_rids(ready, require_all_ranks=True) == ["one"]
    stores = [
        dict(rid=rid, token_ids=[1, 2, 3, 4], kv_indices=torch.arange(4),
             swa_indices=torch.tensor([0, 0, 8, 9]))
        for rid in ("one", "two")
    ]
    assert connector.store_kv_batch(stores) == [17, 18]
    assert connector.check_completed_stores() == ["one", "two"]

    for stage in (comm, _make_comm(rank, world_size, "cp")):
        connector._sync_ctx = stage
        shorter = dict(stores[0], token_ids=[1, 2], kv_indices=torch.arange(2), swa_indices=None)
        assert connector.store_kv_batch([shorter if rank == 1 else stores[0], stores[1]]) == [-1, 17]
        assert connector.check_completed_stores() == ["two"]
        for agree in (False, True):
            repeated = [dict(stores[0], duplicate_checkpoint=agree or rank != 1), stores[1]]
            assert connector.store_kv_batch(repeated) == ([-1, 17] if agree else [17, 18])
            assert connector.check_completed_stores() == (["two"] if agree else ["one", "two"])
        assert connector.store_kv_batch([]) == []
        for malformed in ([], stores[:1], stores[::-1], [dict(stores[0], rid="other"), stores[1]]):
            try:
                connector.store_kv_batch(malformed if rank == 1 else stores)
            except ValueError as error:
                assert "store vote order disagrees" in str(error)
            else:
                raise AssertionError("different vote counts, RID or order must reject on every rank")
            assert connector._pending_store_batch is None and not connector._inflight_stores

    connector._sync_ctx = comm
    # Disagreement in the unaligned tail is still a length disagreement,
    # even though the two inputs would reserve the same number of pages.
    connector.page_size = 2
    shorter = dict(stores[0], token_ids=[1, 2], kv_indices=torch.tensor([1, 2]), swa_indices=None)
    longer = dict(shorter, token_ids=[1, 2, 3], kv_indices=torch.arange(3))
    assert connector.store_kv_batch([longer if rank == 1 else shorter, stores[1]]) == [-1, 17]
    assert connector.check_completed_stores() == ["two"]
    connector.page_size = 1

    connector._draft_kv_pools = (object(),)
    assert connector.store_kv_batch([dict(stores[0], duplicate_checkpoint=True)]) == [17]
    assert connector.check_completed_stores() == ["one"]
    connector._draft_kv_pools = ()
    connector._mamba_state_groups = (object(),)
    connector._mamba_num_gpu_slots = 32
    stateful = [dict(store, state_slot=3 if rank == 1 and i == 0 else 4,
                     duplicate_checkpoint=True) for i, store in enumerate(stores)]
    assert connector.store_kv_batch(stateful) == [-1, 17]
    assert connector.check_completed_stores() == ["two"]
    connector._mamba_state_groups = ()
    stores[0]["validation_error"] = "bad snapshot" if rank == 1 else ""
    try:
        connector.store_kv_batch(stores)
    except ValueError:
        pass
    else:
        raise AssertionError("rank-local validation must reject every rank")
    stores[0].pop("validation_error")
    admission = connector.submit_store_kv_batch(stores)
    assert connector.poll_store_kv_batch(admission) is None
    if rank == 0:
        connector.kv_manager.pending.set_result(
            connector.kv_manager.put_match_batch(connector.kv_manager.requests)
        )
    assert connector.poll_store_kv_batch(admission) is None
    assert not connector._inflight_stores
    if rank == 0:
        connector.kv_manager.pending_launch.set_result([17, 18])
    assert connector.poll_store_kv_batch(admission) == [17, 18]
    assert connector.check_completed_stores() == ["one", "two"]
    admission = connector.submit_store_kv_batch(stores)
    assert connector.poll_store_kv_batch(admission) is None
    if rank == 0:
        connector.kv_manager.pending.set_exception(RuntimeError("leader match failed"))
    try:
        connector.poll_store_kv_batch(admission)
    except RuntimeError as error:
        assert "leader match failed" in str(error)
    else:
        raise AssertionError("every rank must observe the leader's queued failure")
    assert connector._pending_store_batch is admission
    connector._drain_pending_store_batch()
    assert connector._pending_store_batch is None
    print(
        json.dumps(
            {
                "rank": rank,
                "task_id": task_id,
                "completed": completed,
                "tracked_after_completion": connector._inflight_stores,
            },
            sort_keys=True,
        ),
        flush=True,
    )

    comm.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
