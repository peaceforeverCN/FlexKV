from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import numpy as np
import pytest
import torch

import flexkv.integration.sglang.connector as connector_module
from flexkv.integration.sglang.comm import FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector

pytestmark = pytest.mark.unit


def test_draft_swa_registration_keeps_native_dtype_and_state_page_rows():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    target = [torch.zeros(4, 32, dtype=torch.uint8) for _ in range(2)]
    draft = [torch.zeros(4, 32, dtype=torch.bfloat16)]
    state = [torch.zeros(16, 8, dtype=torch.float32)]
    connector._draft_cache_plan = SimpleNamespace(
        transfer_layers=3,
        swa_groups=[
            dict(buffers=target, sub_page_size=4, layer_ids=[0, 1], ratio=1),
            dict(buffers=draft, sub_page_size=4, layer_ids=[2], ratio=1),
        ],
    )
    connector._dsv4_state_groups = [
        dict(buffers=state, sub_page_size=4, head_size=8, layer_ids=[1], ratio=4)
    ]
    buffers, primary, specs, layouts, handles = connector._build_draft_swa_registration()
    assert primary.num_layer == 3
    assert [spec.dtype for spec in specs] == [torch.uint8, torch.bfloat16, torch.float32]
    assert [spec.layer_indices for spec in specs] == [[0, 1], [2], [1]]
    assert [(layout.num_block, layout.tokens_per_block, layout.head_size) for layout in layouts] == [
        (4, 4, 8), (4, 4, 8), (4, 4, 8)
    ]
    assert [[tensor.data_ptr() for tensor in group] for group in handles] == [
        [tensor.data_ptr() for tensor in target],
        [tensor.data_ptr() for tensor in draft],
        [tensor.data_ptr() for tensor in state],
    ]
    assert [tensor.data_ptr() for tensor in buffers] == [
        tensor.data_ptr() for tensor in target + draft + state
    ]


def test_lookup_accepts_sglang_array_token_ids():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 1
    connector.kv_manager = None
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=False,
        needs_sync=True,
        scatter=MagicMock(return_value={"task_id": -1, "hit": 0}),
    )
    connector._pending_lookups = {}
    connector._pending_lookup_contexts = {}
    connector._new_op_context = MagicMock(
        return_value=SimpleNamespace(task_id=-1)
    )
    connector._log_cache_op = MagicMock()
    token_ids = array("q", [1, 2, 3, 4])

    assert connector.lookup_kv(
        token_ids,
        torch.ones(len(token_ids), dtype=torch.bool),
        rid="request",
    ) == (-1, 0)
    connector._log_cache_op.assert_called_once()


def test_registration_distinguishes_physical_and_global_kv_heads():
    for physical_heads, global_heads in ((8, 32), (1, 4), (1, 1)):
        connector = FlexKVConnector.__new__(FlexKVConnector)
        connector.model_config = SimpleNamespace(
            kv_dim=2, num_kv_heads=global_heads
        )
        connector.rank_info = SimpleNamespace(num_layers_per_pp_stage=2)
        connector.page_size = 16
        connector.tp_client = MagicMock()
        connector._label = "test"
        kv_caches = [torch.empty(160, physical_heads, 128)] * 4

        connector._register_standard_to_server(kv_caches)

        layout = connector.tp_client.register_to_server.call_args.kwargs[
            "kv_layout"
        ]
        assert layout.num_head == physical_heads
        assert layout.num_kv_heads == global_heads


def _idle_connector(chunked_prefetch):
    return SimpleNamespace(
        _sync_ctx=SimpleNamespace(is_sync_leader=True),
        kv_manager=MagicMock(),
        _launched_load_tids=[],
        _chunked_prefetch=chunked_prefetch,
    )


def test_idle_connector_polls_detached_tasks():
    connector = _idle_connector(chunked_prefetch=False)
    FlexKVConnector.drain_launched_loads(connector)
    connector.kv_manager.try_wait.assert_called_once_with(task_ids=[])
    connector.kv_manager.wait.assert_not_called()


def test_idle_connector_rate_limits_engine_nudges(monkeypatch):
    connector = _idle_connector(chunked_prefetch=False)
    now = [100.0]
    monkeypatch.setattr(connector_module.time, "monotonic", lambda: now[0])

    for _ in range(1000):
        FlexKVConnector.drain_launched_loads(connector)
    assert connector.kv_manager.try_wait.call_count == 1

    now[0] += connector_module._IDLE_DRIVE_INTERVAL_S * 0.5
    FlexKVConnector.drain_launched_loads(connector)
    assert connector.kv_manager.try_wait.call_count == 1

    now[0] += connector_module._IDLE_DRIVE_INTERVAL_S
    FlexKVConnector.drain_launched_loads(connector)
    assert connector.kv_manager.try_wait.call_count == 2


def test_idle_chunked_connector_leaves_draining_to_task_runtime():
    connector = _idle_connector(chunked_prefetch=True)
    for _ in range(10):
        FlexKVConnector.drain_launched_loads(connector)
    connector.kv_manager.try_wait.assert_not_called()
    connector.kv_manager.wait.assert_not_called()


def test_single_launched_load_is_polled_until_fully_complete():
    manager = MagicMock()
    manager.wait.return_value = {}
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = SimpleNamespace(is_sync_leader=True)
    connector.kv_manager = manager
    connector._launched_load_tids = [7]

    connector.drain_launched_loads()

    manager.wait.assert_called_once_with([7], timeout=0.0, completely=True)
    assert connector._launched_load_tids == [7]


def test_nonleader_does_not_poll_idle_or_launched_loads():
    for task_ids in ([], [7]):
        manager = MagicMock()
        connector = SimpleNamespace(
            _sync_ctx=SimpleNamespace(is_sync_leader=False),
            kv_manager=manager,
            _launched_load_tids=task_ids,
        )

        FlexKVConnector.drain_launched_loads(connector)

        assert not manager.mock_calls


def test_legacy_cancel_prefetch_cancels_lookup_and_prefetch_tasks():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._chunked_prefetch = False
    connector.kv_manager = MagicMock()
    connector._sync_ctx = SimpleNamespace(is_sync_leader=True)
    connector._pending_lookups = {"r": 11}
    connector._pending_lookup_contexts = {}
    connector._ongoing_prefetches = {"r": 22}
    connector._prefetch_planned_tokens = {"r": 64}
    connector._prefetch_loaded_tokens = {}
    connector._prefetch_contexts = {}
    connector._log_cache_op = MagicMock()

    connector.cancel_prefetch("r")
    connector.cancel_prefetch("r")  # Repeated cancellation must be harmless.

    assert [c.args[0] for c in connector.kv_manager.cancel.call_args_list] == [
        [11],
        [22],
    ]
    assert not connector._pending_lookups and not connector._ongoing_prefetches


def _restore_mapping_connector(swa_pool, translate=None):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._swa_kv_pool = swa_pool
    connector._kvcache = SimpleNamespace(
        **({} if translate is None else {"translate_loc_from_full_to_swa": translate})
    )
    return connector


def test_restore_mappings_without_an_swa_pool_return_only_the_full_mapping():
    connector = _restore_mapping_connector(None)
    slots = torch.arange(4, dtype=torch.int64)

    full, swa = connector._restore_slot_mappings(slots)

    assert swa is None
    assert torch.equal(full, slots)
    assert full.dtype == torch.int64


def test_restore_mappings_keep_only_the_mapped_swa_tail():
    # The allocator maps the SWA sidecar for the tail page alone, so the
    # translation of the earlier slots reads as unmapped and must be dropped
    # before the mapping reaches FlexKV.
    translated = torch.tensor([0, 0, 8, 9], dtype=torch.int64)
    connector = _restore_mapping_connector(
        object(), translate=lambda _slots: translated
    )
    slots = torch.arange(40, 44, dtype=torch.int64)

    full, swa = connector._restore_slot_mappings(slots)

    assert torch.equal(full, slots)
    assert torch.equal(swa, torch.tensor([8, 9], dtype=torch.int64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_restore_mappings_land_in_pinned_memory_on_one_host_wait():
    # Pageable copies were two separate cudaStreamSynchronize calls on the
    # scheduler thread. The replacement must still produce detached, own-
    # storage tensors: they are pickled onto the FlexKV control socket, where
    # a view would carry its whole base buffer.
    translated = torch.cat(
        [torch.zeros(6, dtype=torch.int64), torch.tensor([3, 4], dtype=torch.int64)]
    ).cuda()
    connector = _restore_mapping_connector(
        object(), translate=lambda _slots: translated
    )
    slots = torch.arange(100, 108, dtype=torch.int64, device="cuda")

    full, swa = connector._restore_slot_mappings(slots)

    assert full.device.type == "cpu" and full.is_pinned()
    assert torch.equal(full, torch.arange(100, 108, dtype=torch.int64))
    assert torch.equal(swa, torch.tensor([3, 4], dtype=torch.int64))
    assert swa.numel() * swa.element_size() == swa.untyped_storage().nbytes()


def _retrieve_connector(defer_wait):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.model_config = SimpleNamespace(pp_size=1, nnodes=1)
    connector.defer_retrieve_wait = defer_wait
    connector._pending_lookups = {"r": 7}
    connector._pending_retrieves = []
    connector._retrieve_launch_error = None
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=True, needs_sync=False,
        should_send_slot_mapping_to_remote=False,
        scatter=MagicMock(side_effect=lambda value, **_: value),
        all_reduce_min=MagicMock(side_effect=lambda value, **_: value),
    )
    connector.kv_manager = MagicMock()
    connector.kv_manager.launch.side_effect = lambda **kwargs: kwargs["task_ids"]
    connector.kv_manager.wait.return_value = {
        7: SimpleNamespace(status=connector_module.KVResponseStatus.SUCCESS)
    }
    connector._pop_context = MagicMock()
    connector._restore_slot_mappings = MagicMock(
        side_effect=lambda slots: (slots, None)
    )
    connector._log_cache_op = MagicMock()
    return connector


def _pp_ring_restore_connector(*, tail=True):
    connector = _retrieve_connector(defer_wait=False)
    connector.model_config = SimpleNamespace(pp_size=4, nnodes=1, cp_size=2)
    connector.flexkv_config = SimpleNamespace(server_recv_port="ipc:///test-relay")
    connector.rank_info = SimpleNamespace(pp_rank=3 if tail else 0)
    connector.cache_config = SimpleNamespace(mamba=SimpleNamespace(enabled=True, draft_ring=True))
    connector.page_size = 2
    connector._mamba_draft_tail_pages = 2 if tail else 0
    connector._mamba_state_groups = [{"name": "state"}]
    connector._mamba_num_gpu_slots = 16
    connector._pending_lookups.clear()
    connector._pending_lookup_contexts = {}
    del connector._pop_context  # Use the lookup context recorded by the real connector.
    connector._sync_ctx.is_sync_leader = not tail
    connector._sync_ctx.is_pp_stage_leader = True
    connector._sync_ctx.is_pp_active = True
    connector._sync_ctx.needs_sync = True
    connector._sync_ctx.needs_sync_without_pp = True
    connector._sync_ctx.all_reduce_minmax_values = lambda values, **_: (values, values)
    return connector


@pytest.mark.parametrize("task_id", [-1, 7])
def test_pp_ring_exact_lookup_accepts_empty_mask_and_holds_zero_target_hit(task_id):
    leader = _pp_ring_restore_connector(tail=False)
    tail = _pp_ring_restore_connector()
    leader.kv_manager.get_match.return_value = (task_id, 0)
    tokens = [1, 2, 3, 4]
    namespace = ["tenant"]

    assert leader.lookup_kv(tokens, torch.empty(0, dtype=torch.bool), rid="r",
                            namespace=namespace, mamba_draft_only=True) == (task_id, 0)
    match = leader.kv_manager.get_match.call_args.kwargs
    assert match["token_ids"].tolist() == tokens
    assert match["token_mask"].tolist() == [False] * len(tokens)
    assert match["namespace"] == namespace
    assert match["cpu_only"] and match["mamba_draft_only"]
    payload = leader._sync_ctx.scatter.call_args.args[0]
    assert payload["leader_device_len"] == len(tokens)

    tail._sync_ctx.scatter.side_effect = lambda _value, **_: payload
    assert tail.lookup_kv(tokens, torch.zeros(len(tokens), dtype=torch.bool), rid="r",
                          namespace=namespace, mamba_draft_only=True) == (task_id, 0)
    for connector in (leader, tail):
        assert connector._pending_lookups == ({"r": task_id} if task_id >= 0 else {})
        assert list(connector._pending_lookup_contexts) == (["r"] if task_id >= 0 else [])
        if task_id >= 0:
            assert connector._pending_lookup_contexts["r"].mamba_draft_only
    tail.kv_manager.get_match.assert_not_called()


@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("status", ["success", "failed", "cancelled", None])
def test_pp_ring_sync_draft_only_restore_reports_terminal_result(tail, status):
    from flexkv.server.request import LaunchPPStageLoadRequest

    connector = _pp_ring_restore_connector(tail=tail)
    connector._pending_lookups["r"] = 7
    context = connector._new_op_context("lookup", "r", task_id=7)
    context.mamba_draft_only = True
    connector._pending_lookup_contexts["r"] = context
    push = MagicMock()
    connector._get_pp_stage_rpc_sockets = lambda: (push, MagicMock(), "ipc:///reply")
    connector._recv_pp_stage_reply = lambda *_: SimpleNamespace(task_id=107, error_msg=None)
    connector._wait_pp_stage_load = MagicMock(return_value={107: SimpleNamespace(status=status)})
    pages = np.array([39, 32], dtype=np.int64) if tail else None
    slots = torch.empty(0, dtype=torch.int64)

    if status == "success":
        assert connector.retrieve_kv("r", slots, mamba_draft_gpu_blocks=pages) == 0
    else:
        error = "draft-only restore failed" if status is not None else "not completely drained"
        with pytest.raises(RuntimeError, match=error):
            connector.retrieve_kv("r", slots, mamba_draft_gpu_blocks=pages)
    connector._wait_pp_stage_load.assert_called_once_with([107], timeout=30.0)
    request = push.send_pyobj.call_args.args[0]
    assert isinstance(request, LaunchPPStageLoadRequest)
    assert (request.task_id, request.pp_rank) == (7, connector.rank_info.pp_rank)
    assert request.slot_mapping.size == 0 and request.mamba_slot_mapping is None
    if tail:
        assert request.mamba_draft_gpu_blocks.tolist() == [39, 32]
    else:
        assert request.mamba_draft_gpu_blocks is None
    assert bool(connector._pending_retrieves) == (status is None)
    if status is not None:
        with pytest.raises(RuntimeError, match="No pending FlexKV draft restore"):
            connector.retrieve_kv("r", slots, mamba_draft_gpu_blocks=pages)


@pytest.mark.parametrize("status", ["success", "failed", "cancelled", "timeout", "notfound", "not_found", None])
def test_pp_stage_restore_receipts_require_true_child_terminal(status):
    connector = _pp_ring_restore_connector(tail=False)
    connector.enable_layerwise = False
    connector.defer_retrieve_wait = True
    connector._pending_lookups = {"a": 7, "b": 8}
    connector._launch_pp_stage_load = MagicMock(side_effect=[107, 108])
    connector._wait_pp_stage_load = MagicMock(return_value={
        107: SimpleNamespace(status=status), 108: SimpleNamespace(status="success"),
    })
    assert connector.retrieve_kv_launch("a", torch.arange(4), state_slot=1)
    assert connector.retrieve_kv_launch("b", torch.arange(4, 8), state_slot=2)

    if status in {"success", "failed", "cancelled"}:
        assert connector.settle_pp_stage_restore_receipts(["b", "a"]) == (
            connector_module.PPStageRestoreReceipt("b", 0, 8, 108, "success"),
            connector_module.PPStageRestoreReceipt("a", 0, 7, 107, status),
        )
        assert connector._pending_retrieves == []
    else:
        with pytest.raises(RuntimeError, match="not completely drained"):
            connector.settle_pp_stage_restore_receipts(["b", "a"])
        assert [entry.rid for entry in connector._pending_retrieves] == ["a", "b"]
    connector._wait_pp_stage_load.assert_called_once_with([108, 107], timeout=30.0)
    assert all(call.kwargs["skip_pp"] for call in connector._sync_ctx.scatter.call_args_list)


def test_pp_stage_restore_receipt_drains_only_the_selected_rid():
    connector = _pp_ring_restore_connector(tail=False)
    connector.enable_layerwise = False
    connector.defer_retrieve_wait = True
    connector._pending_lookups = {"a": 7, "b": 8}
    connector._launch_pp_stage_load = MagicMock(side_effect=[107, 108])
    connector._wait_pp_stage_load = MagicMock(return_value={108: SimpleNamespace(status="failed")})
    assert connector.retrieve_kv_launch("a", torch.arange(4), state_slot=1)
    assert connector.retrieve_kv_launch("b", torch.arange(4, 8), state_slot=2)

    assert connector.settle_pp_stage_restore_receipts(["b"]) == (
        connector_module.PPStageRestoreReceipt("b", 0, 8, 108, "failed"),
    )
    assert [entry.rid for entry in connector._pending_retrieves] == ["a"]
    connector._wait_pp_stage_load.assert_called_once_with([108], timeout=30.0)


@pytest.mark.parametrize("status, failed", [("success", 0), ("failed", 1)])
def test_pp_stage_strict_seal_consumes_child_receipts(status, failed):
    connector = _pp_ring_restore_connector()
    connector.enable_layerwise = False
    connector.defer_retrieve_wait = True
    connector._pending_lookups["r"] = 7
    context = connector._new_op_context("lookup", "r", task_id=7)
    context.mamba_draft_only = True
    connector._pending_lookup_contexts["r"] = context
    connector._launch_pp_stage_load = MagicMock(return_value=107)
    connector._wait_pp_stage_load = MagicMock(return_value={107: SimpleNamespace(status=status)})
    assert connector.retrieve_kv_launch(
        "r", torch.empty(0, dtype=torch.int64),
        mamba_draft_gpu_blocks=np.array([39, 32], dtype=np.int64),
    )
    assert connector.flush_pending_retrieves() == failed
    assert connector._pending_retrieves == []
    connector._wait_pp_stage_load.assert_called_once_with([107], timeout=30.0)


def test_pp_launch_without_rid_preserves_legacy_response():
    from flexkv.server.request import (
        LaunchPPStageLoadRequest, Response, launch_pp_stage_load_reply,
    )

    engine = SimpleNamespace(launch_pp_stage_load=MagicMock(return_value=107))
    request = LaunchPPStageLoadRequest(1, 7, 0, np.arange(4))
    assert launch_pp_stage_load_reply(engine, request) == Response(dp_client_id=1, task_id=107)


@pytest.mark.parametrize("case", ["rejected", "wrong_rid", "wrong_parent", "wrong_rank", "generic", "mixed_ack"])
def test_pp_launch_non_submission_requires_matching_proof_and_keeps_strict(case):
    from dataclasses import replace
    from flexkv.common.request import PPStageLoadNotSubmitted
    from flexkv.server.request import launch_pp_stage_load_reply

    connector = _pp_ring_restore_connector(tail=False)
    connector.enable_layerwise = False
    connector.defer_retrieve_wait = True
    connector._pending_lookups = {"r": 7}
    push = MagicMock()
    connector._get_pp_stage_rpc_sockets = lambda: (push, MagicMock(), "ipc:///reply")
    engine_error = (RuntimeError("parent aborted") if case == "generic"
                    else PPStageLoadNotSubmitted(7, 0, "parent aborted"))
    engine = SimpleNamespace(launch_pp_stage_load=MagicMock(side_effect=engine_error))

    def rpc_reply(*_):
        request = push.send_pyobj.call_args.args[0]
        assert request.rid == "r"
        reply = launch_pp_stage_load_reply(engine, request)
        mismatch = {"wrong_rid": {"rid": "stale"}, "wrong_parent": {"parent_task_id": 6},
                    "wrong_rank": {"pp_rank": 3}}.get(case, {})
        return replace(reply, **mismatch)

    connector._recv_pp_stage_reply = rpc_reply
    if case == "mixed_ack":
        connector._sync_ctx.all_reduce_min.side_effect = [1, 0, 0]
    with pytest.raises(RuntimeError) as exc:
        connector.retrieve_kv_launch("r", torch.arange(4), state_slot=1)
    assert isinstance(exc.value, PPStageLoadNotSubmitted) == (case == "rejected")
    entry, = connector._pending_retrieves
    assert entry.stage_not_submitted == (case == "rejected")
    assert not entry.launch_confirmed and entry.stage_task_id is None
    blocked = "was not submitted" if case == "rejected" else "unknown launch status"
    with pytest.raises(RuntimeError, match=blocked):
        connector.flush_pending_retrieves()
    assert connector._pending_retrieves == [entry]


@pytest.mark.parametrize("failure", ["no_child_ack", "lost_child_ack", "duplicate", "unknown_rid", "peer_manifest"])
def test_pp_stage_restore_receipts_never_wait_on_held_parent(failure):
    connector = _pp_ring_restore_connector(tail=False)
    connector.enable_layerwise = False
    connector.defer_retrieve_wait = True
    connector._pending_lookups = {"a": 7}
    connector._launch_pp_stage_load = MagicMock(return_value=107)
    connector._wait_pp_stage_load = MagicMock()
    if failure == "lost_child_ack":
        connector._launch_pp_stage_load.side_effect = TimeoutError("launch reply lost")
        with pytest.raises(RuntimeError, match="launch reply lost"):
            connector.retrieve_kv_launch("a", torch.arange(4), state_slot=1)
    else:
        assert connector.retrieve_kv_launch("a", torch.arange(4), state_slot=1)
    entry, = connector._pending_retrieves
    if failure == "no_child_ack":
        entry.stage_task_id = None
    if failure == "peer_manifest":
        connector._sync_ctx.is_pp_stage_leader = False
        connector._sync_ctx.scatter.side_effect = lambda value, **_: dict(
            value, members=[("a", 7, 999)], statuses=["success"],
        )
    request_ids = {"duplicate": ["a", "a"], "unknown_rid": ["b"]}.get(failure, ["a"])
    with pytest.raises(RuntimeError, match="manifest|unknown launch status|not completely drained"):
        connector.settle_pp_stage_restore_receipts(request_ids)
    connector._wait_pp_stage_load.assert_not_called()
    assert connector._pending_retrieves == [entry]


def test_pp_stage_poll_preserves_receipts_until_explicit_retirement():
    from dataclasses import replace
    from flexkv.common.request import PPStageLoadNotSubmitted

    connector = _pp_ring_restore_connector(tail=False)
    connector.enable_layerwise = False
    connector.defer_retrieve_wait = True
    connector._pending_lookups = {"unknown": 7, "rejected": 8, "healthy": 9}
    connector._launch_pp_stage_load = MagicMock(side_effect=[
        TimeoutError("launch ACK lost"), PPStageLoadNotSubmitted(8, 0, "aborted"), 109,
    ])
    connector._poll_pp_stage_children = MagicMock(side_effect=[{}, {109: "success"}])
    connector._wait_pp_stage_load = MagicMock()
    for rid in connector._pending_lookups.copy():
        assert connector.retrieve_kv_launch(rid, torch.arange(4), state_slot=1, stage_receipts=True)

    rejected = connector_module.PPStageRestoreReceipt("rejected", 0, 8, None, "not_submitted")
    healthy = connector_module.PPStageRestoreReceipt("healthy", 0, 9, 109, "success")
    assert connector.poll_pp_stage_restore_receipts() == (rejected,)
    assert connector.poll_pp_stage_restore_receipts() == (rejected, healthy)
    assert connector.poll_pp_stage_restore_receipts() == (rejected, healthy)
    with pytest.raises(RuntimeError, match="manifest"):
        connector.flush_pending_retrieves()
    with pytest.raises(RuntimeError, match="does not match"):
        connector.retire_pp_stage_restore_receipt(replace(healthy, stage_task_id=107))
    for receipt in (healthy, rejected):
        with pytest.raises(RuntimeError, match="not been completely drained"):
            connector._assert_retrieve_release_safe(receipt.rid)
        connector.retire_pp_stage_restore_receipt(receipt)
        connector._assert_retrieve_release_safe(receipt.rid)
    assert connector.poll_pp_stage_restore_receipts() == ()
    assert [entry.rid for entry in connector._pending_retrieves] == ["unknown"]
    assert connector._pending_retrieves[0].mapping_source.numel() == 4
    connector._wait_pp_stage_load.assert_not_called()
    assert connector._poll_pp_stage_children.call_args_list == [call([109]), call([109])]
    assert all(call_.kwargs["skip_pp"] for call_ in connector._sync_ctx.scatter.call_args_list)


@pytest.mark.parametrize("mismatch", ["client", "sequence", "child", "status", "error", None])
def test_pp_stage_rpc_poll_requires_current_child_terminal(mismatch, monkeypatch):
    import zmq
    from flexkv.server.request import Response

    connector = _pp_ring_restore_connector(tail=False)
    push, pull = MagicMock(), MagicMock()
    connector._get_pp_stage_rpc_sockets = MagicMock(return_value=(push, pull, "ipc:///poll"))
    clock = [1.0]
    monkeypatch.setattr(connector_module.time, "monotonic", lambda: clock[0])
    pull.recv_pyobj.side_effect = zmq.Again()
    assert connector._poll_pp_stage_children([107, 108]) == {}
    request = push.send_pyobj.call_args.args[0]
    assert (request.request_id, request.wait_timeout, request.completely) == (1, 0, True)
    assert request.wait_task_ids == [107, 108]
    assert push.send_pyobj.call_args.kwargs == {"flags": zmq.NOBLOCK}
    pull.poll.assert_not_called()

    clock[0] = 3.0
    assert connector._poll_pp_stage_children([107, 108]) == {}
    assert push.send_pyobj.call_args.args[0].request_id == 2
    late = Response(0, status={108: SimpleNamespace(task_id=108, status="success")}, request_id=1)
    current = Response(
        dp_client_id=int(mismatch == "client"),
        status={107: SimpleNamespace(task_id=999 if mismatch == "child" else 107,
                                     status="not_found" if mismatch == "status" else "failed")},
        error_msg="owner stopped" if mismatch == "error" else None,
        request_id=3 if mismatch == "sequence" else 2,
    )
    pull.recv_pyobj.side_effect = [late, current, zmq.Again()]
    assert connector._poll_pp_stage_children([107, 108]) == ({} if mismatch else {107: "failed"})
    assert connector._get_pp_stage_rpc_sockets.call_args.kwargs == {"poll": True}
    assert all(c.kwargs == {"flags": zmq.NOBLOCK} for c in pull.recv_pyobj.call_args_list)


@pytest.mark.parametrize("defer_wait", [False, True])
def test_synchronous_retrieve_does_not_leave_deferred_entries(defer_wait):
    connector = _retrieve_connector(defer_wait)

    assert connector.retrieve_kv("r", torch.arange(4)) == 4
    assert connector._pending_retrieves == []
    assert connector.flush_pending_retrieves() == 0
    connector.kv_manager.wait.assert_called_once_with([7], timeout=30.0, completely=True)
    assert connector._pending_lookups == {}


@pytest.mark.parametrize("defer_wait", [False, True])
def test_retrieve_launch_waits_once_at_the_selected_handoff(defer_wait):
    connector = _retrieve_connector(defer_wait)

    assert connector.retrieve_kv_launch("r", torch.arange(4))
    if defer_wait:
        connector.kv_manager.wait.assert_not_called()
        assert [e.task_id for e in connector._pending_retrieves] == [7]
    else:
        connector.kv_manager.wait.assert_called_once_with([7], timeout=30.0, completely=True)
        assert connector._pending_retrieves == []

    assert connector.flush_pending_retrieves() == 0
    assert connector._pending_retrieves == []
    assert connector.flush_pending_retrieves() == 0
    connector.kv_manager.wait.assert_called_once_with([7], timeout=30.0, completely=True)


@pytest.mark.parametrize("outcome", ["drained", "unknown", "strict"])
def test_non_layerwise_admission_receipt_identifies_only_drained_failures(outcome, monkeypatch):
    connector = _retrieve_connector(True)
    connector._pending_lookups["healthy"] = 8
    connector.kv_manager.wait.return_value = {
        8: SimpleNamespace(status="success"),
        **({7: SimpleNamespace(status="failed")} if outcome != "unknown" else {}),
    }
    assert connector.retrieve_kv_launch("r", torch.arange(4))
    assert connector.retrieve_kv_launch("healthy", torch.arange(4, 8))
    if outcome == "unknown":
        with pytest.raises(RuntimeError, match="not completely drained"):
            connector.flush_pending_retrieves_for_admission(["r", "healthy"])
        assert len(connector._pending_retrieves) == 2
    elif outcome == "strict":
        monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "0")
        with pytest.raises(RuntimeError, match="strict mode"):
            connector.flush_pending_retrieves_for_admission(["r", "healthy"])
        assert not connector._pending_retrieves
    else:
        assert connector.flush_pending_retrieves_for_admission(["r", "healthy"]) == ("r",)
        assert not connector._pending_retrieves
    connector.kv_manager.wait.assert_called_once_with([7, 8], timeout=30.0, completely=True)


def test_retrieve_launch_without_a_lookup_does_not_add_a_deferred_entry():
    connector = _retrieve_connector(True)
    connector._pending_lookups.clear()

    assert not connector.retrieve_kv_launch("r", torch.arange(4))
    assert connector._pending_retrieves == []
    connector.kv_manager.launch.assert_not_called()
    connector.kv_manager.wait.assert_not_called()


def test_synchronous_retrieve_preserves_other_deferred_restores():
    connector = _retrieve_connector(True)
    connector._pending_lookups["deferred"] = 8
    connector.kv_manager.wait.return_value[8] = SimpleNamespace(
        status=connector_module.KVResponseStatus.SUCCESS
    )

    assert connector.retrieve_kv_launch("deferred", torch.arange(4))
    assert connector.retrieve_kv("r", torch.arange(4)) == 4
    assert [e.task_id for e in connector._pending_retrieves] == [8]
    assert connector.flush_pending_retrieves() == 0
    assert connector._pending_retrieves == []
    assert [call.args[0] for call in connector.kv_manager.wait.call_args_list] == [
        [7], [8]
    ]


def _batched_restore_connector(*, pipelined=True, synchronized=False, leader=True):
    from flexkv.integration.sglang.comm import FlexKVLayerDoneCounter

    connector = _restore_mapping_connector(object(), lambda slots: slots + 100)
    connector.enable_layerwise = True
    connector._batch_mapping_snapshots = True
    connector._prepared_layerwise_loads = {}
    connector._pending_layerwise_launch = []
    connector._pending_lookups = {"a": 7, "b": 8, "c": 9}
    connector._pending_lookup_contexts = {}
    connector._launched_load_tids = []
    connector._launched_load_contexts = {}
    connector._layerwise_batch_launch_error = None
    connector._layerwise_generation = 0
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=leader, needs_sync=synchronized, needs_sync_without_pp=synchronized,
        should_send_slot_mapping_to_remote=False, world_rank=0,
        scatter=MagicMock(side_effect=lambda value, **_: value),
        all_reduce_min=MagicMock(side_effect=lambda value, **_: value),
    )
    connector.kv_manager = MagicMock()
    connector.kv_manager.server_client_mode = False
    connector.kv_manager.launch.return_value = [77]
    connector._log_cache_op = MagicMock()
    connector.cache_config = SimpleNamespace(tokens_per_block=2, swa=None)
    connector.layer_done_counter = FlexKVLayerDoneCounter(2, num_counters=3)
    if pipelined:
        for event in connector.layer_done_counter.events:
            event._ipc_events = [None, None]
    return connector


def _cpu_receipt(slots):
    import weakref

    source = slots.clone()
    full, swa = slots.clone(), slots.clone() + 100
    source._l2_cpu_slot_receipt = (weakref.ref(source), source._version, full, swa)
    return source, full, swa


def test_owned_cpu_receipts_skip_readbacks_and_keep_c_producer_seal(monkeypatch):
    connector = _batched_restore_connector(synchronized=True)
    first, full, swa = _cpu_receipt(torch.arange(4, 8))
    second, _, _ = _cpu_receipt(torch.arange(8, 12))
    cat = MagicMock(side_effect=AssertionError("receipt must not dispatch torch.cat"))
    monkeypatch.setattr(torch, "cat", cat)

    assert connector.start_load_kv_layerwise("a", first, defer_launch=True) == (4, -1)
    assert connector.start_load_kv_layerwise("b", second, defer_launch=True) == (4, -1)
    assert connector.layer_done_counter._open_producer == -1
    connector.kv_manager.launch.assert_not_called()
    connector._sync_ctx.scatter.assert_not_called()
    with pytest.raises(RuntimeError, match="flushed before sealing"):
        connector.seal_layerwise_batch()

    connector.flush_layerwise_loads(["a", "b"])

    assert connector._l2_cpu_slot_restores == 2
    assert connector._l2_cpu_slot_nocopy == 2
    assert connector.layer_done_counter.consumer_index == -1
    assert connector.layer_done_counter._open_producer == 0
    assert connector.layer_done_counter.events[0].pending_transfers() == 1
    assert connector._launched_load_tids == [77]
    assert connector._prepared_layerwise_loads == {}
    launch = connector.kv_manager.launch.call_args.kwargs
    assert launch["task_ids"] == [7, 8]
    assert launch["slot_mappings"][0] is full
    assert launch["swa_slot_mappings"][0].data_ptr() == swa.data_ptr()
    assert launch["as_batch"] and launch["layerwise_transfer"]
    assert connector._sync_ctx.scatter.call_count == 2
    assert connector._sync_ctx.scatter.call_args.kwargs["blocking"] is False
    slot = connector.seal_layerwise_batch()
    assert slot == 0
    connector.activate_layerwise_consumer(slot)
    assert connector.layer_done_counter.consumer_index == slot
    cat.assert_not_called()


def test_batched_restore_arms_next_slot_while_previous_consumer_is_active():
    connector = _batched_restore_connector()
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)
    connector.flush_layerwise_loads(["a"])
    slot_a = connector.seal_layerwise_batch()
    connector.activate_layerwise_consumer(slot_a)

    connector.start_load_kv_layerwise("b", torch.arange(8, 12), defer_launch=True)
    connector.flush_layerwise_loads(["b"])
    slot_b = connector.seal_layerwise_batch()

    assert slot_b != slot_a
    assert connector.layer_done_counter.consumer_index == slot_a
    assert connector.layer_done_counter.events[slot_a].pending_transfers() == 1
    assert connector.layer_done_counter.events[slot_b].pending_transfers() == 1
    assert connector.kv_manager.launch.call_count == 2


@pytest.mark.parametrize("pipelined", [False, True])
def test_deferred_merge_has_one_signal_per_layer_in_both_counter_modes(pipelined):
    connector = _batched_restore_connector(pipelined=pipelined)
    for rid, start in (("a", 4), ("b", 8)):
        connector.start_load_kv_layerwise(rid, torch.arange(start, start + 4), defer_launch=True)
    connector.flush_layerwise_loads(["a", "b"])
    assert connector.layer_done_counter.events[0].pending_transfers() == 1
    if not pipelined:
        assert connector.layer_done_counter.consumer_index == 0


@pytest.mark.parametrize("mutation", ["source", "receipt"])
def test_mutated_receipt_falls_back_to_owned_batch_snapshot(mutation):
    connector = _batched_restore_connector()
    source, full, _ = _cpu_receipt(torch.arange(4, 8))
    connector.start_load_kv_layerwise("a", source, defer_launch=True)
    if mutation == "source":
        source.add_(10)
    else:
        full.add_(50)
    connector.flush_layerwise_loads(["a"])
    launch = connector.kv_manager.launch.call_args.kwargs
    assert torch.equal(launch["slot_mappings"][0], source)
    assert launch["slot_mappings"][0].data_ptr() != source.data_ptr()
    assert torch.equal(launch["swa_slot_mappings"][0], source + 100)
    assert getattr(connector, "_l2_cpu_slot_nocopy", 0) == 0


@pytest.mark.parametrize("invalid", ["owner", "version"])
def test_foreign_receipt_owner_and_missing_version_never_use_cpu_fastpath(invalid):
    import weakref

    connector = _batched_restore_connector()
    source, _, _ = _cpu_receipt(torch.arange(4, 8))
    foreign = source.clone()
    source._l2_cpu_slot_receipt = (
        weakref.ref(foreign if invalid == "owner" else source),
        source._version if invalid == "owner" else None,
        foreign + 50, foreign + 150,
    )
    connector.start_load_kv_layerwise("a", source, defer_launch=True)
    connector.flush_layerwise_loads(["a"])
    assert torch.equal(connector.kv_manager.launch.call_args.kwargs["slot_mappings"][0], source)
    assert getattr(connector, "_l2_cpu_slot_restores", 0) == 0


@pytest.mark.parametrize("field", ["destinations", "entries", "generation"])
def test_cross_rank_restore_mismatch_rolls_back_without_launch(field):
    connector = _batched_restore_connector(synchronized=True)
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)

    def mismatch(manifest, **_):
        manifest = dict(manifest)
        manifest[field] = b"different" if field == "destinations" else [] if field == "entries" else 100
        return manifest

    connector._sync_ctx.scatter.side_effect = mismatch
    with pytest.raises(RuntimeError, match="differ across ranks"):
        connector.flush_layerwise_loads(["a"])
    connector.kv_manager.launch.assert_not_called()
    assert connector._prepared_layerwise_loads["a"].producer_id == -1
    assert connector.layer_done_counter._open_producer == -1
    assert connector.layer_done_counter.events[0]._finished
    connector.release_pending("a")
    connector.kv_manager.cancel.assert_called_once_with([7])
    assert connector._prepared_layerwise_loads == {}


def test_remote_preflight_failure_rolls_back_new_slot_not_active_consumer():
    connector = _batched_restore_connector(synchronized=True)
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)
    connector.flush_layerwise_loads(["a"])
    slot = connector.seal_layerwise_batch()
    connector.activate_layerwise_consumer(slot)
    connector.start_load_kv_layerwise("b", torch.arange(8, 12), defer_launch=True)
    connector._sync_ctx.all_reduce_min.side_effect = [0, 1]
    with pytest.raises(RuntimeError, match="Another rank rejected"):
        connector.flush_layerwise_loads(["b"])
    assert connector.layer_done_counter.consumer_index == slot
    assert connector.layer_done_counter.events[slot].pending_transfers() == 1
    assert connector.layer_done_counter._open_producer == -1
    assert connector.layer_done_counter.events[1]._finished
    assert connector.kv_manager.launch.call_count == 1


@pytest.mark.parametrize("failure", ["preflight", "counter_cleanup", "cancel_timeout", "dispatch", "strict"])
def test_layerwise_admission_returns_only_proven_rollback(failure, monkeypatch):
    from concurrent.futures import Future

    connector = _batched_restore_connector(synchronized=True)
    connector.supports_bounded_layerwise_rollback = True
    connector.kv_manager.kv_task_engine = SimpleNamespace(_runtime=object())
    request_ids = ["a", "b"]
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)
    connector.start_load_kv_layerwise("b", torch.arange(8, 12), defer_launch=True)
    cancel = Future()
    if failure != "cancel_timeout":
        cancel.set_result(None)
    connector.kv_manager.cancel_async.return_value = cancel
    if failure == "dispatch":
        connector.kv_manager.launch.side_effect = RuntimeError("missing launch ACK")
    else:
        connector._sync_ctx.all_reduce_min.side_effect = [0, 0 if failure == "counter_cleanup" else 1, 1, 0 if failure == "cancel_timeout" else 1]
    if failure == "strict":
        monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "0")
    if failure == "preflight":
        assert connector.flush_layerwise_loads_for_admission(request_ids) == ("a", "b")
        assert connector._prepared_layerwise_loads == {}
        assert connector._layerwise_batch_launch_error is None
        assert connector.seal_layerwise_batch() == -1
    else:
        with pytest.raises(RuntimeError):
            connector.flush_layerwise_loads_for_admission(request_ids)
        assert set(connector._prepared_layerwise_loads) == {"a", "b"}
        if failure != "strict":
            assert connector._layerwise_batch_launch_error
    if failure != "dispatch":
        connector.kv_manager.launch.assert_not_called()
    if failure in {"preflight", "cancel_timeout"}:
        connector.kv_manager.cancel_async.assert_called_once_with([7, 8])
    else:
        connector.kv_manager.cancel_async.assert_not_called()


@pytest.mark.parametrize("admitted", [["a", "a"], [], ["b"]])
def test_invalid_admission_retains_unlaunched_receipts(admitted):
    connector = _batched_restore_connector(synchronized=True)
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)
    with pytest.raises(RuntimeError):
        connector.flush_layerwise_loads(admitted)
    connector.kv_manager.launch.assert_not_called()
    assert "a" in connector._prepared_layerwise_loads
    assert connector.layer_done_counter._open_producer == -1


@pytest.mark.parametrize("failure", ["rpc", "invalid_ack", "scatter"])
def test_unknown_launch_retains_receipts_and_blocks_cancellation_reset_seal(failure):
    connector = _batched_restore_connector(synchronized=True)
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)
    if failure == "rpc":
        connector.kv_manager.launch.side_effect = RuntimeError("lost launch reply")
    elif failure == "invalid_ack":
        connector.kv_manager.launch.return_value = []
    else:
        calls = [0]

        def failed_ack(value, **_):
            calls[0] += 1
            if calls[0] == 2:
                raise RuntimeError("lost rank ACK")
            return value

        connector._sync_ctx.scatter.side_effect = failed_ack
    with pytest.raises(RuntimeError):
        connector.flush_layerwise_loads(["a"])
    assert connector._layerwise_batch_launch_error
    assert connector._prepared_layerwise_loads["a"].producer_id == 0
    assert connector.layer_done_counter.events[0].pending_transfers() == 1
    for operation in (lambda: connector.release_pending("a"),
                      lambda: connector.cancel_prefetch("a"), connector.reset,
                      connector.seal_layerwise_batch,
                      lambda: connector.flush_layerwise_loads(["a"])):
        with pytest.raises(RuntimeError, match="unknown launch status"):
            operation()
    connector.kv_manager.cancel.assert_not_called()
    assert "a" in connector._prepared_layerwise_loads


def test_empty_batch_still_participates_in_rank_agreement():
    connector = _batched_restore_connector(synchronized=True)
    connector.flush_layerwise_loads([])
    connector._sync_ctx.scatter.assert_called_once()
    connector._sync_ctx.all_reduce_min.assert_called_once_with(1, skip_pp=True)
    connector.kv_manager.launch.assert_not_called()
    assert connector.seal_layerwise_batch() == -1


def test_follower_adopts_explicit_producer_and_confirmed_launch():
    connector = _batched_restore_connector(synchronized=True, leader=False)
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)

    def leader_manifest(value, **_):
        if "entries" in value:
            return dict(value, producer_id=1)
        return {"error": None, "task_ids": [77]}

    connector._sync_ctx.scatter.side_effect = leader_manifest
    connector.flush_layerwise_loads(["a"])
    assert connector.layer_done_counter._open_producer == 1
    assert connector.layer_done_counter.consumer_index == -1
    assert connector.seal_layerwise_batch() == 1
    connector.kv_manager.launch.assert_not_called()
    assert connector._prepared_layerwise_loads == {}


def test_deferred_mapping_capability_is_disabled_without_pp1_agreement():
    connector = _batched_restore_connector()
    connector._batch_mapping_snapshots = False
    assert connector.validates_batched_restore_destinations is False
    with pytest.raises(RuntimeError, match="require layerwise PP1"):
        connector.start_load_kv_layerwise("a", torch.arange(4), defer_launch=True)
    assert connector._pending_lookups["a"] == 7
    connector._sync_ctx.scatter.assert_not_called()


@pytest.mark.parametrize("pipelined", [False, True])
def test_default_layerwise_api_keeps_existing_launch_handoff(pipelined):
    connector = _batched_restore_connector(pipelined=pipelined)
    assert connector.start_load_kv_layerwise("a", torch.arange(4, 8)) == (4, 0)
    assert connector._prepared_layerwise_loads == {}
    if pipelined:
        connector.kv_manager.launch.assert_not_called()
        assert connector.seal_layerwise_batch() == 0
    connector.kv_manager.launch.assert_called_once()
    assert connector.kv_manager.launch.call_args.kwargs["task_ids"] == [7]


@pytest.mark.parametrize("target", ["full", "swa"])
def test_destination_digest_matches_c_physical_block_conversion(target):
    connector = _batched_restore_connector()
    connector.cache_config = SimpleNamespace(tokens_per_block=2, swa=SimpleNamespace(tokens_per_block=1))
    first = SimpleNamespace(slot_mapping=torch.tensor([4, 5, 8, 9]),
                            swa_slot_mapping=torch.tensor([100, 101, 104, 105]))
    same_blocks = SimpleNamespace(slot_mapping=first.slot_mapping.clone(),
                                  swa_slot_mapping=first.swa_slot_mapping.clone())
    slots = same_blocks.slot_mapping if target == "full" else same_blocks.swa_slot_mapping
    slots[1] += 1000
    assert connector._layerwise_destination_digest([first]) == connector._layerwise_destination_digest([same_blocks])
    slots[2] += 2
    assert connector._layerwise_destination_digest([first]) != connector._layerwise_destination_digest([same_blocks])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_batch_snapshots_wait_once_and_detach_destinations(monkeypatch):
    connector = _batched_restore_connector()
    sources = [torch.arange(4, 8, device="cuda"), torch.arange(8, 12, device="cuda")]
    for rid, source in zip(("a", "b"), sources, strict=True):
        connector.start_load_kv_layerwise(rid, source, defer_launch=True)
    stream = torch.cuda.current_stream()
    synchronize = MagicMock(side_effect=stream.synchronize)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: SimpleNamespace(synchronize=synchronize))
    connector.flush_layerwise_loads(["a", "b"])
    synchronize.assert_called_once()
    launch = connector.kv_manager.launch.call_args.kwargs
    assert launch["confirm_launch"] is True
    for source, full, swa in zip(sources, launch["slot_mappings"], launch["swa_slot_mappings"], strict=True):
        assert full.is_pinned() and swa.is_pinned()
        assert torch.equal(full, source.cpu())
        assert torch.equal(swa, source.cpu() + 100)


@pytest.mark.parametrize("ack", [[], [True], [-1], [77, 78]])
def test_follower_rejects_invalid_launch_ack_without_releasing_receipt(ack):
    connector = _batched_restore_connector(synchronized=True, leader=False)
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)
    connector._sync_ctx.scatter.side_effect = (
        lambda value, **_: dict(value, producer_id=0) if "entries" in value
        else {"error": None, "task_ids": ack}
    )
    with pytest.raises(RuntimeError, match="did not ACK one batch task"):
        connector.flush_layerwise_loads(["a"])
    assert connector._layerwise_batch_launch_error
    assert "a" in connector._prepared_layerwise_loads


@pytest.mark.parametrize("phase", ["manifest", "preflight", "rollback"])
def test_preflight_transport_failure_retains_destinations_and_blocks_release(phase):
    connector = _batched_restore_connector(synchronized=True)
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)
    if phase == "manifest":
        connector._sync_ctx.scatter.side_effect = RuntimeError("lost manifest")
    elif phase == "preflight":
        connector._sync_ctx.all_reduce_min.side_effect = RuntimeError("lost preflight")
    else:
        connector._sync_ctx.all_reduce_min.side_effect = [0, RuntimeError("lost rollback")]
    with pytest.raises(RuntimeError, match="lost"):
        connector.flush_layerwise_loads(["a"])
    assert connector._layerwise_batch_launch_error
    assert "a" in connector._prepared_layerwise_loads
    connector.kv_manager.launch.assert_not_called()
    for operation in (lambda: connector.release_pending("a"),
                      lambda: connector.cancel_prefetch("a"), connector.reset):
        with pytest.raises(RuntimeError, match="unknown launch status"):
            operation()
    connector.kv_manager.cancel.assert_not_called()


@pytest.mark.parametrize("pipelined", [False, True])
@pytest.mark.parametrize("failure", ["rpc", "ack"])
def test_legacy_layerwise_failure_retains_pending_mapping_and_blocks_reset(pipelined, failure):
    connector = _batched_restore_connector(pipelined=pipelined)
    if failure == "rpc":
        connector.kv_manager.launch.side_effect = RuntimeError("lost launch reply")
    else:
        connector.kv_manager.launch.return_value = []
    if pipelined:
        assert connector.start_load_kv_layerwise("a", torch.arange(4, 8)) == (4, 0)
        with pytest.raises(RuntimeError):
            connector.seal_layerwise_batch()
    else:
        with pytest.raises(RuntimeError):
            connector.start_load_kv_layerwise("a", torch.arange(4, 8))
    assert connector._layerwise_batch_launch_error
    assert len(connector._pending_layerwise_launch) == 1
    assert connector._pending_layerwise_launch[0].rid == "a"
    assert connector.kv_manager.launch.call_args.kwargs["confirm_launch"] is True
    for operation in (lambda: connector.release_pending("a"),
                      lambda: connector.cancel_prefetch("a"), connector.reset,
                      connector.seal_layerwise_batch):
        with pytest.raises(RuntimeError, match="unknown launch status"):
            operation()
    connector.kv_manager.cancel.assert_not_called()
    assert connector.kv_manager.launch.call_count == 1


def test_cancel_unlaunched_receipt_drops_temporary_mapping_references():
    import gc
    import weakref

    connector = _batched_restore_connector()
    source, full, swa = _cpu_receipt(torch.arange(4, 8))
    source_ref, full_ref, swa_ref = weakref.ref(source), weakref.ref(full), weakref.ref(swa)
    connector.start_load_kv_layerwise("a", source, defer_launch=True)
    del source, full, swa
    gc.collect()
    assert all(ref() is not None for ref in (source_ref, full_ref, swa_ref))
    connector.release_pending("a")
    connector.release_pending("a")
    gc.collect()
    assert all(ref() is None for ref in (source_ref, full_ref, swa_ref))
    connector.kv_manager.cancel.assert_called_once_with([7])
    assert connector._prepared_layerwise_loads == {}


def test_failed_prelaunch_cancellation_keeps_receipt_until_success():
    connector = _batched_restore_connector()
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)
    connector.kv_manager.cancel.side_effect = RuntimeError("cancel failed")
    with pytest.raises(RuntimeError, match="cancel failed"):
        connector.release_pending("a")
    assert "a" in connector._prepared_layerwise_loads
    connector.kv_manager.cancel.side_effect = None
    connector.release_pending("a")
    assert connector._prepared_layerwise_loads == {}


@pytest.mark.parametrize("status", ["cancelled", "not_found"])
def test_server_prepared_cancel_waits_for_terminal_confirmation(status):
    from flexkv.common.request import KVResponseStatus

    status = KVResponseStatus(status)
    connector = _batched_restore_connector()
    connector.kv_manager.server_client_mode = True
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=True)

    def confirmed(task_ids, *, timeout, completely):
        connector.kv_manager.cancel.assert_called_once_with([7])
        assert task_ids == [7] and timeout == 0.0 and completely
        assert "a" in connector._prepared_layerwise_loads
        return {7: SimpleNamespace(status=status)}

    connector.kv_manager.wait.side_effect = confirmed
    connector.release_pending("a")
    connector.kv_manager.wait.assert_called_once_with([7], timeout=0.0, completely=True)
    assert connector._prepared_layerwise_loads == {}
    connector.kv_manager.cancel_async.assert_not_called()


@pytest.mark.parametrize("failure", ["missing", "timeout", "success", "transport"])
def test_unconfirmed_server_prepared_cancel_retains_destination_references(failure):
    import gc
    import weakref

    connector = _batched_restore_connector()
    connector.kv_manager.server_client_mode = True
    source, full, swa = _cpu_receipt(torch.arange(4, 8))
    refs = [weakref.ref(value) for value in (source, full, swa)]
    connector.start_load_kv_layerwise("a", source, defer_launch=True)
    del source, full, swa
    if failure == "transport":
        connector.kv_manager.wait.side_effect = RuntimeError("lost cancel confirmation")
    else:
        connector.kv_manager.wait.return_value = (
            {} if failure == "missing" else {7: SimpleNamespace(status=failure)}
        )
    with pytest.raises(RuntimeError):
        connector.release_pending("a")
    gc.collect()
    assert "a" in connector._prepared_layerwise_loads
    assert all(ref() is not None for ref in refs)
    connector.kv_manager.wait.side_effect = None
    connector.kv_manager.wait.return_value = {7: SimpleNamespace(status="not_found")}
    connector.release_pending("a")
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("first_deferred", [False, True])
def test_registered_and_prepared_loads_cannot_mix_or_consume_second_lookup(first_deferred):
    connector = _batched_restore_connector()
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), defer_launch=first_deferred)
    with pytest.raises(RuntimeError, match="Cannot mix registered and deferred mappings"):
        connector.start_load_kv_layerwise("b", torch.arange(8, 12), defer_launch=not first_deferred)
    assert connector._pending_lookups["b"] == 8
    assert len(connector._prepared_layerwise_loads) == int(first_deferred)
    assert len(connector._pending_layerwise_launch) == int(not first_deferred)
    connector.kv_manager.launch.assert_not_called()


@pytest.mark.parametrize("failure_after_add", [False, True])
def test_partial_preflight_registration_rolls_back_all_added_transfers(failure_after_add):
    connector = _batched_restore_connector(synchronized=True)
    for rid, start in (("a", 4), ("b", 8)):
        connector.start_load_kv_layerwise(rid, torch.arange(start, start + 4), defer_launch=True)
    counter = connector.layer_done_counter
    original = counter.set_consumer

    def fail_second(task_id):
        if task_id == 8 and not failure_after_add:
            raise RuntimeError("registration failed")
        original(task_id)
        if task_id == 8:
            raise RuntimeError("registration failed")

    counter.set_consumer = fail_second
    with pytest.raises(RuntimeError, match="registration failed"):
        connector.flush_layerwise_loads(["a", "b"])
    assert counter._task_to_producer == {}
    assert counter._slot_task_ids == {}
    assert counter._open_producer == -1
    assert counter.events[0].pending_transfers() == 0
    assert counter.events[0].is_released()
    assert set(connector._prepared_layerwise_loads) == {"a", "b"}
    assert connector._layerwise_batch_launch_error is None
    connector.kv_manager.launch.assert_not_called()
    connector.release_pending("a")
    connector.release_pending("b")
    assert connector.kv_manager.cancel.call_count == 2


@pytest.mark.parametrize("defer_wait", [False, True])
@pytest.mark.parametrize("failure", ["rpc", "empty", "fake_batch", "bool"])
def test_nonlayerwise_launch_failure_retains_destinations_and_blocks_release(defer_wait, failure):
    import gc
    import weakref

    connector = _retrieve_connector(defer_wait)
    source, full, swa = [torch.arange(4) + offset for offset in (0, 10, 20)]
    refs = [weakref.ref(value) for value in (source, full, swa)]
    connector._restore_slot_mappings.side_effect = None
    connector._restore_slot_mappings.return_value = (full, swa)

    def launch(**kwargs):
        entry = connector._pending_retrieves[0]
        assert entry.mapping_source is source and entry.slot_mapping is full
        assert entry.swa_slot_mapping is swa and "r" not in connector._pending_lookups
        assert kwargs["as_batch"] is False and kwargs["confirm_launch"] is True
        if failure == "rpc":
            raise RuntimeError("launch reply lost after submit")
        return [] if failure == "empty" else [77] if failure == "fake_batch" else [True]

    connector.kv_manager.launch.side_effect = launch
    with pytest.raises(RuntimeError):
        connector.retrieve_kv_launch("r", source)
    connector.kv_manager.launch.reset_mock(side_effect=True)
    connector._restore_slot_mappings.reset_mock(return_value=True)
    del source, full, swa
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert not connector._pending_retrieves[0].launch_confirmed
    for operation in (lambda: connector.release_pending("r"),
                      lambda: connector.cancel_prefetch("r"), connector.reset,
                      connector.flush_pending_retrieves,
                      lambda: connector.retrieve_kv("r", torch.arange(4))):
        with pytest.raises(RuntimeError, match="unknown launch status"):
            operation()
    connector.kv_manager.launch.assert_not_called()
    connector.kv_manager.cancel.assert_not_called()
    connector.kv_manager.wait.assert_not_called()


@pytest.mark.parametrize("defer_wait", [False, True])
@pytest.mark.parametrize("failure", ["missing", "timeout", "not_found", "transport"])
def test_nonlayerwise_wait_failure_keeps_ledger_until_confirmed_retry(defer_wait, failure):
    connector = _retrieve_connector(defer_wait)
    if failure == "transport":
        connector.kv_manager.wait.side_effect = RuntimeError("wait reply lost")
    else:
        connector.kv_manager.wait.return_value = (
            {} if failure == "missing" else {7: SimpleNamespace(status=failure)}
        )
    if defer_wait:
        assert connector.retrieve_kv_launch("r", torch.arange(4))
        settle = connector.flush_pending_retrieves
    else:
        settle = lambda: connector.retrieve_kv("r", torch.arange(4))
    with pytest.raises(RuntimeError):
        settle()
    assert len(connector._pending_retrieves) == 1
    assert connector._pending_retrieves[0].launch_confirmed
    for operation in (lambda: connector.release_pending("r"),
                      lambda: connector.cancel_prefetch("r")):
        with pytest.raises(RuntimeError, match="not been completely drained"):
            operation()
    for _ in range(2):
        with pytest.raises(RuntimeError):
            connector.reset()
        assert len(connector._pending_retrieves) == 1
    connector.kv_manager.wait.side_effect = None
    connector.kv_manager.wait.return_value = {7: SimpleNamespace(status="success")}
    assert connector.flush_pending_retrieves() == 0
    assert connector._pending_retrieves == []
    assert connector.kv_manager.launch.call_count == 1
    connector.kv_manager.cancel.assert_not_called()
    assert all(call.kwargs["completely"] for call in connector.kv_manager.wait.call_args_list)


def test_nonlayerwise_partial_drain_retry_does_not_wait_reaped_completed_task():
    connector = _retrieve_connector(True)
    connector._pending_lookups["other"] = 8
    for rid in ("r", "other"):
        connector.retrieve_kv_launch(rid, torch.arange(4))
    connector.kv_manager.wait.return_value = {
        7: SimpleNamespace(status="success"), 8: SimpleNamespace(status="timeout"),
    }
    with pytest.raises(RuntimeError, match="not completely drained"):
        connector.flush_pending_retrieves()
    assert len(connector._pending_retrieves) == 2
    assert connector._pending_retrieves[0].drain_status == "success"
    connector.kv_manager.wait.return_value = {8: SimpleNamespace(status="success")}
    assert connector.flush_pending_retrieves() == 0
    assert [call.args[0] for call in connector.kv_manager.wait.call_args_list] == [[7, 8], [8]]


@pytest.mark.parametrize("phase", ["launch_scatter", "launch_reduce", "drain_scatter", "drain_reduce"])
def test_nonlayerwise_rank_ack_failure_preserves_ledger(phase):
    connector = _retrieve_connector(True)
    connector._sync_ctx.needs_sync = True
    if phase == "launch_scatter":
        connector._sync_ctx.scatter.side_effect = RuntimeError("lost rank ACK")
    elif phase == "launch_reduce":
        connector._sync_ctx.all_reduce_min.side_effect = [1, RuntimeError("lost rank ACK")]
    if phase.startswith("launch"):
        with pytest.raises(RuntimeError, match="lost rank ACK"):
            connector.retrieve_kv_launch("r", torch.arange(4))
        assert connector._retrieve_launch_error
    else:
        connector.retrieve_kv_launch("r", torch.arange(4))
        if phase == "drain_scatter":
            connector._sync_ctx.scatter.side_effect = RuntimeError("lost rank ACK")
        else:
            connector._sync_ctx.all_reduce_min.side_effect = RuntimeError("lost rank ACK")
        with pytest.raises(RuntimeError, match="lost rank ACK"):
            connector.flush_pending_retrieves()
        assert connector._pending_retrieves[0].drain_status == "success"
        connector._sync_ctx.scatter.side_effect = lambda value, **_: value
        connector._sync_ctx.all_reduce_min.side_effect = lambda value, **_: value
        assert connector.flush_pending_retrieves() == 0
        connector.kv_manager.wait.assert_called_once()
    assert connector.kv_manager.launch.call_count == 1


@pytest.mark.parametrize("status", ["success", "failed", "cancelled", "timeout"])
def test_nonlayerwise_follower_drain_verdict_matches_leader(status):
    connector = _retrieve_connector(True)
    connector._sync_ctx.is_sync_leader = False
    connector._sync_ctx.needs_sync = True

    def leader(value, **_):
        if "statuses" in value:
            return dict(value, statuses=[status])
        return dict(value, task_ids=[7])

    connector._sync_ctx.scatter.side_effect = leader
    assert connector.retrieve_kv_launch("r", torch.arange(4))
    if status == "timeout":
        with pytest.raises(RuntimeError, match="not completely drained"):
            connector.flush_pending_retrieves()
        assert len(connector._pending_retrieves) == 1
    else:
        assert connector.flush_pending_retrieves() == int(status != "success")
        assert connector._pending_retrieves == []
    connector.kv_manager.launch.assert_not_called()
    connector.kv_manager.wait.assert_not_called()


def test_nonlayerwise_reset_drains_before_mutating_any_other_state():
    connector = _retrieve_connector(True)
    connector.retrieve_kv_launch("r", torch.arange(4))
    connector._prepared_lock = MagicMock(side_effect=RuntimeError("rest of reset reached"))
    connector.kv_manager.wait.return_value = {7: SimpleNamespace(status="timeout")}
    with pytest.raises(RuntimeError, match="not completely drained"):
        connector.reset()
    connector._prepared_lock.assert_not_called()
    assert len(connector._pending_retrieves) == 1
    connector.kv_manager.wait.return_value = {7: SimpleNamespace(status="success")}
    with pytest.raises(RuntimeError, match="rest of reset reached"):
        connector.reset()
    assert connector._pending_retrieves == []
    connector._prepared_lock.assert_called_once()


@pytest.mark.parametrize("launch_error", [None, "server rejected launch"])
def test_nonlayerwise_actual_manager_client_api_ack_keeps_original_task_id(launch_error):
    import threading

    from flexkv.kvmanager import KVManager
    from flexkv.server.client import KVDPClient

    connector = _retrieve_connector(True)
    client = SimpleNamespace(
        _rpc_lock=threading.Lock(), dp_client_id=0,
        send_to_server=MagicMock(), recv_from_server=MagicMock(),
        _get_task_id=MagicMock(side_effect=AssertionError("must not create a batch task id")),
    )
    client.recv_from_server.recv_pyobj.return_value = SimpleNamespace(error_msg=launch_error)
    client.launch_tasks = lambda **kwargs: KVDPClient.launch_tasks(client, **kwargs)
    manager = SimpleNamespace(server_client_mode=True, dp_client=client)
    connector.kv_manager.launch.side_effect = lambda **kwargs: KVManager.launch(manager, **kwargs)
    if launch_error:
        with pytest.raises(RuntimeError, match="server rejected launch"):
            connector.retrieve_kv_launch("r", torch.arange(4))
        assert connector._retrieve_launch_error
        assert not connector._pending_retrieves[0].launch_confirmed
    else:
        assert connector.retrieve_kv_launch("r", torch.arange(4))
        assert connector._pending_retrieves[0].task_id == 7
        assert connector._pending_retrieves[0].launch_confirmed
        assert connector.flush_pending_retrieves() == 0
    request = client.send_to_server.send_pyobj.call_args.args[0]
    assert request.task_ids == [7] and request.batch_id == -1
    assert request.as_batch is False and request.confirm_launch is True
    client.recv_from_server.recv_pyobj.assert_called_once()
    client._get_task_id.assert_not_called()


@pytest.mark.parametrize("failure", ["local_mapping", "peer_mapping", "preflight_transport"])
def test_nonlayerwise_mapping_preflight_failure_retains_source_without_launch(failure):
    connector = _retrieve_connector(True)
    connector._sync_ctx.needs_sync = True
    source = torch.arange(4)
    if failure == "local_mapping":
        connector._restore_slot_mappings.side_effect = RuntimeError("mapping copy failed")
    elif failure == "peer_mapping":
        connector._sync_ctx.all_reduce_min.return_value = 0
        connector._sync_ctx.all_reduce_min.side_effect = None
    else:
        connector._sync_ctx.all_reduce_min.side_effect = RuntimeError("lost mapping agreement")
    with pytest.raises(RuntimeError):
        connector.retrieve_kv_launch("r", source)
    assert connector._pending_retrieves[0].mapping_source is source
    assert connector._retrieve_launch_error
    assert connector._pending_lookups == {}
    connector.kv_manager.launch.assert_not_called()
    connector._sync_ctx.scatter.assert_not_called()


def test_nonlayerwise_leader_wait_exception_still_enters_rank_agreement():
    connector = _retrieve_connector(True)
    connector._sync_ctx.needs_sync = True
    connector.retrieve_kv_launch("r", torch.arange(4))
    connector._sync_ctx.scatter.reset_mock()
    connector._sync_ctx.all_reduce_min.reset_mock()
    connector.kv_manager.wait.side_effect = RuntimeError("leader wait failed")
    with pytest.raises(RuntimeError, match="leader wait failed"):
        connector.flush_pending_retrieves()
    connector._sync_ctx.scatter.assert_called_once()
    assert connector._sync_ctx.scatter.call_args.kwargs["blocking"] is False
    connector._sync_ctx.all_reduce_min.assert_called_once_with(0, skip_pp=True)
    assert len(connector._pending_retrieves) == 1


def _mamba_layerwise_connector(*, pp=False, leader=True, pipelined=True):
    connector = _batched_restore_connector(pipelined=pipelined, synchronized=True, leader=leader)
    connector._mamba_state_groups = [{"name": "state"}]
    connector._mamba_num_gpu_slots = 16
    connector._swa_kv_pool = None
    connector._batch_mapping_snapshots = not pp
    connector.model_config = SimpleNamespace(pp_size=2 if pp else 1, nnodes=1)
    connector.flexkv_config = SimpleNamespace(server_recv_port="ipc:///unused-test-relay")
    connector.rank_info = SimpleNamespace(pp_rank=1 if pp else 0)
    connector._sync_ctx.is_pp_stage_leader = leader
    connector._sync_ctx.is_sync_leader = leader and not pp
    connector._sync_ctx.needs_sync_without_pp = True
    connector._sync_ctx.all_reduce_min.side_effect = lambda value, **_: value
    connector._launch_pp_stage_load = MagicMock(side_effect=[107, 108, 109])
    connector._wait_pp_stage_load = MagicMock(return_value={})
    connector._cancel_pp_stage_load = MagicMock()
    return connector


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("pipelined", [False, True])
def test_mamba_layerwise_passes_private_state_slots_to_shared_launch(deferred, pipelined):
    connector = _mamba_layerwise_connector(pipelined=pipelined)
    connector.start_load_kv_layerwise("a", torch.arange(4, 8), state_slot=3,
                                      defer_launch=deferred)
    if deferred:
        connector.flush_layerwise_loads(["a"])
    elif pipelined:
        connector.seal_layerwise_batch()
    launch = connector.kv_manager.launch.call_args.kwargs
    assert launch["layerwise_transfer"] and launch["as_batch"]
    assert launch["mamba_slot_mappings"][0].tolist() == [3]
    assert launch["swa_slot_mappings"] == [None]
    assert connector._launched_load_tids == [77]
    connector._launch_pp_stage_load.assert_not_called()


@pytest.mark.parametrize("state_slot", [None, -1, 16, True, 1.5])
def test_mamba_layerwise_rejects_invalid_private_state_slot_before_launch(state_slot):
    connector = _mamba_layerwise_connector()
    assert connector.start_load_kv_layerwise("a", torch.arange(4), state_slot=state_slot) == (0, -1)
    connector.kv_manager.launch.assert_not_called()
    assert connector._pending_layerwise_launch == []
    assert connector.layer_done_counter._open_producer == -1


def test_mamba_deferred_destination_digest_includes_state_slot():
    connector = _mamba_layerwise_connector()
    connector.start_load_kv_layerwise("a", torch.arange(4), state_slot=2, defer_launch=True)
    member = connector._prepared_layerwise_loads["a"]
    connector._snapshot_layerwise_mappings([member])
    before = connector._layerwise_destination_digest([member])
    member.mamba_slot_mapping = connector._mamba_slot_mapping(3)
    assert connector._layerwise_destination_digest([member]) != before


def test_mamba_layerwise_tp_slot_mismatch_rolls_back_and_cancels_local_stage():
    connector = _mamba_layerwise_connector(pp=True, leader=True)
    connector._sync_ctx.scatter.side_effect = lambda value, **_: dict(value, state_slot=4)
    assert connector.start_load_kv_layerwise("a", torch.arange(4), state_slot=3) == (0, -1)
    connector._launch_pp_stage_load.assert_not_called()
    connector._cancel_pp_stage_load.assert_called_once_with(7, reason="layerwise_preflight")
    connector.kv_manager.cancel.assert_not_called()
    assert connector.layer_done_counter._open_producer == -1


def test_pp_mamba_layerwise_uses_stage_local_counter_ack_and_child_drain():
    connector = _mamba_layerwise_connector(pp=True)
    # PP1 owns a counter and sends GETs even though the global manager lives on PP0.
    connector.kv_manager = None
    for rid, state_slot in (("a", 3), ("b", 4)):
        assert connector.start_load_kv_layerwise(rid, torch.arange(4), state_slot=state_slot) == (4, 0)
    assert connector.seal_layerwise_batch() == 0
    assert connector.layer_done_counter.events[0].pending_transfers() == 2
    assert [call.args[0] for call in connector._launch_pp_stage_load.call_args_list] == [7, 8]
    assert [call.args[2].tolist() for call in connector._launch_pp_stage_load.call_args_list] == [[3], [4]]
    for call in connector._launch_pp_stage_load.call_args_list:
        assert call.kwargs == {"layerwise_transfer": True, "counter_id": 0}
    for call in connector._sync_ctx.scatter.call_args_list:
        assert call.kwargs["skip_pp"] is True
    for call in connector._sync_ctx.all_reduce_min.call_args_list:
        assert call.kwargs["skip_pp"] is True
    assert connector._launched_load_tids == [107, 108]
    connector.drain_launched_loads()
    connector._wait_pp_stage_load.assert_called_once_with([107, 108], timeout=0.0)
    assert connector._launched_load_tids == [107, 108]


def test_pp_ring_layerwise_get_retains_tail_pages_until_sealed_rpc():
    from flexkv.server.request import LaunchPPStageLoadRequest

    connector = _mamba_layerwise_connector(pp=True)
    connector.model_config = SimpleNamespace(pp_size=4, nnodes=1, cp_size=2)
    connector.rank_info.pp_rank = 3
    connector.cache_config.mamba = SimpleNamespace(enabled=True, draft_ring=True)
    connector.page_size = 2
    connector._mamba_draft_tail_pages = 2
    connector._mamba_num_gpu_slots = 16
    del connector._launch_pp_stage_load  # Exercise serialization through the real relay API.
    push = MagicMock()
    connector._get_pp_stage_rpc_sockets = lambda: (push, MagicMock(), "ipc:///reply")
    connector._recv_pp_stage_reply = lambda *_: SimpleNamespace(task_id=107, error_msg=None)
    slots = torch.tensor([8, 9])
    pages = np.array([39, 32], dtype=np.int64)

    assert connector.start_load_kv_layerwise(
        "a", slots, state_slot=3, mamba_draft_gpu_blocks=pages,
    ) == (2, 0)
    push.send_pyobj.assert_not_called()
    pages[:] = [91, 92]
    assert connector.seal_layerwise_batch() == 0

    request = push.send_pyobj.call_args.args[0]
    assert isinstance(request, LaunchPPStageLoadRequest)
    assert (request.task_id, request.pp_rank, request.counter_id) == (7, 3, 0)
    assert request.layerwise_transfer
    assert request.slot_mapping.tolist() == [8, 9]
    assert request.mamba_slot_mapping.tolist() == [3]
    assert request.mamba_draft_gpu_blocks.tolist() == [39, 32]
    assert connector._launched_load_tids == [107]


def test_pp_mamba_layerwise_follower_registers_local_manifest_without_global_launch():
    connector = _mamba_layerwise_connector(pp=True, leader=False)
    connector.kv_manager = None

    def stage_reply(value, **kwargs):
        assert kwargs["skip_pp"] is True
        if kwargs["channel"] == FlexKVScatterChannel.LAYERWISE_MANIFEST:
            return dict(value, producer_id=1, expected_signal_count=1)
        return dict(value, task_ids=[107])

    connector._sync_ctx.scatter.side_effect = stage_reply
    assert connector.start_load_kv_layerwise("a", torch.arange(4), state_slot=3) == (4, 1)
    assert connector.seal_layerwise_batch() == 1
    assert connector.layer_done_counter.events[1].pending_transfers() == 1
    assert connector._pending_layerwise_launch == []
    assert connector._launched_load_tids == []
    connector._launch_pp_stage_load.assert_not_called()


def test_pp_mamba_layerwise_partial_launch_failure_retains_acknowledged_child():
    connector = _mamba_layerwise_connector(pp=True)
    connector._launch_pp_stage_load.side_effect = [107, RuntimeError("second child rejected")]
    for rid, state_slot in (("a", 3), ("b", 4)):
        connector.start_load_kv_layerwise(rid, torch.arange(4), state_slot=state_slot)
    with pytest.raises(RuntimeError, match="second child rejected"):
        connector.seal_layerwise_batch()
    assert connector._launched_load_tids == [107]
    assert len(connector._pending_layerwise_launch) == 2
    assert connector._layerwise_batch_launch_error
    assert connector._sync_ctx.scatter.call_args.kwargs["skip_pp"] is True
    with pytest.raises(RuntimeError, match="unknown launch status"):
        connector.seal_layerwise_batch()


@pytest.mark.parametrize("layerwise", [False, True])
def test_pp_stage_load_rpc_preserves_defaults_and_relays_layerwise_counter(layerwise):
    from flexkv.server.request import LaunchPPStageLoadRequest

    connector = _mamba_layerwise_connector(pp=True)
    push, pull = MagicMock(), MagicMock()
    connector._get_pp_stage_rpc_sockets = MagicMock(return_value=(push, pull, "ipc:///reply"))
    connector._recv_pp_stage_reply = MagicMock(return_value=SimpleNamespace(task_id=107, error_msg=None))
    options = {"layerwise_transfer": True, "counter_id": 2} if layerwise else {}
    assert FlexKVConnector._launch_pp_stage_load(
        connector, 7, torch.arange(4), connector._mamba_slot_mapping(3), **options
    ) == 107
    request = push.send_pyobj.call_args.args[0]
    assert isinstance(request, LaunchPPStageLoadRequest)
    assert request.layerwise_transfer is layerwise
    assert request.counter_id == (2 if layerwise else 0)
    assert request.mamba_slot_mapping.tolist() == [3]


def test_mamba_layerwise_lease_wait_reuses_swept_shared_batch_completion():
    connector = _mamba_layerwise_connector()
    for rid, slot in (("a", 3), ("b", 4)):
        connector.start_load_kv_layerwise(rid, torch.arange(4), state_slot=slot, defer_launch=True)
    connector.flush_layerwise_loads(["a", "b"])
    connector.kv_manager.wait.return_value = {77: SimpleNamespace(status="success")}
    connector.drain_launched_loads()
    assert connector._launched_load_tids == []
    assert connector._layerwise_load_status == {77: "success"}
    connector.kv_manager.wait.reset_mock()
    connector.wait_layerwise_load("a")
    assert connector._layerwise_load_tasks == {"b": 77}
    assert connector._layerwise_load_status == {77: "success"}
    connector.wait_layerwise_load("b")
    assert connector._layerwise_load_tasks == connector._layerwise_load_status == {}
    connector.kv_manager.wait.assert_not_called()


def test_pp_mamba_layerwise_lease_wait_only_waits_its_child():
    connector = _mamba_layerwise_connector(pp=True)
    connector.kv_manager = None
    connector.start_load_kv_layerwise("a", torch.arange(4), state_slot=3)
    connector.seal_layerwise_batch()
    connector._wait_pp_stage_load.return_value = {107: SimpleNamespace(status="success")}
    connector.wait_layerwise_load("a")
    connector._wait_pp_stage_load.assert_called_once_with([107], timeout=30.0)
    assert connector._launched_load_tids == []
    assert connector._layerwise_load_tasks == {}
    assert connector._sync_ctx.scatter.call_args.kwargs["skip_pp"] is True


@pytest.mark.parametrize("status", ["failed", "cancelled", "not_found"])
def test_mamba_layerwise_lease_failure_remains_cached_and_cannot_release(status):
    connector = _mamba_layerwise_connector(pp=True)
    connector.start_load_kv_layerwise("a", torch.arange(4), state_slot=3)
    connector.seal_layerwise_batch()
    connector._wait_pp_stage_load.return_value = {107: SimpleNamespace(status=status)}
    for _ in range(2):
        with pytest.raises(RuntimeError, match="not successfully drained"):
            connector.wait_layerwise_load("a")
    connector._wait_pp_stage_load.assert_called_once()
    assert connector._layerwise_load_tasks == {"a": 107}
    assert connector._layerwise_load_status == {107: status}
    assert connector._launched_load_tids == []
