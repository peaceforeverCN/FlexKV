"""TDD tests for per-PP-stage independent FULL/KDA slot mappings & async scheduling.

Covers three requirements:
1. Diverged slots across PP stages:
   - Store: PP0 uses KDA slot 7 + FULL pages [1, 2]; PP1 uses KDA slot 12 + FULL pages [5, 6].
     PP1's slot 7 and FULL pages [1, 2] hold distinct sentinel bytes to detect misread/miswrite.
   - Load:  PP0 uses KDA slot 20 + FULL pages [3, 4]; PP1 uses KDA slot 31 + FULL pages [8, 9].
   - Verify PP1 slot 31 recovers exact temporal+conv from PP1 slot 12 (and FULL [8,9] from [5,6]),
     while PP1 slot 7, slot 20, and all other slots/pages are untouched.
2. Non-blocking async PP reporting:
   - PP1 reports 1 microbatch later than PP0; PP0 can immediately issue microbatch 2 without blocking.
3. Consistent rollback on stage allocation failure:
   - PP1 fails allocation on a 4-stage load; all 4 stages observe abort/rollback with 0 DMA launched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pytest
import torch

from flexkv.common.config import (
    CacheConfig,
    LayerGroupSpec,
    ModelConfig,
    configure_mamba_pool,
)
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import (
    PoolId,
    TransferOp,
    TransferOpGraph,
    TransferType,
    WorkerKey,
)
from flexkv.transfer.template import compile_stage_host_regions
from flexkv.transfer.transfer_engine import TransferEngine


class _RecordingWorker:
    """In-memory worker simulating GPU<->CPU DMA using real compiled host regions."""

    def __init__(
        self,
        pp_rank: int,
        full_gpu: torch.Tensor,
        mamba_conv_gpu: torch.Tensor,
        mamba_temporal_gpu: torch.Tensor,
        full_cpu: torch.Tensor,
        mamba_cpu: torch.Tensor,
        full_regions,
        mamba_regions,
    ):
        self.pp_rank = pp_rank
        self.full_gpu = full_gpu  # [num_pages, full_page_bytes] uint8
        self.mamba_conv_gpu = mamba_conv_gpu  # [num_slots, conv_bytes] uint8
        self.mamba_temporal_gpu = mamba_temporal_gpu  # [num_slots, temp_bytes] uint8
        self.full_cpu = full_cpu  # [num_cpu_blocks, total_full_block_bytes] uint8
        self.mamba_cpu = mamba_cpu  # [num_cpu_slots, total_mamba_snapshot_bytes] uint8
        self.full_regions = full_regions
        self.mamba_regions = mamba_regions
        self.ops: List[TransferOp] = []

    def submit_transfer(self, op: TransferOp) -> None:
        self.ops.append(op)
        if op.pool_id == PoolId.MAMBA:
            conv_reg, temp_reg = self.mamba_regions
            conv_span = conv_reg.chunk_bytes * conv_reg.num_layers
            temp_span = temp_reg.chunk_bytes * temp_reg.num_layers
            if op.transfer_type == TransferType.D2H:
                for src, dst in zip(op.src_block_ids, op.dst_block_ids):
                    self.mamba_cpu[dst, conv_reg.base_offset:conv_reg.base_offset + conv_span] = (
                        self.mamba_conv_gpu[src]
                    )
                    self.mamba_cpu[dst, temp_reg.base_offset:temp_reg.base_offset + temp_span] = (
                        self.mamba_temporal_gpu[src]
                    )
            elif op.transfer_type == TransferType.H2D:
                for src, dst in zip(op.src_block_ids, op.dst_block_ids):
                    self.mamba_conv_gpu[dst] = (
                        self.mamba_cpu[src, conv_reg.base_offset:conv_reg.base_offset + conv_span]
                    )
                    self.mamba_temporal_gpu[dst] = (
                        self.mamba_cpu[src, temp_reg.base_offset:temp_reg.base_offset + temp_span]
                    )
        elif op.pool_id == PoolId.FULL_KV:
            reg = self.full_regions[0]
            span = reg.chunk_bytes * reg.num_layers
            if op.transfer_type == TransferType.D2H:
                for src, dst in zip(op.src_block_ids, op.dst_block_ids):
                    self.full_cpu[dst, reg.base_offset:reg.base_offset + span] = self.full_gpu[src]
            elif op.transfer_type == TransferType.H2D:
                for src, dst in zip(op.src_block_ids, op.dst_block_ids):
                    self.full_gpu[dst] = self.full_cpu[src, reg.base_offset:reg.base_offset + span]


def _make_pp2_engine_and_workers():
    """Build a minimal PP2 TransferEngine with real host region partitioning."""
    full_s0 = [LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=16, layer_indices=[0, 2], dtype=torch.uint8)]
    full_s1 = [LayerGroupSpec(num_layers=3, num_kv_heads=1, head_size=16, layer_indices=[0, 1, 3], dtype=torch.uint8)]
    mamba_s0 = [
        LayerGroupSpec(num_layers=3, num_kv_heads=1, head_size=8, layer_indices=[1, 3, 4], dtype=torch.bfloat16),
        LayerGroupSpec(num_layers=3, num_kv_heads=1, head_size=16, layer_indices=[1, 3, 4], dtype=torch.float32),
    ]
    mamba_s1 = [
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=8, layer_indices=[2, 4], dtype=torch.bfloat16),
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=16, layer_indices=[2, 4], dtype=torch.float32),
    ]
    model_cfg = ModelConfig(
        num_layers=10, num_kv_heads=1, head_size=16, kv_dim=1, dtype=torch.uint8,
        tp_size=1, pp_size=2, dp_size=1, nnodes=1,
        layer_groups=full_s0 + full_s1,
        pp_stage_group_counts=(1, 1),
        pp_stage_num_layers=(5, 5),
    )
    cache_cfg = CacheConfig(
        enable_cpu=True, tokens_per_block=64, num_cpu_blocks=16,
        _user_cpu_cache_gb=1.0, cpu_mamba_cache_ratio=0.1,
    )
    configure_mamba_pool(
        model_cfg, cache_cfg, mamba_s0 + mamba_s1,
        pp_stage_group_counts=(2, 2),
    )
    cache_cfg.mamba.num_cpu_slots = 8
    mcfg = cache_cfg.mamba

    full_block_bytes = sum(g.num_layers * g.head_size * 64 for g in model_cfg.layer_groups)
    full_cpu_layout = KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST, num_layer=1, num_block=16,
        tokens_per_block=1, num_head=1, head_size=full_block_bytes, kv_dim=1, num_kv_heads=1,
    )
    mamba_cpu_layout = KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST, num_layer=1, num_block=8,
        tokens_per_block=1, num_head=1, head_size=mcfg.snapshot_bytes, kv_dim=1, num_kv_heads=1,
    )

    full_cpu = torch.zeros((16, full_block_bytes), dtype=torch.uint8)
    mamba_cpu = torch.zeros((8, mcfg.snapshot_bytes), dtype=torch.uint8)

    workers = {}
    for pp_rank, (n_full, n_mamba) in enumerate([(2, 3), (3, 2)]):
        f_reg = compile_stage_host_regions(
            model_cfg.layer_groups, model_cfg.pp_stage_group_slice(pp_rank),
            full_cpu_layout, 1, torch.uint8,
        )
        m_reg = compile_stage_host_regions(
            mcfg.layer_groups, mcfg.pp_stage_group_slice(pp_rank),
            mamba_cpu_layout, 1, torch.uint8, allow_empty=True,
        )
        conv_bytes = m_reg[0].chunk_bytes * m_reg[0].num_layers
        temp_bytes = m_reg[1].chunk_bytes * m_reg[1].num_layers
        full_bytes = f_reg[0].chunk_bytes * f_reg[0].num_layers
        workers[pp_rank] = _RecordingWorker(
            pp_rank=pp_rank,
            full_gpu=torch.full((16, full_bytes), 0xA0 + pp_rank, dtype=torch.uint8),
            mamba_conv_gpu=torch.full((40, conv_bytes), 0xB0 + pp_rank, dtype=torch.uint8),
            mamba_temporal_gpu=torch.full((40, temp_bytes), 0xC0 + pp_rank, dtype=torch.uint8),
            full_cpu=full_cpu,
            mamba_cpu=mamba_cpu,
            full_regions=f_reg,
            mamba_regions=m_reg,
        )

    engine = TransferEngine.__new__(TransferEngine)
    engine.pin_buffer = None
    engine._child_id_to_child = {}
    engine._child_to_parent_op_id = {}
    engine.op_id_to_nvtx_range = {}
    import itertools
    engine._replica_op_id_counter = itertools.count(-1, -1)
    wk0 = WorkerKey(dp_client_id=0, pp_rank=0)
    wk1 = WorkerKey(dp_client_id=0, pp_rank=1)
    wmap = {wk0: workers[0], wk1: workers[1]}
    engine._worker_map = {TransferType.D2H: wmap, TransferType.H2D: wmap}
    engine._swa_worker_map = {}
    engine._mamba_worker_map = {TransferType.D2H: wmap, TransferType.H2D: wmap}
    engine._pool_workers = {
        PoolId.FULL_KV: engine._worker_map,
        PoolId.MAMBA: engine._mamba_worker_map,
    }
    return engine, workers


def test_pp2_diverged_slots_store_and_load_exact_data_and_no_misread_miswrite(monkeypatch):
    """Store PP0(kda=7, full=[1,2]) / PP1(kda=12, full=[5,6]); Load PP0(20,[3,4]) / PP1(31,[8,9])."""
    import flexkv.transfer.transfer_engine as te_mod
    monkeypatch.setattr(te_mod, "register_op_to_buffer", lambda op, buf: None)

    engine, workers = _make_pp2_engine_and_workers()
    w0, w1 = workers[0], workers[1]

    # Distinct ground-truth payloads for Store
    pp0_full_gt = torch.arange(w0.full_gpu.shape[1], dtype=torch.int64).remainder(251).to(torch.uint8)
    pp0_full_gt_b = (pp0_full_gt + 17).remainder(251).to(torch.uint8)
    w0.full_gpu[1] = pp0_full_gt
    w0.full_gpu[2] = pp0_full_gt_b
    pp0_conv_gt = torch.full((w0.mamba_conv_gpu.shape[1],), 0x11, dtype=torch.uint8)
    pp0_temp_gt = torch.full((w0.mamba_temporal_gpu.shape[1],), 0x22, dtype=torch.uint8)
    w0.mamba_conv_gpu[7] = pp0_conv_gt
    w0.mamba_temporal_gpu[7] = pp0_temp_gt

    pp1_full_gt = torch.arange(w1.full_gpu.shape[1], dtype=torch.int64).remainder(239).to(torch.uint8)
    pp1_full_gt_b = (pp1_full_gt + 29).remainder(239).to(torch.uint8)
    w1.full_gpu[5] = pp1_full_gt
    w1.full_gpu[6] = pp1_full_gt_b
    pp1_conv_gt = torch.full((w1.mamba_conv_gpu.shape[1],), 0x55, dtype=torch.uint8)
    pp1_temp_gt = torch.full((w1.mamba_temporal_gpu.shape[1],), 0x66, dtype=torch.uint8)
    w1.mamba_conv_gpu[12] = pp1_conv_gt
    w1.mamba_temporal_gpu[12] = pp1_temp_gt

    # Poisoned sentinels at PP1's slot 7 & FULL [1, 2] (PP0's slot IDs!) to catch any misread/miswrite
    w1.mamba_conv_gpu[7] = 0xEE
    w1.mamba_temporal_gpu[7] = 0xDD
    w1.full_gpu[1] = 0xCC
    w1.full_gpu[2] = 0xCB
    w1_conv_before = w1.mamba_conv_gpu.clone()
    w1_temp_before = w1.mamba_temporal_gpu.clone()
    w1_full_before = w1.full_gpu.clone()

    # --- 1. STORE (D2H) with diverged per-PP GPU slots ---
    store_graph = TransferOpGraph.create_empty_graph()
    full_d2h = TransferOp(
        graph_id=store_graph.graph_id, transfer_type=TransferType.D2H,
        src_block_ids=np.array([-1, -1], dtype=np.int64),
        dst_block_ids=np.array([2, 3], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
    )
    mamba_d2h = TransferOp(
        graph_id=store_graph.graph_id, transfer_type=TransferType.D2H,
        src_block_ids=np.array([-1], dtype=np.int64),
        dst_block_ids=np.array([4], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA,
    )
    store_graph.add_transfer_op(full_d2h)
    store_graph.add_transfer_op(mamba_d2h)
    store_graph.set_gpu_blocks(
        np.array([1, 2], dtype=np.int64),
        mamba_gpu_slots=np.array([7], dtype=np.int64),
        pp_gpu_blocks={
            0: np.array([1, 2], dtype=np.int64),
            1: np.array([5, 6], dtype=np.int64),
        },
        pp_mamba_gpu_slots={
            0: np.array([7], dtype=np.int64),
            1: np.array([12], dtype=np.int64),
        },
    )
    engine._assign_op_to_worker(full_d2h)
    engine._assign_op_to_worker(mamba_d2h)

    # --- 2. LOAD (H2D) into new diverged slots: PP0(20, [3,4]), PP1(31, [8,9]) ---
    load_graph = TransferOpGraph.create_empty_graph()
    full_h2d = TransferOp(
        graph_id=load_graph.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([2, 3], dtype=np.int64),
        dst_block_ids=np.array([-1, -1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
    )
    mamba_h2d = TransferOp(
        graph_id=load_graph.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([4], dtype=np.int64),
        dst_block_ids=np.array([-1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA,
    )
    load_graph.add_transfer_op(full_h2d)
    load_graph.add_transfer_op(mamba_h2d)
    load_graph.set_gpu_blocks(
        np.array([3, 4], dtype=np.int64),
        mamba_gpu_slots=np.array([20], dtype=np.int64),
        pp_gpu_blocks={
            0: np.array([3, 4], dtype=np.int64),
            1: np.array([8, 9], dtype=np.int64),
        },
        pp_mamba_gpu_slots={
            0: np.array([20], dtype=np.int64),
            1: np.array([31], dtype=np.int64),
        },
    )
    engine._assign_op_to_worker(full_h2d)
    engine._assign_op_to_worker(mamba_h2d)

    # --- 3. Verify PP1 slot 31 recovered exact conv+temporal from PP1 slot 12 ---
    assert torch.equal(w1.mamba_conv_gpu[31], pp1_conv_gt)
    assert torch.equal(w1.mamba_temporal_gpu[31], pp1_temp_gt)
    assert torch.equal(w1.full_gpu[8], pp1_full_gt)
    assert torch.equal(w1.full_gpu[9], pp1_full_gt_b)

    # Verify PP0 slot 20 & FULL [3, 4] recovered exact PP0 data
    assert torch.equal(w0.mamba_conv_gpu[20], pp0_conv_gt)
    assert torch.equal(w0.mamba_temporal_gpu[20], pp0_temp_gt)
    assert torch.equal(w0.full_gpu[3], pp0_full_gt)
    assert torch.equal(w0.full_gpu[4], pp0_full_gt_b)

    # Verify ZERO miswrite on PP1's other slots (especially 7 and 20!) and pages (especially 1, 2, 3, 4!)
    for slot in range(40):
        if slot != 31:
            assert torch.equal(w1.mamba_conv_gpu[slot], w1_conv_before[slot]), f"PP1 conv slot {slot} corrupted"
            assert torch.equal(w1.mamba_temporal_gpu[slot], w1_temp_before[slot]), f"PP1 temp slot {slot} corrupted"
    for page in range(16):
        if page not in (8, 9):
            assert torch.equal(w1.full_gpu[page], w1_full_before[page]), f"PP1 full page {page} corrupted"


def test_legacy_shared_mapping_would_corrupt_pp1_when_slots_diverge(monkeypatch):
    """Sanity proof: omitting pp_gpu_blocks/pp_mamba_gpu_slots causes PP1 to read slot 7 and write slot 20."""
    import flexkv.transfer.transfer_engine as te_mod
    monkeypatch.setattr(te_mod, "register_op_to_buffer", lambda op, buf: None)

    engine, workers = _make_pp2_engine_and_workers()
    w1 = workers[1]
    w1.mamba_conv_gpu[12] = 0x55
    w1.mamba_conv_gpu[7] = 0xEE  # poison at PP0's slot ID

    g_store = TransferOpGraph.create_empty_graph()
    m_d2h = TransferOp(
        graph_id=g_store.graph_id, transfer_type=TransferType.D2H,
        src_block_ids=np.array([-1], dtype=np.int64),
        dst_block_ids=np.array([4], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA,
    )
    g_store.add_transfer_op(m_d2h)
    g_store.set_gpu_blocks(np.array([], dtype=np.int64), mamba_gpu_slots=np.array([7], dtype=np.int64))
    engine._assign_op_to_worker(m_d2h)

    g_load = TransferOpGraph.create_empty_graph()
    m_h2d = TransferOp(
        graph_id=g_load.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([4], dtype=np.int64),
        dst_block_ids=np.array([-1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA,
    )
    g_load.add_transfer_op(m_h2d)
    g_load.set_gpu_blocks(np.array([], dtype=np.int64), mamba_gpu_slots=np.array([20], dtype=np.int64))
    engine._assign_op_to_worker(m_h2d)

    # Without per-PP mappings, PP1 mistakenly read poison 0xEE from slot 7 and wrote it into slot 20!
    assert torch.all(w1.mamba_conv_gpu[20] == 0xEE)
    assert not torch.all(w1.mamba_conv_gpu[31] == 0x55)


def test_pp_async_stage_coordinator_late_pp1_does_not_block_pp0():
    """PP1 reporting 1 microbatch later must not block PP0 from submitting microbatch 2."""
    from flexkv.kvtask import PPStageMappingCoordinator

    launched = []
    aborted = []
    coord = PPStageMappingCoordinator(
        pp_size=2,
        on_ready=lambda tid, full_map, mamba_map: launched.append((tid, full_map, mamba_map)),
        on_abort=lambda tid, reason: aborted.append((tid, reason)),
    )

    # Microbatch 1: PP0 reports first -> returns immediately as pending (non-blocking)
    st1_p0 = coord.report(
        task_id=101, pp_rank=0,
        slot_mapping=np.array([1, 2], dtype=np.int64),
        mamba_slot_mapping=np.array([7], dtype=np.int64),
    )
    assert st1_p0 == "pending"
    assert launched == []

    # Microbatch 2: PP0 advances immediately without waiting for PP1 on task 101!
    st2_p0 = coord.report(
        task_id=102, pp_rank=0,
        slot_mapping=np.array([3, 4], dtype=np.int64),
        mamba_slot_mapping=np.array([20], dtype=np.int64),
    )
    assert st2_p0 == "pending"
    assert launched == []

    # One microbatch later: PP1 reports for task 101 -> launches with per-stage mappings
    st1_p1 = coord.report(
        task_id=101, pp_rank=1,
        slot_mapping=np.array([5, 6], dtype=np.int64),
        mamba_slot_mapping=np.array([12], dtype=np.int64),
    )
    assert st1_p1 == "launched"
    assert len(launched) == 1
    tid, fmap, mmap = launched[0]
    assert tid == 101
    assert np.array_equal(fmap[0], [1, 2]) and np.array_equal(fmap[1], [5, 6])
    assert np.array_equal(mmap[0], [7]) and np.array_equal(mmap[1], [12])

    # PP1 reports for task 102 -> launches task 102
    st2_p1 = coord.report(
        task_id=102, pp_rank=1,
        slot_mapping=np.array([8, 9], dtype=np.int64),
        mamba_slot_mapping=np.array([31], dtype=np.int64),
    )
    assert st2_p1 == "launched"
    assert len(launched) == 2
    assert aborted == []


def test_pp4_stage_allocation_failure_rolls_back_all_four_stages():
    """When PP1 fails allocation, all 4 stages consistently observe abort and 0 DMA launches."""
    from flexkv.kvtask import PPStageMappingCoordinator

    launched = []
    aborted = []
    coord = PPStageMappingCoordinator(
        pp_size=4,
        on_ready=lambda tid, full_map, mamba_map: launched.append((tid, full_map, mamba_map)),
        on_abort=lambda tid, reason: aborted.append((tid, reason)),
    )

    # PP0 succeeds locally and reports
    assert coord.report(
        task_id=201, pp_rank=0,
        slot_mapping=np.array([0], dtype=np.int64),
        mamba_slot_mapping=np.array([5], dtype=np.int64),
    ) == "pending"

    # PP1 fails allocation -> immediately aborts the task once
    assert coord.report(
        task_id=201, pp_rank=1, failed=True, error="PP1 OOM allocating KDA slot"
    ) == "aborted"
    assert launched == []
    assert len(aborted) == 1
    assert aborted[0][0] == 201 and "PP1 OOM" in aborted[0][1]

    # PP2 and PP3 arrive later -> both immediately see "aborted", on_abort not double-fired
    assert coord.report(
        task_id=201, pp_rank=2,
        slot_mapping=np.array([1], dtype=np.int64),
        mamba_slot_mapping=np.array([6], dtype=np.int64),
    ) == "aborted"
    assert coord.report(
        task_id=201, pp_rank=3,
        slot_mapping=np.array([2], dtype=np.int64),
        mamba_slot_mapping=np.array([7], dtype=np.int64),
    ) == "aborted"
    assert len(aborted) == 1
    assert launched == []

    # PP0 polling status also sees "aborted" with the failure reason so all 4 stages roll back
    status, reason = coord.status(201)
    assert status == "aborted"
    assert "PP1 OOM" in reason


def test_pp_on_demand_stage_load_dispatches_only_target_pp_rank(monkeypatch):
    """PP0 completes H2D to slot 20 BEFORE PP1 allocates slot 31; GPU1[7] and GPU1[20] are never touched."""
    import flexkv.transfer.transfer_engine as te_mod
    monkeypatch.setattr(te_mod, "register_op_to_buffer", lambda op, buf: None)

    engine, workers = _make_pp2_engine_and_workers()
    w0, w1 = workers[0], workers[1]

    # Store diverged: PP0(kda=7, full=[1,2]), PP1(kda=12, full=[5,6]); poison PP1 slot 7 & 20
    w0.mamba_conv_gpu[7] = 0x11
    w0.mamba_temporal_gpu[7] = 0x22
    w1.mamba_conv_gpu[12] = 0x55
    w1.mamba_temporal_gpu[12] = 0x66
    w1.mamba_conv_gpu[7] = 0xEE
    w1.mamba_temporal_gpu[7] = 0xDD
    w1.mamba_conv_gpu[20] = 0x99
    w1.mamba_temporal_gpu[20] = 0x88
    w1_conv_before = w1.mamba_conv_gpu.clone()
    w1_temp_before = w1.mamba_temporal_gpu.clone()

    g_store = TransferOpGraph.create_empty_graph()
    m_d2h = TransferOp(
        graph_id=g_store.graph_id, transfer_type=TransferType.D2H,
        src_block_ids=np.array([-1], dtype=np.int64),
        dst_block_ids=np.array([4], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA,
    )
    g_store.add_transfer_op(m_d2h)
    g_store.set_gpu_blocks(
        np.array([], dtype=np.int64),
        mamba_gpu_slots=np.array([7], dtype=np.int64),
        pp_mamba_gpu_slots={0: np.array([7], dtype=np.int64), 1: np.array([12], dtype=np.int64)},
    )
    engine._assign_op_to_worker(m_d2h)
    w0.ops.clear()
    w1.ops.clear()

    # Step 1: PP0 launches on-demand H2D (target_pp_rank=0) -> dst slot 20
    g_load0 = TransferOpGraph.create_empty_graph()
    m_h2d_0 = TransferOp(
        graph_id=g_load0.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([4], dtype=np.int64),
        dst_block_ids=np.array([-1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA, target_pp_rank=0,
    )
    g_load0.add_transfer_op(m_h2d_0)
    g_load0.set_gpu_blocks(np.array([], dtype=np.int64), mamba_gpu_slots=np.array([20], dtype=np.int64))
    engine._assign_op_to_worker(m_h2d_0)

    # PP0 recovered slot 20, while PP1 received ZERO H2D ops and GPU1 is 100% untouched!
    assert len(w0.ops) == 1 and len(w1.ops) == 0
    assert torch.all(w0.mamba_conv_gpu[20] == 0x11)
    assert torch.all(w0.mamba_temporal_gpu[20] == 0x22)
    assert torch.equal(w1.mamba_conv_gpu, w1_conv_before)
    assert torch.equal(w1.mamba_temporal_gpu, w1_temp_before)

    # Step 2: Later, PP1 allocates slot 31 and launches on-demand H2D (target_pp_rank=1)
    g_load1 = TransferOpGraph.create_empty_graph()
    m_h2d_1 = TransferOp(
        graph_id=g_load1.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([4], dtype=np.int64),
        dst_block_ids=np.array([-1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA, target_pp_rank=1,
    )
    g_load1.add_transfer_op(m_h2d_1)
    g_load1.set_gpu_blocks(np.array([], dtype=np.int64), mamba_gpu_slots=np.array([31], dtype=np.int64))
    engine._assign_op_to_worker(m_h2d_1)

    assert len(w1.ops) == 1
    assert torch.all(w1.mamba_conv_gpu[31] == 0x55)
    assert torch.all(w1.mamba_temporal_gpu[31] == 0x66)
    for slot in range(40):
        if slot != 31:
            assert torch.equal(w1.mamba_conv_gpu[slot], w1_conv_before[slot])
            assert torch.equal(w1.mamba_temporal_gpu[slot], w1_temp_before[slot])


def test_cancel_pp_stage_load_releases_parent_cpu_pin_and_blocks_later_stages():
    """When PP1 cancels/fails, PP2 launch sees abort and parent CPU pin releases once all 4 stages settle."""
    import itertools
    from types import SimpleNamespace
    from flexkv.common.request import PPStageLoadNotSubmitted
    from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine._runtime = None
    engine.model_config = SimpleNamespace(pp_size=4)
    engine.cache_config = SimpleNamespace(tokens_per_block=64)
    engine.cache_engine = SimpleNamespace(
        slot_mapping_to_block_ids=lambda sm, tpb: np.asarray(sm, dtype=np.int64) // tpb
    )
    engine.tasks = {}
    engine.graph_to_task = {}
    engine.transfer_handles = [SimpleNamespace(submit_batch=lambda gs: None, shutdown=lambda: None)]
    ctr = itertools.count(10)
    engine._gen_task_id = lambda: next(ctr)

    parent_graph = TransferOpGraph.create_empty_graph()
    parent_graph.add_transfer_op(TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([2], dtype=np.int64),
        dst_block_ids=np.array([-1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA,
    ))
    pin_releases = []
    parent = KVTask(
        task_id=2, task_type=TaskType.GET, task_end_op_id=-1,
        task_end_op_finished=False, status=TaskStatus.UNREADY,
        token_ids=np.zeros(64, dtype=np.int64),
        slot_mapping=np.arange(64, dtype=np.int64),
        token_mask=None, graph=parent_graph,
        return_mask=np.ones(64, dtype=np.bool_),
        callback=lambda: pin_releases.append("released"),
        op_callback_dict={},
    )
    engine.tasks[2] = parent

    # PP0 launches and completes its stage H2D
    st0 = engine.launch_pp_stage_load(2, pp_rank=0, slot_mapping=np.arange(64, dtype=np.int64), mamba_slot_mapping=np.array([7]))
    engine.tasks[st0].callback()
    assert pin_releases == []  # still held for PP1..PP3

    # PP1 fails allocation and cancels
    engine.cancel_pp_stage_load(2, pp_rank=1, reason="PP1 OOM")
    assert pin_releases == []  # PP2 & PP3 not settled yet

    # PP2 tries to launch -> immediately rejected with abort error, settles PP2
    with pytest.raises(PPStageLoadNotSubmitted, match="aborted: PP1 OOM") as rejected:
        engine.launch_pp_stage_load(2, pp_rank=2, slot_mapping=np.arange(64, dtype=np.int64), mamba_slot_mapping=np.array([8]))
    assert (rejected.value.parent_task_id, rejected.value.pp_rank) == (2, 2)
    # A duplicate of PP0's previously claimed child is NOT no-submit evidence.
    with pytest.raises(RuntimeError, match="aborted: PP1 OOM") as duplicate:
        engine.launch_pp_stage_load(2, pp_rank=0, slot_mapping=np.arange(64, dtype=np.int64), mamba_slot_mapping=np.array([7]))
    assert not isinstance(duplicate.value, PPStageLoadNotSubmitted)
    assert pin_releases == []  # PP3 not settled yet

    # PP3 cancels -> all 4 stages settled -> parent CPU/Mamba pin released ONCE!
    engine.cancel_pp_stage_load(2, pp_rank=3, reason="peer aborted")
    assert pin_releases == ["released"]
    assert parent.status == TaskStatus.CANCELLED


def test_mooncake_store_keys_isolate_uneven_pp4_and_mamba_layouts():
    """Uneven PP4 + Mamba+DSA layout must get a distinct Mooncake key namespace from PP1 or non-Mamba."""
    from flexkv.external.mooncake_store_keys import (
        PoolKind,
        build_key,
        build_layout_fingerprint,
    )

    m_pp4 = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=1, dtype=torch.float8_e4m3fn,
        tp_size=2, pp_size=4, dp_size=1, nnodes=1,
        layer_groups=[
            LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=528, layer_indices=[3, 7], dtype=torch.float8_e4m3fn),
            LayerGroupSpec(num_layers=3, num_kv_heads=1, head_size=528, layer_indices=[0, 4, 8], dtype=torch.float8_e4m3fn),
            LayerGroupSpec(num_layers=3, num_kv_heads=1, head_size=528, layer_indices=[1, 5, 9], dtype=torch.float8_e4m3fn),
            LayerGroupSpec(num_layers=3, num_kv_heads=1, head_size=528, layer_indices=[2, 6, 10], dtype=torch.float8_e4m3fn),
        ],
        pp_stage_group_counts=(1, 1, 1, 1),
        pp_stage_num_layers=(11, 11, 11, 12),
    )
    m_pp1 = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=1, dtype=torch.float8_e4m3fn,
        tp_size=8, pp_size=1, dp_size=1, nnodes=1,
    )
    c_cfg = CacheConfig(enable_cpu=True, tokens_per_block=256, num_cpu_blocks=16)

    fp_pp4 = build_layout_fingerprint(m_pp4, c_cfg)
    fp_pp1 = build_layout_fingerprint(m_pp1, c_cfg)
    assert fp_pp4 != fp_pp1

    k_pp4 = build_key(12345, PoolKind.KV, pp_rank=0, pp_size=4, node_layer_start=0, node_layer_end=45, total_layers=45, layout_version=fp_pp4)
    k_pp1 = build_key(12345, PoolKind.KV, pp_rank=0, pp_size=1, node_layer_start=0, node_layer_end=45, total_layers=45, layout_version=fp_pp1)
    k_mamba = build_key(12345, PoolKind.MAMBA, pp_rank=0, pp_size=4, node_layer_start=0, node_layer_end=45, total_layers=45, layout_version=fp_pp4)
    assert len({k_pp4, k_pp1, k_mamba}) == 3
    assert f"_lv_{fp_pp4}" in k_pp4 and f"_lv_{fp_pp4}" in k_mamba


def test_mooncake_joint_slot_keys_isolate_legacy_and_draft_weights():
    from flexkv.common.config import MambaPoolConfig
    from flexkv.external.mooncake_store_keys import (
        PoolKind, build_key, build_mamba_draft_tail_tag,
    )

    cfg = CacheConfig(enable_cpu=True, tokens_per_block=256, num_cpu_blocks=16)
    cfg.mamba = MambaPoolConfig(draft_tail_pages=8, draft_tail_fingerprint="weights-a")
    tag_a = build_mamba_draft_tail_tag(cfg)
    cfg.mamba.draft_tail_fingerprint = "weights-b"
    tag_b = build_mamba_draft_tail_tag(cfg)

    def key(kind, tag):
        return build_key(12345, kind, pp_size=4, node_layer_end=45, total_layers=45,
                         layout_version="explicit", mamba_draft_tail_tag=tag)

    mamba_keys = {key(PoolKind.MAMBA, tag) for tag in ("", tag_a, tag_b)}
    assert len(mamba_keys) == 3
    assert all(k.count("FlexKV_mamba") == 1 and "_pp_rank_" not in k for k in mamba_keys)
    assert len({key(PoolKind.KV, tag) for tag in ("", tag_a, tag_b)}) == 1


def test_launch_pp_stage_load_l3_staging_success_gates_h2d():
    """L3 REMOTE2H staging ops run once and gate per-stage H2D until staging completes."""
    from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=1, dtype=torch.float8_e4m3fn,
        tp_size=2, pp_size=4, dp_size=1, nnodes=1,
    )
    engine.cache_config = CacheConfig(enable_cpu=True, tokens_per_block=64, num_cpu_blocks=16)
    engine.tasks = {}
    engine.graph_to_task = {}
    engine._task_id_counter = 10
    engine._gen_task_id = lambda: setattr(engine, "_task_id_counter", engine._task_id_counter + 1) or engine._task_id_counter

    class _FakeCE:
        @staticmethod
        def slot_mapping_to_block_ids(sm, tpb):
            return np.asarray(sm, dtype=np.int64)[::tpb] // tpb

    submitted_graphs = []

    class _FakeTH:
        @staticmethod
        def submit_batch(graphs):
            submitted_graphs.extend(graphs)

        @staticmethod
        def shutdown():
            pass

    engine.cache_engine = _FakeCE()
    engine.transfer_handles = [_FakeTH()]

    parent_graph = TransferOpGraph.create_empty_graph()
    full_r2h = TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.REMOTE2H,
        src_block_ids=np.array([0, 1], dtype=np.int64),
        dst_block_ids=np.array([10, 11], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
        mooncake_store_block_hashes=np.array([111, 222], dtype=np.int64),
    )
    mamba_r2h = TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.REMOTE2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([3], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA,
        mooncake_store_block_hashes=np.array([222], dtype=np.int64),
    )
    full_h2d = TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([10, 11], dtype=np.int64),
        dst_block_ids=np.array([-1, -1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
    )
    mamba_h2d = TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([3], dtype=np.int64),
        dst_block_ids=np.array([-1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA,
    )
    for op in (full_r2h, mamba_r2h, full_h2d, mamba_h2d):
        parent_graph.add_transfer_op(op)

    op_cb_calls = []
    pin_releases = []
    parent = KVTask(
        task_id=5, task_type=TaskType.GET, task_end_op_id=-1,
        task_end_op_finished=False, status=TaskStatus.UNREADY,
        token_ids=np.zeros(128, dtype=np.int64),
        slot_mapping=np.arange(128, dtype=np.int64),
        token_mask=None, graph=parent_graph,
        return_mask=np.ones(128, dtype=np.bool_),
        callback=lambda: pin_releases.append("released"),
        op_callback_dict={
            full_r2h.op_id: lambda: op_cb_calls.append("full_r2h"),
            mamba_r2h.op_id: lambda: op_cb_calls.append("mamba_r2h"),
        },
    )
    engine.tasks[5] = parent

    # PP0 and PP1 launch while staging is still running -> ONLY 1 staging graph submitted!
    st0 = engine.launch_pp_stage_load(5, pp_rank=0, slot_mapping=np.arange(128, dtype=np.int64), mamba_slot_mapping=np.array([1]))
    st1 = engine.launch_pp_stage_load(5, pp_rank=1, slot_mapping=np.arange(128, 256, dtype=np.int64), mamba_slot_mapping=np.array([2]))
    assert len(submitted_graphs) == 1
    staging_graph = submitted_graphs[0]
    assert {op.transfer_type for op in staging_graph._op_map.values()} == {TransferType.REMOTE2H}
    staging_tid = engine.graph_to_task[staging_graph.graph_id]
    staging_task = engine.tasks[staging_tid]
    assert len(staging_task.op_callback_dict) == 2

    # Simulate staging completion (op callbacks + task callback)
    for cb in staging_task.op_callback_dict.values():
        cb()
    staging_task.callback()
    assert sorted(op_cb_calls) == ["full_r2h", "mamba_r2h"]
    # Now PP0 and PP1 H2D stage graphs should have been released!
    assert len(submitted_graphs) == 3
    assert {op.target_pp_rank for op in submitted_graphs[1]._op_map.values()} == {0}
    assert {op.target_pp_rank for op in submitted_graphs[2]._op_map.values()} == {1}

    # PP2 & PP3 launch after staging is done -> submitted immediately
    st2 = engine.launch_pp_stage_load(5, pp_rank=2, slot_mapping=np.arange(256, 384, dtype=np.int64), mamba_slot_mapping=np.array([3]))
    st3 = engine.launch_pp_stage_load(5, pp_rank=3, slot_mapping=np.arange(384, 512, dtype=np.int64), mamba_slot_mapping=np.array([4]))
    assert len(submitted_graphs) == 5

    # Complete all 4 PP stages -> parent pin released once
    for st in (st0, st1, st2):
        engine.tasks[st].callback()
        assert pin_releases == []
    engine.tasks[st3].callback()
    assert pin_releases == ["released"]
    assert parent.status == TaskStatus.COMPLETED


def test_launch_pp_stage_load_l3_staging_failure_aborts_waiting_stages():
    """If L3 REMOTE2H staging fails, queued PP stages fail cleanly and parent pins release once all settle."""
    from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=1, dtype=torch.float8_e4m3fn,
        tp_size=2, pp_size=4, dp_size=1, nnodes=1,
    )
    engine.cache_config = CacheConfig(enable_cpu=True, tokens_per_block=64, num_cpu_blocks=16)
    engine.tasks = {}
    engine.graph_to_task = {}
    engine._task_id_counter = 20
    engine._gen_task_id = lambda: setattr(engine, "_task_id_counter", engine._task_id_counter + 1) or engine._task_id_counter

    class _FakeCE:
        @staticmethod
        def slot_mapping_to_block_ids(sm, tpb):
            return np.asarray(sm, dtype=np.int64)[::tpb] // tpb

    submitted_graphs = []

    class _FakeTH:
        @staticmethod
        def submit_batch(graphs):
            submitted_graphs.extend(graphs)

        @staticmethod
        def shutdown():
            pass

    engine.cache_engine = _FakeCE()
    engine.transfer_handles = [_FakeTH()]

    parent_graph = TransferOpGraph.create_empty_graph()
    parent_graph.add_transfer_op(TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.REMOTE2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([10], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
        mooncake_store_block_hashes=np.array([999], dtype=np.int64),
    ))
    parent_graph.add_transfer_op(TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([10], dtype=np.int64),
        dst_block_ids=np.array([-1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
    ))
    pin_releases = []
    parent = KVTask(
        task_id=6, task_type=TaskType.GET, task_end_op_id=-1,
        task_end_op_finished=False, status=TaskStatus.UNREADY,
        token_ids=np.zeros(64, dtype=np.int64),
        slot_mapping=np.arange(64, dtype=np.int64),
        token_mask=None, graph=parent_graph,
        return_mask=np.ones(64, dtype=np.bool_),
        callback=lambda: pin_releases.append("released"),
        op_callback_dict={},
    )
    engine.tasks[6] = parent

    st0 = engine.launch_pp_stage_load(6, pp_rank=0, slot_mapping=np.arange(64, dtype=np.int64), mamba_slot_mapping=np.array([1]))
    st1 = engine.launch_pp_stage_load(6, pp_rank=1, slot_mapping=np.arange(64, 128, dtype=np.int64), mamba_slot_mapping=np.array([2]))
    assert len(submitted_graphs) == 1

    # Simulate Mooncake REMOTE2H failure
    staging_tid = engine.graph_to_task[submitted_graphs[0].graph_id]
    staging_task = engine.tasks[staging_tid]
    staging_task.transfer_failed = True
    staging_task.callback()

    # Queued H2D stages were never submitted and are marked FAILED
    assert len(submitted_graphs) == 1
    assert engine.tasks[st0].status == TaskStatus.FAILED
    assert engine.tasks[st1].status == TaskStatus.FAILED
    assert pin_releases == []  # PP2 & PP3 not settled yet

    # PP2 & PP3 try to launch -> immediately rejected and settled
    with pytest.raises(RuntimeError, match="L3 staging transfer failed"):
        engine.launch_pp_stage_load(6, pp_rank=2, slot_mapping=np.arange(128, 192, dtype=np.int64), mamba_slot_mapping=np.array([3]))
    with pytest.raises(RuntimeError, match="L3 staging transfer failed"):
        engine.launch_pp_stage_load(6, pp_rank=3, slot_mapping=np.arange(192, 256, dtype=np.int64), mamba_slot_mapping=np.array([4]))
    assert pin_releases == ["released"]
    assert parent.status == TaskStatus.FAILED


@pytest.mark.parametrize("submit_raises", [False, True])
def test_launch_pp_stage_load_single_stage_h2d_failure_fails_parent(submit_raises):
    """A child failure stops new launches but cannot retire a submitted graph early."""
    from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=1, dtype=torch.float8_e4m3fn,
        tp_size=2, pp_size=4, dp_size=1, nnodes=1,
    )
    engine.cache_config = CacheConfig(enable_cpu=True, tokens_per_block=64, num_cpu_blocks=16)
    engine.tasks = {}
    engine.graph_to_task = {}
    engine._task_id_counter = 30
    engine._gen_task_id = lambda: setattr(engine, "_task_id_counter", engine._task_id_counter + 1) or engine._task_id_counter

    class _FakeCE:
        @staticmethod
        def slot_mapping_to_block_ids(sm, tpb):
            return np.asarray(sm, dtype=np.int64)[::tpb] // tpb

    class _FakeTH:
        def __init__(self):
            self.graph_ids = []

        def submit_batch(self, graphs):
            self.graph_ids.extend(graph.graph_id for graph in graphs)
            if submit_raises and len(self.graph_ids) == 2:
                raise RuntimeError("stage send is ambiguous")

        @staticmethod
        def shutdown():
            pass

    engine.cache_engine = _FakeCE()
    handle = _FakeTH()
    engine.transfer_handles = [handle]

    parent_graph = TransferOpGraph.create_empty_graph()
    parent_graph.add_transfer_op(TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([2], dtype=np.int64),
        dst_block_ids=np.array([-1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.MAMBA,
    ))
    pin_releases = []
    parent = KVTask(
        task_id=7, task_type=TaskType.GET, task_end_op_id=-1,
        task_end_op_finished=False, status=TaskStatus.UNREADY,
        token_ids=np.zeros(64, dtype=np.int64),
        slot_mapping=np.arange(64, dtype=np.int64),
        token_mask=None, graph=parent_graph,
        return_mask=np.ones(64, dtype=np.bool_),
        callback=lambda: pin_releases.append("released"),
        op_callback_dict={},
    )
    engine.tasks[7] = parent

    st0 = engine.launch_pp_stage_load(7, pp_rank=0, slot_mapping=np.arange(64, dtype=np.int64), mamba_slot_mapping=np.array([7]))
    engine._mark_completed(st0)
    if submit_raises:
        with pytest.raises(RuntimeError, match="stage send is ambiguous"):
            engine.launch_pp_stage_load(7, pp_rank=1, slot_mapping=np.arange(64, 128, dtype=np.int64), mamba_slot_mapping=np.array([12]))
        st1 = engine.graph_to_task[handle.graph_ids[1]]
        assert engine.tasks[st1].status == TaskStatus.RUNNING
    else:
        st1 = engine.launch_pp_stage_load(7, pp_rank=1, slot_mapping=np.arange(64, 128, dtype=np.int64), mamba_slot_mapping=np.array([12]))
        engine._fail_task(st1)
    assert pin_releases == []  # PP2 & PP3 not settled yet

    # PP2 tries to launch -> rejected because PP1 failed or is uncertain.
    with pytest.raises(RuntimeError, match="pp_rank=1 H2D"):
        engine.launch_pp_stage_load(7, pp_rank=2, slot_mapping=np.arange(128, 192, dtype=np.int64), mamba_slot_mapping=np.array([13]))
    engine.cancel_pp_stage_load(7, pp_rank=3, reason="peer failed")
    if submit_raises:
        assert parent.status == TaskStatus.RUNNING
        assert pin_releases == []
        engine._mark_completed(st1)  # Late graph terminal does not turn the request into a hit.
        assert engine.tasks[st1].status == TaskStatus.FAILED
    assert pin_releases == ["released"]
    assert parent.status == TaskStatus.FAILED


def test_layout_fingerprint_includes_mamba_num_kv_heads():
    """Changing Mamba LayerGroupSpec.num_kv_heads must change the Mooncake layout fingerprint."""
    from flexkv.common.config import MambaPoolConfig
    from flexkv.external.mooncake_store_keys import build_layout_fingerprint

    m_cfg = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=1, dtype=torch.float8_e4m3fn,
        tp_size=2, pp_size=4, dp_size=1, nnodes=1,
    )
    c1 = CacheConfig(
        enable_cpu=True, tokens_per_block=256, num_cpu_blocks=16,
        mamba=MambaPoolConfig(
            enabled=True,
            layer_groups=[LayerGroupSpec(num_layers=34, num_kv_heads=1, head_size=128, layer_indices=list(range(34)), dtype=torch.bfloat16)],
        ),
    )
    c2 = CacheConfig(
        enable_cpu=True, tokens_per_block=256, num_cpu_blocks=16,
        mamba=MambaPoolConfig(
            enabled=True,
            layer_groups=[LayerGroupSpec(num_layers=34, num_kv_heads=2, head_size=128, layer_indices=list(range(34)), dtype=torch.bfloat16)],
        ),
    )
    assert build_layout_fingerprint(m_cfg, c1) != build_layout_fingerprint(m_cfg, c2)

    m_kvd1 = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=1, dtype=torch.float8_e4m3fn,
        tp_size=2, pp_size=4, dp_size=1, nnodes=1,
    )
    m_kvd2 = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=2, dtype=torch.float8_e4m3fn,
        tp_size=2, pp_size=4, dp_size=1, nnodes=1,
    )
    assert build_layout_fingerprint(m_kvd1, c1) != build_layout_fingerprint(m_kvd2, c1)


def test_launch_pp_stage_load_h2d_submit_exception_retains_queued_tasks():
    """A send error is not a drain fence, even if another handle accepted the graphs."""
    from flexkv.common.transfer import CompletedOp
    from flexkv.kvtask import KVResponseStatus, KVTask, KVTaskEngine, TaskStatus, TaskType

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=1, dtype=torch.float8_e4m3fn,
        tp_size=2, pp_size=2, dp_size=1, nnodes=1,
    )
    engine.cache_config = CacheConfig(enable_cpu=True, tokens_per_block=64, num_cpu_blocks=16)
    engine.tasks = {}
    engine.graph_to_task = {}
    engine._task_id_counter = 50
    engine._gen_task_id = lambda: setattr(engine, "_task_id_counter", engine._task_id_counter + 1) or engine._task_id_counter

    class _FakeCE:
        @staticmethod
        def slot_mapping_to_block_ids(sm, tpb):
            return np.asarray(sm, dtype=np.int64)[::tpb] // tpb

    class _Handle:
        def __init__(self, fail=False):
            self.graphs = []
            self.responses = []
            self.fail = fail

        def submit_batch(self, graphs):
            self.graphs.extend(graphs)
            if self.fail and len(self.graphs) > 1:
                # Even the throwing handle may have accepted this send.
                raise RuntimeError("IPC pipe broken")

        def wait(self, timeout):
            completed, self.responses = self.responses, []
            return completed

        def shutdown(self):
            pass

    accepted, uncertain = _Handle(), _Handle(fail=True)
    engine.cache_engine = _FakeCE()
    engine.transfer_handles = [accepted, uncertain]
    engine.required_completed_count = 2
    engine.uncompleted_graphs = {}
    engine.uncompleted_ops = {}

    parent_graph = TransferOpGraph.create_empty_graph()
    parent_graph.add_transfer_op(TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.REMOTE2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([10], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
        mooncake_store_block_hashes=np.array([888], dtype=np.int64),
    ))
    parent_graph.add_transfer_op(TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([10], dtype=np.int64),
        dst_block_ids=np.array([-1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
    ))
    pin_releases = []
    parent = KVTask(
        task_id=8, task_type=TaskType.GET, task_end_op_id=-1,
        task_end_op_finished=False, status=TaskStatus.UNREADY,
        token_ids=np.zeros(64, dtype=np.int64),
        slot_mapping=np.arange(64, dtype=np.int64),
        token_mask=None, graph=parent_graph,
        return_mask=np.ones(64, dtype=np.bool_),
        callback=lambda: pin_releases.append("released"),
        op_callback_dict={},
    )
    engine.tasks[8] = parent

    st0 = engine.launch_pp_stage_load(8, pp_rank=0, slot_mapping=np.arange(64, dtype=np.int64), mamba_slot_mapping=np.array([1]))
    st1 = engine.launch_pp_stage_load(8, pp_rank=1, slot_mapping=np.arange(64, 128, dtype=np.int64), mamba_slot_mapping=np.array([2]))

    staging_graph_id = accepted.graphs[0].graph_id
    for handle in (accepted, uncertain):
        handle.responses = [CompletedOp.completed_graph(staging_graph_id)]
    engine._update_tasks(timeout=0)

    child_graph_ids = [graph.graph_id for graph in accepted.graphs[1:]]
    assert len(child_graph_ids) == 2
    for graph_id, tid in zip(child_graph_ids, (st0, st1), strict=True):
        assert engine.graph_to_task[graph_id] == tid
        assert engine.tasks[tid].status == TaskStatus.RUNNING
    assert parent.status == TaskStatus.RUNNING
    assert pin_releases == []

    accepted.responses = [CompletedOp.completed_graph(gid) for gid in child_graph_ids]
    replies = engine._wait_impl([st0, st1], timeout=0, completely=True)
    assert all(reply.status == KVResponseStatus.TIMEOUT for reply in replies.values())
    assert pin_releases == []
    with pytest.raises(RuntimeError, match="drained transfers"):
        engine.reset_cache()

    # Only actual graph terminals from every handle are proof of drain.
    uncertain.responses = [CompletedOp.failed_graph(gid) for gid in child_graph_ids]
    replies = engine._wait_impl([st0, st1], timeout=0, completely=True)
    assert all(reply.status == KVResponseStatus.FAILED for reply in replies.values())
    assert parent.status == TaskStatus.FAILED
    assert parent.request_returned is True
    assert pin_releases == ["released"]


def test_launch_pp_stage_load_staging_submit_exception_requires_real_drain():
    """Even an exception from the first handle does not prove staging never ran."""
    from flexkv.common.request import PPStageLoadNotSubmitted
    from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=1, dtype=torch.float8_e4m3fn,
        tp_size=2, pp_size=2, dp_size=1, nnodes=1,
    )
    engine.cache_config = CacheConfig(enable_cpu=True, tokens_per_block=64, num_cpu_blocks=16)
    engine.tasks = {}
    engine.graph_to_task = {}
    engine._task_id_counter = 70
    engine._gen_task_id = lambda: setattr(engine, "_task_id_counter", engine._task_id_counter + 1) or engine._task_id_counter

    class _FakeCE:
        @staticmethod
        def slot_mapping_to_block_ids(sm, tpb):
            return np.asarray(sm, dtype=np.int64)[::tpb] // tpb

    class _BrokenTH:
        graph_id = None

        def submit_batch(self, graphs):
            self.graph_id = graphs[0].graph_id
            raise RuntimeError("staging submit failed")

        @staticmethod
        def shutdown():
            pass

    engine.cache_engine = _FakeCE()
    handle = _BrokenTH()
    engine.transfer_handles = [handle]

    parent_graph = TransferOpGraph.create_empty_graph()
    parent_graph.add_transfer_op(TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.REMOTE2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([10], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
        mooncake_store_block_hashes=np.array([901], dtype=np.int64),
    ))
    parent_graph.add_transfer_op(TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.H2D,
        src_block_ids=np.array([10], dtype=np.int64),
        dst_block_ids=np.array([-1], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
    ))
    pin_releases = []
    parent = KVTask(
        task_id=9, task_type=TaskType.GET, task_end_op_id=-1,
        task_end_op_finished=False, status=TaskStatus.UNREADY,
        token_ids=np.zeros(64, dtype=np.int64),
        slot_mapping=np.arange(64, dtype=np.int64),
        token_mask=None, graph=parent_graph,
        return_mask=np.ones(64, dtype=np.bool_),
        callback=lambda: pin_releases.append("released"),
        op_callback_dict={},
    )
    engine.tasks[9] = parent
    engine.graph_to_task[parent_graph.graph_id] = 9

    def launch():
        return engine.launch_pp_stage_load(
            9, pp_rank=0, slot_mapping=np.arange(64, dtype=np.int64),
            mamba_slot_mapping=np.array([1], dtype=np.int64),
        )

    with pytest.raises(RuntimeError, match="staging submit failed"):
        launch()
    # Retrying after a lost reply cannot turn an ambiguous send into no-submit proof.
    with pytest.raises(RuntimeError, match="Staging launch is unconfirmed") as retry:
        launch()
    assert not isinstance(retry.value, PPStageLoadNotSubmitted)
    assert parent._pp_staging_state == "running"
    staging_tid = engine.graph_to_task[handle.graph_id]
    assert engine.tasks[staging_tid].status == TaskStatus.RUNNING

    # Peer cancellation still cannot release the staging slots.
    engine.cancel_pp_stage_load(9, pp_rank=1, reason="peer failed")
    assert parent.status == TaskStatus.RUNNING
    assert pin_releases == []
    engine._mark_completed(staging_tid)
    assert parent.status == TaskStatus.FAILED
    assert parent.request_returned is True
    assert parent.graph is None
    assert parent_graph.graph_id not in engine.graph_to_task
    assert pin_releases == ["released"]


def test_mooncake_store_backend_and_cache_engine_wire_layout_version():
    """MooncakeStoreBackend and MooncakeStoreCacheEngine must both include cache_config.mooncake_store_layout_version."""
    from types import SimpleNamespace
    from flexkv.external.mooncake_store_keys import PoolKind
    from flexkv.external.mooncake_store_utils import MooncakeStoreCacheEngine
    from flexkv.transfer.backends import MooncakeStoreBackend

    cfg = CacheConfig(
        enable_cpu=True, tokens_per_block=256, num_cpu_blocks=16,
        use_mooncake_store_backend=True,
        mooncake_store_config_path="/tmp/dummy_mooncake.json",
        mooncake_store_pp_rank=0, mooncake_store_pp_size=4,
        mooncake_store_node_layer_start=0, mooncake_store_node_layer_end=45,
        mooncake_store_total_layers=45,
        mooncake_store_layout_version="deadbeef1234",
    )
    backend = MooncakeStoreBackend(cache_config=cfg, pool_kind=PoolKind.MAMBA)
    backend._cpu_buffer = torch.zeros(4, 16, dtype=torch.uint8)
    backend.block_size_bytes = 16
    op = SimpleNamespace(
        transfer_type=TransferType.H2REMOTE,
        valid_block_num=1,
        pool_id=PoolId.MAMBA,
        mooncake_store_block_hashes=np.array([777], dtype=np.int64),
        mooncake_store_swa_block_hashes=None,
    )
    _, _, keys = backend._keys_and_ptrs(op, torch.tensor([2]), torch.tensor([0]))
    assert keys == ["777_FlexKV_mamba_lv_deadbeef1234"]

    ce = MooncakeStoreCacheEngine.__new__(MooncakeStoreCacheEngine)
    ce.pp_rank = cfg.mooncake_store_pp_rank
    ce.pp_size = cfg.mooncake_store_pp_size
    ce.node_layer_start = cfg.mooncake_store_node_layer_start
    ce.node_layer_end = cfg.mooncake_store_node_layer_end
    ce.total_layers = cfg.mooncake_store_total_layers
    ce.layout_version = cfg.mooncake_store_layout_version
    assert ce._build_pool_key("777", PoolKind.MAMBA) == keys[0]


def test_sync_ready_store_rids_pp_preserves_leader_payload_when_follower_delayed():
    """Under PP, a slower stage must not locally truncate the leader's STORE_READY payload."""
    from types import SimpleNamespace
    from flexkv.integration.sglang.connector import FlexKVConnector

    class _FakeSyncCtx:
        def __init__(self, *, is_pp_active: bool, is_leader: bool):
            self.is_sync_leader = is_leader
            self.needs_sync = True
            self.needs_sync_without_pp = False
            self.is_pp_active = is_pp_active

        def scatter(self, payload, channel=None):
            return ["req-A"]

    # PP follower with delayed local ready_rids=[] must still get leader's ["req-A"].
    conn_pp = FlexKVConnector.__new__(FlexKVConnector)
    conn_pp._sync_ctx = _FakeSyncCtx(is_pp_active=True, is_leader=False)
    assert conn_pp.sync_ready_store_rids([], require_all_ranks=True) == ["req-A"]

    # Non-PP follower with local ready_rids=[] still truncates to common prefix [].
    conn_tp = FlexKVConnector.__new__(FlexKVConnector)
    conn_tp._sync_ctx = _FakeSyncCtx(is_pp_active=False, is_leader=False)
    assert conn_tp.sync_ready_store_rids([], require_all_ranks=True) == []


def test_lookup_kv_all_false_mask_skips_get_match_but_scatters_lookup():
    """When leader has a full L1 hit (all-False mask), lookup_kv skips get_match but still scatters."""
    from types import SimpleNamespace
    from flexkv.integration.sglang.connector import FlexKVConnector

    calls = {"get_match": 0, "scatter": []}

    class _FakeSyncCtx:
        is_sync_leader = True
        needs_sync = True
        is_pp_active = True
        _lookup_channel = None

        def scatter(self, payload, channel=None, **kwargs):
            calls["scatter"].append((payload, channel))
            return payload

    class _FakeKVManager:
        def get_match(self, **kwargs):
            calls["get_match"] += 1
            return (1, 256)

    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn._sync_ctx = _FakeSyncCtx()
    conn.kv_manager = _FakeKVManager()
    conn.page_size = 256
    conn._swa_kv_pool = None
    conn._pending_lookups = {}
    conn._pending_lookup_contexts = {}
    conn._new_op_context = lambda *a, **kw: SimpleNamespace()
    conn._log_cache_op = lambda *a, **kw: None
    conn._pop_arrival_lookup = lambda rid: None
    conn._release_prefetch_result = lambda rid: None

    token_ids = [1] * 512
    token_mask = torch.zeros(512, dtype=torch.bool)  # all-False: full L1 hit
    task_id, hit_len = conn.lookup_kv(token_ids, token_mask, rid="req-full-l1")

    assert task_id == -1
    assert hit_len == 0
    assert calls["get_match"] == 0
    assert len(calls["scatter"]) == 1
    assert calls["scatter"][0][0] == {
        "task_id": -1,
        "hit": 0,
        "leader_device_len": 512,
    }


def test_lookup_kv_pp_l1_divergence_raises_fail_fast():
    """If PP1 has a different local L1 prefix length than PP0's scattered leader_device_len, fail fast."""
    from types import SimpleNamespace
    from flexkv.integration.sglang.connector import FlexKVConnector

    class _FakeFollowerSyncCtx:
        is_sync_leader = False
        needs_sync = True
        is_pp_active = True
        _lookup_channel = None

        def scatter(self, payload, channel=None, **kwargs):
            # Leader PP0 had 1536 tokens in L1 and hit=0 in L2.
            return {"task_id": -1, "hit": 0, "leader_device_len": 1536}

    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn._sync_ctx = _FakeFollowerSyncCtx()
    conn.kv_manager = None
    conn.rank_info = SimpleNamespace(pp_rank=1)
    conn.page_size = 256
    conn._swa_kv_pool = None
    conn._pending_lookups = {}
    conn._pending_lookup_contexts = {}
    conn._new_op_context = lambda *a, **kw: SimpleNamespace()
    conn._log_cache_op = lambda *a, **kw: None
    conn._release_prefetch_result = lambda rid: None

    # PP1 evicted L1 -> all 1536 tokens are True in token_mask (local_device_len=0 != 1536).
    token_ids = [1] * 1536
    token_mask = torch.ones(1536, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="Cross-PP L1 prefix divergence"):
        conn.lookup_kv(token_ids, token_mask, rid="req-diverge")


def test_launch_pp_stage_load_l3_staging_keeps_abort_callback_until_drain():
    """A staging resource owner is retained after an ambiguous submit."""
    from types import SimpleNamespace
    from flexkv.cache.cache_engine import TransferPlanHandle
    from flexkv.kvtask import KVTaskEngine, KVTask, TaskStatus, TaskType

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.cache_config = CacheConfig(enable_cpu=True, tokens_per_block=256, num_cpu_blocks=16)
    engine.model_config = SimpleNamespace(pp_size=2, tp_size=1)
    engine.tasks = {}
    engine.graph_to_task = {}
    engine.completed_tasks = set()
    engine._next_internal_task_id = 1 << 29
    engine._allocate_internal_task_id = lambda: (
        setattr(engine, "_next_internal_task_id", engine._next_internal_task_id + 1)
        or (engine._next_internal_task_id - 1)
    )
    engine.cache_engine = SimpleNamespace(
        slot_mapping_to_block_ids=lambda sm, tpb: np.asarray([0], dtype=np.int64)
    )

    class _FailingHandle:
        def submit_batch(self, graphs):
            raise RuntimeError("boom submit")

        def shutdown(self):
            pass

    engine.transfer_handles = [_FailingHandle()]

    parent_graph = TransferOpGraph.create_empty_graph()
    r2h_op = TransferOp(
        graph_id=parent_graph.graph_id,
        transfer_type=TransferType.REMOTE2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([0], dtype=np.int64),
        dp_client_id=0,
        pool_id=PoolId.MAMBA,
    )
    h2d_op = TransferOp(
        graph_id=parent_graph.graph_id,
        transfer_type=TransferType.H2D,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([0], dtype=np.int64),
        dp_client_id=0,
        pool_id=PoolId.MAMBA,
    )
    parent_graph.add_transfer_op(r2h_op)
    parent_graph.add_transfer_op(h2d_op)
    parent_graph.add_dependency(h2d_op.op_id, r2h_op.op_id)

    aborted = []
    parent = KVTask(
        task_id=42,
        task_type=TaskType.GET,
        status=TaskStatus.UNREADY,
        token_ids=np.zeros(256, dtype=np.int64),
        slot_mapping=np.zeros(256, dtype=np.int64),
        token_mask=np.ones(256, dtype=bool),
        graph=parent_graph,
        return_mask=np.ones(256, dtype=bool),
        callback=TransferPlanHandle(lambda: None, lambda: aborted.append("aborted")),
        op_callback_dict={},
        task_end_op_id=h2d_op.op_id,
        task_end_op_finished=False,
    )
    engine.tasks[42] = parent
    engine.graph_to_task[parent_graph.graph_id] = 42

    with pytest.raises(RuntimeError, match="boom submit"):
        engine.launch_pp_stage_load(
            parent_task_id=42,
            pp_rank=0,
            slot_mapping=np.zeros(256, dtype=np.int64),
            mamba_slot_mapping=np.array([0], dtype=np.int64),
        )

    stage_tid, = (tid for tid in engine.tasks if tid != 42)
    assert parent._pp_staging_state == "running"
    engine.cancel_pp_stage_load(42, pp_rank=1, reason="peer failed")
    assert parent.status == TaskStatus.RUNNING
    assert aborted == []
    engine._fail_task(stage_tid)
    assert stage_tid not in engine.tasks
    assert parent.status == TaskStatus.FAILED
    assert parent.graph is None


def test_wait_impl_pp_stage_terminal_status_is_requeriable():
    """After a PP stage child task (>= 1<<29) is consumed by first wait, re-querying returns terminal status, not NOTFOUND."""
    from flexkv.kvtask import KVResponseStatus, KVTask, KVTaskEngine, TaskStatus, TaskType

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.tasks = {}
    engine.graph_to_task = {}
    engine._update_tasks = lambda timeout=0: None
    engine._release_task = lambda tid: engine.tasks.pop(tid, None)

    stage_tid = (1 << 29) + 42
    task = KVTask(
        task_id=stage_tid,
        task_type=TaskType.GET,
        status=TaskStatus.COMPLETED,
        token_ids=np.zeros(64, dtype=np.int64),
        slot_mapping=np.zeros(64, dtype=np.int64),
        token_mask=None,
        graph=None,
        return_mask=None,
        callback=None,
        op_callback_dict={},
        task_end_op_id=-1,
        task_end_op_finished=True,
    )
    engine.tasks[stage_tid] = task

    first = engine._wait_impl([stage_tid], timeout=1.0, completely=True)
    assert first[stage_tid].status == KVResponseStatus.SUCCESS
    assert stage_tid not in engine.tasks

    # Second wait simulates re-query after lost RPC reply: must still return SUCCESS, not NOTFOUND
    second = engine._wait_impl([stage_tid], timeout=1.0, completely=True)
    assert second[stage_tid].status == KVResponseStatus.SUCCESS


def test_wait_pp_stage_load_requeries_on_timeout_and_recovers_success():
    """If the first wait_pp_stage_load RPC times out (lost reply), re-querying within budget recovers SUCCESS."""
    from types import SimpleNamespace
    from flexkv.integration.sglang.connector import FlexKVConnector
    from flexkv.kvtask import KVResponseStatus

    stage_tid = (1 << 29) + 99
    sent = []
    attempts = {"n": 0}

    class _FakePush:
        def send_pyobj(self, req):
            sent.append(req)

    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.rank_info = SimpleNamespace(pp_rank=1)
    conn.dp_client_id = 0
    conn._get_pp_stage_rpc_sockets = lambda: (_FakePush(), object(), f"ipc:///tmp/fake_{attempts['n']}")

    def _fake_recv(pull, timeout_s, op_name):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("simulated lost reply")
        return SimpleNamespace(
            dp_client_id=0, error_msg=None,
            status={stage_tid: SimpleNamespace(task_id=stage_tid, status=KVResponseStatus.SUCCESS)},
        )

    conn._recv_pp_stage_reply = _fake_recv

    res = conn._wait_pp_stage_load([stage_tid], timeout=10.0)
    assert attempts["n"] == 2
    assert len(sent) == 2
    assert sent[0].wait_task_ids == [stage_tid]
    assert sent[1].wait_task_ids == [stage_tid]
    assert res[stage_tid].status == KVResponseStatus.SUCCESS


@pytest.mark.parametrize("fault", ["wrong_client", "wrong_child", "extra_child", "not_found"])
def test_wait_pp_stage_load_rejects_unproven_rpc_status(fault):
    from types import SimpleNamespace
    from flexkv.common.request import KVResponse, KVResponseStatus
    from flexkv.integration.sglang.connector import FlexKVConnector
    from unittest.mock import MagicMock

    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.rank_info = SimpleNamespace(pp_rank=1)
    conn.dp_client_id = 3
    tid = (1 << 29) + 99
    response = SimpleNamespace(
        dp_client_id=4 if fault == "wrong_client" else 3,
        error_msg=None,
        status={tid: KVResponse(
            KVResponseStatus.NOTFOUND if fault == "not_found" else KVResponseStatus.SUCCESS,
            tid + 1 if fault == "wrong_child" else tid,
            None,
        )},
    )
    if fault == "extra_child":
        response.status[tid + 1] = KVResponse(KVResponseStatus.SUCCESS, tid + 1, None)
    push = MagicMock()
    conn._get_pp_stage_rpc_sockets = lambda: (push, object(), "ipc:///fake")
    conn._recv_pp_stage_reply = MagicMock(return_value=response)
    with pytest.raises(RuntimeError, match="identity mismatch|terminal status unavailable"):
        conn._wait_pp_stage_load([tid])
    push.send_pyobj.assert_called_once()
    assert push.send_pyobj.call_args.args[0].completely is True


def test_configure_mamba_pool_allows_layerwise_mooncake_remote(monkeypatch):
    """Mooncake L3 is prefetch-only (ignore_gpu=True), so it coexists with layerwise=True; non-Mooncake remote stays rejected."""
    from flexkv.common.config import (
        GLOBAL_CONFIG_FROM_ENV,
        KVCacheLayoutType,
        configure_mamba_pool,
    )

    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "enable_layerwise_transfer", True)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "cpu_layout_type", KVCacheLayoutType.BLOCKFIRST)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "remote_layout_type", KVCacheLayoutType.BLOCKFIRST)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "kv_shared_across_ranks_mode", "sharded")
    groups = [
        LayerGroupSpec(
            num_layers=8, num_kv_heads=1, head_size=128,
            layer_indices=list(range(8)), dtype=torch.bfloat16,
        )
    ]

    # Non-Mooncake remote + layerwise still rejected
    m1 = ModelConfig(
        num_layers=12, num_kv_heads=1, head_size=528, kv_dim=1,
        dtype=torch.float8_e4m3fn, tp_size=2, pp_size=4, dp_size=1, nnodes=1,
    )
    c1 = CacheConfig(enable_cpu=True, enable_remote=True, tokens_per_block=256, num_cpu_blocks=1000)
    with pytest.raises(ValueError, match="Mamba layerwise remote restore is not supported"):
        configure_mamba_pool(m1, c1, groups)

    # Mooncake L3 + layerwise is allowed (L3 runs via ignore_gpu=True async prefetch)
    m4 = ModelConfig(
        num_layers=12, num_kv_heads=1, head_size=528, kv_dim=1,
        dtype=torch.float8_e4m3fn, tp_size=2, pp_size=4, dp_size=1, nnodes=1,
        layer_groups=[
            LayerGroupSpec(
                num_layers=4, num_kv_heads=1, head_size=528,
                layer_indices=[8, 9, 10, 11], dtype=torch.float8_e4m3fn,
            )
        ],
    )
    c4 = CacheConfig(
        enable_cpu=True, enable_remote=True, use_mooncake_store_backend=True,
        mooncake_store_config_path="/tmp/dummy_mooncake.json",
        tokens_per_block=256, num_cpu_blocks=1000,
    )
    c4._user_cpu_cache_gb = 10.0
    configure_mamba_pool(m4, c4, groups, pp_stage_group_counts=[1, 0, 0, 0])
    assert c4.mamba is not None and c4.mamba.enabled is True


def test_layerwise_pp_stage_load_rejects_remote2h(monkeypatch):
    from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
    from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType

    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "enable_layerwise_transfer", True)
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config = ModelConfig(
        num_layers=45, num_kv_heads=1, head_size=528, kv_dim=1, dtype=torch.float8_e4m3fn,
        tp_size=2, pp_size=2, dp_size=1, nnodes=1,
    )
    engine.cache_config = CacheConfig(enable_cpu=True, enable_remote=True, tokens_per_block=64, num_cpu_blocks=16)
    engine.tasks = {}
    engine.graph_to_task = {}
    parent_graph = TransferOpGraph.create_empty_graph()
    parent_graph.add_transfer_op(TransferOp(
        graph_id=parent_graph.graph_id, transfer_type=TransferType.REMOTE2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([10], dtype=np.int64),
        dp_client_id=0, pool_id=PoolId.FULL_KV,
        mooncake_store_block_hashes=np.array([555], dtype=np.int64),
    ))
    engine.tasks[15] = KVTask(
        task_id=15, task_type=TaskType.GET, task_end_op_id=-1,
        task_end_op_finished=False, status=TaskStatus.UNREADY,
        token_ids=np.zeros(64, dtype=np.int64),
        slot_mapping=np.arange(64, dtype=np.int64),
        token_mask=None, graph=parent_graph,
        return_mask=np.ones(64, dtype=np.bool_),
        callback=lambda: None, op_callback_dict={},
    )
    with pytest.raises(ValueError, match="Mamba layerwise remote restore is not supported"):
        engine.launch_pp_stage_load(
            15, pp_rank=0, slot_mapping=np.arange(64, dtype=np.int64),
            mamba_slot_mapping=np.array([1]), layerwise_transfer=True, counter_id=0,
        )


def test_pp_store_non_leader_stage_reject_aborts_coordinator_without_hang():
    """When a non-leader PP stage rejects a store batch (e.g. missing snapshot),
    it must stay aligned through STORE_START and report failed=True so
    PPStageMappingCoordinator aborts the task cleanly instead of stranding peers."""
    from types import SimpleNamespace
    from flexkv.integration.sglang.connector import FlexKVConnector
    from flexkv.kvtask import PPStageMappingCoordinator

    launched = []
    aborted = []
    coord = PPStageMappingCoordinator(
        pp_size=2,
        on_ready=lambda tid, fm, mm: launched.append((tid, fm, mm)),
        on_abort=lambda tid, reason: aborted.append((tid, reason)),
    )
    scattered = {}

    def _make_connector(pp_rank: int):
        conn = FlexKVConnector.__new__(FlexKVConnector)
        conn.page_size = 256
        conn._mamba_state_groups = (object(),)
        conn._inflight_stores = {}
        conn._inflight_store_contexts = {}
        conn._pending_store_batch = None
        conn.rank_info = SimpleNamespace(pp_rank=pp_rank)
        conn._uses_pp_stage_mapping = lambda: True
        conn._new_op_context = lambda op, rid, srid=None: SimpleNamespace(op=op, rid=rid, task_id=-1)
        conn._log_cache_op = lambda *a, **kw: None
        conn._note_store_launched = lambda: None
        conn._mamba_slot_mapping = lambda s: None if s is None else np.array([int(s)], dtype=np.int64)
        conn._report_pp_stage_mapping = lambda tid, sm, msm=None, failed=False, error=None: coord.report(
            task_id=tid, pp_rank=pp_rank, slot_mapping=sm, mamba_slot_mapping=msm,
            failed=failed, error=error,
        )

        class _FakeSync:
            is_sync_leader = (pp_rank == 0)
            is_pp_stage_leader = True
            needs_sync = True
            needs_sync_without_pp = False
            should_send_slot_mapping_to_remote = False
            is_cross_node_pp = False
            pp_size = 2

            @staticmethod
            def scatter(payload, channel=None, **kw):
                if pp_rank == 0:
                    scattered["payload"] = payload
                return scattered["payload"]

        conn._sync_ctx = _FakeSync()
        if pp_rank == 0:
            next_tid = {"v": 99}

            class _FakeKVM:
                @staticmethod
                def put_match_batch(reqs, validate_slots=None):
                    tid = next_tid["v"]
                    next_tid["v"] += 1
                    return [(tid, np.ones(len(reqs[0]["token_ids"]), dtype=np.bool_), True)]

                @staticmethod
                def cancel(tids):
                    pass

            conn.kv_manager = _FakeKVM()
        else:
            conn.kv_manager = None
        return conn

    pp0 = _make_connector(0)
    pp1 = _make_connector(1)

    tokens = np.arange(256, dtype=np.int64)
    slots = torch.arange(256, dtype=torch.int64)
    # 1) Batch A: PP1 is missing its local snapshot -> coordinator aborts task 99
    res0 = pp0.store_kv_batch([dict(rid="r1", token_ids=tokens, kv_indices=slots, state_slot=5)])
    res1 = pp1.store_kv_batch([dict(
        rid="r1", token_ids=tokens, kv_indices=slots, state_slot=5,
        validation_error="missing local store snapshot",
    )])

    assert res0 == [99]
    assert res1 == [99]
    assert launched == []
    assert len(aborted) == 1
    assert aborted[0][0] == 99
    assert "missing local store snapshot" in aborted[0][1]
    assert pp0._inflight_stores == {"r1": 99}
    assert pp1._inflight_stores == {"r1": 99}

    # 2) Batch B: subsequent request succeeds on both stages and launches D2H cleanly
    res0_b = pp0.store_kv_batch([dict(rid="r2", token_ids=tokens, kv_indices=slots, state_slot=6)])
    res1_b = pp1.store_kv_batch([dict(rid="r2", token_ids=tokens, kv_indices=slots + 256, state_slot=9)])
    assert res0_b == [100]
    assert res1_b == [100]
    assert len(launched) == 1
    assert launched[0][0] == 100
    assert sorted(launched[0][1].keys()) == [0, 1]
    assert int(launched[0][2][0][0]) == 6
    assert int(launched[0][2][1][0]) == 9


def test_pp_store_leader_stage_reject_skips_match_and_returns_minus_one():
    """When PP0 (global leader) rejects a store batch under PP, it skips put_match_batch
    and scatters active=False so all PP stages return [-1] cleanly without deadlock."""
    from types import SimpleNamespace
    from flexkv.integration.sglang.connector import FlexKVConnector

    scattered = {}
    match_calls = []

    def _make_connector(pp_rank: int):
        conn = FlexKVConnector.__new__(FlexKVConnector)
        conn.page_size = 256
        conn._mamba_state_groups = (object(),)
        conn._inflight_stores = {}
        conn._inflight_store_contexts = {}
        conn._pending_store_batch = None
        conn.rank_info = SimpleNamespace(pp_rank=pp_rank)
        conn._uses_pp_stage_mapping = lambda: True
        conn._new_op_context = lambda op, rid, srid=None: SimpleNamespace(op=op, rid=rid, task_id=-1)
        conn._log_cache_op = lambda *a, **kw: None
        conn._note_store_launched = lambda: None
        conn._mamba_slot_mapping = lambda s: None if s is None else np.array([int(s)], dtype=np.int64)

        class _FakeSync:
            is_sync_leader = (pp_rank == 0)
            is_pp_stage_leader = True
            needs_sync = True
            needs_sync_without_pp = False
            should_send_slot_mapping_to_remote = False
            is_cross_node_pp = False
            pp_size = 2

            @staticmethod
            def scatter(payload, channel=None, **kw):
                if pp_rank == 0:
                    scattered["payload"] = payload
                return scattered["payload"]

        conn._sync_ctx = _FakeSync()
        if pp_rank == 0:
            class _FakeKVM:
                @staticmethod
                def put_match_batch(reqs, validate_slots=None):
                    match_calls.append(reqs)
                    return []

            conn.kv_manager = _FakeKVM()
        else:
            conn.kv_manager = None
        return conn

    pp0 = _make_connector(0)
    pp1 = _make_connector(1)

    tokens = np.arange(256, dtype=np.int64)
    slots = torch.arange(256, dtype=torch.int64)
    res0 = pp0.store_kv_batch([dict(
        rid="r2", token_ids=tokens, kv_indices=slots, state_slot=5,
        validation_error="missing local store snapshot",
    )])
    res1 = pp1.store_kv_batch([dict(rid="r2", token_ids=tokens, kv_indices=slots, state_slot=5)])

    assert match_calls == []
    assert res0 == [-1]
    assert res1 == [-1]
    assert pp0._inflight_stores == {}
    assert pp1._inflight_stores == {}


def test_non_pp_store_reject_still_raises_value_error():
    """Without PP stage mapping, store validation failure still raises ValueError immediately."""
    from types import SimpleNamespace
    from flexkv.integration.sglang.connector import FlexKVConnector

    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.page_size = 256
    conn._mamba_state_groups = ()
    conn._inflight_stores = {}
    conn._pending_store_batch = None
    conn._uses_pp_stage_mapping = lambda: False
    conn._sync_ctx = SimpleNamespace(needs_sync=False, needs_sync_without_pp=False, is_sync_leader=True)

    with pytest.raises(ValueError, match="bad snapshot"):
        conn._prepare_store_batch([dict(
            rid="r3", token_ids=np.arange(256, dtype=np.int64),
            kv_indices=torch.arange(256, dtype=torch.int64),
            validation_error="bad snapshot",
        )])


def test_pp_store_same_batch_mismatch_aborts_remaining_tasks():
    """When item A in a same-batch [A, B] fails slot_count validation on PP1,
    PP1 must report failed=True for BOTH A and B so B does not hang in coordinator."""
    from types import SimpleNamespace
    from flexkv.integration.sglang.connector import FlexKVConnector
    from flexkv.kvtask import PPStageMappingCoordinator

    launched = []
    aborted = []
    coord = PPStageMappingCoordinator(
        pp_size=2,
        on_ready=lambda tid, fm, mm: launched.append((tid, fm, mm)),
        on_abort=lambda tid, reason: aborted.append((tid, reason)),
    )
    scattered = {}

    def _make_connector(pp_rank: int):
        conn = FlexKVConnector.__new__(FlexKVConnector)
        conn.page_size = 256
        conn._mamba_state_groups = (object(),)
        conn._inflight_stores = {}
        conn._inflight_store_contexts = {}
        conn._pending_store_batch = None
        conn.rank_info = SimpleNamespace(pp_rank=pp_rank)
        conn._uses_pp_stage_mapping = lambda: True
        conn._new_op_context = lambda op, rid, srid=None: SimpleNamespace(op=op, rid=rid, task_id=-1)
        conn._log_cache_op = lambda *a, **kw: None
        conn._note_store_launched = lambda: None
        conn._mamba_slot_mapping = lambda s: None if s is None else np.array([int(s)], dtype=np.int64)
        conn._report_pp_stage_mapping = lambda tid, sm, msm=None, failed=False, error=None: coord.report(
            task_id=tid, pp_rank=pp_rank, slot_mapping=sm, mamba_slot_mapping=msm,
            failed=failed, error=error,
        )

        class _FakeSync:
            is_sync_leader = (pp_rank == 0)
            is_pp_stage_leader = True
            needs_sync = True
            needs_sync_without_pp = False
            should_send_slot_mapping_to_remote = False
            is_cross_node_pp = False
            pp_size = 2

            @staticmethod
            def scatter(payload, channel=None, **kw):
                if pp_rank == 0:
                    scattered["payload"] = payload
                return scattered["payload"]

        conn._sync_ctx = _FakeSync()
        if pp_rank == 0:
            class _FakeKVM:
                @staticmethod
                def put_match_batch(reqs, validate_slots=None):
                    return [
                        (201, np.ones(len(reqs[0]["token_ids"]), dtype=np.bool_), True),
                        (202, np.ones(len(reqs[1]["token_ids"]), dtype=np.bool_), True),
                    ]

                @staticmethod
                def cancel(tids):
                    pass

            conn.kv_manager = _FakeKVM()
        else:
            conn.kv_manager = None
        return conn

    pp0 = _make_connector(0)
    pp1 = _make_connector(1)

    t256 = np.arange(256, dtype=np.int64)
    s256 = torch.arange(256, dtype=torch.int64)
    t512 = np.arange(512, dtype=np.int64)
    s512 = torch.arange(512, dtype=torch.int64)

    res0 = pp0.store_kv_batch([
        dict(rid="A", token_ids=t512, kv_indices=s512, state_slot=1),
        dict(rid="B", token_ids=t256, kv_indices=s256, state_slot=2),
    ])
    assert res0 == [201, 202]

    # PP1 has mismatched slot_count for A (256 vs 512) -> must abort BOTH 201 and 202
    with pytest.raises(RuntimeError, match="rid/slot mismatch"):
        pp1.store_kv_batch([
            dict(rid="A", token_ids=t256, kv_indices=s256, state_slot=1),
            dict(rid="B", token_ids=t256, kv_indices=s256, state_slot=2),
        ])
    assert launched == []
    assert [tid for tid, _ in aborted] == [201, 202]
