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
    with pytest.raises(RuntimeError, match="aborted: PP1 OOM"):
        engine.launch_pp_stage_load(2, pp_rank=2, slot_mapping=np.arange(64, dtype=np.int64), mamba_slot_mapping=np.array([8]))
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
