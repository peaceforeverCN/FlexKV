"""Shared physical prefetch credit without network or GPU transfers."""

from types import SimpleNamespace

import pytest

from flexkv.common.config import CacheConfig, ModelConfig
from flexkv.prefetch.budget import resolve_prefetch_budget

pytestmark = pytest.mark.unit


@pytest.fixture
def geometry():
    return (ModelConfig(num_layers=1, num_kv_heads=2, head_size=2),
            CacheConfig(tokens_per_block=4, num_cpu_blocks=512))


@pytest.mark.parametrize("blocks", [0, 1, 3, 5, 10, 256, 257, 512])
def test_half_actual_pool_minus_one_block(geometry, blocks):
    model, cache = geometry
    budget = resolve_prefetch_budget(model, cache, cpu_blocks=blocks)
    assert budget.byte_limit == min(cache.prefetch_max_pinned_bytes,
                                   max(0, blocks // 2 - 1) * budget.block_bytes)


def test_explicit_credit_and_actual_capacity_both_apply(geometry):
    model, cache = geometry
    block_bytes = resolve_prefetch_budget(model, cache).block_bytes
    cache.prefetch_max_pinned_bytes = 2 * block_bytes
    assert resolve_prefetch_budget(model, cache, cpu_blocks=512).byte_limit == 2 * block_bytes
    assert resolve_prefetch_budget(model, cache, cpu_blocks=5).byte_limit == block_bytes


@pytest.mark.parametrize("limit", [True, 0, -1, 1.5, float("inf")])
def test_invalid_credit_rejected(geometry, limit):
    model, cache = geometry
    cache.prefetch_max_pinned_bytes = limit
    with pytest.raises(ValueError, match="positive integer"):
        resolve_prefetch_budget(model, cache)


def test_registered_swa_sidecar_and_full_only_geometry(geometry):
    model, cache = geometry
    cache.swa = SimpleNamespace(enabled=True, multi_group=True, snapshot_bytes=11)
    assert resolve_prefetch_budget(model, cache).swa_slot_bytes == 11
    assert resolve_prefetch_budget(model, cache, swa_aware=False).swa_slot_bytes == 0
    cache.swa.snapshot_bytes = None
    with pytest.raises(ValueError, match="snapshot geometry"):
        resolve_prefetch_budget(model, cache)


def test_a_configuration_default_remains_two_gib(geometry):
    _, cache = geometry
    assert cache.prefetch_max_pinned_bytes == 2 * 1024**3


def test_storage_tracker_outliers_and_fault_decay():
    from math import isclose
    from flexkv.prefetch.budget import RobustStorageBandwidthTracker

    tracker = RobustStorageBandwidthTracker()
    nbytes = 40_000_000
    for _ in range(32):
        tracker.record_chunk(nbytes, 0.01, committed_bytes=nbytes, native_bw_bps=8e9)
    tracker.record_chunk(nbytes, 9.5, committed_bytes=0, native_bw_bps=nbytes / 9.5)
    tracker.record_chunk(nbytes, 0.01, committed_bytes=nbytes // 2, read_failed=True)
    assert isclose(tracker.bw_eff_bps, 4e9)
    assert isclose(tracker.native_bw_bps, 8e9)
    assert tracker.stall_ewma > 0
    assert tracker.metrics().tail_excess_s > 0
    assert isclose(tracker.metrics().wasted_fetch_ratio, 1.5 / 34)
    for _ in range(80):
        tracker.record_chunk(nbytes, 0.01, committed_bytes=nbytes, native_bw_bps=8e9)
    assert tracker.stall_ewma == tracker.metrics().tail_excess_s == 0


def test_storage_tracker_recovers_after_sustained_fast_completions():
    from math import isclose
    from flexkv.prefetch.budget import RobustStorageBandwidthTracker

    tracker = RobustStorageBandwidthTracker()
    for _ in range(8):
        tracker.record_chunk(40_000_000, 0.02, committed_bytes=40_000_000)
    initial = tracker.bw_eff_bps
    for failed in (False, True, False):
        tracker.record_chunk(40_000_000, 40_000_000 / 25e9,
                             committed_bytes=40_000_000, read_failed=failed)
    assert tracker.bw_eff_bps == initial
    for _ in range(64):
        tracker.record_chunk(40_000_000, 40_000_000 / 25e9, committed_bytes=40_000_000)
    assert isclose(tracker.bw_eff_bps, 25e9, rel_tol=0.05)


def test_storage_tracker_cold_timeout_preserves_unknown_native():
    from math import isclose
    from flexkv.prefetch.budget import RobustStorageBandwidthTracker

    tracker = RobustStorageBandwidthTracker()
    tracker.record_chunk(4_000_000, 9.5, committed_bytes=4_000_000)
    assert tracker.bw_eff_bps == 4e9
    assert tracker.native_bw_bps == 0
    assert tracker.stall_ewma > 0
    assert isclose(tracker.metrics().tail_excess_s, 9.499)


def test_storage_tracker_timeout_does_not_age_bandwidth_window():
    from math import isclose
    from flexkv.prefetch.budget import RobustStorageBandwidthTracker

    tracker = RobustStorageBandwidthTracker(window=8)
    for _ in range(8):
        tracker.record_chunk(40_000_000, 0.01, committed_bytes=40_000_000)
    for _ in range(16):
        tracker.record_chunk(40_000_000, 9.5, committed_bytes=40_000_000, timed_out=True)
    assert isclose(tracker.bw_eff_bps, 4e9)
    for _ in range(16):
        tracker.record_chunk(40_000_000, 0.08, committed_bytes=40_000_000)
    assert tracker.bw_eff_bps < 1e9
