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
