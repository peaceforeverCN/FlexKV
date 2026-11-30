from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.common.config import CacheConfig, GLOBAL_CONFIG_FROM_ENV, ModelConfig
from flexkv.common.storage import KVCacheLayoutType
from flexkv.common.transfer import DeviceType
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.planner import MooncakeChunkPlanner
from flexkv.prefetch.types import PrefetchOptions

RANGES = ((0, 8, 0), (8, 16, 1))
CLIENTS = {42: 1, 7: None, 0: 0}


@pytest.fixture(params=[False, True], ids=["python_radix", "cpp_radix"])
def cache(request, monkeypatch):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", request.param)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "cpu_layout_type", KVCacheLayoutType.BLOCKFIRST)
    config = CacheConfig(tokens_per_block=4, num_cpu_blocks=16)
    model = ModelConfig(num_layers=1, head_size=64, dp_size=8)
    value = GlobalCacheEngine(config, model)
    value.configure_cpu_numa(RANGES, CLIENTS)
    return value


def test_real_sparse_client_prefers_registered_node(cache):
    np.testing.assert_array_equal(cache._take_cpu_blocks(42, num_required_blocks=2), [8, 9])


@pytest.mark.parametrize("client", [7, 99])
def test_unknown_or_cross_node_client_balances(cache, client):
    np.testing.assert_array_equal(cache._take_cpu_blocks(client, num_required_blocks=4), [0, 1, 8, 9])


def test_identical_configuration_is_idempotent_even_after_use(cache):
    pool = cache.cpu_cache_engine.mempool
    cache._take_cpu_blocks(42, num_required_blocks=2)
    cache.configure_cpu_numa(tuple(reversed(RANGES)), dict(CLIENTS))
    assert cache.cpu_cache_engine.mempool is pool


@pytest.mark.parametrize("reset", [False, True])
def test_configuration_change_after_allocation_or_reset_is_rejected(cache, reset):
    allocated = cache._take_cpu_blocks(42, num_required_blocks=2)
    cache.cpu_cache_engine.recycle(allocated)
    if reset:
        cache.reset()
    with pytest.raises(RuntimeError, match="after allocating"):
        cache.configure_cpu_numa(RANGES, {42: 0})
    with pytest.raises(RuntimeError, match="after allocating"):
        cache.configure_cpu_numa((), {})
    assert cache.cpu_cache_engine.mempool.numa_block_ranges == RANGES


@pytest.mark.parametrize("clients", [{True: 0}, {0: True}, {-1: 0}, {0: -1}, {0: 0.5}, {"0": 0}, []])
def test_invalid_client_topology_does_not_mutate_pool(cache, clients):
    pool = cache.cpu_cache_engine.mempool
    with pytest.raises(ValueError):
        cache.configure_cpu_numa(RANGES, clients)
    assert cache.cpu_cache_engine.mempool is pool
    assert cache._client_numa_nodes == CLIENTS


def test_empty_regions_restore_legacy_allocation_before_use(cache):
    cache.configure_cpu_numa((), CLIENTS)
    np.testing.assert_array_equal(cache._take_cpu_blocks(42, num_required_blocks=2), [0, 1])


def test_layerfirst_layout_keeps_legacy_allocation(cache, monkeypatch):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "cpu_layout_type", KVCacheLayoutType.LAYERFIRST)
    legacy = GlobalCacheEngine(cache.cache_config, cache.model_config)
    legacy.configure_cpu_numa(RANGES, CLIENTS)
    assert legacy._cpu_numa_block_ranges == ()
    np.testing.assert_array_equal(legacy._take_cpu_blocks(42, num_required_blocks=2), [0, 1])


def test_external_custom_pool_is_not_replaced(cache):
    custom = NS(take=Mock(return_value=np.array([12], dtype=np.int64)))
    cache.cpu_cache_engine = custom
    cache._cpu_numa_block_ranges = ()
    cache.configure_cpu_numa(RANGES, CLIENTS)
    assert cache.cpu_cache_engine is custom and cache._cpu_numa_block_ranges == ()
    cache._take_cpu_blocks(42, num_required_blocks=1)
    custom.take.assert_called_once_with(num_required_blocks=1)


def test_chunk_reserve_uses_main_client_preference_without_swa_coupling(cache):
    cache.remote_cache_engine = NS(_build_pool_key=lambda h, kind: h)
    submitted = []
    engine = NS(
        cache_engine=cache,
        cache_config=cache.cache_config,
        model_config=cache.model_config,
        transfer_handles=[NS(submit_batch=lambda graphs: submitted.extend(graphs))],
    )
    planner = MooncakeChunkPlanner(engine, 1 << 20)
    planner._query_client = NS(batch_exists=lambda keys: len(keys))
    coordinator = PrefetchCoordinator(planner, max_reserved_bytes=1 << 20)
    engine._prefetch = coordinator
    tracker = Mock(wraps=cache._take_cpu_blocks)
    cache._take_cpu_blocks = tracker
    try:
        handle = coordinator.start(np.arange(8, dtype=np.int64), PrefetchOptions(chunk_max_blocks=2), client_id=42)
        coordinator.sessions[handle].context.future.result(timeout=2)
        coordinator.tick()
        assert tracker.called
        assert all(call.args == (42,) for call in tracker.call_args_list)
        assert submitted
        for graph in submitted:
            op = next(iter(graph._op_map.values()))
            assert op.dp_client_id == 42
            assert np.all((op.dst_block_ids >= 8) & (op.dst_block_ids < 16))
    finally:
        planner.shutdown()


def test_cpu_ready_configuration_has_no_cpu_affinity_operations():
    import ast
    import inspect
    function = GlobalCacheEngine.configure_cpu_numa.__wrapped__
    calls = [node for node in ast.walk(ast.parse(inspect.cleandoc(inspect.getsource(function)))) if isinstance(node, ast.Call)]
    assert not any(isinstance(call.func, ast.Attribute) and call.func.attr == "sched_setaffinity" for call in calls)
