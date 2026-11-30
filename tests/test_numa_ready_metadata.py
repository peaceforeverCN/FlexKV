import multiprocessing as mp
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from flexkv.common.pool import PoolId
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import DeviceType
from flexkv.kvtask import KVTaskManager
from flexkv.transfer_manager import (
    TransferManager,
    TransferManagerHandle,
    TransferManagerInterProcessHandle,
)


def cpu_pool(regions=((0, 32768, 0), (32768, 32768, 1))):
    layout = KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST,
        num_layer=2, num_block=64, tokens_per_block=16,
        num_head=2, head_size=4, kv_dim=2,
    )
    return NS(kv_layout=layout, dtype=torch.float16, numa_regions=regions)


def manager(registrations, identities, swa=None):
    value = TransferManager.__new__(TransferManager)
    value.model_config = NS(effective_tp_size=4, pp_size=1, nnodes=1)
    value.cache_config = NS(enable_cpu=True)
    value.all_gpu_blocks = dict.fromkeys(registrations, [])
    value.gpu_numa_identity_mapping = identities
    pool = cpu_pool()
    value.storage_engine = NS(
        get_storage_handle=lambda device, pool_id=PoolId.FULL_KV: swa if pool_id == PoolId.SWA else pool,
        has_storage_handle=lambda device, pool_id=PoolId.FULL_KV: swa is not None,
    )
    return value


def test_cpu_byte_regions_convert_to_whole_blocks():
    assert TransferManager._cpu_numa_block_ranges(cpu_pool()) == ((0, 32, 0), (32, 64, 1))
    assert TransferManager._cpu_numa_block_ranges(cpu_pool(())) == ()
    assert TransferManager._cpu_numa_block_ranges(None) == ()
    layerfirst = cpu_pool()
    layerfirst.kv_layout.type = KVCacheLayoutType.LAYERFIRST
    assert TransferManager._cpu_numa_block_ranges(layerfirst) == ()


@pytest.mark.parametrize("regions", [
    ((0, 32769, 0), (32769, 32767, 1)),
    ((1, 32768, 0), (32769, 32767, 1)),
    ((0, 32768, 0),),
    ((0, 32768, 0), (32768, 32768, -1)),
    ((0, 32768, 0), (32768, 32768, True)),
    ((0, 32768, 0), (32768, 32768, "1")),
])
def test_invalid_regions_do_not_silently_floor_to_blocks(regions):
    with pytest.raises(ValueError, match="NUMA"):
        TransferManager._cpu_numa_block_ranges(cpu_pool(regions))


def test_real_cp_tp_registration_set_not_dp_times_tp(monkeypatch):
    from flexkv.common import numa_topology
    monkeypatch.setattr(numa_topology, "verify_local_gpu_numa_node", lambda pci, host: pci)
    keys = [(9, i) for i in range(4)] + [(2, i) for i in range(4)]
    identities = {key: (1 if key[0] == 9 else key[1] % 2, "local") for key in keys}
    value = manager(keys, identities)
    metadata = value.cpu_numa_metadata()
    assert metadata["cpu_numa_block_ranges"] == ((0, 32, 0), (32, 64, 1))
    assert metadata["client_numa_nodes"] == {9: 1, 2: None}


@pytest.mark.parametrize("keys,identities", [
    ([(3, i) for i in range(3)], {(3, i): (0, "local") for i in range(3)}),
    ([(3, i) for i in range(4)], {(3, i): (None, None) for i in range(4)}),
    ([(3, i) for i in (0, 1, 2, 7)], {(3, i): (0, "local") for i in (0, 1, 2, 7)}),
    ([(3, i) for i in range(4)], {(3, i): (2, "local") for i in range(4)}),
])
def test_incomplete_unknown_or_unavailable_topology_uses_balanced_allocation(monkeypatch, keys, identities):
    from flexkv.common import numa_topology
    monkeypatch.setattr(numa_topology, "verify_local_gpu_numa_node", lambda pci, host: pci)
    assert manager(keys, identities).cpu_numa_metadata()["client_numa_nodes"] == {3: None}


def test_multinode_has_no_preference_and_swa_does_not_change_main_preference(monkeypatch):
    from flexkv.common import numa_topology
    monkeypatch.setattr(numa_topology, "verify_local_gpu_numa_node", lambda pci, host: pci)
    keys = [(0, i) for i in range(4)]
    identities = {key: (0, "local") for key in keys}
    value = manager(keys, identities)
    value.model_config.nnodes = 2
    assert value.cpu_numa_metadata()["client_numa_nodes"] == {0: None}
    swa = cpu_pool(((0, 32768, 1), (32768, 32768, 0)))
    assert manager(keys, identities, swa).cpu_numa_metadata()["client_numa_nodes"] == {0: 0}


def test_ready_waits_for_metadata_and_does_not_consume_completion_pipe():
    handle = TransferManagerInterProcessHandle.__new__(TransferManagerInterProcessHandle)
    handle._check_worker_health = Mock()
    handle.ready_event = NS(is_set=lambda: True)
    handle._cpu_numa_metadata = None
    reader, writer = mp.Pipe(duplex=False)
    handle.numa_parent_conn = reader
    handle.result_parent_conn = Mock()
    metadata = {"cpu_numa_block_ranges": ((0, 32, 0), (32, 64, 1)), "client_numa_nodes": {0: 0}}
    try:
        assert not handle.is_ready()
        writer.send(metadata)
        assert handle.is_ready()
        assert handle.is_ready()
        assert handle._cpu_numa_metadata == metadata
        assert reader.closed
        assert not handle.result_parent_conn.mock_calls
    finally:
        reader.close()
        writer.close()


def test_metadata_larger_than_pipe_capacity_is_read_before_ready():
    handle = TransferManagerInterProcessHandle.__new__(TransferManagerInterProcessHandle)
    handle._check_worker_health = Mock()
    handle.ready_event = threading.Event()
    handle._cpu_numa_metadata = None
    reader, writer = mp.Pipe(duplex=False)
    handle.numa_parent_conn = reader
    metadata = {
        "cpu_numa_block_ranges": ((0, 32, 0), (32, 64, 1)),
        "client_numa_nodes": dict.fromkeys(range(200000), 0),
    }
    sent = threading.Event()

    def publish():
        try:
            writer.send(metadata)
            handle.ready_event.set()
        finally:
            writer.close()
            sent.set()

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    try:
        assert reader.poll(2)
        assert not handle.ready_event.is_set()
        handle.is_ready()
        assert sent.wait(2)
        assert handle.is_ready()
        assert handle._cpu_numa_metadata == metadata
        assert reader.closed
    finally:
        if not reader.closed and reader.poll(0.1):
            reader.recv()
        thread.join(timeout=2)
        reader.close()
    assert not thread.is_alive()


def test_metadata_without_ready_does_not_claim_ready():
    handle = TransferManagerInterProcessHandle.__new__(TransferManagerInterProcessHandle)
    handle._check_worker_health = Mock()
    handle.ready_event = threading.Event()
    handle._cpu_numa_metadata = None
    reader, writer = mp.Pipe(duplex=False)
    handle.numa_parent_conn = reader
    try:
        writer.send({"cpu_numa_block_ranges": (), "client_numa_nodes": {}})
        assert not handle.is_ready()
        assert reader.closed
        handle.ready_event.set()
        assert handle.is_ready()
    finally:
        reader.close()
        writer.close()


def test_missing_ready_metadata_raises_instead_of_claiming_local_placement():
    handle = TransferManagerInterProcessHandle.__new__(TransferManagerInterProcessHandle)
    handle._check_worker_health = Mock()
    handle.ready_event = NS(is_set=lambda: True)
    handle._cpu_numa_metadata = None
    reader, writer = mp.Pipe(duplex=False)
    handle.numa_parent_conn = reader
    writer.close()
    with pytest.raises(RuntimeError, match="metadata missing"):
        handle.is_ready()
    assert reader.closed


def test_task_ready_installs_metadata_once_and_keeps_custom_cache_fallback():
    cache = Mock()
    value = KVTaskManager.__new__(KVTaskManager)
    value.cache_engine = cache
    value.transfer_handles = [NS(
        is_ready=lambda: True,
        cpu_numa_block_ranges=((0, 32, 0), (32, 64, 1)),
        client_numa_nodes={0: 0},
    )]
    assert value.is_ready() and value.is_ready()
    cache.configure_cpu_numa.assert_called_once_with(((0, 32, 0), (32, 64, 1)), {0: 0})
    value.cache_engine = object()
    value._cpu_numa_configured = False
    assert value.is_ready()
    value.transfer_handles = [NS(is_ready=lambda: False, shutdown=lambda: None)]
    assert not value.is_ready()


def test_handle_properties_have_safe_remote_fallback():
    handle = TransferManagerHandle.__new__(TransferManagerHandle)
    handle._handle = NS()
    assert handle.cpu_numa_block_ranges == () and handle.client_numa_nodes == {}
