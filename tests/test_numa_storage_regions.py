"""CPU-only tests for allocator-installed NUMA region metadata."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flexkv.common import numa
from flexkv.common.storage import AccessHandleType, KVCacheLayout, KVCacheLayoutType, StorageHandle
from flexkv.storage import allocator as alloc
from flexkv.transfer import backends
from flexkv.transfer.geometry import HostSide
from flexkv.transfer.workers.remote import CPURemoteTransferWorker
from flexkv.transfer.workers.runtime import TransferWorkerBase

pytestmark = pytest.mark.unit
MiB = 1 << 20


@pytest.fixture(autouse=True)
def no_real_numa_or_affinity(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected real NUMA syscall or affinity change")

    monkeypatch.setattr(numa, "_syscall", forbidden)
    monkeypatch.setattr(numa.os, "sched_setaffinity", forbidden)
    monkeypatch.setattr(numa, "describe_cpu_pool_placement", lambda *args: "mocked")


def layout():
    return KVCacheLayout(type=KVCacheLayoutType.BLOCKFIRST, num_layer=1,
                         num_block=8, tokens_per_block=1, num_head=1,
                         head_size=16, kv_dim=1)


def install_mock_plan(monkeypatch, tensor, mapped_size=None):
    logical = tensor.numel() * tensor.element_size()
    regions = ((0, logical // 2, 0), (logical // 2, logical // 2, 1))
    monkeypatch.setattr(numa, "get_spread_nodes", lambda: (0, 1))
    monkeypatch.setattr(numa, "plan_cpu_pool_numa_regions", lambda *args: list(regions))
    monkeypatch.setattr(numa, "bind_range", lambda *args: None)
    monkeypatch.setattr(numa, "prefault_cpu_pool", lambda *args: None)
    monkeypatch.setattr(alloc, "_free_hugepages_per_node", lambda *args: {0: -1, 1: -1})
    if mapped_size is not None:
        monkeypatch.setitem(alloc._live_hugepage_mappings, tensor.data_ptr(),
                            SimpleNamespace(aligned=mapped_size))
    return regions


@pytest.mark.parametrize("fail_on", [None, 1, 2])
def test_binding_metadata_is_all_or_nothing_and_excludes_padding(monkeypatch, fail_on):
    calls = []
    regions = ((0, 64, 0), (64, 64, 1))

    def bind(ptr, size, node):
        calls.append((ptr, size, node))
        if len(calls) == fail_on:
            raise OSError(1, "mock mbind failure")

    monkeypatch.setattr(numa, "bind_range", bind)
    installed = numa.bind_cpu_pool_regions(1000, regions, 160, "test")
    assert installed == (regions if fail_on is None else ())
    assert calls == [(1000, 64, 0), (1064, 96, 1)][:fail_on]


def test_old_binding_api_still_returns_bool(monkeypatch):
    monkeypatch.setattr(numa, "bind_range", lambda *args: None)
    assert numa.bind_cpu_pool(1000, ((0, 64, 0),), 64, "test") is True
    assert numa.bind_cpu_pool_regions(1000, (), 64, "test") == ()


@pytest.mark.parametrize("failure", [None, "bind", "populate", "materialize"])
def test_regular_allocator_publishes_only_successful_regions(monkeypatch, failure):
    tensor = torch.empty(layout().get_total_elements(), dtype=torch.uint8)
    regions = install_mock_plan(monkeypatch, tensor)
    closed = []

    class Mapping(bytearray):
        def __new__(cls, fd, size, **kwargs):
            return super().__new__(cls)

        def __init__(self, fd, size, **kwargs):
            super().__init__(size)

        def close(self):
            closed.append("mapping")

    def fail(*args):
        raise OSError(1, "mock allocation failure")

    monkeypatch.setattr(alloc.os, "memfd_create", lambda *args: 123)
    monkeypatch.setattr(alloc.os, "ftruncate", lambda *args: None)
    monkeypatch.setattr(alloc.os, "close", lambda fd: closed.append(fd))
    monkeypatch.setattr(alloc.mmap, "mmap", Mapping)
    monkeypatch.setattr(numa, "populate_shmem_fd", fail if failure == "populate" else lambda *args: 0.0)
    monkeypatch.setattr(torch.UntypedStorage, "_new_shared_fd_cpu",
                        fail if failure == "materialize" else lambda *args: tensor.untyped_storage())
    if failure == "bind":
        monkeypatch.setattr(numa, "bind_range", fail)
    handle = alloc.CPUAllocator.allocate(layout(), torch.uint8)
    assert handle.numa_regions == (regions if failure is None else ())
    assert handle.data.numel() == tensor.numel()
    assert closed == ["mapping", 123]


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("failure", [None, "bind", "prefault", "allocate"])
def test_hugepage_allocator_metadata_and_safe_fallback(monkeypatch, failure, required):
    monkeypatch.setenv("FLEXKV_REQUIRE_HUGEPAGE_CPU_BUFFER", "1" if required else "0")
    tensor = torch.empty(layout().get_total_elements(), dtype=torch.uint8)
    regions = install_mock_plan(monkeypatch, tensor, tensor.numel() + 32)
    freed = []
    fallback = StorageHandle(AccessHandleType.TENSOR, tensor, layout(), torch.uint8,
                             numa_regions=((0, tensor.numel(), 3),))

    def fail(*args, **kwargs):
        raise OSError(1, "mock hugepage failure")

    monkeypatch.setattr(alloc, "alloc_hugepage_tensor",
                        fail if failure == "allocate" else lambda *args, **kwargs: tensor)
    monkeypatch.setattr(alloc, "get_worker_hugepage_handle", lambda *args: "worker-handle")
    monkeypatch.setattr(alloc, "free_hugepage_tensor", lambda value: freed.append(value))
    monkeypatch.setattr(alloc.CPUAllocator, "allocate", lambda *args, **kwargs: fallback)
    if failure == "bind":
        monkeypatch.setattr(numa, "bind_range", fail)
    if failure == "prefault":
        monkeypatch.setattr(numa, "prefault_cpu_pool", fail)
    if required and failure in {"prefault", "allocate"}:
        with pytest.raises(RuntimeError, match="Required hugepage CPU buffer") as raised:
            alloc.HugePageAllocator.allocate(layout(), torch.uint8)
        assert isinstance(raised.value.__cause__, OSError)
        assert freed == ([tensor] if failure == "prefault" else [])
        return
    handle = alloc.HugePageAllocator.allocate(layout(), torch.uint8)
    if failure in {"prefault", "allocate"}:
        assert handle is fallback
        assert len(freed) == (failure == "prefault")
    else:
        assert handle.numa_regions == (regions if failure is None else ())
        assert handle.worker_data == "worker-handle"
        assert not freed
    assert sum(length for _, length, _ in regions) == tensor.numel()


def test_raw_external_pool_does_not_claim_placement(monkeypatch):
    tensor = torch.empty(128, dtype=torch.uint8)
    monkeypatch.setattr(numa, "get_spread_nodes", lambda: (0, 1))
    for allocator in (alloc.CPUAllocator, alloc.HugePageAllocator):
        assert allocator.from_raw_data(tensor, layout(), torch.uint8).numa_regions == ()


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16, torch.float32])
def test_remote_worker_forwards_exact_allocator_metadata(monkeypatch, dtype):
    tensor = torch.empty(layout().get_total_elements(), dtype=dtype)
    regions = ((0, tensor.nbytes // 2, 0), (tensor.nbytes // 2, tensor.nbytes // 2, 1))
    attached = []
    monkeypatch.setattr(TransferWorkerBase, "__init__", lambda *args: None)
    monkeypatch.setattr(CPURemoteTransferWorker, "_get_layer_ptrs",
                        lambda *args, **kwargs: torch.empty(0, dtype=torch.int64))
    monkeypatch.setattr(CPURemoteTransferWorker, "_attach_backend",
                        lambda self, backend, geometry: attached.append(geometry))
    CPURemoteTransferWorker(0, None, None, torch.empty(0), tensor, layout(), dtype,
                            SimpleNamespace(needs_pinned_block_ids=False), regions)
    assert attached[0].cpu.numa_regions == regions
    assert attached[0].cpu.block_stride == alloc._numa_block_bytes(layout(), dtype)
    assert attached[0].cpu.block_stride == tensor.nbytes // layout().num_block
    legacy = HostSide(layout(), tensor, torch.empty(0), tensor.nbytes // layout().num_block)
    assert legacy.numa_regions == ()


def make_backend(logical, block=16, max_mr=192 * MiB, policy="strict"):
    backend = backends.MooncakeStoreBackend.__new__(backends.MooncakeStoreBackend)
    backend._cpu_buffer = SimpleNamespace(data_ptr=lambda: 0x80000000,
                                          numel=lambda: logical, element_size=lambda: 1)
    backend.block_size_bytes = block
    backend.cache_config = SimpleNamespace(hugepage_size_bytes=2 * MiB,
                                           mooncake_max_mr_size_bytes=max_mr,
                                           mooncake_mr_split_policy=policy)
    return backend


@pytest.mark.parametrize("metadata", [None, ()])
def test_missing_or_failed_placement_never_replans(monkeypatch, metadata):
    monkeypatch.setattr(numa, "plan_cpu_pool_numa_regions",
                        lambda *args: pytest.fail("worker must not replan placement"))
    monkeypatch.setattr(backends, "touch_pages", lambda *args: pytest.fail("unexpected touch"))
    cpu = SimpleNamespace(mapped_size=None)
    if metadata is not None:
        cpu.numa_regions = metadata
    backend = make_backend(128)
    assert backend._registration_regions(cpu) == [(0x80000000, 128)]


@pytest.mark.parametrize("regions", [
    ((0, 64, 0),),
    ((16, 64, 0), (80, 48, 1)),
    ((0, 64, 0), (80, 48, 1)),
    ((0, 80, 0), (64, 64, 1)),
    ((0, 65, 0), (65, 63, 1)),
    ((0, 64, -1), (64, 64, 1)),
    ((0, 64, 0), (64, 96, 1)),
])
def test_invalid_metadata_is_rejected_before_registering(regions):
    with pytest.raises(ValueError, match="NUMA regions"):
        make_backend(128)._registration_regions(SimpleNamespace(mapped_size=None, numa_regions=regions))


@pytest.mark.parametrize("policy,max_mr", [("strict", 192 * MiB), ("block_boundary", 128 * MiB)])
def test_hugepage_region_subsplits_preserve_padding_blocks_and_rollback(monkeypatch, policy, max_mr):
    monkeypatch.setenv("FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES", str(32 * MiB))
    logical, mapped, block = 600 * MiB, 608 * MiB, 6 * MiB
    installed = ((0, 288 * MiB, 0), (288 * MiB, 312 * MiB, 1))
    touched = []
    monkeypatch.setattr(backends, "touch_pages", lambda starts: touched.extend(starts))
    monkeypatch.setattr(backends, "query_page_nodes", lambda starts: [0] * len(starts))
    backend = make_backend(logical, block, max_mr, policy)
    regions = backend._registration_regions(SimpleNamespace(mapped_size=mapped, numa_regions=installed))
    base = backend._cpu_buffer.data_ptr()
    assert sum(size for _, size in regions) == mapped
    assert all(size <= max_mr for _, size in regions)
    assert all((ptr - base) % block == 0 for ptr, _ in regions)
    assert base + 288 * MiB in [ptr for ptr, _ in regions]
    assert regions[-1][0] + regions[-1][1] == base + mapped
    assert touched == [ptr for ptr, _ in regions]
    assert sum(length for _, length, _ in installed) == logical
    registered, unregistered = [], []

    def register(ptr, size):
        registered.append((ptr, size))
        if len(registered) == 3:
            raise RuntimeError("mock MR failure")

    client = SimpleNamespace(register_buffer=register,
                             unregister_buffer=lambda ptr: unregistered.append(ptr))
    with pytest.raises(RuntimeError, match="mock MR failure"):
        backends._register_mooncake_regions(client, regions)
    assert unregistered == [ptr for ptr, _ in reversed(regions[:2])]


def test_every_remote_worker_creation_forwards_its_pool_metadata():
    source = Path(__file__).parents[1] / "flexkv/transfer/transfer_engine.py"
    calls = [node for node in ast.walk(ast.parse(source.read_text()))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and isinstance(node.func.value, ast.Name)
             and node.func.value.id == "CPURemoteTransferWorker"
             and node.func.attr == "create_worker"]
    assert len(calls) == 8  # Full, SWA and Mamba remote staging.
    for call in calls:
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        pool = kwargs["cpu_blocks"].func.value
        regions = kwargs["cpu_numa_regions"]
        assert regions.attr == "numa_regions"
        assert ast.dump(regions.value) == ast.dump(pool)
