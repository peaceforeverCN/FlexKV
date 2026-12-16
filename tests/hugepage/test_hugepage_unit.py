from __future__ import annotations

import errno
import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from flexkv.common.config import CacheConfig, ModelConfig
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import DeviceType
from flexkv.storage import allocator
from flexkv.storage.storage_engine import StorageEngine
from flexkv.storage.allocator import (
    DEFAULT_HUGE_PAGE_SIZE,
    HugePageTensorHandle,
    HugePageAllocator,
    _live_hugepage_mappings,
    alloc_hugepage_tensor,
    free_hugepage_tensor,
    get_worker_hugepage_handle,
    materialize_worker_tensor,
)
from tests.hugepage.conftest import (
    alloc_hugepage_or_skip,
    cuda_ops_or_skip,
    unregister_suppress,
)

PAGE = DEFAULT_HUGE_PAGE_SIZE


def test_basic_alloc_free() -> None:
    n_bytes = 16 * 1024 * 1024
    n_elem = n_bytes // 2
    tensor = alloc_hugepage_or_skip(n_elem, torch.bfloat16, PAGE)
    addr = tensor.data_ptr()

    try:
        assert isinstance(tensor, torch.Tensor)
        assert tensor.numel() == n_elem
        assert tensor.dtype == torch.bfloat16
        assert tensor.device.type == "cpu"
        assert addr != 0
        assert addr % PAGE == 0
        assert addr in _live_hugepage_mappings

        tensor.view(torch.int16).fill_(0x5A5A)
        assert int(tensor.view(torch.int16)[0].item()) == 0x5A5A
    finally:
        free_hugepage_tensor(tensor)

    assert addr not in _live_hugepage_mappings


def test_invalid_args() -> None:
    with pytest.raises(ValueError):
        alloc_hugepage_tensor(0, torch.float32, page_size_bytes=PAGE)

    with pytest.raises(ValueError):
        alloc_hugepage_tensor(1, torch.float32, page_size_bytes=PAGE + 1)


def _fail_memfd(*_args, **_kwargs):
    raise RuntimeError("HugePage: memfd_create(MFD_HUGETLB) failed: injected")


def test_memfd_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(*_args, **_kwargs):
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(allocator.os, "memfd_create", _raise)

    with pytest.raises(RuntimeError, match="memfd_create"):
        alloc_hugepage_tensor(1024, torch.float32, page_size_bytes=PAGE, shareable=True)


def _alloc_shareable_or_skip(num_elements: int, dtype: torch.dtype) -> torch.Tensor:
    try:
        return alloc_hugepage_tensor(num_elements, dtype, PAGE, shareable=True)
    except Exception as e:
        pytest.skip(f"shareable hugepage allocation failed: {e}")


def test_worker_hugepage_handle_round_trip() -> None:
    tensor = _alloc_shareable_or_skip(1024 * 1024, torch.bfloat16)

    try:
        handle = get_worker_hugepage_handle(tensor, tensor.numel(), tensor.dtype)
        assert isinstance(handle, HugePageTensorHandle)
        assert handle.path.startswith(f"/proc/{os.getpid()}/fd/")

        rebuilt = materialize_worker_tensor(handle)
        rebuilt.view(torch.int16)[0] = 0x1234

        assert int(tensor.view(torch.int16)[0].item()) == 0x1234
        free_hugepage_tensor(rebuilt)
    finally:
        free_hugepage_tensor(tensor)


def test_shareable_pool_leaves_no_file_and_closes_owner_fd() -> None:
    hugetlbfs_dirs = [d for d in ("/dev/hugepages", "/mnt/hugepages") if os.path.isdir(d)]
    before = {d: set(os.listdir(d)) for d in hugetlbfs_dirs}
    tensor = _alloc_shareable_or_skip(1024 * 1024, torch.bfloat16)
    handle = get_worker_hugepage_handle(tensor, tensor.numel(), tensor.dtype)
    assert handle is not None
    owner_fd = int(handle.path.rsplit("/", 1)[1])

    try:
        os.fstat(owner_fd)
        assert os.readlink(handle.path).startswith("/memfd:flexkv_hugepage")
        for d in hugetlbfs_dirs:
            assert set(os.listdir(d)) == before[d]
    finally:
        free_hugepage_tensor(tensor)

    with pytest.raises(OSError):
        os.fstat(owner_fd)


def test_hugepage_allocator_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    layout = KVCacheLayout(
        type=KVCacheLayoutType.LAYERFIRST,
        num_layer=2,
        num_block=64,
        tokens_per_block=16,
        num_head=8,
        head_size=128,
        kv_dim=2,
        num_kv_heads=8,
    )
    dtype = torch.bfloat16
    monkeypatch.setattr(allocator, "_create_hugepage_memfd", _fail_memfd)
    handle = HugePageAllocator.allocate(
        layout=layout,
        dtype=dtype,
        page_size_bytes=PAGE,
    )

    tensor = handle.get_tensor()
    assert isinstance(tensor, torch.Tensor)
    assert tensor.numel() == layout.get_total_elements()
    assert tensor.dtype == dtype
    assert tensor.data_ptr() not in _live_hugepage_mappings
    HugePageAllocator.free(handle)


def test_cuda_host_register() -> None:
    cudaHostRegister, _ = cuda_ops_or_skip()
    tensor = alloc_hugepage_or_skip(1024 * 1024, torch.bfloat16, PAGE)

    try:
        cudaHostRegister(tensor)

        gpu_tensor = torch.empty_like(tensor, device="cuda")
        tensor.fill_(1.25)
        gpu_tensor.copy_(tensor, non_blocking=True)
        torch.cuda.synchronize()
        out = torch.empty_like(tensor)
        out.copy_(gpu_tensor, non_blocking=True)
        torch.cuda.synchronize()
        assert torch.all(out == 1.25).item()
    finally:
        unregister_suppress(tensor)
        free_hugepage_tensor(tensor)


def test_host_buffer_release_is_idempotent() -> None:
    from flexkv.transfer.host_buffer import allocate_host_buffer

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for pinned host buffer allocation")

    handle = allocate_host_buffer(
        num_elements=1024,
        dtype=torch.bfloat16,
        use_hugepage=False,
        hugepage_size_bytes=PAGE,
    )

    handle.release()
    handle.release()

    assert not handle.is_hugepage
    assert not handle.is_cuda_registered


def test_storage_engine_cpu_cache_uses_hugepage_when_enabled() -> None:
    model_config = ModelConfig(
        num_layers=1,
        num_kv_heads=1,
        head_size=128,
        kv_dim=2,
        dtype=torch.bfloat16,
    )
    cache_config = CacheConfig(
        enable_cpu=True,
        enable_ssd=False,
        num_cpu_blocks=8,
        tokens_per_block=16,
        use_hugepage_cpu_buffer=True,
        hugepage_size_bytes=PAGE,
    )

    storage_engine = StorageEngine(model_config, cache_config, model_config.num_layers)
    cpu_handle = storage_engine.get_storage_handle(DeviceType.CPU)
    cpu_tensor = cpu_handle.get_tensor()

    try:
        if cpu_tensor.data_ptr() not in _live_hugepage_mappings:
            pytest.skip("hugepage CPU cache allocation fell back on this host")
        assert cpu_tensor.data_ptr() in _live_hugepage_mappings
        worker_tensor = cpu_handle.get_worker_tensor()
        assert isinstance(worker_tensor, HugePageTensorHandle)
    finally:
        HugePageAllocator.free(cpu_handle)


def test_storage_engine_cpu_cache_falls_back_when_hugepage_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    model_config = ModelConfig(
        num_layers=1,
        num_kv_heads=1,
        head_size=128,
        kv_dim=2,
        dtype=torch.bfloat16,
    )
    cache_config = CacheConfig(
        enable_cpu=True,
        enable_ssd=False,
        num_cpu_blocks=8,
        tokens_per_block=16,
        use_hugepage_cpu_buffer=True,
        hugepage_size_bytes=PAGE,
    )
    monkeypatch.setattr(allocator, "_create_hugepage_memfd", _fail_memfd)

    storage_engine = StorageEngine(model_config, cache_config, model_config.num_layers)
    cpu_handle = storage_engine.get_storage_handle(DeviceType.CPU)
    cpu_tensor = cpu_handle.get_tensor()

    assert cpu_tensor.data_ptr() not in _live_hugepage_mappings
    HugePageAllocator.free(cpu_handle)


@pytest.mark.parametrize(
    "register_rc,unregister_rc,pinned,rdma,required,expected",
    [
        (0, 0, True, "ok", False, "huge"),
        (2, 713, False, "ok", False, "fallback"),
        (2, 2, False, "ok", False, "retained"),
        (0, 0, False, "ok", False, "fallback"),
        (0, 0, True, "registration_failed", False, "fallback"),
        (0, 0, True, "registration_failed", True, "strict"),
        (0, 0, True, "cleanup_failed", False, "retained"),
        (0, 713, True, "ok", False, "retained_on_close"),
        (0, 0, True, "unregister_failed", False, "retained_on_close"),
    ],
)
def test_decode_l3_native_ownership(monkeypatch, register_rc, unregister_rc, pinned, rdma, required, expected):
    from flexkv.integration.sglang import comm
    from flexkv.transfer import host_buffer as hb

    events, retained = [], []
    empty = torch.empty
    backing = empty(PAGE * 2, dtype=torch.uint8)
    logical = PAGE + 7

    def alloc(n, dtype, *, page_size_bytes, unmap_at_exit):
        assert (n, dtype, page_size_bytes, unmap_at_exit) == (PAGE * 2, torch.uint8, PAGE, False)
        events.append("map")
        return backing

    def pin(ptr, size, flags):
        assert ptr.value == backing.data_ptr() and size.value == PAGE * 2
        assert flags.value == hb.CUDA_HOST_REGISTER_PORTABLE
        events.append("pin")
        return register_rc

    def unpin(ptr):
        assert ptr.value == backing.data_ptr()
        events.append("unpin")
        return unregister_rc

    def register(tensor, *, backing=None):
        assert tensor.nbytes == logical
        if backing is not None:
            assert tensor.data_ptr() == backing.data_ptr()
            assert backing.nbytes == PAGE * 2
            events.append("rdma-register")
            if rdma in ("registration_failed", "cleanup_failed"):
                raise RuntimeError("RDMA register failed")
        else:
            events.append("ordinary-register")

    def unregister(tensor):
        if tensor.data_ptr() == backing.data_ptr():
            events.append("rdma-unregister")
            return rdma not in ("cleanup_failed", "unregister_failed")
        events.append("ordinary-unregister")

    store = SimpleNamespace(register_buffer=register, unregister_buffer=unregister)
    monkeypatch.setattr(hb, "alloc_hugepage_tensor", alloc)
    monkeypatch.setattr(hb, "free_hugepage_tensor", lambda tensor: events.append("unmap"))
    monkeypatch.setattr(hb, "_retained_decode_arenas", retained)
    monkeypatch.setattr(comm, "_load_cudart", lambda: SimpleNamespace(cudaHostRegister=pin, cudaHostUnregister=unpin))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda tensor: pinned)
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory, **kw: empty(*args, **kw))

    def open_host():
        return hb.DecodeL3HostBuffer.open((logical,), store=store, device=torch.device("cuda:0"),
                                        policy=hb.DecodeL3HostPolicy(PAGE, required), label="test")

    native = ["map", "pin"]
    if not register_rc and pinned:
        native += ["rdma-register", "rdma-unregister"]
    if rdma not in ("cleanup_failed", "unregister_failed"):
        native += ["unpin"]
    if expected in ("retained", "retained_on_close"):
        with pytest.raises(hb.DecodeL3HostRetainedError) as exc:
            if expected == "retained_on_close":
                open_host().release()
            else:
                open_host()
        assert exc.value.nbytes == logical
        assert len(retained) == 1 and retained[0].backing is backing
        assert events == native
    elif expected == "strict":
        with pytest.raises(RuntimeError, match="RDMA register failed"):
            open_host()
        assert events == native + ["unmap"] and not retained
    else:
        host = open_host()
        assert (host.nbytes, host.mapped_bytes) == (logical, PAGE * 2 if expected == "huge" else logical)
        host.release()
        if expected == "fallback":
            native += ["unmap", "ordinary-register", "ordinary-unregister"]
        else:
            native += ["unmap"]
        assert events == native and not retained


@pytest.mark.parametrize("required", [False, True])
def test_decode_l3_mmap_failure_falls_back_only_in_prefer_mode(monkeypatch, required):
    from flexkv.transfer import host_buffer as hb

    def no_pages(*args, **kwargs):
        raise RuntimeError("no free HugePages")

    registered = []
    store = SimpleNamespace(register_buffer=registered.append, unregister_buffer=registered.remove)
    monkeypatch.setattr(hb, "alloc_hugepage_tensor", no_pages)
    options = dict(store=store, device=torch.device("cpu"), policy=hb.DecodeL3HostPolicy(PAGE, required), label="test")
    if required:
        with pytest.raises(RuntimeError, match="no free HugePages"):
            hb.DecodeL3HostBuffer.open((7, 3), **options)
    else:
        host = hb.DecodeL3HostBuffer.open((7, 3), **options)
        assert registered[0] is host.tensor and host.tensor.shape == (7, 3)
        assert host.page_bytes == 0 and host.mapped_bytes == 21
        host.release()
    assert not registered
