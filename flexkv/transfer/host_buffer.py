from __future__ import annotations

import ctypes
import math
import os
import time
import weakref
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np
import torch

from flexkv.common.debug import flexkv_logger
from flexkv.storage.allocator import (
    DEFAULT_HUGE_PAGE_SIZE,
    alloc_hugepage_tensor,
    free_hugepage_tensor,
)

_cudart = None
_cudart_load_error: Optional[OSError] = None


def _get_cudart():
    global _cudart
    global _cudart_load_error

    if _cudart is None and _cudart_load_error is None:
        try:
            _cudart = ctypes.CDLL("libcudart.so")
        except OSError as e:
            _cudart_load_error = e

    if _cudart is None:
        raise RuntimeError(f"libcudart.so is unavailable: {_cudart_load_error}")
    return _cudart


def cuda_host_registration_available() -> bool:
    try:
        _get_cudart()
    except RuntimeError:
        return False
    return True


# Portable + Mapped: required for custom D2H kernels that store into host pointers.
CUDA_HOST_REGISTER_PORTABLE = 0x01
CUDA_HOST_REGISTER_MAPPED = 0x02
CUDA_HOST_ALLOC_PORTABLE = 0x01
CUDA_HOST_ALLOC_MAPPED = 0x02


_FLEXKV_CUDAHOST_REGISTER_PORTABLE = 1  # cudaHostRegisterPortable
_FLEXKV_CUDAHOST_CHUNK_SAFETY_MARGIN_BYTES = 4 * 1024  # 4 KiB cushion for CUDA internal alignment


def _get_cudahost_chunk_bytes() -> int:
    chunk_gb = float(os.getenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", "0"))
    if chunk_gb <= 0:
        return 0  # no chunking
    chunk = int(chunk_gb * (1024 ** 3)) - _FLEXKV_CUDAHOST_CHUNK_SAFETY_MARGIN_BYTES
    # Round down to 4 KiB page boundary
    return chunk & ~0xFFF


def cudaHostRegister(tensor: torch.Tensor) -> None:
    """Register a CPU tensor with CUDA, optionally in chunks of FLEXKV_CUDAHOST_CHUNK_SIZE_GB.

    Chunked registration keeps each cudaHostRegister call under the configured size,
    which avoids failures on very large buffers. When the chunk size is 0 (default)
    the whole tensor is registered in a single call.
    """
    cudart = _get_cudart()
    ptr_base = tensor.data_ptr()
    total_size = tensor.numel() * tensor.element_size()
    flags = CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_MAPPED
    chunk_size = _get_cudahost_chunk_bytes()

    if chunk_size == 0 or total_size <= chunk_size:
        ret = cudart.cudaHostRegister(
            ctypes.c_void_p(ptr_base), ctypes.c_size_t(total_size), ctypes.c_uint(flags)
        )
        if ret != 0:
            raise RuntimeError(f"cudaHostRegister failed with error code {ret}")
        return

    for offset in range(0, total_size, chunk_size):
        size = min(chunk_size, total_size - offset)
        ret = cudart.cudaHostRegister(
            ctypes.c_void_p(ptr_base + offset), ctypes.c_size_t(size), ctypes.c_uint(flags)
        )
        if ret != 0:
            # Roll back already-registered chunks so we don't leak registrations.
            for done in range(0, offset, chunk_size):
                cudart.cudaHostUnregister(ctypes.c_void_p(ptr_base + done))
            raise RuntimeError(
                f"cudaHostRegister failed at offset={offset} bytes with error code {ret}"
            )


def cudaHostUnregister(tensor: torch.Tensor) -> None:
    """Unregister a CPU tensor from CUDA, matching the chunked register layout."""
    cudart = _get_cudart()
    ptr_base = tensor.data_ptr()
    total_size = tensor.numel() * tensor.element_size()
    chunk_size = _get_cudahost_chunk_bytes()

    if chunk_size == 0 or total_size <= chunk_size:
        cudart.cudaHostUnregister(ctypes.c_void_p(ptr_base))
        return

    for offset in range(0, total_size, chunk_size):
        ret = cudart.cudaHostUnregister(ctypes.c_void_p(ptr_base + offset))
        if ret != 0:
            flexkv_logger.warning(
                f"cudaHostUnregister failed at offset={offset} bytes, "
                f"error code {ret} (ignored)"
            )

def safe_cuda_host_unregister(tensor: torch.Tensor, label: str = "") -> None:
    """Best-effort unregister; never raises (idempotent shutdown helper)."""
    suffix = f" ({label})" if label else ""
    try:
        size_gb = tensor.numel() * tensor.element_size() / (1024 ** 3)
        ptr = int(tensor.data_ptr())
        # Print before/after so test.log still sees progress even if logger
        # handlers are torn down mid-unpin.
        flexkv_logger.info(
            f"[host_buffer] cudaHostUnregister begin {suffix}: "
            f"ptr=0x{ptr:x} size={size_gb:.3f} GiB",
        )
        cudaHostUnregister(tensor)
        msg = (
            f"[host_buffer] cudaHostUnregister ok {suffix}: "
            f"ptr=0x{ptr:x} size={size_gb:.3f} GiB"
        )
        flexkv_logger.info(msg)
    except Exception as e:
        msg = f"[host_buffer] cudaHostUnregister failed{suffix}: {e}"
        flexkv_logger.warning(msg)



@dataclass
class HostBufferHandle:
    tensor: torch.Tensor
    is_hugepage: bool = False
    is_cuda_registered: bool = False

    def __post_init__(self) -> None:
        if self.is_cuda_registered and not self.is_hugepage:
            raise ValueError("CUDA-registered host buffer must be HugePage-backed")

    @classmethod
    def pinned(cls, tensor: torch.Tensor) -> HostBufferHandle:
        return cls(tensor=tensor)

    @classmethod
    def hugepage(cls, tensor: torch.Tensor) -> HostBufferHandle:
        return cls(tensor=tensor, is_hugepage=True, is_cuda_registered=True)

    def release(self) -> None:
        if not self.is_hugepage:
            return

        if self.is_cuda_registered:
            try:
                cudaHostUnregister(self.tensor)
            except Exception as e:
                flexkv_logger.warning(
                    f"[host_buffer] release hugepage host buffer: cuda unregister failed ({e})"
                )
            self.is_cuda_registered = False

        free_hugepage_tensor(self.tensor)
        flexkv_logger.info("[host_buffer] release hugepage host buffer")
        self.is_hugepage = False


def alloc_mapped_host_tensor(num_elements: int, dtype: torch.dtype) -> torch.Tensor:
    """cudaHostAlloc(PORTABLE|MAPPED) buffer writable from device kernels."""
    cudart = _get_cudart()
    num_bytes = num_elements * dtype.itemsize
    host_ptr = ctypes.c_void_p()
    flags = CUDA_HOST_ALLOC_PORTABLE | CUDA_HOST_ALLOC_MAPPED
    err = cudart.cudaHostAlloc(
        ctypes.byref(host_ptr),
        ctypes.c_size_t(num_bytes),
        ctypes.c_uint(flags),
    )
    if err != 0:
        raise RuntimeError(f"cudaHostAlloc(mapped) failed with error code {err}")

    buf_type = ctypes.c_uint8 * num_bytes
    raw = buf_type.from_address(host_ptr.value)
    np_arr = np.frombuffer(raw, dtype=np.uint8, count=num_bytes)
    tensor = (
        torch.frombuffer(np_arr, dtype=torch.uint8, count=num_bytes)
        .view(dtype)[:num_elements]
    )
    weakref.finalize(tensor, lambda p=host_ptr: cudart.cudaFreeHost(p))
    return tensor


def _allocate_pinned_cpu_tensor(num_elements: int, dtype: torch.dtype) -> HostBufferHandle:
    return HostBufferHandle.pinned(alloc_mapped_host_tensor(num_elements, dtype))


def _fallback_to_pinned(
    num_elements: int,
    dtype: torch.dtype,
    reason: Exception,
) -> HostBufferHandle:
    flexkv_logger.warning(
        f"[host_buffer] fallback to pinned host buffer ({reason})"
    )
    return _allocate_pinned_cpu_tensor(num_elements, dtype)


def allocate_host_buffer(
    num_elements: int,
    dtype: torch.dtype,
    use_hugepage: bool,
    hugepage_size_bytes: int,
) -> HostBufferHandle:
    if not use_hugepage:
        return _allocate_pinned_cpu_tensor(num_elements, dtype)

    flexkv_logger.info("[host_buffer] attempt hugepage host buffer")

    hugepage_buf = None
    try:
        hugepage_buf = alloc_hugepage_tensor(
            num_elements=num_elements,
            dtype=dtype,
            page_size_bytes=hugepage_size_bytes,
        )
        cudaHostRegister(hugepage_buf)
    except Exception as e:
        if hugepage_buf is not None:
            free_hugepage_tensor(hugepage_buf)
        return _fallback_to_pinned(num_elements, dtype, e)

    flexkv_logger.info(
        f"[host_buffer] hugepage host buffer ready: "
        f"{hugepage_buf.numel() * hugepage_buf.element_size() / (1024 ** 3):.3f} GB"
    )
    return HostBufferHandle.hugepage(hugepage_buf)


@dataclass(frozen=True)
class DecodeL3HostPolicy:
    page_bytes: int = 0
    require_hugepage: bool = False

    @classmethod
    def from_env(cls) -> DecodeL3HostPolicy:
        use = os.getenv("FLEXKV_DECODE_L3_USE_HUGEPAGE_HOST_BUFFER", "0")
        require = os.getenv("FLEXKV_DECODE_L3_REQUIRE_HUGEPAGE_HOST_BUFFER", "0")
        if use not in ("0", "1") or require not in ("0", "1"):
            raise ValueError("Decode L3 HugePage switches must be 0 or 1")
        if use == "0":
            if require == "1":
                raise ValueError("Decode L3 HugePage require mode needs HugePage enabled")
            return cls()
        page_bytes = int(os.getenv("FLEXKV_HUGEPAGE_SIZE_BYTES", str(DEFAULT_HUGE_PAGE_SIZE)))
        if page_bytes <= os.sysconf("SC_PAGE_SIZE") or page_bytes & (page_bytes - 1):
            raise ValueError("FLEXKV_HUGEPAGE_SIZE_BYTES must be a power of two larger than the base page")
        return cls(page_bytes, require == "1")


class DecodeL3HostRetainedError(RuntimeError):
    def __init__(self, label, nbytes, mapped_bytes):
        super().__init__(f"Decode L3 {label}: native ownership not cleared; retaining {mapped_bytes} bytes until exit")
        self.nbytes = nbytes
        self.mapped_bytes = mapped_bytes


_retained_decode_arenas = []
_CUDA_HOST_MEMORY_NOT_REGISTERED = 713


@dataclass
class DecodeL3HostBuffer:
    """Own the logical tensor, its mmap root and both native registrations."""

    tensor: torch.Tensor
    store: object
    device: torch.device
    label: str
    backing: torch.Tensor | None = None
    page_bytes: int = 0
    _cuda_unregister: Callable[[ctypes.c_void_p], int] | None = None
    _cuda_registered: bool = False
    _store_attempted: bool = False

    @property
    def nbytes(self):
        return self.tensor.nbytes

    @property
    def mapped_bytes(self):
        return self.backing.nbytes if self.backing is not None else self.nbytes

    def _pin(self):
        # Use the same runtime as the GLM5.3 copy path. Register the whole arena:
        # an existing 2D copy can span multiple pages and must not cross CUDA
        # registration boundaries.
        from flexkv.integration.sglang.comm import _load_cudart

        cudart = _load_cudart()
        register, unregister = cudart.cudaHostRegister, cudart.cudaHostUnregister
        with torch.cuda.device(self.device):
            ptr = ctypes.c_void_p(self.backing.data_ptr())
            self._cuda_unregister = unregister
            rc = register(ptr, ctypes.c_size_t(self.mapped_bytes), ctypes.c_uint(CUDA_HOST_REGISTER_PORTABLE))
            if rc != 0:
                raise RuntimeError(f"cudaHostRegister failed with CUDA error {rc}")
            self._cuda_registered = True
            if not self.tensor.is_pinned() or not self.tensor.view(-1)[-1:].is_pinned():
                raise RuntimeError("Torch does not see the registered HugePage arena as pinned")

    def release(self):
        """Call only after all GET/PUT calls and CUDA fences have drained."""
        try:
            if self._store_attempted:
                if self.store.unregister_buffer(self.tensor) is False:
                    raise RuntimeError("Mooncake arena unregister failed")
                self._store_attempted = False
            if self._cuda_unregister is not None:
                with torch.cuda.device(self.device):
                    rc = self._cuda_unregister(ctypes.c_void_p(self.backing.data_ptr()))
                # A failed register may already have taken effect. Only a
                # successful unregister or definite absence clears ownership.
                if rc != 0 and (self._cuda_registered or rc != _CUDA_HOST_MEMORY_NOT_REGISTERED):
                    raise RuntimeError(f"cudaHostUnregister failed with CUDA error {rc}")
                self._cuda_unregister = None
            if self.backing is not None:
                free_hugepage_tensor(self.backing)
                self.backing = None
        except BaseException as exc:
            _retained_decode_arenas.append(self)
            raise DecodeL3HostRetainedError(self.label, self.nbytes, self.mapped_bytes) from exc

    @classmethod
    def open(cls, shape, *, store, device, policy: DecodeL3HostPolicy, label, cancelled=None):
        def check_cancelled():
            if cancelled is not None and cancelled():
                raise TimeoutError(f"Decode L3 {label}: arena allocation was abandoned")

        check_cancelled()
        nbytes = math.prod(shape)
        page = policy.page_bytes
        if page:
            buf = None
            backing = None
            try:
                mapped_bytes = ((nbytes + page - 1) // page) * page
                backing = alloc_hugepage_tensor(
                    mapped_bytes, torch.uint8, page_size_bytes=page, unmap_at_exit=False,
                )
                buf = cls(backing[:nbytes].view(shape), store, device, label, backing, page)
                check_cancelled()
                if device.type == "cuda":
                    buf._pin()
                check_cancelled()
                buf._register()
            except BaseException as exc:
                if buf is not None:
                    buf.release()
                elif backing is not None:
                    free_hugepage_tensor(backing)
                if policy.require_hugepage or not isinstance(exc, Exception):
                    raise
                check_cancelled()  # No ordinary-pinned replacement after startup expired.
                flexkv_logger.warning(f"[decode_l3] {label}: HugePage fallback ({exc})")
            else:
                buf._log_ready()
                return buf

        check_cancelled()
        tensor = torch.empty(shape, dtype=torch.uint8, pin_memory=device.type == "cuda")
        buf = cls(tensor, store, device, label)
        try:
            check_cancelled()
            buf._register()
        except BaseException:
            buf.release()
            raise
        buf._log_ready()
        return buf

    def _register(self):
        self._store_attempted = True
        if self.backing is not None:
            result = self.store.register_buffer(self.tensor, backing=self.backing)
        else:
            result = self.store.register_buffer(self.tensor)
        if result is False:
            raise RuntimeError("Mooncake arena registration failed")

    def _log_ready(self):
        backing = f"hugetlb/{self.page_bytes}" if self.page_bytes else (
            "ordinary-pinned" if self.device.type == "cuda" else "ordinary"
        )
        flexkv_logger.info(
            f"[decode_l3] {self.label}: backing={backing}, logical_bytes={self.nbytes}, "
            f"registered_bytes={self.mapped_bytes}"
        )
