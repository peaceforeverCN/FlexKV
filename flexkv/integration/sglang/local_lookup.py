"""Same-host lookup ring, ported from FlexKV !37 (bf5ef68)."""
import ctypes
import logging
import math
import mmap
import os
import stat
import threading
import time
import uuid
from pathlib import Path

import torch
import torch.distributed as dist
from flexkv import c_ext

logger = logging.getLogger(__name__)


class ShmLookupChannel:
    def __init__(self, group):
        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        if not 1 < self.size <= 16:
            raise RuntimeError("shm lookup supports 2..16 ranks")
        names = ("shm_ring_bytes", "shm_ring_publish", "shm_ring_wait",
                 "shm_ring_state", "shm_ring_close")
        if not all(hasattr(c_ext, name) for name in names):
            raise RuntimeError("missing native shm lookup bindings")
        self.source = dist.get_global_rank(group, 0)
        self.seq = 0
        try:
            default_timeout = group._get_backend(torch.device("cpu")).options._timeout.total_seconds()
        except Exception:
            default_timeout = 1800.0
        valid_options = True
        try:
            self.timeout_s = float(os.getenv("FLEXKV_LOCAL_LOOKUP_TIMEOUT_S", str(default_timeout)))
            self.warn_interval = float(os.getenv("FLEXKV_LOCAL_LOOKUP_WARN_INTERVAL_S", "30"))
            valid_options = (math.isfinite(self.timeout_s) and self.timeout_s > 0
                             and math.isfinite(self.warn_interval) and self.warn_interval >= 0)
        except ValueError:
            valid_options = False
        vote = torch.tensor([int(valid_options)], dtype=torch.int32)
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
        if not vote.item():
            raise ValueError("invalid shm lookup timeout/warning configuration on a rank")
        self.addr = None
        self.mm = None
        self.name = None
        self.closed = False
        self._lock = threading.Lock()
        self._exchange_lock = threading.Lock()
        self._inflight = 0
        metadata = [None]
        if self.rank == 0:
            try:
                path = Path("/dev/shm") / ("flexkv-lookup-" + uuid.uuid4().hex)
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                self.name = path
                try:
                    os.ftruncate(fd, c_ext.shm_ring_bytes())
                    self.mm = mmap.mmap(fd, c_ext.shm_ring_bytes())
                finally:
                    os.close(fd)
                metadata[0] = (str(path), c_ext.shm_ring_bytes(), os.getuid())
            except Exception as exc:
                metadata[0] = str(exc)
        dist.broadcast_object_list(metadata, src=self.source, group=group)
        local_ok = True
        try:
            if not isinstance(metadata[0], tuple):
                raise RuntimeError(str(metadata[0]))
            name, length, uid = metadata[0]
            if Path(name).parent != Path("/dev/shm") or length != c_ext.shm_ring_bytes():
                raise RuntimeError("invalid shm lookup metadata")
            self.name = Path(name)
            if self.rank != 0:
                fd = os.open(self.name, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
                try:
                    info = os.fstat(fd)
                    if (not stat.S_ISREG(info.st_mode) or info.st_uid != uid
                            or info.st_size != length or info.st_mode & 0o077):
                        raise RuntimeError("unsafe shm lookup file")
                    self.mm = mmap.mmap(fd, length)
                finally:
                    os.close(fd)
            self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
            if self.addr % 64:
                raise RuntimeError("unaligned shm lookup mapping")
        except Exception:
            local_ok = False
        votes = torch.tensor([int(local_ok)], dtype=torch.int32)
        try:
            dist.all_reduce(votes, op=dist.ReduceOp.MIN, group=group)
        finally:
            self._unlink()
        if not votes.item():
            self.close()
            raise RuntimeError("shm lookup init failed on a rank")

    @staticmethod
    def enabled(profile):
        default = "1" if profile == "dsv41" else "0"
        return os.getenv("FLEXKV_LOCAL_LOOKUP", os.getenv("FLEXKV_LOCAL_LOOKUP_SHM", default)) == "1"

    def exchange(self, result, check_tag=0):
        with self._exchange_lock:
            with self._lock:
                if self.closed or self.addr is None:
                    raise RuntimeError("shm lookup channel closed")
                self._inflight += 1
            try:
                return self._exchange(result, check_tag)
            finally:
                with self._lock:
                    self._inflight -= 1
                    if self.closed and not self._inflight:
                        self._unmap()

    def _wait_native(self, task_id, hit, check_tag):
        def attempt(timeout, stop):
            if self.rank == 0:
                return c_ext.shm_ring_publish(self.addr, self.size, self.seq,
                    task_id, hit, timeout, check_tag, stop)
            return c_ext.shm_ring_wait(self.addr, self.rank, self.seq,
                                      timeout, check_tag, stop)
        interval = self.warn_interval
        if interval <= 0 or self.timeout_s <= interval:
            return attempt(self.timeout_s, True)
        result = attempt(interval, False)
        if result is not None and result is not False:
            return result
        elapsed = interval
        logger.warning("[FlexKV] shm lookup waiting rank=%d seq=%d elapsed=%.1fs", self.rank, self.seq, elapsed)
        started = time.monotonic()
        while True:
            elapsed = interval + time.monotonic() - started
            remaining = max(0.0, self.timeout_s - elapsed)
            result = attempt(min(interval, remaining), remaining <= interval)
            if result is not None and result is not False:
                return result
            logger.warning("[FlexKV] shm lookup waiting rank=%d seq=%d elapsed=%.1fs", self.rank, self.seq, elapsed + interval)

    def _exchange(self, result, check_tag):
        self.seq += 1
        sideband = False
        if self.rank == 0:
            if not isinstance(result, dict) or "task_id" not in result or "hit" not in result:
                return self.fallback()
            sideband = set(result) != {"task_id", "hit"}
            hit = int(result["hit"])
            task_id = int(result["task_id"])
        else:
            task_id = hit = 0
        try:
            values = self._wait_native(task_id, -hit - 1 if sideband else hit, check_tag)
        except RuntimeError as exc:
            if "desync" in str(exc) or "check_tag" in str(exc):
                self.close()
                raise
            return self.fallback()
        if values is None or values is False:
            return self.fallback()
        if self.rank != 0:
            sideband = int(values[1]) < 0
            result = {"task_id": int(values[0]), "hit": -int(values[1]) - 1 if sideband else int(values[1])}
        if sideband:
            payload = [result if self.rank == 0 else None]
            dist.broadcast_object_list(payload, src=self.source, group=self.group)
            result = payload[0]
        return result

    def fallback(self):
        c_ext.shm_ring_close(self.addr)
        boundary, stopped = c_ext.shm_ring_state(self.addr)
        if not stopped:
            raise RuntimeError("shm lookup failed without stop boundary")
        state = torch.tensor([int(boundary), int(self.seq)], dtype=torch.int64)
        low, high = state.clone(), state.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN, group=self.group)
        dist.all_reduce(high, op=dist.ReduceOp.MAX, group=self.group)
        if low.tolist() != high.tolist() or int(low[1]) != int(low[0]) + 1:
            raise RuntimeError("shm lookup fallback sequence desync")
        self.close()
        return None

    def _unlink(self):
        if self.rank == 0 and self.name is not None:
            try:
                self.name.unlink()
            except FileNotFoundError:
                pass

    def _unmap(self):
        self.addr = None
        if self.mm is not None:
            self.mm.close()
            self.mm = None

    def close(self):
        with self._lock:
            if self.closed:
                return
            self.closed = True
            if self.addr is not None:
                c_ext.shm_ring_close(self.addr)
            if not self._inflight:
                self._unmap()
            self._unlink()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
