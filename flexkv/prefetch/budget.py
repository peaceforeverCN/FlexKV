"""Pool-wide prefetch byte policy shared by backend and serving adapters."""

from dataclasses import dataclass
import math
from typing import Optional


DEFAULT_PREFETCH_MAX_PINNED_BYTES = 128 * 1024**3


@dataclass(frozen=True)
class PrefetchBudget:
    tokens_per_block: int
    block_bytes: int
    swa_slot_bytes: int
    byte_limit: int
    mamba_slot_bytes: int = 0


def resolve_prefetch_budget(model, cache, *, cpu_blocks: Optional[int] = None,
                            swa_aware: bool = True) -> PrefetchBudget:
    from flexkv.common.config import (
        GLOBAL_CONFIG_FROM_ENV,
        RankInfo,
        block_size_in_bytes_for_cache,
    )

    configured_limit = cache.prefetch_max_pinned_bytes
    if isinstance(configured_limit, bool) or not isinstance(configured_limit, int) or configured_limit <= 0:
        raise ValueError("prefetch_max_pinned_bytes must be a positive integer")
    replicas = 1
    if model.num_kv_heads == 1 and GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode == "all_write":
        replicas = model.effective_tp_size_per_node
    block_bytes = replicas * block_size_in_bytes_for_cache(model, cache, RankInfo(model))
    swa_bytes = 0
    swa = cache.swa
    if swa_aware and swa is not None and swa.enabled:
        if swa.multi_group and swa.snapshot_bytes is None:
            raise ValueError("multi-group SWA prefetch requires registered snapshot geometry")
        swa_bytes = replicas * (
            swa.snapshot_bytes
            or swa.num_swa_layers * cache.tokens_per_block * swa.bytes_per_token_per_layer
        )
    if cpu_blocks is None:
        cpu_blocks = cache.num_cpu_blocks
    if isinstance(cpu_blocks, bool) or not isinstance(cpu_blocks, int) or cpu_blocks < 0:
        raise ValueError("cpu_blocks must be a nonnegative integer")
    capacity_blocks = max(0, cpu_blocks // 2 - 1)
    limit = min(configured_limit, capacity_blocks * block_bytes)
    mamba = getattr(cache, "mamba", None)
    state_bytes = int(mamba.snapshot_bytes or 0) if getattr(mamba, "enabled", False) else 0
    return PrefetchBudget(cache.tokens_per_block, block_bytes, swa_bytes, limit, state_bytes)


DEFAULT_STORAGE_BW_BPS = 4e9
DEFAULT_STALL_THRESHOLD_S = 1.0


@dataclass(frozen=True)
class StorageRuntimeMetrics:
    bw_eff_bps: float = DEFAULT_STORAGE_BW_BPS
    native_bw_bps: float = 0.0
    reserved_bytes: int = 0
    tail_excess_s: float = 0.0
    stall_ewma: float = 0.0
    wasted_bytes: int = 0
    completed_bytes: int = 0
    stalled_chunks: int = 0

    @property
    def scheduler_visible_bw_bps(self) -> float:
        return self.bw_eff_bps

    @property
    def wasted_fetch_ratio(self) -> float:
        return self.wasted_bytes / max(1, self.completed_bytes + self.wasted_bytes)


class RobustStorageBandwidthTracker:
    def __init__(self, *, initial_bw_bps=DEFAULT_STORAGE_BW_BPS, window=32,
                 alpha=0.2, stall_threshold_s=DEFAULT_STALL_THRESHOLD_S):
        if not (math.isfinite(initial_bw_bps) and initial_bw_bps > 0
                and window >= 4 and 0 < alpha <= 1
                and math.isfinite(stall_threshold_s) and stall_threshold_s > 0):
            raise ValueError("invalid storage tracker settings")
        self.stall_threshold_s = stall_threshold_s
        self._alpha = alpha
        self._bucket_size = max(1, (window + 3) // 4)
        self._bucket_index = self._bucket_count = 0
        self._bucket0 = self._bucket1 = self._bucket2 = self._bucket3 = 0.0
        self._visible_ewma = initial_bw_bps
        self._consecutive_fast = self._consecutive_slow = 0
        self.dev_s = 0.0
        self.scheduler_visible_bw_bps = initial_bw_bps
        self.native_bw_bps = 0.0
        self.stall_ewma = 0.0
        self.wasted_bytes = self.completed_bytes = 0

    @property
    def bw_eff_bps(self):
        return self.scheduler_visible_bw_bps

    def stall_limit(self, expected_s):
        return max(self.stall_threshold_s, 3 * expected_s)

    def note_stall(self):
        self.stall_ewma += self._alpha * (1 - self.stall_ewma)

    def _update_visible(self, bw, *, regime_shift=False):
        if regime_shift:
            self._bucket0 = min(self._bucket0, max(bw, 0.5 * self._bucket0))
            self._bucket1 = min(self._bucket1, max(bw, 0.5 * self._bucket1))
            self._bucket2 = min(self._bucket2, max(bw, 0.5 * self._bucket2))
            self._bucket3 = min(self._bucket3, max(bw, 0.5 * self._bucket3))
            self._visible_ewma = max(bw, 0.1 * self._visible_ewma)
        else:
            if bw < 0.5 * self.scheduler_visible_bw_bps:
                self._bucket0 *= 0.75
                self._bucket1 *= 0.75
                self._bucket2 *= 0.75
                self._bucket3 *= 0.75
            self._visible_ewma += self._alpha * (bw - self._visible_ewma)
        if self._bucket_count == self._bucket_size:
            self._bucket_index = (self._bucket_index + 1) & 3
            self._bucket_count = 0
            setattr(self, "_bucket" + str(self._bucket_index), 0.0)
        self._bucket_count += 1
        name = "_bucket" + str(self._bucket_index)
        setattr(self, name, max(getattr(self, name), bw))
        self.scheduler_visible_bw_bps = max(
            self._visible_ewma, self._bucket0, self._bucket1, self._bucket2, self._bucket3
        )

    def record_chunk(self, nbytes, elapsed_s, *, committed_bytes, expected_s=None,
                     native_bw_bps=0.0, read_failed=False, timed_out=False,
                     stall_observed=False):
        if (nbytes < 0 or not 0 <= committed_bytes <= nbytes
                or not math.isfinite(elapsed_s) or elapsed_s < 0):
            raise ValueError("invalid storage completion sample")
        self.completed_bytes += committed_bytes
        self.wasted_bytes += nbytes - committed_bytes
        if expected_s is None:
            expected_s = nbytes / self.bw_eff_bps
        slow = elapsed_s > self.stall_limit(expected_s)
        fault = slow or timed_out or read_failed or stall_observed
        residual = max(0.0, elapsed_s - expected_s)
        if read_failed or timed_out:
            residual = max(residual, expected_s)
        self.dev_s += 0.5 * (residual - self.dev_s)
        if self.dev_s < 1e-6:
            self.dev_s = 0.0
        if fault:
            if not stall_observed:
                self.note_stall()
        else:
            self.stall_ewma *= 1 - self._alpha
            if self.stall_ewma < 1e-6:
                self.stall_ewma = 0.0
        if not (read_failed or timed_out or stall_observed) and elapsed_s > 0:
            bw = nbytes / elapsed_s
            fast = (math.isfinite(bw) and bw > 4 * self.bw_eff_bps
                    and committed_bytes == nbytes and not slow)
            self._consecutive_fast = self._consecutive_fast + 1 if fast else 0
            if self._consecutive_fast >= 3:
                self._update_visible(min(bw, 2 * self.bw_eff_bps))
                self._consecutive_slow = 0
            elif bw > 0 and math.isfinite(bw) and bw <= 4 * self.bw_eff_bps:
                if slow and bw < 0.25 * self.bw_eff_bps:
                    self._consecutive_slow += 1
                    if self._consecutive_slow >= 2:
                        self._update_visible(bw, regime_shift=True)
                else:
                    self._consecutive_slow = 0
                    self._update_visible(bw)
            else:
                self._consecutive_slow = 0
            if not slow and native_bw_bps > 0 and math.isfinite(native_bw_bps):
                if not self.native_bw_bps:
                    self.native_bw_bps = native_bw_bps
                elif 0.25 * self.native_bw_bps <= native_bw_bps <= 4 * self.native_bw_bps:
                    self.native_bw_bps += self._alpha * (native_bw_bps - self.native_bw_bps)
        else:
            self._consecutive_fast = self._consecutive_slow = 0

    def metrics(self, *, reserved_bytes=0, stalled_chunks=0):
        return StorageRuntimeMetrics(
            bw_eff_bps=self.bw_eff_bps, native_bw_bps=self.native_bw_bps,
            reserved_bytes=reserved_bytes, tail_excess_s=2.0 * self.dev_s,
            stall_ewma=self.stall_ewma, wasted_bytes=self.wasted_bytes,
            completed_bytes=self.completed_bytes, stalled_chunks=stalled_chunks,
        )
