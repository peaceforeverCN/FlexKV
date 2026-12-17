"""Pickle-safe prefetch protocol. All positions are absolute token offsets."""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple


def legacy_prefetch_key_contract() -> dict:
    """The production prefetch boundary, not a native ABI or worker capability."""
    from flexkv.common.hash_utils import HASH_BITS_LEGACY, XXH64_PROTOCOL

    return dict(schema_version=1, key_protocol=XXH64_PROTOCOL,
                key_width_bytes=HASH_BITS_LEGACY // 8, lane_order="single-u64",
                wide_prefetch_supported=False)


def validate_prefetch_key_contract(contract) -> dict:
    expected = legacy_prefetch_key_contract()
    if (type(contract) is not dict or contract.keys() != expected.keys()
            or any(type(contract[k]) is not type(v) or contract[k] != v
                   for k, v in expected.items())):
        raise RuntimeError("unsupported or malformed prefetch key contract")
    return contract


class PrefetchCapacityExhausted(RuntimeError):
    """Expected admission stop when existing prefixes exhaust the pin budget."""


@dataclass(frozen=True)
class PrefetchHandle:
    epoch: str
    session_id: int


class PrefetchSessionCapacityExhausted(RuntimeError):
    """No session was created because all session slots are occupied."""


class PrefetchAdmissionClosed(RuntimeError):
    """No session was created because the coordinator stopped accepting."""


MAX_PREFETCH_CAP_TARGETS = 1024


def validate_prefetch_cap_targets(cap_targets, handles):
    """Validate the optional progress field before any session is changed."""
    if not isinstance(cap_targets, (tuple, list)) or len(cap_targets) > MAX_PREFETCH_CAP_TARGETS:
        raise ValueError("invalid prefetch cap batch")
    allowed = frozenset(handles)
    seen = set()
    validated = []
    for record in cap_targets:
        if not isinstance(record, (tuple, list)) or len(record) != 2:
            raise ValueError("invalid prefetch cap record")
        handle, end = record
        if (not isinstance(handle, PrefetchHandle) or type(handle.epoch) is not str
                or type(handle.session_id) is not int or handle.session_id < 0
                or type(end) is not int or end < 0 or handle not in allowed or handle in seen):
            raise ValueError("invalid or out-of-batch prefetch cap target")
        seen.add(handle)
        validated.append((handle, end))
    return tuple(validated)


@dataclass(frozen=True)
class PrefetchAdmissionResult:
    state: str
    handle: Optional[PrefetchHandle] = None


@dataclass(frozen=True)
class PrefetchTicketAdmission:
    ticket: int
    state: str


@dataclass(frozen=True)
class PrefetchOptions:
    policy: str = "wait_complete"
    chunk_max_blocks: int = 128
    max_inflight_chunks: int = 2
    timeout_base_s: float = 2.0
    timeout_per_ki_token_s: float = 0.1
    timeout_max_s: float = 30.0
    timeout_budget_s: Optional[float] = None
    candidate_start_token: int = 0
    swa_aware: bool = False
    min_load_tokens: int = 0
    bootstrap_query: bool = False
    mamba_aware: bool = False
    fallback_on_timeout: bool = False

    def validate(self) -> None:
        from .policy import get_policy

        get_policy(self.policy)
        if self.mamba_aware and self.swa_aware:
            raise ValueError("Joint SWA+Mamba prefetch is not supported")
        if not isinstance(self.fallback_on_timeout, bool):
            raise ValueError("fallback_on_timeout must be a boolean")
        if not isinstance(self.bootstrap_query, bool):
            raise ValueError("bootstrap_query must be a boolean")
        for name in ("chunk_max_blocks", "max_inflight_chunks"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.candidate_start_token, bool)
            or not isinstance(self.candidate_start_token, int)
            or self.candidate_start_token < 0
        ):
            raise ValueError("candidate_start_token must be a nonnegative integer")
        if (isinstance(self.min_load_tokens, bool)
                or not isinstance(self.min_load_tokens, int) or self.min_load_tokens < 0):
            raise ValueError("min_load_tokens must be a nonnegative integer")
        for name in (
            "timeout_base_s",
            "timeout_per_ki_token_s",
            "timeout_max_s",
            "timeout_budget_s",
        ):
            value = getattr(self, name)
            if value is None and name == "timeout_budget_s":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")

    def budget(self, candidate_tokens: int) -> float:
        if self.timeout_budget_s is not None:
            return self.timeout_budget_s
        return min(
            self.timeout_max_s,
            self.timeout_base_s + self.timeout_per_ki_token_s * candidate_tokens / 1024,
        )


@dataclass(frozen=True)
class PrefetchSnapshot:
    handle: PrefetchHandle
    version: int
    state: str
    terminal: bool
    outcome: Optional[str]
    stop_reason: Optional[str]
    planned_end_token: Optional[int]
    reusable_prefix_end_token: int
    l3_loaded_spans: Tuple[Tuple[int, int], ...]
    inflight_chunks: int
    inflight_bytes: int
    submitted_chunks: int
    sealed_submit_seq: Optional[int]
    lease_valid: bool
    error: Optional[str] = None
    query_latency_s: Optional[float] = None
    read_started_at: Optional[float] = None
    read_latency_s: Optional[float] = None
    planned_start_token: int = 0
    read_complete: bool = False
    storage_metrics: Optional[Dict[str, float]] = None
    read_claimed: Optional[bool] = None
    applied_target_cap: Optional[int] = None

    @classmethod
    def expired(cls, handle: PrefetchHandle) -> "PrefetchSnapshot":
        """Tombstone for an unknown lease; never acknowledges an applied cap."""
        return cls(
            handle=handle, version=0, state="expired", terminal=True,
            outcome="expired", stop_reason=None, planned_end_token=None,
            reusable_prefix_end_token=0, l3_loaded_spans=(), inflight_chunks=0,
            inflight_bytes=0, submitted_chunks=0, sealed_submit_seq=None, lease_valid=False,
        )

    @property
    def loaded_tokens(self) -> int:
        return sum(end - begin for begin, end in self.l3_loaded_spans)


@dataclass(frozen=True)
class PrefetchCapabilities:
    protocol_version: int = 1
    policies: Tuple[str, ...] = ("wait_complete", "timeout", "best_effort")
    stop_and_drain: bool = True
    partial_dense: bool = True
    partial_swa_checkpoints: bool = False
    admission_observation: bool = False
    storage_metrics_observation: bool = False
    partial_mamba_checkpoints: bool = False
    recs_target_cap: bool = False
    recs_owner_samples: bool = False
