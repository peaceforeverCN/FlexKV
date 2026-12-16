"""
mooncake_store_keys.py
----------------------
Single source of truth for Mooncake-store key suffixes used across the
FlexKV ↔ mooncake-store integration.

Pool namespaces are independent:

* ``KV``    – full KV-cache blocks (default FlexKV traffic).
* ``SWA``   – sliding-window attention snapshot (one tail block per window).
* ``MAMBA`` – complete recurrent checkpoint at an exact prefix boundary.

Indexer data is stored inside the KV block payload, not as a separate key.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from numbers import Integral
from typing import Any, Optional, Union

import numpy as np


class PoolKind(str, Enum):
    KV = "FlexKV"
    SWA = "FlexKV_swa"
    MAMBA = "FlexKV_mamba"


# Store protocol tags are part of the object-key contract, not layout suffixes.
XXH64_STORE_PROTOCOL = "xxh64-v1"
XXH3_128_STORE_PROTOCOL = "xxh3-128-v1"


@dataclass(frozen=True)
class StoreHash128:
    """An entire XXH3-128 v1 digest, not a widened XXH64 scalar."""

    value: int

    def __post_init__(self) -> None:
        if (isinstance(self.value, bool) or not isinstance(self.value, Integral)
                or not 0 <= int(self.value) < (1 << 128)):
            raise ValueError("Expected an unsigned 128-bit Store digest")


StoreHash = Union[int, str, StoreHash128]
StoreHashes = Union[np.ndarray, list[str], list[StoreHash128]]


def store_hash_bits(key_protocol: str, kind: PoolKind = PoolKind.KV) -> int:
    if key_protocol == XXH64_STORE_PROTOCOL:
        return 64
    if key_protocol == XXH3_128_STORE_PROTOCOL:
        if kind != PoolKind.KV:
            raise ValueError("XXH3-128 Mooncake Store keys are supported only for FULL KV")
        return 128
    raise ValueError("Unknown Mooncake Store key protocol")


def _legacy_hash_text(block_hash: Union[int, str]) -> str:
    if isinstance(block_hash, str):
        text = block_hash.strip()
        if text.startswith(("xxh3-128-v", "xxh64-v")) and ":" in text:
            raise ValueError("Versioned Mooncake Store keys require a typed digest")
        if text.startswith("["):
            raise ValueError("Legacy Mooncake Store does not accept stringified hash rows")
        # Preserve spellings such as "0007", but never accept a wider decimal
        # digest just because a caller stringified it before reaching Store.
        decimal = text[1:] if text[:1] in ("-", "+") else text
        if decimal.isascii() and decimal.isdecimal():
            significant = decimal.lstrip("0")
            limit = "9223372036854775808" if text.startswith("-") else "18446744073709551615"
            if (len(significant) > len(limit)
                    or len(significant) == len(limit) and significant > limit):
                raise ValueError("Legacy Mooncake Store hash does not fit in 64 bits")
        return str(block_hash)
    if isinstance(block_hash, bool) or not isinstance(block_hash, Integral):
        raise ValueError("Legacy Mooncake Store requires a 64-bit scalar or legacy string")
    value = int(block_hash)
    if not -(1 << 63) <= value < (1 << 64):
        raise ValueError("Legacy Mooncake Store hash does not fit in 64 bits")
    return str(value)


def store_hashes_for_keys(
    hashes, key_protocol: str, count: int, kind: PoolKind = PoolKind.KV,
) -> StoreHashes:
    """Validate the whole batch and decode exactly one digest per block/slot."""
    if store_hash_bits(key_protocol, kind) == 128:
        if (not isinstance(hashes, np.ndarray) or hashes.dtype != np.uint64
                or hashes.shape != (count, 2)):
            raise ValueError("XXH3-128 Mooncake Store requires one [low, high] uint64 row per block")
        from flexkv.common.hash_utils import hash128_row_to_int, require_hash128_native

        require_hash128_native()
        return [StoreHash128(hash128_row_to_int(row)) for row in hashes]
    if (not isinstance(hashes, (list, tuple, np.ndarray))
            or (isinstance(hashes, np.ndarray) and hashes.ndim != 1)
            or len(hashes) != count):
        raise ValueError("Legacy Mooncake Store requires one scalar hash per block")
    if isinstance(hashes, np.ndarray) and hashes.dtype in (np.int64, np.uint64):
        # The common native path is validated by shape/dtype without allocating
        # a second list or preformatting blocks that the planner never queries.
        return hashes
    return [_legacy_hash_text(digest) for digest in hashes]


def store_sequence_hashes(
    sequence, key_protocol: str, kind: PoolKind = PoolKind.KV,
) -> StoreHashes:
    expected_bits = store_hash_bits(key_protocol, kind)
    bits = getattr(sequence, "hash_bits", 64)
    if type(bits) is not int or bits != expected_bits:
        raise ValueError("Mooncake Store sequence hash protocol mismatch")
    return store_hashes_for_keys(sequence.block_hashes, key_protocol, sequence.num_blocks, kind)


def build_layout_fingerprint(model_config: Any, cache_config: Any = None) -> str:
    """Deterministic short fingerprint isolating model/PP/layer-group/Mamba layouts."""
    parts = [
        f"L={getattr(model_config, 'num_layers', 0)}",
        f"kvd={getattr(model_config, 'kv_dim', 1)}",
        f"pp={getattr(model_config, 'pp_size', 1)}",
        f"tp={getattr(model_config, 'tp_size', 1)}",
        f"dt={getattr(model_config, 'dtype', '')}",
        f"pp_l={getattr(model_config, 'pp_stage_num_layers', None)}",
        f"pp_g={getattr(model_config, 'pp_stage_group_counts', None)}",
    ]
    lgs = getattr(model_config, "layer_groups", None) or []
    parts.append(
        "lg=" + ",".join(
            f"{g.num_layers}:{g.num_kv_heads}:{g.head_size}:{g.compress_ratio}:{g.dtype}:{g.layer_indices}"
            for g in lgs
        )
    )
    replicated = [i for i, g in enumerate(lgs) if g.tp_replicated]
    if replicated:
        parts.append(f"tp_replicated={replicated}")
    if cache_config is not None:
        parts.append(f"tpb={getattr(cache_config, 'tokens_per_block', 0)}")
        mcfg = getattr(cache_config, "mamba", None)
        if mcfg is not None and getattr(mcfg, "enabled", False):
            mlgs = getattr(mcfg, "layer_groups", None) or []
            parts.append(
                f"mamba={getattr(mcfg, 'pp_stage_group_counts', None)}:"
                + ",".join(
                    f"{g.num_layers}:{g.num_kv_heads}:{g.head_size}:{g.dtype}:{g.layer_indices}"
                    for g in mlgs
                )
            )
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]


def canonical_weights_identity(identity: dict[str, str]) -> str:
    if not isinstance(identity, dict) or not identity or any(
        not isinstance(k, str) or not k or not isinstance(v, str)
        or not v or v.strip() != v or "\x00" in v or "\x00" in k
        for k, v in identity.items()
    ):
        raise ValueError("An explicit immutable deployment/weight identity is required")
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def build_pp_draft_cache_namespace(
    model_config: Any, cache_config: Any, identity: Optional[dict[str, str]] = None,
    *, draft_fingerprint: Optional[str] = None, label: str = "",
) -> str:
    if (not isinstance(label, str) or len(label) > 64
            or any(not (c.isascii() and (c.isalnum() or c in "_-")) for c in label)):
        raise ValueError("Invalid PP draft cache namespace label")
    layout = build_layout_fingerprint(model_config, cache_config)
    draft = cache_config.mamba.draft_tail_fingerprint if draft_fingerprint is None else draft_fingerprint
    if identity is None:
        if label:
            raise ValueError("A PP draft cache namespace label requires a weight identity")
        return f"sglang-pp-draft-cache-v1:{layout}:{draft}"
    digest = hashlib.sha256(canonical_weights_identity(identity).encode()).hexdigest()
    namespace = f"sglang-pp-draft-cache-v2:{layout}:{draft}:weights:{digest}"
    return f"{namespace}:label:{label}" if label else namespace


def build_mamba_draft_tail_tag(cache_config: Any) -> str:
    """Fingerprint the joint slot independently of an explicit layout version."""
    mcfg = getattr(cache_config, "mamba", None)
    pages = getattr(mcfg, "draft_tail_pages", 0)
    if not pages:
        return ""
    groups = mcfg.layer_groups or []
    parts = [
        f"pages={pages}",
        f"tpb={cache_config.tokens_per_block}",
        f"snapshot={mcfg.snapshot_bytes}",
        f"pp_g={mcfg.pp_stage_group_counts}",
        f"draft={mcfg.draft_tail_fingerprint}",
        *(
            f"{g.num_layers}:{g.num_kv_heads}:{g.head_size}:{g.dtype}:"
            f"{g.layer_indices}:{g.tp_replicated}"
            for g in groups
        ),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]


def build_key(
    block_hash: StoreHash,
    kind: PoolKind,
    pp_rank: int = 0,
    pp_size: int = 1,
    node_layer_start: int = 0,
    node_layer_end: int = 0,
    total_layers: int = 0,
    layout_version: Optional[str] = None,
    mamba_draft_tail_tag: str = "",
    *,
    key_protocol: str = XXH64_STORE_PROTOCOL,
) -> str:
    """Build a Mooncake object key without changing any legacy layout suffix."""
    if store_hash_bits(key_protocol, kind) == 128:
        if not isinstance(block_hash, StoreHash128):
            raise ValueError("XXH3-128 Mooncake Store requires a typed digest")
        digest = f"{XXH3_128_STORE_PROTOCOL}:{int(block_hash.value):032x}"
    else:
        digest = _legacy_hash_text(block_hash)
    base = f"{digest}_{kind.value}"
    if kind == PoolKind.MAMBA and mamba_draft_tail_tag:
        # This suffix is outside the layout-version override; never reuse a
        # state-only key for a joint slot, even with the same explicit version.
        base = f"{base}_draft_tail_v1_{mamba_draft_tail_tag}"
    if layout_version:
        base = f"{base}_lv_{layout_version}"
    if total_layers > 0 and (node_layer_end - node_layer_start) == total_layers:
        return base
    if pp_size > 1:
        return f"{base}_pp_rank_{pp_rank}_of_{pp_size}"
    return base
