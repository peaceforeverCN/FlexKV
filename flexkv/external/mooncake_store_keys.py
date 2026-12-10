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

from enum import Enum
import hashlib
from typing import Any, Optional, Union


class PoolKind(str, Enum):
    KV = "FlexKV"
    SWA = "FlexKV_swa"
    MAMBA = "FlexKV_mamba"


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


def build_key(
    block_hash: Union[int, str],
    kind: PoolKind,
    pp_rank: int = 0,
    pp_size: int = 1,
    node_layer_start: int = 0,
    node_layer_end: int = 0,
    total_layers: int = 0,
    layout_version: Optional[str] = None,
) -> str:
    """Build a Mooncake-store key from a block hash, pool kind, and optional layout version."""
    base = f"{block_hash}_{kind.value}"
    if layout_version:
        base = f"{base}_lv_{layout_version}"
    if total_layers > 0 and (node_layer_end - node_layer_start) == total_layers:
        return base
    if pp_size > 1:
        return f"{base}_pp_rank_{pp_rank}_of_{pp_size}"
    return base
