"""Read or publish A's single-node GLM5.3 Mooncake objects from PP1/CP1.

A stores one BLOCKFIRST Full + DSA object per page, and one independent
KDA + DFlash2-window object per *checkpoint*, not per physical Mamba slot or
PP rank. Only the already registered P layout may define the on-wire bytes.
The caller owns the page/slot leases and all CUDA fences for nonblocking copies.
"""
from __future__ import annotations

import ctypes
import json
import math
import operator
import sys
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch

from flexkv.common.block import _get_namespace_hash_key
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, LayerGroupSpec, block_size_in_bytes_for_cache
from flexkv.common.hash_utils import Hasher, gen_hashes
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.external.mooncake_store_keys import (
    PoolKind, build_key, build_layout_fingerprint, build_mamba_draft_tail_tag,
)
from flexkv.integration.sglang.draft_cache import _mha_page_rows, standard_target_groups
from flexkv.transfer.template import compile_host_regions


_DTYPES = {str(dtype): dtype for dtype in (torch.uint8, torch.float8_e4m3fn,
                                            torch.bfloat16, torch.float16, torch.float32)}


def _integer(value, minimum=0):
    if isinstance(value, (bool, np.bool_, torch.Tensor)):
        raise ValueError("Expected a host integer index")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError("Expected a host integer index") from exc
    if value < minimum:
        raise ValueError(f"Expected an integer >= {minimum}")
    return value


def _shape(values):
    result = tuple(_integer(v, 1) for v in values)
    if not result:
        raise ValueError("Empty tensor row shape")
    return result


def _identity(value):
    # P and D should use immutable target/draft weight identities, not a
    # topology-dependent draft-plan fingerprint or the key layout version.
    if not isinstance(value, dict) or not value:
        raise ValueError("An explicit deployment/weight identity is required")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _groups_by_stage(groups, counts):
    cursor = 0
    for count in counts:
        yield groups[cursor:cursor + count]
        cursor += count
    if cursor != len(groups):
        raise ValueError("PP group counts do not cover the registered groups")


def _serialize_group(group):
    return dict(layers=list(group.layer_indices), width=group.head_size,
                dtype=str(group.dtype), ratio=group.compress_ratio, replica=group.tp_replicated)


def _group(value):
    ids = [_integer(layer) for layer in value["layers"]]
    if not ids or len(set(ids)) != len(ids) or type(value["replica"]) is not bool:
        raise ValueError("Invalid BLOCKFIRST layer group")
    return LayerGroupSpec(len(ids), 1, _integer(value["width"], 1), ids,
                          _DTYPES[value["dtype"]], _integer(value["ratio"], 1), value["replica"])


def _regions(groups, page_size, total_layers):
    layout = KVCacheLayout(type=KVCacheLayoutType.BLOCKFIRST, num_layer=total_layers,
                           num_block=1, tokens_per_block=page_size, num_head=1,
                           head_size=1, kv_dim=1, layer_groups=groups, tp_size=2)
    return compile_host_regions(groups, layout, 1, torch.uint8), layout.get_block_stride()


@dataclass(frozen=True)
class L3Object:
    key: str
    size: int


@dataclass(frozen=True)
class PageObjects:
    full: L3Object
    state: L3Object


@dataclass(frozen=True)
class _Member:
    kind: str
    layer: int
    shape: tuple
    dtype: torch.dtype
    offset: int
    size: int
    # Offset between two CP/linear-TP shards; zero for a compact replica.
    rank_stride: int = 0
    # The draft window uses an ordinal independent of the Full physical page.
    ordinal: int = 0


class GLM53DecodeL3Layout:
    @classmethod
    def describe_prefill(cls, model, cache, namespace, stage_formats, *, linear_config, identity):
        """Export from A's resolved PP/CP registration (identical on all P ranks)."""
        cfg = cache.mamba
        keys = (cache.mooncake_store_node_layer_start, cache.mooncake_store_node_layer_end,
                cache.mooncake_store_total_layers, cache.mooncake_store_pp_size)
        if ((model.nnodes, model.pp_size, model.tp_size, model.cp_size, model.kv_dim,
             model.num_kv_heads) != (1, 4, 1, 2, 1, 1) or model.enable_dp_attention
                or not cache.enable_remote or not cache.use_mooncake_store_backend
                or (GLOBAL_CONFIG_FROM_ENV.cpu_layout_type != KVCacheLayoutType.BLOCKFIRST)
                or GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode != "sharded"
                # The key range is set before the connector appends draft
                # layers to ModelConfig. It nevertheless covers all of P.
                or not (keys[0] == 0 and 0 < keys[1] == keys[2] <= model.num_layers and keys[3] == 4)
                or cfg is None or not cfg.enabled or not cfg.draft_tail_pages
                or not stage_formats or len(stage_formats) != 4
                or any(g.num_kv_heads != 1 for g in (*model.layer_groups, *cfg.layer_groups))):
            raise ValueError("Expected A's single-node PP4/CP2 Mooncake joint BLOCKFIRST registration")

        stage_widths = list(model.pp_stage_num_layers)
        stages = []
        for stage_width, full_groups, state_groups, fmt in zip(
            stage_widths, _groups_by_stage(model.layer_groups, model.pp_stage_group_counts),
            _groups_by_stage(cfg.layer_groups, cfg.pp_stage_group_counts), stage_formats, strict=True,
        ):
            full_shape, full_format, index_kpool, compress, state_formats, draft_format, draft_shapes, window = fmt
            stages.append(dict(layers=stage_width, full=[_serialize_group(g) for g in full_groups],
                               state=[_serialize_group(g) for g in state_groups],
                               full_shape=full_shape, full_format=full_format,
                               index_kpool=index_kpool, index_kpool_compress=compress,
                               state_formats=state_formats, draft_format=draft_format,
                               draft_shapes=draft_shapes, window=window))
        if not linear_config:
            raise ValueError("Missing P GLM5.3 KDA model configuration")
        heads = _integer(linear_config["num_heads"], 1)
        dim = _integer(linear_config["head_dim"], 1)
        kernel = _integer(linear_config["short_conv_kernel_size"], 2)
        value = dict(schema_version=1, identity=identity, page_size=cache.tokens_per_block,
                     model_dtype=str(model.dtype), kda=dict(heads=heads, dim=dim, kernel=kernel),
                     namespace=namespace, layout_version=cache.mooncake_store_layout_version,
                     draft_fingerprint=cfg.draft_tail_fingerprint,
                     state_tag=build_mamba_draft_tail_tag(cache), draft_tail_pages=cfg.draft_tail_pages,
                     full_size=block_size_in_bytes_for_cache(model, cache),
                     state_size=cfg.snapshot_bytes, stages=stages)
        value = json.loads(json.dumps(value, allow_nan=False))
        cls.from_description(value, identity=identity)
        return value

    @classmethod
    def from_description(cls, description, *, identity):
        """Validate a trusted description captured from P; never guess the key format."""
        try:
            return cls(description, identity=identity)
        except (AttributeError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid GLM5.3 Decode L3 layout description") from exc

    def __init__(self, value, *, identity):
        if (type(value["schema_version"]) is not int or value["schema_version"] != 1
                or sys.byteorder != "little" or _identity(value["identity"]) != _identity(identity)):
            raise ValueError("Unsupported schema/byte order or mismatched weight identity")
        self.page_size = _integer(value["page_size"], 2)
        self.draft_tail_pages = _integer(value["draft_tail_pages"], 1)
        self.cache_format_namespace = value["namespace"]
        self.layout_version = value["layout_version"]
        self.state_tag = value["state_tag"]
        if (not isinstance(self.cache_format_namespace, str)
                or not self.cache_format_namespace.startswith("sglang-pp-draft-cache-v1:")
                or "\x00" in self.cache_format_namespace
                or not isinstance(self.layout_version, str) or not self.layout_version):
            raise ValueError("Invalid P namespace or layout version")
        stages = value["stages"]
        if len(stages) != 4:
            raise ValueError("Expected four P stages")
        stage_widths = [_integer(s["layers"], 1) for s in stages]
        full_groups = [[_group(g) for g in s["full"]] for s in stages]
        state_groups = [[_group(g) for g in s["state"]] for s in stages]
        all_full = [g for gs in full_groups for g in gs]
        all_state = [g for gs in state_groups for g in gs]
        self.total_layers = sum(stage_widths)
        full_regions, self.full_size = _regions(all_full, self.page_size, self.total_layers)
        state_regions, self.state_size = _regions(all_state, 1, self.total_layers)
        state_counts = tuple(map(len, state_groups))
        fingerprint = value["draft_fingerprint"]
        if (not isinstance(fingerprint, str) or len(fingerprint) != 64
                or any(c not in "0123456789abcdef" for c in fingerprint)):
            raise ValueError("Invalid P draft-layout fingerprint")
        key_cache = SimpleNamespace(
            tokens_per_block=self.page_size, mamba=SimpleNamespace(
                enabled=True, snapshot_bytes=self.state_size, pp_stage_group_counts=state_counts,
                draft_tail_pages=self.draft_tail_pages, layer_groups=all_state,
                draft_tail_fingerprint=fingerprint,
            ),
        )
        key_model = SimpleNamespace(num_layers=self.total_layers, kv_dim=1, pp_size=4, tp_size=1,
                                    dtype=_DTYPES[value["model_dtype"]], layer_groups=all_full,
                                    pp_stage_num_layers=tuple(stage_widths),
                                    pp_stage_group_counts=tuple(map(len, full_groups)))
        expected_namespace = f"sglang-pp-draft-cache-v1:{build_layout_fingerprint(key_model, key_cache)}:{fingerprint}"
        if (self.full_size != _integer(value["full_size"], 1)
                or self.state_size != _integer(value["state_size"], 1)
                or build_mamba_draft_tail_tag(key_cache) != self.state_tag
                or self.cache_format_namespace != expected_namespace):
            raise ValueError("BLOCKFIRST size or joint format tag differs from P")

        self.full_format = tuple(stages[0]["full_format"])
        # FP8 MLA tensors may expose byte storage (rather than numerical FP8
        # dtype); the logical dtype and packed MLA flag must match as well.
        if (len(self.full_format) != 2 or self.full_format[0] != str(torch.float8_e4m3fn)
                or type(self.full_format[1]) is not bool):
            raise ValueError("Expected FP8-E4M3 MLA/DSA storage")
        self.index_kpool = _integer(stages[0]["index_kpool"], 1)
        self.index_kpool_compress = stages[0]["index_kpool_compress"]
        if type(self.index_kpool_compress) is not bool or self.page_size % self.index_kpool:
            raise ValueError("DSA page does not tile Index-K pools")
        tail = stages[-1]
        self.draft_window = _integer(tail["window"], 1)
        self.draft_format = tail["draft_format"]
        if (self.draft_window > 2048 or self.draft_window != self.draft_tail_pages * self.page_size
                or len(tail["draft_shapes"]) != 2 or not isinstance(self.draft_format, str)
                or self.draft_format not in ("nhd", "hnd", "hnd_vectorized")):
            raise ValueError("Unsupported DFlash2 sliding-window page layout")
        kda = value["kda"]
        heads, dim, kernel = (_integer(kda[name], 1) for name in ("heads", "dim", "kernel"))
        if heads % 2 or kernel < 2:
            raise ValueError("KDA geometry does not tile two linear attention TP ranks")
        self._conv_groups = (heads * dim,) * 3
        state_shapes = {"conv0": (kernel - 1, 3 * heads * dim // 2),
                        "temporal1": (heads // 2, dim, dim)}
        full, state, draft = [], [], []
        full_cursor, state_cursor, layer_start = 0, 0, 0
        for rank, (stage, width, fg, sg) in enumerate(zip(stages, stage_widths, full_groups, state_groups)):
            if (tuple(stage["full_format"]) != self.full_format or stage["index_kpool"] != self.index_kpool
                    or stage["index_kpool_compress"] is not self.index_kpool_compress or len(fg) != 2):
                raise ValueError("Expected one FULL and one skip-topk-aware DSA group per P stage")
            if (fg[0].compress_ratio != 1 or fg[1].compress_ratio != self.page_size
                    or fg[0].dtype not in (torch.uint8, torch.float8_e4m3fn)
                    or fg[1].dtype != torch.uint8 or not all(g.tp_replicated for g in fg)
                    or not set(fg[1].layer_indices) <= set(fg[0].layer_indices)):
                raise ValueError("Unexpected MLA or DSA group registration")
            formats = stage["state_formats"]
            if not formats or len(formats) > len(sg):
                raise ValueError("Missing stage-local Mamba geometry")
            local = set(fg[0].layer_indices)
            if any(i >= width for i in local):
                raise ValueError("Invalid PP-local attention layer ID")
            self._add_members(full, "full", fg[0], full_regions[full_cursor], layer_start,
                              (self.page_size, *_shape(stage["full_shape"])))
            self._add_members(full, "index", fg[1], full_regions[full_cursor + 1], layer_start,
                              (fg[1].head_size,))
            for pos, ((name, shape), group) in enumerate(zip(formats, sg)):
                if (_shape(shape) != state_shapes.get(name) or group.tp_replicated or group.compress_ratio != 1
                        or group.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                        or any(i >= width or i in local for i in group.layer_indices)):
                    raise ValueError("Unsupported KDA state member or layer ownership")
                self._add_members(state, name, group, state_regions[state_cursor + pos],
                                  layer_start, _shape(shape))
            remaining = sg[len(formats):]
            if rank != 3:
                if remaining:
                    raise ValueError("Non-tail P stage advertises draft data")
            else:
                if len(remaining) != 2 * self.draft_tail_pages:
                    raise ValueError("Invalid DFlash2 K/V group count")
                start = min(remaining[0].layer_indices)
                self.draft_layer_start = layer_start + start
                expected = list(range(start, width))
                if self.draft_layer_start >= self.total_layers or any(
                    layer >= self.draft_layer_start for layer in (m.layer for m in (*full, *state))
                ):
                    raise ValueError("Draft layers overlap the target model")
                for pos, group in enumerate(remaining):
                    if (not group.tp_replicated or group.compress_ratio != 1 or group.dtype != torch.bfloat16
                            or group.layer_indices != expected
                            or _serialize_group(group) != _serialize_group(remaining[pos % 2])):
                        raise ValueError("Inconsistent DFlash2 tail ordinal")
                    plane = pos % 2
                    row_shape = _shape(tail["draft_shapes"][plane])
                    row_shape = (self.page_size, *row_shape) if self.draft_format == "nhd" else row_shape
                    self._add_members(draft, "k" if plane == 0 else "v", group,
                                      state_regions[state_cursor + len(formats) + pos],
                                      layer_start, row_shape, ordinal=pos // 2)
            full_cursor += len(fg)
            state_cursor += len(sg)
            layer_start += width
        self._full, self._state, self._draft = tuple(full), tuple(state), tuple(draft)
        full_ids = {m.layer for m in full if m.kind == "full"}
        state_ids = {m.layer for m in state}
        if (full_ids & state_ids or full_ids | state_ids != set(range(self.draft_layer_start))
                or any({m.kind for m in state if m.layer == i} != {"conv0", "temporal1"} for i in state_ids)):
            raise ValueError("The target model is missing complete FULL or KDA members")
        self._check_coverage(self._full, self.full_size)
        self._check_coverage((*self._state, *self._draft), self.state_size)

    @staticmethod
    def _add_members(out, kind, group, region, start, shape, *, ordinal=0):
        if (math.prod(shape) * group.dtype.itemsize != region.chunk_bytes
                or (kind != "conv0" and kind != "temporal1" and region.chunk_bytes % 16)
                or region.chunk_bytes % 8):
            raise ValueError(f"Invalid byte count/alignment for {kind}")
        out.extend(_Member(kind, start + layer, shape, group.dtype,
                           region.base_offset + i * region.layer_stride, region.chunk_bytes,
                           region.tp_stride or 0, ordinal)
                   for i, layer in enumerate(group.layer_indices))

    @staticmethod
    def _check_coverage(members, size):
        spans = sorted((m.offset + shift, m.size) for m in members
                       for shift in ((0, m.rank_stride) if m.rank_stride else (0,)))
        cursor = 0
        for offset, count in spans:
            if offset != cursor:
                raise ValueError("BLOCKFIRST members have holes or overlapping byte ranges")
            cursor += count
        if cursor != size:
            raise ValueError("Incomplete BLOCKFIRST object")

    def new_hasher(self, namespace=None):
        """Start A's seed-0 XXH64 with P's cache namespace + SGLang caller components."""
        if isinstance(namespace, str):
            raise ValueError("Namespace must be a sequence of components")
        parts = tuple(namespace or ())
        if any(not isinstance(part, str) or "\x00" in part or part == self.cache_format_namespace
               for part in parts):
            raise ValueError("Invalid caller namespace component")
        hasher = Hasher()
        hasher.reset()
        hasher.update(_get_namespace_hash_key([self.cache_format_namespace, *parts]))
        return hasher

    def objects_for_hash(self, page_hash):
        hash_value = _integer(page_hash)
        if hash_value >= 1 << 64:
            raise ValueError("Expected an unsigned XXH64 digest")
        # Single-node PP4 packs all stages in each object and suppresses PP suffix.
        def key(kind):
            return build_key(hash_value, kind, pp_size=4, node_layer_end=self.total_layers,
                             total_layers=self.total_layers, layout_version=self.layout_version,
                             mamba_draft_tail_tag=self.state_tag)
        return PageObjects(L3Object(key(PoolKind.KV), self.full_size),
                           L3Object(key(PoolKind.MAMBA), self.state_size))

    def page_objects(self, token_ids, namespace=None):
        tokens = np.asarray(token_ids)
        if (tokens.ndim != 1 or (tokens.size and tokens.dtype.kind not in "iu")
                or (tokens.dtype.kind == "u" and tokens.size and int(tokens.max()) >= 1 << 63)):
            raise ValueError("Expected one-dimensional int64-compatible token IDs")
        hashes = gen_hashes(tokens.astype(np.int64, copy=False), self.page_size, self.new_hasher(namespace))
        return tuple(self.objects_for_hash(h) for h in hashes)

    def bind_sglang(self, target_pool, draft_pool=None, *, full_only=False):
        """Bind a D attention owner (PP1/CP1); read-only FULL need not bind state."""
        if (target_pool.page_size != self.page_size or not target_pool.use_dsa
                or getattr(target_pool, "swa_kv_pool", None) is not None):
            raise ValueError("Decode requires the matching hybrid DSA pool")
        mapping = target_pool.full_attention_layer_id_mapping
        ids = sorted(mapping, key=mapping.get)
        if [mapping[i] for i in ids] != list(range(len(ids))):
            raise ValueError("D attention layer mapping does not describe every physical layer")
        pool = target_pool.full_kv_pool
        if (getattr(pool, "dcp_replicated", False) or getattr(pool, "layer_shard_enabled", False)
                or (str(getattr(pool, "dtype", None)), getattr(pool, "dsa_kv_cache_store_fp8", False))
                != self.full_format or getattr(pool, "index_kpool", None) != self.index_kpool
                or getattr(pool, "index_kpool_compress", False) is not self.index_kpool_compress):
            raise ValueError("Decode DSA physical layout is not compatible with P")
        groups = standard_target_groups(pool, self.page_size, len(ids), target_layer_ids=ids)
        if len(groups) != 2 or any(g is None for g in groups):
            raise ValueError("Decode requires both FULL and Index-K pages")
        rows = {(kind, layer): tensor for kind, group in zip(("full", "index"), groups)
                for layer, tensor in zip(group["layer_ids"], group["buffers"], strict=True)}
        for m in self._full:
            if m.kind == "full":
                src = pool.kv_buffer[mapping[m.layer]] if m.layer in mapping else None
                if src is None or tuple(src.shape[1:]) != m.shape[1:]:
                    raise ValueError("D MLA per-token shape differs from P")
        if full_only:
            return _BoundLayout(self, rows, {}, {}, None)

        mamba = target_pool.mamba_pool
        state_rows = {}
        group_names = {}
        for field, tensor, axis, layer in mamba._iter_transfer_state_entries():
            if field not in ("conv", "temporal"):
                raise ValueError(f"Unsupported D state {field}")
            key = (field, tensor.untyped_storage().data_ptr())
            name = group_names.setdefault(key, f"{field}{len(group_names)}")
            if (name, layer) in state_rows:
                raise ValueError("Duplicate D Mamba layer member")
            state_rows[name, layer] = (tensor, axis)
        if (draft_pool is None or draft_pool.page_size != self.page_size
                or getattr(draft_pool, "kv_cache_layout", "nhd") != self.draft_format
                or getattr(draft_pool, "layer_shard_enabled", False)
                or any(getattr(draft_pool, field, None) is not None for field in (
                    "k_scale_buffer", "v_scale_buffer", "native_k_scale_buffer", "native_v_scale_buffer",
                ))):
            raise ValueError("Decode has no compatible DFlash2 K/V pool")
        meta = getattr(draft_pool, "draft_ring_meta", None)
        if meta is not None and (meta.page_size != self.page_size or meta.window_size != self.draft_window):
            raise ValueError("Decode DFlash2 ring geometry differs from P")
        draft_rows = {}
        for part in ("k", "v"):
            buffers = getattr(draft_pool, part + "_buffer")
            if len(buffers) != self.total_layers - self.draft_layer_start:
                raise ValueError("Decode draft layer count differs from P")
            for i, (tensor, rows_view) in enumerate(zip(
                buffers, _mha_page_rows(draft_pool, buffers, self.page_size, part), strict=True,
            )):
                layer = self.draft_layer_start + i
                member = next(m for m in self._draft if m.kind == part and m.layer == layer)
                expected_shape = member.shape[1:] if self.draft_format == "nhd" else member.shape
                if tuple(tensor.shape[1:]) != expected_shape:
                    raise ValueError("Decode draft per-page layout differs from P")
                draft_rows[part, layer] = rows_view
        conv_groups = getattr(mamba, "conv_shard_groups", None)
        # UnifiedMambaPool omits the PD conv descriptor; its exact row/axis
        # geometry is still checked against the P GLM5.3 model configuration.
        if conv_groups is not None and tuple(conv_groups) != self._conv_groups:
            raise ValueError("D KDA convolution components differ from P")
        return _BoundLayout(self, rows, state_rows, draft_rows, self._conv_groups)


def _state_segments(member, tensor, axis, conv_groups):
    # On GLM5.3 CP/TP group sharing, real KDA TP2 is independent of replicated
    # attention KV. A stores shard-major bytes over all stages. Temporal state
    # splits heads (axis 0); [window, channels] conv splits *each* Q/K/V sub-block.
    is_conv = member.kind == "conv0"
    if axis != int(is_conv) or len(member.shape) <= axis or not member.rank_stride:
        raise ValueError("Unverified KDA shard axis")
    size = member.shape[axis]
    full_shape = (*member.shape[:axis], 2 * size, *member.shape[axis + 1:])
    if tuple(tensor.shape[1:]) != full_shape:
        raise ValueError("Decode KDA state is not the corresponding TP1 tensor")
    dims = tuple(_integer(n, 1) for n in (conv_groups or ())) if is_conv else (2 * size,)
    if (is_conv and len(dims) != 3) or sum(dims) != 2 * size or any(d % 2 for d in dims):
        raise ValueError("Missing/invalid KDA conv Q/K/V shard metadata")
    unit = math.prod(member.shape[axis + 1:]) * member.dtype.itemsize
    for rank in range(2):
        for outer in range(math.prod(member.shape[:axis])):
            full_at = outer * 2 * size
            shard_at = outer * size
            for dim in dims:
                count = dim // 2
                yield (member.offset + rank * member.rank_stride + shard_at * unit,
                       (full_at + rank * count) * unit, count * unit)
                full_at += dim
                shard_at += count


@lru_cache(maxsize=1)
def _cuda_copy_2d():
    # Reuse the same CUDA runtime instance as the connector. Missing optional
    # symbols are handled before any copies are submitted, never mid-transfer.
    from flexkv.integration.sglang.comm import _load_cudart

    try:
        copy = _load_cudart().cudaMemcpy2DAsync
    except (RuntimeError, AttributeError):
        return None
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    copy.restype = ctypes.c_int
    return copy


class _BoundLayout:
    def __init__(self, layout, full_rows, state_rows, draft_rows, conv_groups):
        self.layout = layout
        self._full = self._bind_rows(layout._full, full_rows)
        self.device = self._full[0][1].device
        self._state = self._draft = ()
        if state_rows or draft_rows:
            self._draft = self._bind_rows(layout._draft, draft_rows)
            if state_rows.keys() != {(m.kind, m.layer) for m in layout._state}:
                raise ValueError("D state members do not cover the P checkpoint")
            self._state = tuple(
                (self._row_bytes(tensor, m.dtype, 2 * m.size), tuple(_state_segments(m, tensor, axis, conv_groups)))
                for m in layout._state for tensor, axis in (state_rows[m.kind, m.layer],)
            )
            if len({len(tensor) for tensor, _ in self._state}) != 1:
                raise ValueError("KDA groups must share an independent slot space")
            if len({len(tensor) for _, tensor in self._draft}) != 1:
                raise ValueError("DFlash2 groups must share a draft page space")
        buffers = [rows for _, rows in (*self._full, *self._draft)] + [rows for rows, _ in self._state]
        if self.device.type not in ("cuda", "cpu") or any(t.device != self.device for t in buffers):
            raise ValueError("All bound tensors must be on one D device")
        windows = sorted({(buf.data_ptr(), buf.data_ptr() + buf.nbytes) for buf in buffers})
        unique_rows = {id(rows) for rows in buffers}
        if len(windows) != len(unique_rows) or any(
            prev[1] > curr[0] for prev, curr in zip(windows, windows[1:])
        ):
            raise ValueError("Unexpected aliasing among D cache members")

    @property
    def supports_state(self):
        return bool(self._state and self._draft)

    @staticmethod
    def _row_bytes(tensor, dtype, size):
        if (tensor.ndim < 2 or tensor.shape[0] <= 0 or tensor.dtype != dtype
                or not tensor.is_contiguous() or tensor[0].nbytes != size):
            raise ValueError("Invalid D physical row shape, dtype or storage")
        return tensor.detach().view(torch.uint8).view(tensor.shape[0], size)

    def _bind_rows(self, members, rows):
        specs = {(m.kind, m.layer): m for m in members}
        if rows.keys() != specs.keys():
            raise ValueError("D cache members differ from registered P members")
        byte_rows = {key: self._row_bytes(rows[key], m.dtype, m.size) for key, m in specs.items()}
        return tuple((m, byte_rows[m.kind, m.layer]) for m in members)

    def _host(self, host, shape):
        if (host.device.type != "cpu" or host.dtype != torch.uint8 or tuple(host.shape) != shape
                or not host.is_contiguous() or (self.device.type == "cuda" and not host.is_pinned())):
            raise ValueError("Expected a correctly sized contiguous uint8 host buffer (pinned for CUDA)")

    @staticmethod
    def _pages(values, limit):
        pages = tuple(_integer(v, 1) for v in values)
        if len(set(pages)) != len(pages) or any(v >= limit for v in pages):
            raise ValueError("Physical page IDs must be distinct and inside the bound pool")
        return pages

    @staticmethod
    def _copy(dev, host, gather, non_blocking):
        if gather:
            host.copy_(dev, non_blocking=non_blocking)
        else:
            dev.copy_(host, non_blocking=non_blocking)

    def matches_pd_buffers(self, full_buffers, index_buffers):
        """Compare actual Mooncake registrations, ignoring non-allocating layers."""
        for kind, registration in (("full", full_buffers), ("index", index_buffers)):
            pointers, totals, widths = registration
            pd_rows = [(ptr, size, width) for ptr, size, width in
                       zip(pointers, totals, widths, strict=True) if width]
            bound_rows = [(rows.data_ptr(), rows.nbytes, member.size)
                          for member, rows in self._full if member.kind == kind]
            if sorted(pd_rows) != sorted(bound_rows):
                return False
        return True

    def validate_full_pages(self, page_ids):
        """Prove page addressability across every bound FULL and Index-K row."""
        return self._pages(page_ids, min(len(rows) for _, rows in self._full))

    def _copy_full(self, page_ids, host, gather, non_blocking, *, use_2d=True):
        pages = self.validate_full_pages(page_ids)
        self._host(host, (len(pages), self.layout.full_size))
        copy_2d = (
            _cuda_copy_2d()
            if use_2d and pages and self.device.type == "cuda" and non_blocking
            else None
        )
        if copy_2d is not None:
            self._copy_full_2d(pages, host, gather, copy_2d)
            return
        for page, data in zip(pages, host):
            for member, rows in self._full:
                self._copy(rows[page], data.narrow(0, member.offset, member.size), gather, non_blocking)

    def _copy_full_2d(self, pages, host, gather, copy):
        from flexkv.integration.sglang.comm import _cuda_check

        # Combine contiguous device page runs. Arbitrary physical page order
        # maps back to host order unchanged. The caller's event keeps the raw
        # pointers live (as with the PyTorch nonblocking copy fallback).
        runs = []
        begin = 0
        for i in range(1, len(pages) + 1):
            if i == len(pages) or pages[i] != pages[i - 1] + 1:
                runs.append((begin, pages[begin], i - begin))
                begin = i
        host_base = host.data_ptr()
        host_pitch = self.layout.full_size
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            for member, rows in self._full:
                width = member.size
                base = rows.data_ptr()
                for start, page, count in runs:
                    h = host_base + start * host_pitch + member.offset
                    d = base + page * width
                    # cudaMemcpyDeviceToHost=2, cudaMemcpyHostToDevice=1.
                    rc = (copy(h, host_pitch, d, width, width, count, 2, stream) if gather else
                          copy(d, width, h, host_pitch, width, count, 1, stream))
                    _cuda_check(rc, "cudaMemcpy2DAsync GLM5.3 FULL/DSA")

    def gather_full(self, page_ids, host, *, non_blocking=False):
        self._copy_full(page_ids, host, True, non_blocking)

    def scatter_full(self, page_ids, host, *, non_blocking=False, backend="cuda_2d"):
        if backend not in ("cuda_2d", "torch"):
            raise ValueError("scatter backend must be 'cuda_2d' or 'torch'")
        self._copy_full(page_ids, host, False, non_blocking, use_2d=backend == "cuda_2d")

    def validate_state_sources(self, state_slot, draft_pages, checkpoint_pages):
        """Prove KDA and chronological draft-tail addressability before submission."""
        if not self.supports_state:
            raise ValueError("D binding does not own all required KDA and DFlash2 state")
        slot = _integer(state_slot, 1)
        expected = min(_integer(checkpoint_pages, 1), self.layout.draft_tail_pages)
        pages = self._pages(draft_pages, len(self._draft[0][1]))
        if slot >= len(self._state[0][0]) or len(pages) != expected:
            raise ValueError("Invalid KDA slot or missing exact DFlash2 checkpoint pages")
        return slot, pages

    def writer_gather_tiles(self, tile_bytes):
        """(Pool address, row stride, ID column, source offset, destination offset, size).

        Column 0 is the staging slot, column 1 the FULL page or KDA slot,
        and columns 2 onward the chronological draft tail (zero for padding).
        """
        def tiles(parts):
            return np.array([
                (rows.data_ptr(), rows.size(1), column, src + i, dst + i, min(tile_bytes, size - i))
                for rows, column, src, dst, size in parts
                for i in range(0, size, tile_bytes)
            ], dtype=np.int64)

        full = [(rows, 1, 0, m.offset, m.size) for m, rows in self._full]
        state = [(rows, 1, src, dst, size)
                 for rows, segments in self._state for dst, src, size in segments]
        state += [(rows, 2 + m.ordinal, 0, m.offset, m.size) for m, rows in self._draft]
        return tiles(full), tiles(state)

    def _copy_state(self, state_slot, draft_pages, host, checkpoint_pages, gather, non_blocking):
        slot, pages = self.validate_state_sources(state_slot, draft_pages, checkpoint_pages)
        self._host(host, (self.layout.state_size,))
        # The caller must retain and validate the checkpoint and chronological
        # tail on the current stream until the transfer fence has elapsed.
        for rows, segments in self._state:
            for host_at, device_at, size in segments:
                self._copy(rows[slot].narrow(0, device_at, size), host.narrow(0, host_at, size),
                           gather, non_blocking)
        for member, rows in self._draft:
            batch = host.narrow(0, member.offset, member.size)
            if member.ordinal < len(pages):
                self._copy(rows[pages[member.ordinal]], batch, gather, non_blocking)
            elif gather:
                batch.zero_()

    def gather_state(self, state_slot, draft_pages, host, *, checkpoint_pages, non_blocking=False):
        self._copy_state(state_slot, draft_pages, host, checkpoint_pages, True, non_blocking)

    def scatter_state(self, state_slot, draft_pages, host, *, checkpoint_pages, non_blocking=False):
        self._copy_state(state_slot, draft_pages, host, checkpoint_pages, False, non_blocking)
