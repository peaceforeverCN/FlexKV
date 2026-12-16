"""Physical draft members of one atomic FlexKV cache entry.

Draft layers are ordinary tail layers of the target KV layout: they share the
target slot ids, cache key, CPU block and remote object. Compatible rows join
an existing group (packed); other rows become heterogeneous groups (sidecars)
in the same registration and transfer task. No independent cache index or
publication is introduced.

Target MLA rows may use the rank-shared copy modes. Draft MHA rows default to
``rank_private``. An explicitly replicated prefill draft can use a single host
copy with each TP rank writing part of the row.
"""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile


_WEIGHT_INDEX = "model.safetensors.index.json"
_MASK_EMBEDDING = "mask_embedding.pt"
_WEIGHT_AUX_CONFIGS = ("hf_quant_config.json", "quantize_config.json", "quantization_config.json")
_SAFETENSORS_HEADER_LIMIT = 100_000_000
_SAFETENSORS_BITS = {
    **dict.fromkeys(("BOOL", "U8", "I8", "F8_E4M3", "F8_E5M2", "F8_E8M0", "F8_E4M3FNUZ", "F8_E5M2FNUZ"), 8),
    **dict.fromkeys(("U16", "I16", "F16", "BF16"), 16),
    **dict.fromkeys(("U32", "I32", "F32"), 32),
    **dict.fromkeys(("U64", "I64", "F64", "C64"), 64),
}


def _identity_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _strict_json(data):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate key in checkpoint JSON")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant {value}")

    return json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid_constant)


def _identity_arg(server_args, name, default=None):
    # The current SGLang ServerArgs keeps raw values and appends resolved
    # declarations separately. Also accept an already resolved view and older
    # args objects without importing SGLang from this CPU-only module.
    for _source, declared in reversed(getattr(server_args, "_resolved_overrides", None) or ()):
        if name in declared:
            return declared[name]
    return getattr(server_args, name, default)


def normalize_glm53_speculative_algorithm(value):
    if value is None:
        return "NONE"
    name = str(getattr(value, "name", value)).strip().upper()
    return {"": "NONE", "NEXTN": "EAGLE"}.get(name, name)


def _file_snapshot(info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Automatic weight identity requires regular checkpoint files")
    # Only cache validation uses stat: the content hash never includes these fields.
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _validate_safetensors_header(source, size, expected_keys):
    length = int.from_bytes(source.read(8), "little")
    if not 0 < length <= min(_SAFETENSORS_HEADER_LIMIT, size - 8):
        raise ValueError("Invalid safetensors header length")
    raw = source.read(length)
    if len(raw) != length or not raw.startswith(b"{"):
        raise ValueError("Invalid safetensors header encoding")
    header = _strict_json(raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header")
    metadata = header.pop("__metadata__", {})
    if (not header or not isinstance(metadata, dict)
            or any(not isinstance(value, str) for value in metadata.values())):
        raise ValueError("Invalid safetensors tensor or metadata entries")
    if expected_keys is not None and header.keys() != expected_keys:
        raise ValueError("Safetensors index and shard tensor names disagree")
    offsets = []
    for name, tensor in header.items():
        if not name or not isinstance(tensor, dict):
            raise ValueError("Invalid safetensors tensor")
        dtype, shape, span = (tensor.get(key) for key in ("dtype", "shape", "data_offsets"))
        if (not isinstance(dtype, str) or dtype not in _SAFETENSORS_BITS or not isinstance(shape, list)
                or any(type(n) is not int or n < 0 for n in shape)
                or not isinstance(span, list) or len(span) != 2
                or any(type(n) is not int or n < 0 for n in span)):
            raise ValueError("Invalid or unsupported safetensors tensor descriptor")
        start, end = span
        if 8 * (end - start) != math.prod(shape) * _SAFETENSORS_BITS[dtype]:
            raise ValueError("Safetensors tensor byte length disagrees with its shape")
        offsets.append((start, end))
    cursor = 0
    for start, end in sorted(offsets):
        if start != cursor:
            raise ValueError("Noncontiguous safetensors tensor offsets")
        cursor = end
    if cursor != size - 8 - length:
        raise ValueError("Safetensors offsets do not cover the complete file")


def _file_content_digest(path, snapshot, *, safetensors=False, expected_keys=None):
    digest = hashlib.sha256()
    # O_NONBLOCK keeps a checkpoint that was replaced by a FIFO from hanging startup.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        if _file_snapshot(os.fstat(source.fileno())) != snapshot:
            raise ValueError("Checkpoint file changed before it could be fingerprinted")
        if safetensors:
            _validate_safetensors_header(source, snapshot[2], expected_keys)
            source.seek(0)
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
        if _file_snapshot(os.fstat(source.fileno())) != snapshot:
            raise ValueError("Checkpoint file changed while being fingerprinted")
    return digest.hexdigest()


def _json_checkpoint_file(path, snapshot):
    if snapshot[2] > _SAFETENSORS_HEADER_LIMIT:
        raise ValueError("Checkpoint JSON is too large for automatic weight identity")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        if _file_snapshot(os.fstat(source.fileno())) != snapshot:
            raise ValueError("Checkpoint JSON changed before it could be fingerprinted")
        data = source.read(snapshot[2] + 1)
        if len(data) != snapshot[2] or _file_snapshot(os.fstat(source.fileno())) != snapshot:
            raise ValueError("Checkpoint JSON changed while being fingerprinted")
    value = _strict_json(data)
    if not isinstance(value, dict):
        raise ValueError("Checkpoint JSON must be an object")
    return value, hashlib.sha256(data).hexdigest()


def _checkpoint_files(root, *, use_mask_embedding=False):
    candidates = {path.name for path in root.glob("*.safetensors") if not path.name.startswith(".")}
    # SGLang matches quantization config filenames by their suffix.
    aux = sorted(path.name for path in root.glob("*.json")
                 if not path.name.startswith(".") and path.name.endswith(_WEIGHT_AUX_CONFIGS))
    manifest = ["config.json", *aux]
    if use_mask_embedding and os.path.lexists(root / _MASK_EMBEDDING):
        manifest.append(_MASK_EMBEDDING)
    if os.path.lexists(root / _WEIGHT_INDEX):
        manifest.append(_WEIGHT_INDEX)
    elif candidates != {"model.safetensors"}:
        raise ValueError("Expected model.safetensors or an indexed local safetensors checkpoint")
    snapshots = {name: _file_snapshot((root / name).stat()) for name in manifest}
    return candidates, snapshots


def _checkpoint_manifest(root, candidates, snapshots):
    shards = {}
    if _WEIGHT_INDEX in snapshots:
        index_data, index_digest = _json_checkpoint_file(root / _WEIGHT_INDEX, snapshots[_WEIGHT_INDEX])
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Safetensors index requires a nonempty weight_map")
        for tensor, shard in weight_map.items():
            if not isinstance(shard, str) or not tensor or shard not in candidates:
                raise ValueError("Safetensors index references a missing or unsupported local shard")
            shards.setdefault(shard, set()).add(tensor)
    else:
        index_digest = None
        shards["model.safetensors"] = None
    files = {**snapshots, **{name: _file_snapshot((root / name).stat()) for name in shards}}
    return shards, files, index_digest


def _weight_digest_cache(root):
    # A local lock deduplicates full reads across ranks (including separately
    # launched DP workers). Only digest + stat validation data are cached.
    uid = os.geteuid()
    cache_dir = Path(tempfile.gettempdir()) / f"flexkv-glm53-weights-v1-{uid}"
    if not cache_dir.parent.is_dir():
        raise ValueError("Automatic weight identity cache parent directory does not exist")
    cache_dir.mkdir(mode=0o700, exist_ok=True)
    directory = cache_dir.lstat()
    if not stat.S_ISDIR(directory.st_mode) or directory.st_uid != uid or directory.st_mode & 0o077:
        raise ValueError("Automatic weight identity cache directory is not private")
    key = hashlib.sha256(os.fsencode(root)).hexdigest()
    fd = os.open(cache_dir / key, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077
            or info.st_nlink != 1):
        os.close(fd)
        raise ValueError("Automatic weight identity cache entry is not private")
    return os.fdopen(fd, "r+", encoding="utf-8")


def _checkpoint_content_digest(path, *, use_mask_embedding=False):
    if not isinstance(path, (str, os.PathLike)) or not path or "://" in os.fspath(path):
        raise ValueError("Automatic weight identity requires a local checkpoint directory")
    root = Path(path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Automatic weight identity requires a local checkpoint directory")
    with _weight_digest_cache(root) as cache:
        fcntl.flock(cache, fcntl.LOCK_EX)
        candidates, manifest = _checkpoint_files(root, use_mask_embedding=use_mask_embedding)
        try:
            cached = json.loads(cache.read(1024 * 1024))
        except (UnicodeError, json.JSONDecodeError):
            cached = None  # Empty entry or interrupted writer; compute from the files again.
        if isinstance(cached, dict):
            digest, shards = cached.get("digest"), cached.get("shards")
            if (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
                    and isinstance(shards, list) and shards
                    and all(isinstance(name, str) and name in candidates for name in shards)):
                snapshots = {**manifest, **{name: _file_snapshot((root / name).stat()) for name in shards}}
                if cached.get("files") == snapshots:
                    return digest
        shards, snapshots, index_digest = _checkpoint_manifest(root, candidates, manifest)
        config_digests = {}
        for name, snapshot in manifest.items():
            if name == _WEIGHT_INDEX:
                continue
            if name == _MASK_EMBEDDING:
                # The DFLASH worker merges this tensor into the target embedding.
                # Fingerprint the entire file without loading or deserializing it.
                config_digests[name] = _file_content_digest(root / name, snapshot)
                continue
            data, config_digests[name] = _json_checkpoint_file(root / name, snapshot)
            if name == "config.json":
                if data.get("configuration_files") or data.get("auto_map"):
                    raise ValueError("Automatic weight identity does not support model config/code redirects")
                # Hugging Face may persist these non-semantic source location hints.
                for key in ("_name_or_path", "name_or_path", "_commit_hash"):
                    data.pop(key, None)
                config_digests[name] = hashlib.sha256(_identity_json(data)).hexdigest()
        shard_digests = {
            name: _file_content_digest(root / name, snapshots[name], safetensors=True, expected_keys=shards[name])
            for name in sorted(shards)
        }
        if any(_file_snapshot((root / name).stat()) != snap for name, snap in snapshots.items()):
            raise ValueError("Checkpoint files changed while computing automatic weight identity")
        # Re-evaluate file selection, including newly created optional files,
        # before committing the digest for the recorded snapshot.
        if _checkpoint_files(root, use_mask_embedding=use_mask_embedding) != (candidates, manifest):
            raise ValueError("Checkpoint manifest changed while computing automatic weight identity")
        digest = hashlib.sha256(_identity_json({"config": config_digests, "index": index_digest,
                                                "safetensors": shard_digests})).hexdigest()
        cache.seek(0)
        cache.write(_identity_json({"files": snapshots, "shards": sorted(shards), "digest": digest}).decode())
        cache.truncate()
        return digest


def detect_glm53_weights_identity(server_args):
    """Return a path-independent ``{"weights": "auto-v1:<sha256>"}`` identity.

    Paths, revisions, topology and role-specific kernel choices do not enter
    the identity. Checkpoints must be immutable while loading/serving. Reject
    loaders or extra weight sources whose actual files cannot be established.
    """
    def arg(name, default=None):
        return _identity_arg(server_args, name, default)

    def obj_arg(name):
        value = arg(name)
        value = _strict_json(value) if isinstance(value, str) else value
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be a JSON object")
        return value

    def dtype(value):
        name = str(value).lower().removeprefix("torch.") if value is not None else None
        return {"half": "float16", "fp16": "float16", "bf16": "bfloat16",
                "float": "float32", "fp32": "float32"}.get(name, name)

    def load_format(value, role):
        name = str(getattr(value, "value", value)).lower()
        if name not in ("auto", "safetensors"):
            raise ValueError(f"Unsupported {role} load format for automatic weight identity: {name}")

    algorithm = normalize_glm53_speculative_algorithm(arg("speculative_algorithm"))
    external_draft = algorithm not in ("NONE", "NGRAM")
    if external_draft and algorithm not in ("DFLASH", "DSPINE2", "DSPARK", "EAGLE", "EAGLE3",
                                             "FROZEN_KV_MTP", "STANDALONE"):
        raise ValueError(f"Cannot identify the actual draft checkpoint for {algorithm}")
    target_format = arg("load_format", "auto")
    load_format(target_format, "target")
    if external_draft:
        override = arg("speculative_draft_load_format")
        load_format(target_format if override is None else override, "draft")
    parser = arg("model_config_parser", "auto")
    if (obj_arg("model_loader_extra_config").keys() - {"enable_multithread_load", "num_threads"}
            or parser not in ("auto", "hf")
            or arg("model_impl", "auto") not in ("auto", "sglang")
            or arg("weight_cache_mode", "off") != "off"
            or any(arg(key) for key in ("custom_weight_loader", "decrypted_config_file", "modelopt_quant",
                                        "quantize_and_serve", "modelopt_checkpoint_restore_path",
                                        "modelopt_checkpoint_save_path", "modelopt_export_path", "kt_weight_path",
                                        "checkpoint_engine_wait_weights_before_ready", "enable_lora", "lora_paths"))
            or (external_draft and any(arg(key) for key in ("decrypted_draft_config_file",
                                                           "speculative_token_map")))):
        raise ValueError(
            "Automatic weight identity requires standard local safetensors loading without overrides to the weight source"
        )
    target_path = arg("model_path")
    draft_path = arg("speculative_draft_model_path") if external_draft else None
    if parser == "auto":
        for path in (target_path, draft_path):
            # Mirror SGLang's automatic parser selection; params.json formats
            # do not use the config.json this identity expects to fingerprint.
            name = str(path).lower()
            if (any(part in name for part in ("mistral-large-3", "mistral-small-4", "leanstral"))
                    or ("eagle" in name and "mistral" in name)):
                raise ValueError("Automatic weight identity requires the Hugging Face model config parser")
    override_args = obj_arg("json_model_override_args")
    if {"_configuration_file", "configuration_files", "auto_map"} & override_args.keys():
        raise ValueError("Automatic weight identity does not support model config/code redirects")
    identity = {
        "algorithm": algorithm,
        "target": {
            "checkpoint": _checkpoint_content_digest(target_path),
            "dtype": dtype(arg("dtype", "auto")),
            "quantization": arg("quantization"),
            "kv_cache_dtype": dtype(arg("kv_cache_dtype", "auto")),
            "mamba_ssm_dtype": dtype(arg("mamba_ssm_dtype")),
            "qsa_indexer_dtype": dtype(arg("qsa_indexer_dtype")),
        },
        "draft": None,
        "model_overrides": override_args,
        "context_length": arg("context_length"),
    }
    scales = arg("quantization_param_path")
    if scales:
        scales_path = Path(scales)
        identity["target"]["kv_scales"] = _json_checkpoint_file(scales_path, _file_snapshot(scales_path.stat()))[1]
    if external_draft:
        identity["draft"] = {
            "checkpoint": _checkpoint_content_digest(
                draft_path, use_mask_embedding=algorithm in ("DFLASH", "DSPINE2")
            ),
            "kv_cache_dtype": dtype(arg("speculative_draft_kv_cache_dtype") or arg("kv_cache_dtype", "auto")),
            "quantization": arg("speculative_draft_model_quantization"),
            "quantization_explicit": bool(arg("_speculative_draft_quantization_explicitly_set")),
            "window": arg("speculative_draft_window_size"),
            "sink": arg("speculative_draft_sink_size"),
            "block_size": arg("speculative_num_draft_tokens") or arg("speculative_dflash_block_size"),
            "multi_layer_eagle": bool(arg("enable_multi_layer_eagle")),
        }
    return {"weights": "auto-v1:" + hashlib.sha256(_identity_json(identity)).hexdigest()}


def _signature(group):
    sample = group["buffers"][0]
    return (
        group["ratio"],
        group["sub_page_size"],
        tuple(sample.shape),
        tuple(sample.stride()),
        str(sample.dtype),
        str(sample.device),
        group.get("rank_private", False),
        group.get("tp_replicated", False),
    )


def _group(name, buffers, layers, page, ratio=1, *, rank_private=False, tp_replicated=False):
    if not buffers or all(b.numel() == 0 for b in buffers):
        return None
    sample = buffers[0]
    if sample.ndim != 2 or not sample.is_contiguous():
        raise ValueError(f"{name}: expected contiguous physical page rows")
    if sample.shape[1] % page:
        raise ValueError(f"{name}: row width does not tile its physical page")
    if len(buffers) != len(layers) or any(
        b.shape != sample.shape or b.dtype != sample.dtype or b.device != sample.device or not b.is_contiguous()
        for b in buffers
    ):
        raise ValueError(f"{name}: inconsistent layer buffers")
    return dict(
        name=name,
        buffers=list(buffers),
        layer_ids=list(layers),
        sub_page_size=page,
        ratio=ratio,
        bytes_per_token=sample.shape[1] // page * sample.element_size(),
        dtype=sample.dtype,
        rank_private=rank_private,
        tp_replicated=tp_replicated,
    )


def _paged_rows(buffers, page, name):
    rows = []
    for buffer in buffers:
        if buffer.ndim != 3 or not buffer.is_contiguous() or buffer.shape[0] % page:
            raise ValueError(f"{name}: MLA token rows must tile full pages")
        rows.append(buffer.view(buffer.shape[0] // page, -1))
    return rows


def _mha_page_rows(pool, buffers, page, name):
    """View per-layer K or V storage as one opaque row per physical page.

    NHD storage is ``[slots, H, D]``; paged layouts (HND, vectorized) already
    lead with the page dimension. The bytes inside a row stay in the pool's
    native layout, which is part of the plan fingerprint.
    """
    slot_rows = getattr(pool, "kv_cache_layout", "nhd") == "nhd"
    rows = []
    for buffer in buffers:
        if not buffer.is_contiguous() or (slot_rows and buffer.shape[0] % page):
            raise ValueError(f"{name}: MHA rows must be contiguous and tile full pages")
        rows.append(buffer.view(buffer.shape[0] // page if slot_rows else buffer.shape[0], -1))
    return rows


def _indexer_group(name, buffers, layers, page, skip=None):
    """Retain logical IDs when skip-topk layers have no Index-K storage."""
    if len(buffers) != len(layers) or (skip is not None and len(skip) != len(layers)):
        raise ValueError(f"{name}: indexer layer metadata length mismatch")
    if skip is not None:
        if any(not flag and buffer.numel() == 0 for flag, buffer in zip(skip, buffers)):
            raise ValueError(f"{name}: missing active indexer buffer")
        # Ordinary pools can alias a previous active buffer for skip-topk;
        # layer-split nonowners are rejected before this generic planner.
        active = [(buffer, layer) for buffer, layer, flag in zip(buffers, layers, skip) if not flag]
    else:
        active = [(buffer, layer) for buffer, layer in zip(buffers, layers) if buffer.numel()]
    return _group(name, [buffer for buffer, _ in active], [layer for _, layer in active], 1, page)


def _append(groups, candidate):
    if candidate is None:
        return "empty"
    for existing in groups:
        # A group holds one member per layer; K and V of the same layers stay
        # separate groups even when their rows look alike.
        if (_signature(existing) == _signature(candidate)
                and not set(existing["layer_ids"]) & set(candidate["layer_ids"])):
            existing["buffers"].extend(candidate["buffers"])
            existing["layer_ids"].extend(candidate["layer_ids"])
            return "packed"
    groups.append(candidate)
    return "sidecar"


_MHA_SIDE_BUFFERS = ("k_scale_buffer", "v_scale_buffer", "native_k_scale_buffer", "native_v_scale_buffer")


def _full_draft_members(pool, index, layers, page_size, *, share_tp_replicas):
    """Physical groups of one full-attention draft pool, in transfer order."""
    count = len(layers)
    if getattr(pool, "kv_buffer", None) is not None:
        # MLA / DSA: one combined row per layer, identical across TP ranks.
        buffers = list(pool.kv_buffer)
        if len(buffers) != count:
            raise ValueError("Draft KV layer count mismatch")
        members = [_group(f"draft{index}_kv", _paged_rows(buffers, page_size, "draft KV"), layers, page_size)]
        indexers = list(getattr(pool, "index_k_with_scale_buffer", None) or [])
        if indexers:
            members.append(_indexer_group(
                f"draft{index}_indexer", indexers, layers, page_size, getattr(pool, "skip_topk_layers", None)))
        return members
    if getattr(pool, "k_buffer", None) is not None and getattr(pool, "v_buffer", None) is not None:
        if any(getattr(pool, name, None) is not None for name in _MHA_SIDE_BUFFERS):
            raise NotImplementedError("FlexKV draft MHA pools with block scales are not supported yet")
        replicated = share_tp_replicas and getattr(pool, "tp_replicated_draft_kv", False) is True
        members = []
        for part, buffers in (("k", list(pool.k_buffer)), ("v", list(pool.v_buffer))):
            if len(buffers) != count:
                raise ValueError("Draft KV layer count mismatch")
            rows = _mha_page_rows(pool, buffers, page_size, f"draft {part.upper()}")
            members.append(_group(f"draft{index}_{part}", rows, layers, page_size,
                                  rank_private=not replicated, tp_replicated=replicated))
        return members
    raise NotImplementedError("FlexKV draft caches require MLA, DSA, MHA or DeepSeek split pools")


@dataclass
class DraftCachePlan:
    full_groups: list
    swa_groups: list
    target_layers: int
    transfer_layers: int
    modes: list
    fingerprint: str
    # First draft tail layer id: the number of model layers in front of it.
    draft_layer_start: int = -1
    mamba_draft_tail_pages: int = 0
    mamba_draft_ring: bool = False


def is_draft_ring(pool):
    return (getattr(pool, "draft_ring_meta", None) is not None
            or getattr(pool, "swa_req_ring_size", None) is not None)


def build_draft_cache_plan(*, target_pool, draft_pools, target_layers, page_size, target_groups, is_dsv4, identity,
                           draft_layer_start=None, share_tp_replicas=False, mamba_draft_window=0):
    """Build a rank-local plan; request rings require the joint Mamba slot."""
    if any(getattr(pool, "layer_shard_enabled", False) for pool in (target_pool, *draft_pools)):
        raise NotImplementedError("Layer-sharded draft caches require an owner-aware layer-split registration")
    if not target_groups or any(group is None for group in target_groups):
        raise ValueError("Draft caches require nonempty target KV groups")
    full = [{**g, "buffers": list(g["buffers"]), "layer_ids": list(g["layer_ids"])} for g in target_groups]
    swa = []
    target_swa = getattr(target_pool, "swa_kv_pool", None)
    if target_swa is not None:
        buffers = list(target_swa.kv_buffer)
        ids = list(range(len(buffers)))
        target_group = _group("swa", buffers, ids, int(target_swa.page_size))
        if target_group is None:
            raise ValueError("Draft caches require nonempty target SWA buffers")
        swa.append(target_group)
    modes = []
    tail = target_layers if draft_layer_start is None else draft_layer_start
    first_draft_layer = tail
    if any(layer_id >= tail for group in full for layer_id in group["layer_ids"]):
        raise ValueError("Draft layer IDs overlap the target layer namespace")
    ring = any(is_draft_ring(pool) for pool in draft_pools)
    if ring and not (len(draft_pools) == 1 and not is_dsv4 and not swa
                     and share_tp_replicas and 0 < mamba_draft_window <= 2048):
        raise NotImplementedError("FlexKV draft request rings require the joint Mamba slot")
    for index, pool in enumerate(draft_pools):
        count = int(pool.layer_num)
        if count <= 0:
            raise ValueError("Draft caches require a positive layer count")
        layers = list(range(tail, tail + count))
        if getattr(pool, "_unified_kv", False):
            raise NotImplementedError("FlexKV draft unified arenas require reconstruction support")
        if ring and hasattr(pool, "compression_ratios"):
            raise NotImplementedError("FlexKV joint Mamba draft rings require independent MHA rows")
        if hasattr(pool, "compression_ratios"):
            start = int(getattr(pool, "_stage_start", 0))
            end = int(getattr(pool, "_stage_end", start + count))
            if any(pool.compression_ratios[start:end]):
                raise NotImplementedError("FlexKV compressed full draft pools are not supported yet")
            draft_swa = getattr(pool, "swa_kv_pool", None)
            if target_swa is None or draft_swa is None:
                raise NotImplementedError("Paged DeepSeek draft SWA requires the target SWA mapping")
            if int(draft_swa.page_size) != int(target_swa.page_size):
                raise ValueError("Draft/target SWA page sizes must share the same physical slot mapping")
            # SGLang binds the draft to the target allocator. Both paged SWA
            # pools must cover the same physical slot space; a full-capacity
            # identity-mapped draft must not follow the target SWA map.
            if int(getattr(pool, "swa_size", -1)) != int(getattr(target_pool, "swa_size", -2)):
                raise ValueError("Draft/target SWA slot capacities differ")
            source_map = getattr(target_pool, "full_to_swa_index_mapping", None)
            draft_map = getattr(pool, "full_to_swa_index_mapping", None)
            if source_map is None or draft_map is None or (
                draft_map is not source_map and (
                    draft_map.data_ptr() != source_map.data_ptr()
                    or draft_map.dtype != source_map.dtype
                    or draft_map.shape != source_map.shape
                    or draft_map.stride() != source_map.stride()
                )
            ):
                raise ValueError("Draft SWA must share the target full-to-SWA mapping")
            candidate = _group(f"draft{index}_swa", list(draft_swa.kv_buffer), layers, int(draft_swa.page_size))
            if candidate is None or candidate["buffers"][0].shape[0] < swa[0]["buffers"][0].shape[0]:
                raise ValueError("Draft SWA does not cover the target allocator's physical page space")
            modes.append(_append(swa, candidate))
        else:
            if int(getattr(pool, "page_size", page_size)) != page_size:
                raise ValueError("Draft and target KV must use the same physical page size")
            required_pages = full[0]["buffers"][0].shape[0]
            for candidate in _full_draft_members(
                pool, index, layers, page_size, share_tp_replicas=share_tp_replicas,
            ):
                if ring and candidate is not None:
                    # Never pack request-local rows into a Full group, even
                    # when their tensor shapes happen to be identical.
                    full.append(candidate)
                    modes.append("sidecar")
                else:
                    if candidate is not None and candidate["buffers"][0].shape[0] < required_pages:
                        raise ValueError(
                            f"{candidate['name']} does not cover the target allocator's physical page space")
                    modes.append(_append(full, candidate))
        tail += count
    target_device = full[0]["buffers"][0].device
    if any(b.device != target_device for group in full + swa for b in group["buffers"]):
        raise ValueError("Draft and target buffers must belong to the same rank device")
    mamba_draft_tail_pages = 0
    if 0 < mamba_draft_window <= 2048 and len(draft_pools) == 1:
        replicas = [g for g in full if g.get("tp_replicated") and min(g["layer_ids"]) >= first_draft_layer]
        draft_layers = list(range(first_draft_layer, tail))
        if len(replicas) == 2 and all(
            g["sub_page_size"] == page_size and g["layer_ids"] == draft_layers for g in replicas
        ):
            mamba_draft_tail_pages = (mamba_draft_window + page_size - 1) // page_size
            identity = {**identity, "mamba_draft_window": (mamba_draft_window,)}
    if ring and not mamba_draft_tail_pages:
        raise NotImplementedError("FlexKV draft rings require replicated MHA K/V in the joint Mamba slot")
    if ring and (ring_format := getattr(draft_pools[0], "dflash2_ring_format", None)):
        identity = {key: value for key, value in identity.items()
                    if key != "speculative_draft_kv_cache_dtype"}
        identity["dflash2_ring_format"] = ring_format
    description = {
        "version": 1,
        "identity": identity,
        "target_layers": target_layers,
        "transfer_layers": tail,
        "full": [],
        "swa": [],
    }
    description["physical_formats"] = [
        dict(
            type=type(p).__name__,
            layout=str(getattr(p, "kv_layout", getattr(p, "kv_cache_layout", None))),
            start_layer=getattr(p, "start_layer", getattr(p, "_stage_start", None)),
            end_layer=getattr(p, "end_layer", getattr(p, "_stage_end", None)),
        )
        for p in (target_pool, *draft_pools)
    ]
    for label, groups in [("full", full), ("swa", swa)]:
        for group in groups:
            sample = group["buffers"][0]
            # Capacity may differ across otherwise compatible instances. Cache
            # identity describes the bytes of a page, not the allocation size.
            entry = dict(
                layers=group["layer_ids"],
                ratio=group["ratio"],
                page=group["sub_page_size"],
                width=sample.shape[1],
                dtype=str(sample.dtype),
            )
            if group.get("rank_private", False):
                entry["rank_private"] = True
            if group.get("tp_replicated", False):
                entry["tp_replicated"] = True
            description[label].append(entry)
    fingerprint = hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()
    return DraftCachePlan(full, swa, target_layers, tail, modes, fingerprint, first_draft_layer,
                          mamba_draft_tail_pages, ring)


def standard_target_groups(pool, page_size, target_layers, indexer_group=None, *, target_layer_ids=None):
    if getattr(pool, "layer_shard_enabled", False):
        raise NotImplementedError("Layer-sharded target caches require an owner-aware layer-split registration")
    buffers = getattr(pool, "kv_buffer", None)
    if buffers is None:
        raise NotImplementedError("FlexKV draft target must use MLA or DeepSeek split pools")
    ids = list(range(target_layers) if target_layer_ids is None else target_layer_ids)
    if len(ids) != target_layers or len(set(ids)) != target_layers or any(i < 0 for i in ids):
        raise ValueError("Invalid target attention layer IDs")
    groups = [_group("kv", _paged_rows(buffers, page_size, "target KV"), ids, page_size)]
    indexers = (
        list(indexer_group.buffers)
        if indexer_group is not None
        else list(getattr(pool, "index_k_with_scale_buffer", None) or [])
    )
    if indexers:
        if indexer_group is not None:
            local_ids = indexer_group.layer_indices
            if any(i < 0 or i >= target_layers for i in local_ids):
                raise ValueError("Invalid target Index-K layer IDs")
            layer_ids = [ids[i] for i in local_ids]
            skip = None
        else:
            layer_ids = ids
            skip = getattr(pool, "skip_topk_layers", None)
        indexer = _indexer_group("indexer", indexers, layer_ids, page_size, skip)
        if indexer is not None:
            groups.append(indexer)
    return groups


class StageLayerCounter:
    """A PP stage's view of one per-layer FlexKV completion counter.

    Every consumer of the stage (target attention, Mamba state, draft KV) waits
    on its own stage-local layer id, so hybrid stages keep per-layer overlap.
    Ids that no consumer reads in a given forward -- the draft tail during a
    prefill only writes it -- are drained when the stage's last model layer is
    reached; draining also retires the slot at the counter's terminal layer.
    """

    def __init__(self, counter, last_model_layer, num_layers):
        if not 0 <= last_model_layer < num_layers:
            raise ValueError("The last model layer must lie inside the counter's layer range")
        self.counter = counter
        self.last_model_layer = last_model_layer
        self.num_layers = num_layers

    @property
    def consumer_index(self):
        return self.counter.consumer_index

    def wait_until(self, layer):
        self.counter.wait_until(layer)
        if layer == self.last_model_layer:
            for pending in range(self.num_layers):
                self.counter.wait_until(pending)


class DraftTransferCounter:
    def __init__(self, counter, transfer_layers):
        self.counter = counter
        self.transfer_layers = transfer_layers

    @property
    def consumer_index(self):
        return self.counter.consumer_index

    def wait_until(self, layer):
        # Some draft backends can read before the last target attention hook.
        # Fence every outstanding member before the counter's terminal layer
        # retires the consumer; do not assume completion order across workers.
        for pending in range(self.transfer_layers):
            self.counter.wait_until(pending)
