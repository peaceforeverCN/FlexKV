"""CPU byte-level contracts for A PP4/CP2 → Decode PP1/CP1 Mooncake reuse."""

import copy
import ctypes
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from flexkv.common.block import SequenceMeta
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, LayerGroupSpec
from flexkv.common.hash_utils import gen_hashes
from flexkv.common.storage import KVCacheLayoutType
from flexkv.external.mooncake_store_keys import (
    PoolKind,
    build_key,
    build_pp_draft_cache_namespace,
)
from flexkv.integration.sglang import draft_cache
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.integration.sglang.glm53_decode_l3_layout import GLM53DecodeL3Layout

ID = {"target": "glm5.3@revision-a", "draft": "dflash2@revision-b"}
PAGE = 4


def _synthetic_safetensors(path, name, payload):
    header = json.dumps({name: {"dtype": "U8", "shape": [len(payload)],
                               "data_offsets": [0, len(payload)]}}).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(len(header).to_bytes(8, "little") + header + payload)


@pytest.fixture
def weights_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(draft_cache.tempfile, "gettempdir", lambda: str(tmp_path))
    target = tmp_path / "target"
    draft = tmp_path / "draft"
    for root in (target, draft):
        root.mkdir()
        (root / "config.json").write_text(json.dumps({"hidden_size": 8, "_name_or_path": str(root)}))
    names = [f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
    for name, key in zip(names, ("target.a", "target.b")):
        _synthetic_safetensors(target / name, key, b"target")
    index = target / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": dict(zip(("target.a", "target.b"), names))}))
    _synthetic_safetensors(draft / "model.safetensors", "draft.a", b"draft")
    args = NS(model_path=target, load_format="auto", speculative_algorithm="dflash",
              speculative_draft_model_path=draft, speculative_draft_kv_cache_dtype="bf16")
    return args, index, names


def test_auto_weights_distinguish_actual_artifacts_and_settings(weights_fixture, tmp_path):
    args, index, names = weights_fixture
    detect = draft_cache.detect_glm53_weights_identity
    actual = detect(args)
    assert list(actual) == ["weights"] and actual["weights"].startswith("auto-v1:")
    assert len(actual["weights"]) == len("auto-v1:") + 64
    # The same files on another node can have different paths, symlinks, inodes,
    # mtimes, local revisions and topology. None are content identity.
    copied_target = shutil.copytree(args.model_path, tmp_path / "decode-target")
    copied_draft = shutil.copytree(args.speculative_draft_model_path, tmp_path / "decode-draft")
    (copied_target / "config.json").write_text('{"_name_or_path":"another","hidden_size":8}')
    os.utime(copied_target / names[0], ns=(1, 1))
    args_d = NS(model_path=copied_target, revision="different", pp_size=1, tp_size=8,
                language_model_only=True, load_format="safetensors", speculative_algorithm="DFLASH",
                speculative_draft_model_path=copied_draft, speculative_draft_model_revision="also-different",
                speculative_draft_kv_cache_dtype="bfloat16")
    assert detect(args_d) == actual
    assert detect(NS(**{**vars(args), "speculative_algorithm": "DSPINE2"})) != actual
    for settings in ({"dtype": "float16"}, {"quantization": "fp8"},
                     {"speculative_draft_model_quantization": "fp8"},
                     {"json_model_override_args": '{"rope_theta": 4}'},
                     {"speculative_draft_window_size": 128}):
        assert detect(NS(**{**vars(args), **settings})) != actual
    assert detect(NS(**{**vars(args), "speculative_algorithm": None})) != actual
    none = NS(model_path=args.model_path, speculative_algorithm="NONE")
    assert detect(none) == detect(NS(**{**vars(none), "speculative_draft_model_path": "unused"}))
    assert detect(NS(model_path=args.model_path, speculative_algorithm="NGRAM")) != actual

    shard = args.model_path / names[0]
    old_mtime = shard.stat().st_mtime_ns
    _synthetic_safetensors(shard, "target.a", b"TARGET")
    os.utime(shard, ns=(old_mtime, old_mtime))
    assert detect(args) != actual  # even same inode, size and restored mtime
    _synthetic_safetensors(shard, "target.a", b"target")
    assert detect(args) == actual
    draft = args.speculative_draft_model_path / "model.safetensors"
    _synthetic_safetensors(draft, "draft.a", b"DRAFT")
    assert detect(args) != actual
    _synthetic_safetensors(draft, "draft.a", b"draft")
    sidecar = draft.with_name("mask_embedding.pt")
    sidecar.write_bytes(b"not a pickle -- identity must only hash bytes")
    with_sidecar = detect(args)
    assert with_sidecar != actual
    sidecar.write_bytes(b"another mask embedding")
    assert detect(args) not in (actual, with_sidecar)
    sidecar.unlink()
    assert detect(args) == actual
    index.write_text(index.read_text() + "\n")
    assert detect(args) != actual  # index bytes are an input too


def test_auto_weights_deduplicates_concurrent_readers_and_uses_resolved_loader(weights_fixture, monkeypatch):
    args, _, _ = weights_fixture
    digest_file = draft_cache._file_content_digest
    reads = []

    def count(path, *args, **kwargs):
        reads.append(path)
        return digest_file(path, *args, **kwargs)

    monkeypatch.setattr(draft_cache, "_file_content_digest", count)
    detect = draft_cache.detect_glm53_weights_identity
    with ThreadPoolExecutor(max_workers=4) as ranks:
        identities = list(ranks.map(detect, (args,) * 8))
    assert identities.count(identities[0]) == 8 and len(reads) == len(set(reads)) == 3
    # The effective draft loader can differ from both the raw declaration and
    # the target loader; unsupported formats must not hash the adjacent .safetensors.
    args._resolved_overrides = [("test", {"speculative_draft_load_format": "dummy"})]
    with pytest.raises(ValueError, match="draft load format.*dummy"):
        detect(args)
    for load_format in ("dummy", "pt", "presharded", "bitsandbytes", "remote_instance"):
        with pytest.raises(ValueError, match="target load format"):
            detect(NS(**{**vars(args), "load_format": load_format}))
    args._resolved_overrides = []
    for settings in ({"weight_cache_mode": "client"}, {"model_loader_extra_config": '{"other_checkpoint": "x"}'},
                     {"decrypted_config_file": "x"}, {"modelopt_checkpoint_restore_path": "x"}):
        with pytest.raises(ValueError, match="overrides to the weight source"):
            detect(NS(**{**vars(args), **settings}))


@pytest.mark.parametrize("fault", ["missing_draft", "ambiguous", "corrupt", "wrong_index", "unsafe_index",
                                  "duplicate_index", "nonregular_sidecar", "wrong_header_offsets"])
def test_auto_weights_rejects_unverifiable_checkpoints(weights_fixture, fault):
    args, index, names = weights_fixture
    draft = args.speculative_draft_model_path / "model.safetensors"
    if fault == "missing_draft":
        args.speculative_draft_model_path = None
    elif fault == "ambiguous":
        shutil.copyfile(draft, draft.with_name("another.safetensors"))
    elif fault == "corrupt":
        draft.write_bytes(b"not a safetensors payload")
    elif fault == "wrong_index":
        index.write_text(json.dumps({"weight_map": {"target.x": names[0], "target.b": names[1]}}))
    elif fault == "unsafe_index":
        index.write_text(json.dumps({"weight_map": {"target.a": "../" + names[0]}}))
    elif fault == "duplicate_index":
        index.write_text('{"weight_map": {"target.a": "a", "target.a": "b"}}')
    elif fault == "nonregular_sidecar":
        draft.with_name("mask_embedding.pt").mkdir()
    else:
        draft.write_bytes(draft.read_bytes() + b"unaccounted bytes")
    with pytest.raises(ValueError):
        draft_cache.detect_glm53_weights_identity(args)


def p_fixture(monkeypatch, *, identity=ID, label=""):
    monkeypatch.setattr(
        GLOBAL_CONFIG_FROM_ENV, "kv_shared_across_ranks_mode", "sharded"
    )
    monkeypatch.setattr(
        GLOBAL_CONFIG_FROM_ENV, "cpu_layout_type", KVCacheLayoutType.BLOCKFIRST
    )
    full, state, formats = [], [], []
    for rank in range(4):
        # Intentionally register in order 2,0 rather than global layer order.
        full += [
            LayerGroupSpec(2, 1, 8, [2, 0], torch.uint8, 1, True),
            LayerGroupSpec(1, 1, 16, [2], torch.uint8, PAGE, True),
        ]
        state += [
            LayerGroupSpec(1, 1, 48, [1], torch.bfloat16),
            LayerGroupSpec(1, 1, 32, [1], torch.float32),
        ]
        formats.append(
            (
                (1, 8),
                (str(torch.float8_e4m3fn), False),
                2,
                False,
                (("conv0", (2, 24)), ("temporal1", (2, 4, 4))),
                "nhd",
                ((1, 4), (1, 4)) if rank == 3 else (),
                8 if rank == 3 else None,
            )
        )
    # Two extras in tail stage, two planes per oldest-to-newest ordinal.
    state += [
        LayerGroupSpec(2, 1, 16, [3, 4], torch.bfloat16, 1, True) for _ in range(4)
    ]
    model = NS(
        nnodes=1,
        pp_size=4,
        tp_size=1,
        cp_size=2,
        kv_dim=1,
        num_kv_heads=1,
        enable_dp_attention=False,
        num_layers=14,
        dtype=torch.uint8,
        pp_stage_num_layers=(3, 3, 3, 5),
        pp_stage_group_counts=(2, 2, 2, 2),
        layer_groups=full,
    )
    mamba = NS(
        enabled=True,
        draft_tail_pages=2,
        draft_tail_fingerprint="a" * 64,
        layer_groups=state,
        pp_stage_group_counts=(2, 2, 2, 6),
        snapshot_bytes=4 * 2 * (96 + 128) + 4 * 2 * 32,
    )
    cache = NS(
        mamba=mamba,
        enable_remote=True,
        use_mooncake_store_backend=True,
        tokens_per_block=PAGE,
        mooncake_store_node_layer_start=0,
        mooncake_store_node_layer_end=12,
        mooncake_store_total_layers=12,
        mooncake_store_pp_size=4,
        mooncake_store_pp_rank=0,
        mooncake_store_layout_version="deployment_explicit_v3",
    )
    namespace = build_pp_draft_cache_namespace(model, cache, identity, label=label)
    linear_config = dict(num_heads=4, head_dim=4, short_conv_kernel_size=3)

    def describe():
        return GLM53DecodeL3Layout.describe_prefill(
            model,
            cache,
            namespace,
            formats,
            linear_config=linear_config,
            identity=identity,
            namespace_label=label,
        )

    return model, cache, namespace, describe


def test_publisher_auto_identity_and_legacy_are_separate(weights_fixture, monkeypatch):
    args, _, _ = weights_fixture
    args.disaggregation_mode = "prefill"
    cfg = NS(hf_config=NS(architectures=["Glm5NextForConditionalGeneration"]))
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._pp_mamba_draft_cache = True
    connector._decode_l3_weights_identity = None
    connector._sync_ctx = NS(all_reduce_minmax_values=lambda words: (words, words), all_reduce_min=int)
    monkeypatch.setenv("SGLANG_FLEXKV_DECODE_L3_WEIGHTS_ID", "manual-id-must-not-win")
    monkeypatch.setenv("SGLANG_FLEXKV_DECODE_L3_LAYOUT_PATH", "old-layout.json")
    connector._identify_glm53_cache_weights(args, cfg)
    assert connector._decode_l3_joint_publication is True
    assert connector._decode_l3_weights_identity is None
    monkeypatch.delenv("SGLANG_FLEXKV_DECODE_L3_LAYOUT_PATH")
    connector._identify_glm53_cache_weights(args, cfg)
    identity = draft_cache.detect_glm53_weights_identity(args)
    assert connector._decode_l3_weights_identity == identity
    model, cache, namespace, _ = p_fixture(monkeypatch, identity=identity)
    connector.model_config, connector.cache_config, connector.cache_format_namespace = model, cache, namespace
    connector._decode_l3_stage_formats = ()
    connector._decode_l3_linear_config = None
    connector._decode_l3_namespace_label = ""
    monkeypatch.setattr(GLM53DecodeL3Layout, "describe_prefill", lambda *_, **kwargs: kwargs["identity"])
    assert connector.export_decode_l3_layout() == identity
    with pytest.raises(ValueError, match="disagrees with the registered P publication"):
        connector.export_decode_l3_layout(identity={"weights": "manual-id-must-not-win"})

    args.speculative_algorithm = "EAGLE"
    connector._identify_glm53_cache_weights(args, cfg)
    assert connector._decode_l3_joint_publication is False
    assert connector._decode_l3_weights_identity != identity
    with pytest.raises(ValueError, match="compatible registered PP draft layout"):
        connector.export_decode_l3_layout()

    args.speculative_algorithm = None
    connector._pp_mamba_draft_cache = False
    connector._draft_cache_plan = None
    connector._identify_glm53_cache_weights(args, cfg)
    connector._set_plain_glm53_prefill_namespace()
    assert connector.cache_format_namespace.startswith("sglang-glm53-prefill-v1:")
    assert connector.cache_format_namespace.endswith(connector._decode_l3_weights_identity["weights"])
    with pytest.raises(ValueError, match="compatible registered PP draft layout"):
        connector.export_decode_l3_layout()

    args.speculative_algorithm = "DFLASH"
    args.speculative_draft_load_format = "dummy"
    connector._pp_mamba_draft_cache = True
    connector._decode_l3_weights_identity = None
    with pytest.raises(ValueError, match="Cannot identify GLM5.3 FlexKV publication weights.*draft load format"):
        connector._identify_glm53_cache_weights(args, cfg)
    assert connector._decode_l3_weights_identity is None


def test_auto_draft_fingerprint_uses_weights_and_geometry_not_paths(monkeypatch):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.model_config = NS(pp_size=1, kv_dim=1)
    connector.rank_info = NS(num_layers_per_pp_stage=1)
    connector.cache_config = NS(mamba=None)
    connector._pp_mamba_draft_cache = False
    connector._attention_layer_ids = None
    connector._is_dsv4 = False
    connector.page_size = PAGE
    connector._kvcache = NS(kv_buffer=[torch.empty((PAGE, 1, 2), dtype=torch.uint8)])
    connector._draft_kv_pools = (NS(layer_num=1, kv_buffer=[torch.empty((PAGE, 1, 2), dtype=torch.uint8)]),)
    monkeypatch.setenv("FLEXKV_MAMBA_DRAFT_TAIL", "0")
    args = NS(model_path="first", revision="first", speculative_draft_model_path="draft-a", tp_size=1)

    def fingerprint():
        return connector._build_local_draft_cache_plan(args, None).fingerprint

    connector._decode_l3_weights_identity = {"weights": "auto-v1:" + "a" * 64}
    first = fingerprint()
    args.model_path, args.revision, args.speculative_draft_model_path = "second", "second", "draft-b"
    assert fingerprint() == first
    args.tp_size = 2
    assert fingerprint() != first
    args.tp_size = 1
    connector._decode_l3_weights_identity = {"weights": "auto-v1:" + "b" * 64}
    assert fingerprint() != first
    connector._decode_l3_weights_identity = None
    legacy = fingerprint()
    args.model_path = "first"
    assert fingerprint() != legacy


def d_fixture(device="cpu"):
    def tensor(shape, dtype, seed):
        n = int(np.prod(shape))
        return (torch.arange(n, device=device).view(shape) + seed).to(dtype)

    attention = [layer for layer in range(12) if layer % 3 != 1]
    kv = [tensor((4 * PAGE, 1, 8), torch.uint8, layer * 11) for layer in attention]
    idx = [
        (
            tensor((4, 16), torch.uint8, layer * 17)
            if layer % 3 == 2
            else torch.empty((0, 16))
        )
        for layer in attention
    ]
    conv = tensor((4, 5, 2, 48), torch.bfloat16, 9)
    temporal = tensor((4, 5, 4, 4, 4), torch.float32, 61)

    def state_entries():
        for field, storage, axis in (("conv", conv, 1), ("temporal", temporal, 0)):
            for idx, layer in enumerate(range(1, 12, 3)):
                yield field, storage[idx], axis, layer

    pool = NS(
        page_size=PAGE,
        use_dsa=True,
        full_attention_layer_id_mapping={layer: n for n, layer in enumerate(attention)},
        full_kv_pool=NS(
            kv_buffer=kv,
            index_k_with_scale_buffer=idx,
            dtype=torch.float8_e4m3fn,
            dsa_kv_cache_store_fp8=False,
            skip_topk_layers=[layer % 3 == 0 for layer in attention],
            index_kpool=2,
        ),
        mamba_pool=NS(
            _iter_transfer_state_entries=state_entries, conv_shard_groups=[16, 16, 16]
        ),
    )
    draft = NS(
        page_size=PAGE,
        kv_cache_layout="nhd",
        k_buffer=[tensor((8 * PAGE, 1, 4), torch.bfloat16, 3 + i) for i in range(2)],
        v_buffer=[tensor((8 * PAGE, 1, 4), torch.bfloat16, 92 + i) for i in range(2)],
    )
    return pool, draft, conv, temporal


def raw(tensor):
    return tensor.contiguous().view(torch.uint8).reshape(-1)


def test_actual_mooncake_key_arguments_and_incremental_xxh64(monkeypatch):
    _, cache, namespace, describe = p_fixture(monkeypatch)
    desc = describe()
    cache.mooncake_store_pp_rank = 3
    assert describe() == desc  # no per-PP key or description on the tail rank
    layout = GLM53DecodeL3Layout.from_description(
        json.loads(json.dumps(desc)), identity=ID
    )
    caller = [json.dumps(["sglang-cache-v1", "a:b", "x\x00y"], separators=(",", ":"))]
    tokens = np.arange(11, dtype=np.int64)
    sequence = SequenceMeta(tokens, PAGE, [namespace, *caller])
    objects = layout.page_objects(tokens, caller)
    assert len(objects) == 2
    for i, page in enumerate(objects):
        kwargs = dict(
            pp_rank=3,
            pp_size=4,
            node_layer_end=12,
            total_layers=12,
            layout_version=cache.mooncake_store_layout_version,
            mamba_draft_tail_tag=desc["state_tag"],
        )
        assert page.full.key == build_key(sequence.get_hash(i), PoolKind.KV, **kwargs)
        assert page.state.key == build_key(
            sequence.get_hash(i), PoolKind.MAMBA, **kwargs
        )
        assert "_pp_rank_" not in page.full.key + page.state.key
        assert page.full.size == 320
        assert page.state.size == 2048
    h = layout.new_hasher(caller)
    first = gen_hashes(tokens[:4], PAGE, h)
    rest = gen_hashes(tokens[4:], PAGE, h)
    assert tuple(layout.objects_for_hash(n) for n in [*first, *rest]) == objects
    assert layout.page_objects(tokens) != objects
    for different in (
        [json.dumps(["sglang-cache-v1", "a:b", "different"], separators=(",", ":"))],
        [json.dumps(["sglang-cache-v1", "a", "b:x\x00y"], separators=(",", ":"))],
    ):
        assert {p.full.key for p in layout.page_objects(tokens, different)}.isdisjoint(
            p.full.key for p in objects
        )
    assert layout.objects_for_hash(2**64 - 1).full.key.startswith(
        "18446744073709551615_"
    )
    with pytest.raises(ValueError):
        layout.new_hasher([namespace, *caller])


def test_weight_generations_and_legacy_layout_are_isolated(monkeypatch):
    model, cache, _, describe = p_fixture(monkeypatch)
    desc = describe()
    second = {**ID, "draft": "dflash2@revision-c"}
    alt = p_fixture(monkeypatch, identity=second)[3]()
    old_namespace = build_pp_draft_cache_namespace(model, cache)
    old = {**desc, "schema_version": 1, "namespace": old_namespace}
    tokens = np.arange(PAGE * 2, dtype=np.int64)
    with pytest.raises(ValueError, match="schema"):
        GLM53DecodeL3Layout.from_description(old, identity=ID)
    with pytest.raises(ValueError):
        GLM53DecodeL3Layout.from_description({**desc, "identity": second}, identity=second)
    first = GLM53DecodeL3Layout.from_description(desc, identity=ID)
    new = GLM53DecodeL3Layout.from_description(alt, identity=second)
    caller = ["same-scope"]
    for page, changed in zip(first.page_objects(tokens, caller), new.page_objects(tokens, caller)):
        assert page.full.key != changed.full.key
        assert page.state.key != changed.state.key
        assert (page.full.size, page.state.size) == (changed.full.size, changed.state.size)
    assert build_pp_draft_cache_namespace(model, cache, dict(reversed(list(ID.items())))) == desc["namespace"]


def test_bound_pd_registrations_and_physical_page_coverage(monkeypatch):
    layout = GLM53DecodeL3Layout.from_description(
        p_fixture(monkeypatch)[3](), identity=ID
    )
    target, *_ = d_fixture()
    pool = target.full_kv_pool

    # Use PD's actual buffer convention: FULL is per-token, Index-K is per-page;
    # placeholder layers have a zero item length.
    def info(buffers, item_len):
        return (
            [row.data_ptr() for row in buffers],
            [row.nbytes for row in buffers],
            [item_len(row) if len(row) else 0 for row in buffers],
        )

    full = info(pool.kv_buffer, lambda row: row[0].nbytes * PAGE)
    index = info(pool.index_k_with_scale_buffer, lambda row: row[0].nbytes)
    bound = layout.bind_sglang(target, full_only=True)
    assert bound.matches_pd_buffers(full, index)
    assert bound.validate_full_pages(np.array([3, 1])) == (3, 1)
    assert not bound.matches_pd_buffers(full, (index[0], index[1], [0] * len(index[2])))
    for pages in ([0], [1, 1], [4], [True]):
        with pytest.raises(ValueError):
            bound.validate_full_pages(pages)


def test_scatter_backends_copy_the_same_bytes_on_a_stubbed_cuda_stream(monkeypatch):
    from flexkv.integration.sglang import glm53_decode_l3_layout as layout_module

    layout = GLM53DecodeL3Layout.from_description(
        p_fixture(monkeypatch)[3](), identity=ID
    )
    pages = (2, 3, 1)  # A contiguous run followed by a backwards jump.
    data = torch.randint(
        0,
        256,
        (len(pages), layout.full_size),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(19),
    )
    calls = []

    def pitched_copy(dst, dst_pitch, src, src_pitch, width, count, kind, stream):
        assert (kind, stream) == (1, 17)
        calls.append(count)
        for i in range(count):
            ctypes.memmove(dst + i * dst_pitch, src + i * src_pitch, width)
        return 0

    monkeypatch.setattr(layout_module, "_cuda_copy_2d", lambda: pitched_copy)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: NS(cuda_stream=17))
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    snapshots = []
    for backend in (None, "torch"):
        pool, *_ = d_fixture()
        bound = layout.bind_sglang(pool, full_only=True)
        bound.device = torch.device("cuda:0")  # Real CPU storage below the shim.
        for _, rows in bound._full:
            rows.zero_()
        kwargs = {} if backend is None else {"backend": backend}
        bound.scatter_full(pages, data, non_blocking=True, **kwargs)
        with pytest.raises(ValueError, match="scatter backend"):
            bound.scatter_full(pages, data, backend="invalid")
        snapshots.append([rows.clone() for _, rows in bound._full])
        readback = torch.empty_like(data)
        bound.gather_full(pages, readback)
        assert torch.equal(readback, data)
        assert all(not torch.count_nonzero(rows[0]) for _, rows in bound._full)
    assert calls == [2, 1] * len(snapshots[0])
    assert all(torch.equal(a, b) for a, b in zip(*snapshots, strict=True))


def test_gather_matches_independent_p_order_and_scatter(monkeypatch):
    layout = GLM53DecodeL3Layout.from_description(
        p_fixture(monkeypatch)[3](), identity=ID
    )
    pool, draft, conv, temporal = d_fixture()
    bound = layout.bind_sglang(pool, draft)
    full = torch.empty((2, layout.full_size), dtype=torch.uint8)
    pages = (3, 1)
    bound.gather_full(pages, full)
    kv = pool.full_kv_pool.kv_buffer
    index = pool.full_kv_pool.index_k_with_scale_buffer
    for dst, physical in zip(full, pages):
        at = slice(physical * PAGE, (physical + 1) * PAGE)
        entries = [
            row
            for stage in range(4)
            for row in (
                raw(kv[2 * stage + 1][at]),
                raw(kv[2 * stage][at]),
                raw(index[2 * stage + 1][physical]),
            )
        ]
        assert torch.equal(dst, torch.cat(entries))

    state = torch.full((layout.state_size,), 255, dtype=torch.uint8)
    state_slot = 2  # deliberately unrelated to target and ring pages
    bound.gather_state(state_slot, (6, 2), state, checkpoint_pages=7)
    entries = []
    for rank in range(2):
        for stage in range(4):
            # Expected P TP2 slot bytes: each Q/K/V group stores this rank's
            # 8 channels within each independent convolution row.
            base = rank * 8
            cols = [
                x
                for start in (0, 16, 32)
                for x in range(start + base, start + base + 8)
            ]
            entries.append(raw(conv[stage, state_slot][:, cols]))
            entries.append(raw(temporal[stage, state_slot, rank * 2 : rank * 2 + 2]))
    for page in (6, 2):
        for plane in (draft.k_buffer, draft.v_buffer):
            entries.extend(raw(t[page * PAGE : (page + 1) * PAGE]) for t in plane)
    assert torch.equal(state, torch.cat(entries))

    d2, draft2, conv2, temporal2 = d_fixture()
    kv2 = d2.full_kv_pool.kv_buffer
    idx2 = d2.full_kv_pool.index_k_with_scale_buffer
    for tensor in [*kv2, *idx2, conv2, temporal2, *draft2.k_buffer, *draft2.v_buffer]:
        tensor.zero_()
    dst = layout.bind_sglang(d2, draft2)
    dst.scatter_full((1, 2), full)
    dst.scatter_state(3, (2, 7), state, checkpoint_pages=7)
    for a, b in zip(kv, kv2):
        assert torch.equal(a[3 * PAGE : 4 * PAGE], b[PAGE : 2 * PAGE])
        assert torch.equal(a[PAGE : 2 * PAGE], b[2 * PAGE : 3 * PAGE])
        assert not torch.count_nonzero(b[:PAGE])
    for a, b in zip(index, idx2):
        if a.numel():
            assert torch.equal(a[3], b[1]) and torch.equal(a[1], b[2])
    assert torch.equal(conv[:, 2], conv2[:, 3]) and torch.equal(
        temporal[:, 2], temporal2[:, 3]
    )
    assert not torch.count_nonzero(conv2[:, 2])
    for a, b in zip(
        [*draft.k_buffer, *draft.v_buffer], [*draft2.k_buffer, *draft2.v_buffer]
    ):
        assert torch.equal(a[6 * PAGE : 7 * PAGE], b[2 * PAGE : 3 * PAGE])
        assert torch.equal(a[2 * PAGE : 3 * PAGE], b[7 * PAGE : 8 * PAGE])
    bound.gather_state(state_slot, (6,), state, checkpoint_pages=1)
    assert not torch.count_nonzero(state[-128:])
    assert torch.equal(state[:-128], torch.cat(entries[:-4]))


def test_unverified_geometry_and_partial_slots_fail_before_copy(monkeypatch):
    desc = p_fixture(monkeypatch)[3]()
    for key, value in (
        ("schema_version", 3),
        ("full_size", 1),
        ("state_tag", "wrong"),
        ("key_protocol", "xxh3-128-v1"),
    ):
        with pytest.raises(ValueError):
            GLM53DecodeL3Layout.from_description({**desc, key: value}, identity=ID)
    with pytest.raises(ValueError, match="identity"):
        GLM53DecodeL3Layout.from_description(desc, identity={"target": "other"})
    bad = copy.deepcopy(desc)
    bad["stages"][0]["full_format"][0] = str(
        torch.float8_e5m2
    )  # same byte dtype, different encoding
    with pytest.raises(ValueError, match="FP8"):
        GLM53DecodeL3Layout.from_description(bad, identity=ID)
    bad = copy.deepcopy(desc)
    bad["stages"][0]["state_formats"][0][1] = [
        4,
        12,
    ]  # same bytes, wrong TP slice axis geometry
    with pytest.raises(ValueError, match="KDA"):
        GLM53DecodeL3Layout.from_description(bad, identity=ID)
    layout = GLM53DecodeL3Layout.from_description(desc, identity=ID)
    pool, draft, *_ = d_fixture()
    bound = layout.bind_sglang(pool, draft)
    full = torch.full((2, layout.full_size), 255, dtype=torch.uint8)
    state = torch.full((layout.state_size,), 255, dtype=torch.uint8)
    for pages in ((1, 0), (2, 2), (1, 4), (1, 2.5)):
        with pytest.raises(ValueError):
            bound.gather_full(pages, full)
        assert torch.all(full == 255)
    for slot, draft_pages in (
        (0, (1, 2)),
        (1, (1,)),
        (1, (1, 1)),
        (1, (1, 8)),
        (1, (0, 1)),
    ):
        with pytest.raises(ValueError):
            bound.gather_state(slot, draft_pages, state, checkpoint_pages=2)
        assert torch.all(state == 255)
    readonly = layout.bind_sglang(pool, full_only=True)
    readonly.gather_full((1, 2), full)
    with pytest.raises(ValueError):
        readonly.gather_state(1, (1, 2), state, checkpoint_pages=2)
    with pytest.raises(ValueError):
        layout.bind_sglang(pool)
    pool.full_kv_pool.index_kpool_compress = True
    with pytest.raises(ValueError, match="DSA"):
        layout.bind_sglang(pool, draft)
    pool.full_kv_pool.index_kpool_compress = False
    pool.full_kv_pool.dsa_kv_cache_store_fp8 = True
    with pytest.raises(ValueError, match="DSA"):
        layout.bind_sglang(pool, draft)
    pool.full_kv_pool.dsa_kv_cache_store_fp8 = False
    pool.mamba_pool.conv_shard_groups = [16, 8, 24]
    with pytest.raises(ValueError, match="convolution"):
        layout.bind_sglang(pool, draft)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("backing", ["torch-pinned", "external-mmap", "hugetlb"])
def test_cuda_pinned_roundtrip_with_mixed_physical_runs(monkeypatch, backing):
    import mmap
    from pathlib import Path

    from flexkv.integration.sglang.glm53_decode_l3_layout import _cuda_copy_2d
    from flexkv.transfer import host_buffer

    if backing == "hugetlb":
        pool = Path("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages")
        if not pool.exists() or int(pool.read_text()) < 2:
            pytest.skip("requires two available Linux 2 MiB HugePages")
    if backing == "external-mmap":
        def allocate_external(n, dtype, **kwargs):
            return torch.frombuffer(mmap.mmap(-1, n), dtype=dtype)

        monkeypatch.setattr(host_buffer, "alloc_hugepage_tensor", allocate_external)
        monkeypatch.setattr(host_buffer, "free_hugepage_tensor", lambda tensor: None)

    if _cuda_copy_2d() is None:
        pytest.skip("optional CUDA pitched-copy symbol unavailable")
    layout = GLM53DecodeL3Layout.from_description(
        p_fixture(monkeypatch)[3](), identity=ID
    )
    target, draft, *_ = d_fixture("cuda:0")
    dest_target, dest_draft, *_ = d_fixture("cuda:0")
    source = layout.bind_sglang(target, draft)
    dest = layout.bind_sglang(dest_target, dest_draft)
    full_bytes = 3 * layout.full_size
    policy = (host_buffer.DecodeL3HostPolicy() if backing == "torch-pinned"
              else host_buffer.DecodeL3HostPolicy(2 << 20, True))
    # Exercise real CUDA copies with a no-op Store; hardware RDMA is separate.
    store = NS(register_buffer=lambda *args, **kwargs: None, unregister_buffer=lambda tensor: None)
    arenas = []

    def allocate():
        arena = host_buffer.DecodeL3HostBuffer.open(
            (full_bytes + layout.state_size,), store=store,
            device=torch.device("cuda:0"), policy=policy, label="roundtrip",
        )
        arenas.append(arena)
        return arena.tensor[:full_bytes].view(3, layout.full_size), arena.tensor[full_bytes:]

    stream = torch.cuda.Stream()
    try:
        full, state = allocate()
        full_back, state_back = allocate()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            source.gather_full((2, 3, 1), full, non_blocking=True)
            source.gather_state(2, (6, 2), state, checkpoint_pages=5, non_blocking=True)
            dest.scatter_full((1, 2, 3), full, non_blocking=True)
            dest.scatter_state(3, (2, 7), state, checkpoint_pages=5, non_blocking=True)
            dest.gather_full((1, 2, 3), full_back, non_blocking=True)
            dest.gather_state(3, (2, 7), state_back, checkpoint_pages=5, non_blocking=True)
        stream.synchronize()
        assert torch.equal(full, full_back) and torch.equal(state, state_back)
        cpu, cpu_draft, *_ = d_fixture()
        expected = torch.empty((3, layout.full_size), dtype=torch.uint8)
        layout.bind_sglang(cpu, cpu_draft).gather_full((2, 3, 1), expected)
        assert torch.equal(full, expected)
    finally:
        stream.synchronize()
        for arena in arenas:
            arena.release()
