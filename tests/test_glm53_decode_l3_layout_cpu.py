"""CPU byte-level contracts for A PP4/CP2 → Decode PP1/CP1 Mooncake reuse."""

import copy
import ctypes
import json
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
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.integration.sglang.glm53_decode_l3_layout import GLM53DecodeL3Layout

PAGE = 4


def p_fixture(monkeypatch, *, fingerprint="a" * 64, label=""):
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
        draft_tail_fingerprint=fingerprint,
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
    namespace = build_pp_draft_cache_namespace(model, cache, label=label)
    linear_config = dict(num_heads=4, head_dim=4, short_conv_kernel_size=3)

    def describe():
        return GLM53DecodeL3Layout.describe_prefill(
            model,
            cache,
            namespace,
            formats,
            linear_config=linear_config,
            namespace_label=label,
        )

    return model, cache, namespace, describe


def test_only_joint_dflash_prefill_publishes_layout(monkeypatch):
    cfg = NS(hf_config=NS(architectures=["Glm5NextForConditionalGeneration"]))
    args = NS(disaggregation_mode="prefill", speculative_algorithm="dflash")
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._pp_mamba_draft_cache = True
    connector._configure_glm53_cache(args, cfg)
    assert connector._decode_l3_joint_publication
    args.speculative_algorithm = "EAGLE"
    connector._configure_glm53_cache(args, cfg)
    with pytest.raises(ValueError, match="compatible registered PP draft layout"):
        connector.export_decode_l3_layout()

    args.speculative_algorithm = None
    connector._pp_mamba_draft_cache = False
    connector._draft_cache_plan = None
    connector.model_config, connector.cache_config, _, _ = p_fixture(monkeypatch)
    connector._configure_glm53_cache(args, cfg)
    connector._set_plain_glm53_prefill_namespace()
    assert connector.cache_format_namespace.startswith("sglang-glm53-prefill-v1:")
    with pytest.raises(ValueError, match="compatible registered PP draft layout"):
        connector.export_decode_l3_layout()


def test_glm53_full_and_state_keys_depend_on_layout_not_checkpoints(monkeypatch):
    cfg = NS(hf_config=NS(architectures=["Glm5NextForConditionalGeneration"]))
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.model_config = NS(pp_size=1, kv_dim=1)
    connector.rank_info = NS(num_layers_per_pp_stage=1)
    connector.cache_config = NS(mamba=None)
    connector._pp_mamba_draft_cache = False
    connector._attention_layer_ids = None
    connector._is_dsv4 = False
    connector.page_size = PAGE
    connector._kvcache = NS(dtype=torch.float8_e4m3fn, kv_buffer=[torch.empty((PAGE, 1, 2), dtype=torch.uint8)])
    connector._draft_kv_pools = (NS(layer_num=1, kv_buffer=[torch.empty((PAGE, 1, 2), dtype=torch.uint8)]),)
    monkeypatch.setenv("FLEXKV_MAMBA_DRAFT_TAIL", "0")
    args = NS(disaggregation_mode="prefill", speculative_algorithm="DFLASH", tp_size=1)
    tokens = np.arange(PAGE * 2, dtype=np.int64)

    def objects():
        connector._configure_glm53_cache(args, cfg)
        plan = connector._build_local_draft_cache_plan(args, None)
        desc = p_fixture(monkeypatch, fingerprint=plan.fingerprint)[3]()
        assert "identity" not in desc and ":weights:" not in desc["namespace"]
        layout = GLM53DecodeL3Layout.from_description(desc)
        return desc, layout.page_objects(tokens, ["same-scope"])

    # These checkpoints deliberately do not exist: no filesystem access is needed.
    args.model_path, args.revision = "/missing/original", "r1"
    args.speculative_draft_model_path = "/missing/draft-a"
    first = objects()
    args.model_path, args.revision, args.quantization = "/missing/kda-gptq", "r2", "modelopt_fp4"
    assert objects() == first
    args.speculative_draft_model_path, args.speculative_draft_model_revision = "/missing/draft-b", "r3"
    args.speculative_draft_model_quantization = "fp8"
    assert objects() == first
    # Same byte width does not imply compatible logical encodings.
    connector._kvcache.dtype = torch.float8_e5m2
    different_target = objects()
    connector._kvcache.dtype = torch.float8_e4m3fn
    connector._draft_kv_pools[0].dtype = torch.float8_e4m3fn
    different_draft = objects()
    for changed in (different_target, different_draft):
        for a, b in zip(first[1], changed[1], strict=True):
            assert a.full.key != b.full.key and a.state.key != b.state.key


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
        json.loads(json.dumps(desc))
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


def test_layout_rejects_legacy_schema_and_mismatched_namespace(monkeypatch):
    desc = p_fixture(monkeypatch)[3]()
    for version in (1, 2):
        with pytest.raises(ValueError, match="schema"):
            GLM53DecodeL3Layout.from_description({**desc, "schema_version": version})
    with pytest.raises(ValueError, match="format tag"):
        GLM53DecodeL3Layout.from_description({**desc, "namespace": desc["namespace"] + ":other"})


def test_bound_pd_registrations_and_physical_page_coverage(monkeypatch):
    layout = GLM53DecodeL3Layout.from_description(
        p_fixture(monkeypatch)[3]()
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
        p_fixture(monkeypatch)[3]()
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
        p_fixture(monkeypatch)[3]()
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
        ("schema_version", 0),
        ("full_size", 1),
        ("state_tag", "wrong"),
        ("key_protocol", "xxh3-128-v1"),
    ):
        with pytest.raises(ValueError):
            GLM53DecodeL3Layout.from_description({**desc, key: value})
    bad = copy.deepcopy(desc)
    bad["stages"][0]["full_format"][0] = str(
        torch.float8_e5m2
    )  # same byte dtype, different encoding
    with pytest.raises(ValueError, match="FP8"):
        GLM53DecodeL3Layout.from_description(bad)
    bad = copy.deepcopy(desc)
    bad["stages"][0]["state_formats"][0][1] = [
        4,
        12,
    ]  # same bytes, wrong TP slice axis geometry
    with pytest.raises(ValueError, match="KDA"):
        GLM53DecodeL3Layout.from_description(bad)
    layout = GLM53DecodeL3Layout.from_description(desc)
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
        p_fixture(monkeypatch)[3]()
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
