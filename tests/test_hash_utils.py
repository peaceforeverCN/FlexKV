"""flexkv.common.hash_utils: the numpy hashing path keeps the torch path's contract."""
import pickle
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from flexkv.common.block import PreparedPrefix, as_immutable_int64_tokens
from flexkv.common.hash_utils import Hasher, gen_hashes

pytestmark = pytest.mark.unit

TPB = 16


def test_gen_hashes_chains_blocks_like_the_incremental_hasher():
    tokens = np.arange(1, 4 * TPB + 1, dtype=np.int64)
    hashes = gen_hashes(tokens, TPB)
    assert hashes.dtype == np.uint64 and hashes.shape == (4,)
    h = Hasher()
    expected = []
    for b in range(4):
        h.update(tokens[b * TPB:(b + 1) * TPB])
        expected.append(int(h.digest()))
    assert hashes.tolist() == expected
    assert gen_hashes(np.repeat(tokens, 2)[::2], TPB).tolist() == expected
    assert gen_hashes(tokens[:2 * TPB + 5], TPB).tolist() == expected[:2]
    assert gen_hashes(tokens[:TPB - 1], TPB).size == 0


def test_gen_hashes_rejects_non_int64_tokens():
    """int32 tokens reinterpreted as int64 would hash the neighbouring memory
    (the torch path raised on them too)."""
    with pytest.raises(TypeError, match="int64"):
        gen_hashes(np.arange(2 * TPB, dtype=np.int32), TPB)


def test_gen_hashes_numpy_binding_checks_its_buffers():
    from flexkv import c_ext
    tokens = np.arange(2 * TPB, dtype=np.int64)
    out = np.zeros(2, dtype=np.uint64)
    with pytest.raises(TypeError, match="int64"):
        c_ext.gen_hashes_numpy(Hasher().hasher, tokens.astype(np.int32), TPB, out)
    with pytest.raises(TypeError, match="uint64"):
        c_ext.gen_hashes_numpy(Hasher().hasher, tokens, TPB, np.zeros(2, dtype=np.int64))
    with pytest.raises(ValueError, match="blocks"):          # 3 blocks asked of 32 tokens
        c_ext.gen_hashes_numpy(Hasher().hasher, tokens, TPB, np.zeros(3, dtype=np.uint64))
    with pytest.raises(ValueError, match="contiguous"):
        c_ext.gen_hashes_numpy(Hasher().hasher, np.repeat(tokens, 2)[::2], TPB, out)
    with pytest.raises(ValueError, match="tokens_per_block"):
        c_ext.gen_hashes_numpy(Hasher().hasher, tokens, 0, out)
    c_ext.gen_hashes_numpy(Hasher().hasher, tokens, TPB, out)  # the valid call still works
    assert out.tolist() == gen_hashes(tokens, TPB).tolist()


@pytest.mark.parametrize("length", [0, 2 * TPB])
def test_immutable_tokens_reuse_readonly_contiguous_int64_input(length):
    tokens = np.arange(length, dtype=np.int64)
    tokens.setflags(write=False)
    assert as_immutable_int64_tokens(tokens) is tokens
    assert PreparedPrefix(tokens, TPB).tokens is tokens


@pytest.mark.parametrize("dtype,stride", [(np.int64, 1), (np.int64, 2), (np.int32, 1)])
def test_immutable_tokens_copy_writable_input(dtype, stride):
    tokens = np.arange(4 * TPB, dtype=dtype)[::stride]
    expected = tokens.astype(np.int64, copy=True)
    snapshot = as_immutable_int64_tokens(tokens)
    prefix = PreparedPrefix(tokens, TPB)
    assert snapshot.dtype == np.int64
    assert snapshot.flags.c_contiguous and not snapshot.flags.writeable
    assert not np.shares_memory(snapshot, tokens)
    assert not np.shares_memory(prefix.tokens, tokens)
    assert tokens.flags.writeable
    tokens[:] = -1
    np.testing.assert_array_equal(snapshot, expected)
    np.testing.assert_array_equal(prefix.tokens, expected)


def test_immutable_tokens_copy_readonly_strided_input_and_validate_shape():
    tokens = np.arange(4 * TPB, dtype=np.int64)[::2]
    tokens.setflags(write=False)
    snapshot = as_immutable_int64_tokens(tokens)
    assert snapshot.flags.c_contiguous and not snapshot.flags.writeable
    assert not np.shares_memory(snapshot, tokens)
    np.testing.assert_array_equal(snapshot, tokens)
    with pytest.raises(ValueError, match="one-dimensional"):
        as_immutable_int64_tokens(np.zeros((2, 2), dtype=np.int64))


def test_prepared_prefix_shares_tokens_and_shallow_hash_slices():
    tokens = as_immutable_int64_tokens(np.arange(4 * TPB, dtype=np.int64))
    prefix = PreparedPrefix(tokens, TPB, ["tenant"])
    sequence = prefix.sequence()
    shorter = prefix.match(tokens[:2 * TPB + 3], TPB, ["tenant"])
    assert sequence.token_ids is tokens
    assert prefix.match(tokens, TPB, ["tenant"]) is sequence
    assert shorter is not sequence
    assert shorter.num_blocks == 2 and shorter.length == 2 * TPB
    assert np.shares_memory(shorter.token_ids, sequence.token_ids)
    assert np.shares_memory(shorter.block_hashes, sequence.block_hashes)
    assert not shorter.token_ids.flags.writeable
    assert shorter.block_hashes.flags.writeable
    probe = prefix.for_cpu_probe(2 * TPB + 3).sequence()
    assert np.shares_memory(probe.token_ids, sequence.token_ids)
    assert np.shares_memory(probe.block_hashes, sequence.block_hashes)
    assert prefix.match(tokens, TPB, ["other"]) is None


def test_prepared_prefix_pickle_keeps_readonly_state_not_shared_ipc_storage():
    prefix = PreparedPrefix(np.arange(4 * TPB, dtype=np.int64), TPB, ["tenant"])
    restored = pickle.loads(pickle.dumps(prefix))
    assert restored.transport_id == prefix.transport_id
    assert restored.sequence().token_ids is restored.tokens
    assert not restored.tokens.flags.writeable
    assert restored.sequence().block_hashes.flags.writeable
    assert not np.shares_memory(restored.sequence().block_hashes, prefix.sequence().block_hashes)
    assert not np.shares_memory(restored.tokens, prefix.tokens)
    np.testing.assert_array_equal(restored.tokens, prefix.tokens)
    np.testing.assert_array_equal(restored.sequence().block_hashes, prefix.sequence().block_hashes)


def test_native_hash_reuses_readonly_buffer_without_mutation_or_warning(monkeypatch):
    from flexkv import c_ext

    tokens = np.arange(4 * TPB, dtype=np.int64)
    expected_tokens = tokens.copy()
    expected_hashes = gen_hashes(tokens, TPB)
    expected_hasher = Hasher()
    expected_hasher.update(tokens)
    expected_digest = expected_hasher.digest()
    tokens.setflags(write=False)
    native_gen_hashes = c_ext.gen_hashes_numpy
    hasher = Hasher()
    native_hasher = hasher.hasher
    seen = []

    def update_numpy(array):
        assert array is tokens and not array.flags.writeable
        seen.append("update")
        native_hasher.update_numpy(array)

    def gen_hashes_numpy(native, array, page_size, hashes):
        assert array is tokens and not array.flags.writeable
        assert not np.shares_memory(array, hashes)
        seen.append("gen_hashes")
        native_gen_hashes(native, array, page_size, hashes)

    hasher.hasher = SimpleNamespace(update_numpy=update_numpy, digest=native_hasher.digest)
    monkeypatch.setattr(c_ext, "gen_hashes_numpy", gen_hashes_numpy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hasher.update(tokens)
        assert hasher.digest() == expected_digest
        np.testing.assert_array_equal(gen_hashes(tokens, TPB), expected_hashes)
    assert seen == ["update", "gen_hashes"]
    assert not tokens.flags.writeable
    np.testing.assert_array_equal(tokens, expected_tokens)


def test_hash128_matches_reference_chain_and_continuation():
    from flexkv.common.block import SequenceMeta
    from flexkv.common.hash_utils import gen_hashes128

    # Independent XXH3 vectors for the packed-u32 and tagged-int64 encodings.
    tokens = np.array([1, 2, 3, 4, -5, 6, 7, 8, 1 << 32, 9], dtype=np.int64)
    sequence = SequenceMeta(tokens, 3, ["tenant", "weights"], hash_bits=128)
    assert sequence.namespace_id == 0xcd56ae24cb04e4986ef4cded5ff8530a
    assert [sequence.get_hash(i) for i in range(sequence.num_blocks)] == [
        0x57ecabee0c64f4058d366f267996dd49,
        0x094b583d7247235aa02866cd5d47de25,
        0x4a5153cdb815b9e51249a9d55cdf1ad8,
    ]
    assert sequence.block_hashes.dtype == np.uint64
    assert sequence.block_hashes.shape == (3, 2)
    assert sequence.block_hashes_i64().data_ptr() == sequence.block_hashes.ctypes.data
    np.testing.assert_array_equal(
        gen_hashes128(tokens[3:], 3, sequence.get_hash(0)), sequence.block_hashes[1:])
    assert not np.array_equal(
        gen_hashes128(tokens[3:], 3, sequence.get_hash(0) ^ (1 << 64)), sequence.block_hashes[1:])
    assert gen_hashes128(tokens[:2], 3).shape == (0, 2)
    with pytest.raises(ValueError, match="NUL-free"):
        SequenceMeta(tokens, 3, ["tenant\x00weights"], hash_bits=128)


def test_wide_local_radix_keeps_same_low_different_high_keys_separate():
    from flexkv.cache.radixtree import RadixTreeIndex
    from flexkv.common.block import SequenceMeta

    tokens = np.arange(2 * TPB, dtype=np.int64)
    a, b, c = (SequenceMeta(tokens, TPB, hash_bits=128) for _ in range(3))
    high_bit = np.uint64(1 << 63)
    b.block_hashes[1, 1] ^= high_bit
    c.block_hashes[:, 1] ^= high_bit
    for peer in (b, c):
        np.testing.assert_array_equal(a.block_hashes[:, 0], peer.block_hashes[:, 0])

    tree = RadixTreeIndex(TPB, hash_bits=128)
    legacy = SequenceMeta(tokens, TPB)
    with pytest.raises(ValueError, match="expected 128"):
        tree.match_prefix(legacy)
    with pytest.raises(ValueError, match="expected 128"):
        tree.insert(legacy, np.array([90, 91], dtype=np.int64))

    def match(seq):
        return tree.match_prefix(seq, False).physical_blocks.tolist()

    def insert(seq, *slots):
        assert tree.insert(seq, np.array(slots, dtype=np.int64)) is not None

    insert(a, 10, 11)
    assert match(b) == [10]
    assert match(c) == []
    insert(b, 21)
    insert(c, 30, 31)
    assert match(a) == [10, 11]
    assert match(b) == [10, 21]
    assert match(c) == [30, 31]

    # A later matching child cannot skip a high-only mismatch in its parent.
    longer = SequenceMeta(np.arange(3 * TPB, dtype=np.int64), TPB, hash_bits=128)
    longer.block_hashes[:2] = c.block_hashes
    insert(longer, 40)
    query = SequenceMeta(longer.token_ids, TPB, hash_bits=128)
    query.block_hashes[:] = longer.block_hashes
    query.block_hashes[1, 1] ^= high_bit
    assert match(query) == [30]
    assert match(longer) == [30, 31, 40]
    # The index must also not retain an alias to a writable source key array.
    longer.block_hashes[-1, 1] ^= high_bit
    assert match(longer) == [30, 31]
    longer.block_hashes[-1, 1] ^= high_bit
    assert match(longer) == [30, 31, 40]

    slots, words = tree.evict(6)
    assert words.shape == (6, 2) and words.dtype == np.uint64
    assert {slot: tuple(row) for slot, row in zip(slots, words)} == {
        10: tuple(a.block_hashes[0]), 11: tuple(a.block_hashes[1]),
        21: tuple(b.block_hashes[1]), 30: tuple(c.block_hashes[0]),
        31: tuple(c.block_hashes[1]), 40: tuple(longer.block_hashes[2]),
    }
    assert match(a) == []
    tree.reset()
    assert tree.evict(0)[1].shape == (0, 2)


def test_explicit_wide_prepared_prefix_rejects_legacy_put_and_native_extension(monkeypatch):
    from flexkv import c_ext
    from flexkv.common.block import prepare_put_requests
    from flexkv.common.hash_utils import XXH3_128_PROTOCOL, gen_hashes128

    tokens = np.arange(4 * TPB, dtype=np.int64)
    scope = ("tenant",)
    wide = PreparedPrefix(tokens, TPB, scope, hash_bits=128)
    state = wide.__getstate__()
    assert state[-1] == XXH3_128_PROTOCOL
    assert len(PreparedPrefix(tokens, TPB, scope).__getstate__()) == 5
    # This trusted, in-process round trip exercises the worker's existing format.
    payload = pickle.dumps(wide)
    restored = pickle.loads(payload)
    assert restored.transport_id == wide.transport_id
    assert restored.hash_bits == 128
    np.testing.assert_array_equal(restored.sequence().block_hashes, wide.sequence().block_hashes)
    assert not np.shares_memory(restored.sequence().block_hashes, wide.sequence().block_hashes)
    prefix = restored.match(tokens[:2 * TPB], TPB, scope, hash_bits=128)
    np.testing.assert_array_equal(prefix.block_hashes, wide.sequence().block_hashes[:2])
    with pytest.raises(ValueError, match="protocol"):
        prepare_put_requests([dict(token_ids=tokens, namespace=scope, prepared_prefix=restored)], TPB)
    with pytest.raises(ValueError, match="transport state"):
        object.__new__(PreparedPrefix).__setstate__(state[:-1])
    with pytest.raises(ValueError, match="transport protocol"):
        object.__new__(PreparedPrefix).__setstate__((*state[:-1], "future-v9"))
    monkeypatch.delattr(c_ext, "HASH128_ABI")
    with pytest.raises(RuntimeError, match="matching FlexKV native extension"):
        pickle.loads(payload)
    with pytest.raises(RuntimeError, match="matching FlexKV native extension"):
        gen_hashes128(tokens, TPB)
    assert gen_hashes(tokens, TPB).shape == (4,)


def test_wide_hashes_cannot_enter_legacy_hash_or_radix_calls():
    import torch
    from flexkv import c_ext
    from flexkv.cache.radixtree import RadixTreeIndex
    from flexkv.common.block import SequenceMeta
    from flexkv.common.hash_utils import get_hash_size

    tokens = np.arange(2 * TPB, dtype=np.int64)
    wide = SequenceMeta(tokens, TPB, hash_bits=128)
    wide_i64 = wide.block_hashes_i64()
    assert get_hash_size() == 8
    legacy = SequenceMeta(tokens, TPB)
    assert legacy.block_hashes.shape == (2,) and legacy.block_hashes.itemsize == 8
    assert RadixTreeIndex(TPB).evict(0)[1].dtype == np.int64
    with pytest.raises(ValueError, match="expected 64"):
        RadixTreeIndex(TPB).match_prefix(wide)
    with pytest.raises(ValueError, match="legacy 64"):
        c_ext.gen_hashes_numpy(Hasher().hasher, tokens, TPB, wide.block_hashes)
    with pytest.raises(RuntimeError, match="legacy 64"):
        c_ext.gen_hashes(Hasher().hasher, torch.from_numpy(tokens), TPB, wide_i64)

    tree = c_ext.CRadixTreeIndex(TPB)
    slots = torch.tensor([3, 4], dtype=torch.int64)
    assert tree.insert(slots, legacy.block_hashes_i64(), 2, -1) is not None
    with pytest.raises(RuntimeError, match="legacy 64"):
        tree.match_prefix(wide_i64, 2, False)
    with pytest.raises(RuntimeError, match="legacy 64"):
        tree.insert(slots, wide_i64, 2, -1)
    evicted = torch.empty(0, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="legacy 64"):
        tree.evict(evicted, wide_i64, 2)
    assert tree.match_prefix(legacy.block_hashes_i64(), 2, False).physical_blocks.tolist() == [3, 4]


def test_redis_radix_refuses_wide_hashes_before_redis_io():
    import torch
    from flexkv import c_ext
    from flexkv.common.block import SequenceMeta

    if not hasattr(c_ext, "DistributedRadixTree"):
        pytest.skip("optional Redis radix extension was not built")
    tokens = np.arange(TPB, dtype=np.int64)
    wide = SequenceMeta(tokens, TPB, hash_bits=128).block_hashes_i64()
    legacy = SequenceMeta(tokens, TPB).block_hashes_i64()
    local = c_ext.LocalRadixTree(TPB, max_num_blocks=8, swap_block_threshold=0)
    remote = c_ext.DistributedRadixTree(TPB, 8, 1)
    slots = torch.tensor([3], dtype=torch.int64)
    try:
        for tree in (local, remote):
            with pytest.raises(RuntimeError, match="legacy 64"):
                tree.match_prefix(wide, 1, False)
        with pytest.raises(RuntimeError, match="legacy 64"):
            local.insert(slots, wide, 1, -1)
        assert local.insert(slots, legacy, 1, -1) is not None
        assert local.match_prefix(legacy, 1, False).physical_blocks.tolist() == [3]
    finally:
        local.reset()


def test_radixshmem_refuses_wide_hashes_without_opening_a_region(monkeypatch):
    import sys
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    from flexkv.common.block import SequenceMeta

    module = sys.modules.get('flexkv.cache.radix_shmem_engine')
    if module is None:
        fake = SimpleNamespace(COMPONENT_MASK_FULL=1, COMPONENT_MASK_SWA=2,
                               ComponentType=SimpleNamespace(FULL=1, SWA=2))
        monkeypatch.setitem(sys.modules, 'radixshmem', fake)
        path = Path(__file__).resolve().parents[1] / 'flexkv/cache/radix_shmem_engine.py'
        spec = spec_from_file_location('_radixshmem_hash_abi_test', path)
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    wide = SequenceMeta(np.arange(TPB, dtype=np.int64), TPB, hash_bits=128)
    engine = object.__new__(module.CacheEngineRadixShmem)
    engine.peer_enabled = True
    for operation in (engine.match, engine.prefetch,
                      lambda seq: engine.insert(seq, np.array([1]), 1)):
        with pytest.raises(ValueError, match='legacy 64'):
            operation(wide)
