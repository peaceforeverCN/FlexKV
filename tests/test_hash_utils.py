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
