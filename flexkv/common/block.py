import ctypes
from copy import copy
from dataclasses import dataclass, field
from threading import Lock
from enum import Enum, auto
from typing import List, Optional
import uuid

import numpy as np
import torch

from flexkv.common.hash_utils import (
    HASH_BITS_LEGACY, HASH_BITS_WIDE, XXH3_128_PROTOCOL, HashType, Hasher, digest_hash128,
    gen_hashes, gen_hashes128, get_hash_size, hash128_row_to_int, require_hash128_native,
)


def as_immutable_int64_tokens(token_ids) -> np.ndarray:
    """Reuse a read-only contiguous token key, or take a private snapshot.

    Reused arrays and their backing storage must remain unmodified by callers.
    """
    if (
        isinstance(token_ids, np.ndarray)
        and token_ids.ndim == 1
        and token_ids.dtype == np.int64
        and token_ids.flags.c_contiguous
        and not token_ids.flags.writeable
    ):
        return token_ids
    tokens = np.array(token_ids, dtype=np.int64, copy=True, order="C")
    if tokens.ndim != 1:
        raise ValueError("token_ids must be one-dimensional")
    tokens.setflags(write=False)
    return tokens


def _get_namespace_hash_key(namespace: Optional[List[str]]) -> Optional[np.ndarray]:
    if not namespace or len(namespace) == 0:
        return None
    
    # Use null character as delimiter to prevent ambiguity
    # e.g. ["a:b", "c"] → "a:b\x00c" != ["a", "b:c"] → "a\x00b:c"
    namespace_key = "\x00".join(namespace)
    namespace_bytes = namespace_key.encode('utf-8')
    namespace_array = np.frombuffer(namespace_bytes, dtype=np.uint8).astype(np.int64)
    return namespace_array


def _get_namespace_hash128_seed(namespace: Optional[List[str]]) -> Optional[HashType]:
    if any(not part or '\x00' in part for part in (namespace or ())):
        raise ValueError('128-bit hash namespaces require non-empty, NUL-free components')
    key = _get_namespace_hash_key(namespace)
    return None if key is None else digest_hash128(key.astype('<i8', copy=False).tobytes())


def hash_token(token_ids: np.ndarray, namespace: Optional[List[str]]) -> HashType:
    hasher = Hasher()
    hasher.reset()

    if namespace:
        namespace_key = _get_namespace_hash_key(namespace)
        if namespace_key is not None:
            hasher.update(namespace_key)

    hasher.update(token_ids)

    return HashType(hasher.digest())


def format_block_hash(value: Optional[int]) -> str:
    """Format signed or unsigned 64-bit hashes as fixed-width hex."""
    if value is None:
        return "-"
    return f"0x{int(value) & ((1 << 64) - 1):016x}"


@dataclass
class SequenceMeta:

    token_ids: np.ndarray

    tokens_per_block: int

    block_hashes: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))

    _has_hashes: bool = False

    namespace_id: Optional[int] = None

    hash_bits: int = HASH_BITS_LEGACY

    def __init__(self, token_ids: np.ndarray, tokens_per_block: int,
                 namespace: Optional[List[str]] = None, *, hash_bits: int = HASH_BITS_LEGACY):
        assert token_ids.ndim == 1
        assert tokens_per_block > 0
        if type(hash_bits) is not int or hash_bits not in (HASH_BITS_LEGACY, HASH_BITS_WIDE):
            raise ValueError('expected a 64-bit or 128-bit block hash protocol')

        self.token_ids = token_ids
        self.tokens_per_block = tokens_per_block
        self.hash_bits = hash_bits
        self.namespace_id = None
        self.block_hashes = np.array([], dtype=np.int64)
        self._has_hashes = False

        self._namespace = namespace

        self.gen_hashes()

    @property
    def num_blocks(self) -> int:
        return len(self.token_ids) // self.tokens_per_block

    @property
    def length(self) -> int:
        return len(self.token_ids)

    def has_hashes(self) -> bool:
        return self._has_hashes

    def _create_initialized_hasher(self) -> Hasher:
        hasher = Hasher()
        hasher.reset()
        if self._namespace and len(self._namespace) > 0:
            namespace_key = _get_namespace_hash_key(self._namespace)
            if namespace_key is not None:
                hasher.update(namespace_key)
                self.namespace_id = int(hasher.digest())
        return hasher

    def get_hash(self, block_id: int) -> Optional[HashType]:
        if block_id >= self.num_blocks:
            return None
        assert self._has_hashes, "Hashes should be generated during initialization"
        if self.hash_bits == HASH_BITS_WIDE:
            return hash128_row_to_int(self.block_hashes[block_id])
        return HashType(int(self.block_hashes[block_id].item()))

    def gen_hashes(self) -> None:
        if self._has_hashes:
            return
        assert self.token_ids.ndim == 1

        if self.hash_bits == HASH_BITS_WIDE:
            self.namespace_id = _get_namespace_hash128_seed(self._namespace)
            self.block_hashes = gen_hashes128(self.token_ids, self.tokens_per_block, self.namespace_id)
        else:
            if get_hash_size() != 8:
                raise RuntimeError('legacy XXH64 requires the 8-byte FlexKV native ABI')
            hasher = self._create_initialized_hasher()
            self.block_hashes = gen_hashes(self.token_ids, self.tokens_per_block, hasher)
        self.validate_hashes(self.hash_bits)
        self._has_hashes = True

    def validate_hashes(self, hash_bits: int) -> None:
        hashes = self.block_hashes
        if self.hash_bits != hash_bits:
            raise ValueError(f'block hash protocol mismatch: expected {hash_bits} bits, got {self.hash_bits}')
        if hash_bits == HASH_BITS_WIDE:
            valid = hashes.dtype == np.uint64 and hashes.shape == (self.num_blocks, 2)
        else:
            valid = hashes.dtype in (np.uint64, np.int64) and hashes.shape == (self.num_blocks,)
        if not valid or not hashes.flags.c_contiguous or not hashes.flags.aligned:
            raise ValueError(f'invalid array for {hash_bits}-bit block hash protocol')

    def block_hashes_i64(self):
        self.gen_hashes()
        self.validate_hashes(self.hash_bits)
        tensor = getattr(self, "_block_hashes_i64", None)
        if (tensor is None or tuple(tensor.shape) != self.block_hashes.shape
                or tensor.data_ptr() != self.block_hashes.ctypes.data):
            tensor = torch.from_numpy(self.block_hashes.view(np.int64))
            self._block_hashes_i64 = tensor
        return tensor


_memcmp = getattr(ctypes.CDLL(None), "memcmp", None)
if _memcmp is not None:
    _memcmp.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
    _memcmp.restype = ctypes.c_int


def _same_token_prefix(stored, tokens, end):
    if (type(tokens) is np.ndarray and tokens.ndim == stored.ndim == 1
            and tokens.dtype == stored.dtype == np.int64
            and tokens.flags.c_contiguous and stored.flags.c_contiguous
            and 0 <= end <= min(stored.size, tokens.size)):
        if stored.ctypes.data == tokens.ctypes.data:
            return True
        if end >= 4096 and _memcmp is not None:
            return _memcmp(stored.ctypes.data, tokens.ctypes.data, end * stored.itemsize) == 0
    return np.array_equal(stored[:end], tokens[:end])


class PreparedPrefix:
    """Shared immutable IDs with one namespace-seeded lazy hash chain."""

    def __init__(self, token_ids, tokens_per_block, namespace=None, *, hash_bits=HASH_BITS_LEGACY):
        if isinstance(tokens_per_block, bool) or not isinstance(tokens_per_block, int) or tokens_per_block <= 0:
            raise ValueError("tokens_per_block must be a positive integer")
        if type(hash_bits) is not int or hash_bits not in (HASH_BITS_LEGACY, HASH_BITS_WIDE):
            raise ValueError("Invalid prepared prefix hash protocol")
        self.hash_bits = hash_bits
        self.tokens = as_immutable_int64_tokens(token_ids)
        self.tokens_per_block = tokens_per_block
        self.namespace = tuple(namespace or ())
        if any(not isinstance(part, str) for part in self.namespace):
            raise ValueError("namespace components must be strings")
        self._sequence = None
        self._hash_lock = Lock()
        self._remote_observations = {}
        self.transport_id = uuid.uuid4().hex

    def __getstate__(self):
        sequence = self.sequence()
        sequence.validate_hashes(self.hash_bits)
        legacy = self.tokens, self.tokens_per_block, self.namespace, sequence, self.transport_id
        # Keep the old five-field wire compatible, but make an old decoder
        # reject the wide state before accepting an untagged digest.
        return legacy if self.hash_bits == HASH_BITS_LEGACY else (*legacy, XXH3_128_PROTOCOL)

    def __setstate__(self, state):
        if len(state) == 5:
            hash_bits = HASH_BITS_LEGACY
        elif len(state) == 6 and state[5] == XXH3_128_PROTOCOL:
            require_hash128_native()
            hash_bits = HASH_BITS_WIDE
        else:
            raise ValueError("Invalid prepared prefix transport protocol")
        tokens, page_size, namespace, sequence, transport_id = state[:5]
        self.__init__(tokens, page_size, namespace, hash_bits=hash_bits)
        if (not isinstance(transport_id, str) or len(transport_id) != 32
                or any(c not in "0123456789abcdef" for c in transport_id)):
            raise ValueError("Invalid prepared prefix transport identity")
        self.transport_id = transport_id
        if (not isinstance(sequence, SequenceMeta)
                or sequence.tokens_per_block != page_size
                or sequence.hash_bits != hash_bits
                or tuple(sequence._namespace or ()) != self.namespace
                or not np.array_equal(sequence.token_ids, self.tokens)):
            raise ValueError("Invalid prepared prefix transport state")
        sequence.validate_hashes(hash_bits)
        self._sequence = copy(sequence)
        self._sequence.token_ids = self.tokens
        self._sequence.block_hashes = sequence.block_hashes.copy()
        self._sequence._has_hashes = True

    def remote_observation(self, pool_id):
        with self._hash_lock:
            return self._remote_observations.get(pool_id)

    def record_remote_observation(self, pool_id, value):
        with self._hash_lock:
            previous = self._remote_observations.get(pool_id)
            if previous is None or value[0] >= previous[0]:
                self._remote_observations[pool_id] = value

    def sequence(self):
        with self._hash_lock:
            if self._sequence is None:
                self._sequence = SequenceMeta(
                    self.tokens, self.tokens_per_block,
                    list(self.namespace) if self.namespace else None, hash_bits=self.hash_bits,
                )
            return self._sequence

    def covers(self, token_ids, tokens_per_block, namespace, *, hash_bits=HASH_BITS_LEGACY):
        if hash_bits != self.hash_bits:
            raise ValueError("Prepared prefix hash protocol mismatch")
        if tokens_per_block != self.tokens_per_block or tuple(namespace or ()) != self.namespace:
            return False
        ids = np.asarray(token_ids)
        if ids.ndim != 1:
            return False
        end = len(ids) // self.tokens_per_block * self.tokens_per_block
        return end <= len(self.tokens) and _same_token_prefix(self.tokens, ids, end)

    def match(self, token_ids, tokens_per_block, namespace, *, hash_bits=HASH_BITS_LEGACY):
        if not self.covers(token_ids, tokens_per_block, namespace, hash_bits=hash_bits):
            return None
        end = len(token_ids) // self.tokens_per_block * self.tokens_per_block
        sequence = self.sequence()
        if end == len(self.tokens):
            return sequence
        prefix = copy(sequence)
        prefix.token_ids = sequence.token_ids[:end]
        prefix.block_hashes = sequence.block_hashes[:end // self.tokens_per_block]
        return prefix

    def for_cpu_probe(self, length):
        if isinstance(length, bool) or not isinstance(length, int) or not 0 <= length <= len(self.tokens):
            raise ValueError("CPU probe length outside prepared prefix")
        return _PreparedPrefixProbe(self, length)


def require_legacy_prefetch_prefix(prefix):
    """Reject non-legacy prepared prefixes without computing or inspecting digests."""
    if prefix is None:
        return
    if not isinstance(prefix, PreparedPrefix):
        raise ValueError("Invalid prepared prefix")
    if type(prefix.hash_bits) is not int or prefix.hash_bits != HASH_BITS_LEGACY:
        raise ValueError("Unsupported prepared prefix key protocol: production prefetch requires XXH64")


def prepare_put_requests(requests, tokens_per_block, validate_slots=None):
    if validate_slots is not None:
        validate_slots()
    prepared = []
    for request in requests:
        value = dict(request)
        tokens = as_immutable_int64_tokens(value["token_ids"])
        prefix = value.get("prepared_prefix")
        if prefix is None:
            prefix = PreparedPrefix(tokens, tokens_per_block, value.get("namespace"))
        if not prefix.covers(tokens, tokens_per_block, value.get("namespace")):
            raise ValueError("Prepared PUT prefix differs from tokens/page/namespace")
        prefix.sequence().gen_hashes()
        value.update(token_ids=tokens, prepared_prefix=prefix)
        prepared.append(value)
    return prepared


@dataclass(frozen=True)
class _PreparedPrefixProbe:
    prefix: PreparedPrefix
    length: int

    @property
    def tokens_per_block(self):
        return self.prefix.tokens_per_block

    def sequence(self):
        return self.prefix.match(self.prefix.tokens[:self.length], self.tokens_per_block,
                                 self.prefix.namespace, hash_bits=self.prefix.hash_bits)
