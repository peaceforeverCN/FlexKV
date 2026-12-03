import ctypes
from copy import copy
from dataclasses import dataclass, field
from threading import Lock
from enum import Enum, auto
from typing import List, NewType, Optional
import uuid

import numpy as np
import torch

from flexkv.common.hash_utils import HashType, Hasher, gen_hashes, get_hash_size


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

    def __init__(self, token_ids: np.ndarray, tokens_per_block: int, namespace: Optional[List[str]] = None):
        assert token_ids.ndim == 1
        assert tokens_per_block > 0
        
        self.token_ids = token_ids
        self.tokens_per_block = tokens_per_block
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
        return HashType(int(self.block_hashes[block_id].item()))

    def gen_hashes(self) -> None:
        if self._has_hashes:
            return
        assert self.token_ids.ndim == 1

        hasher = self._create_initialized_hasher()

        self.block_hashes = gen_hashes(self.token_ids, self.tokens_per_block, hasher)

        assert self.block_hashes.ndim == 1
        assert self.block_hashes.size == self.num_blocks
        assert self.block_hashes.itemsize == get_hash_size()
        self._has_hashes = True

    def block_hashes_i64(self):
        self.gen_hashes()
        tensor = getattr(self, "_block_hashes_i64", None)
        if (tensor is None or tensor.numel() != self.block_hashes.size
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

    def __init__(self, token_ids, tokens_per_block, namespace=None):
        if isinstance(tokens_per_block, bool) or not isinstance(tokens_per_block, int) or tokens_per_block <= 0:
            raise ValueError("tokens_per_block must be a positive integer")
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
        return self.tokens, self.tokens_per_block, self.namespace, sequence, self.transport_id

    def __setstate__(self, state):
        tokens, page_size, namespace, sequence, transport_id = state
        self.__init__(tokens, page_size, namespace)
        if (not isinstance(transport_id, str) or len(transport_id) != 32
                or any(c not in "0123456789abcdef" for c in transport_id)):
            raise ValueError("Invalid prepared prefix transport identity")
        self.transport_id = transport_id
        if (not isinstance(sequence, SequenceMeta)
                or sequence.tokens_per_block != page_size
                or tuple(sequence._namespace or ()) != self.namespace
                or not np.array_equal(sequence.token_ids, self.tokens)
                or sequence.block_hashes.ndim != 1
                or len(sequence.block_hashes) != len(self.tokens) // page_size
                or sequence.block_hashes.dtype not in (np.dtype(np.uint64), np.dtype(np.int64))):
            raise ValueError("Invalid prepared prefix transport state")
        self._sequence = copy(sequence)
        self._sequence.token_ids = self.tokens
        self._sequence.block_hashes = sequence.block_hashes.copy()
        self._sequence._has_hashes = True

    def remote_observation(self, swa_aware):
        with self._hash_lock:
            return self._remote_observations.get(swa_aware)

    def record_remote_observation(self, swa_aware, value):
        with self._hash_lock:
            previous = self._remote_observations.get(swa_aware)
            if previous is None or value[0] >= previous[0]:
                self._remote_observations[swa_aware] = value

    def sequence(self):
        with self._hash_lock:
            if self._sequence is None:
                self._sequence = SequenceMeta(
                    self.tokens, self.tokens_per_block,
                    list(self.namespace) if self.namespace else None,
                )
            return self._sequence

    def covers(self, token_ids, tokens_per_block, namespace):
        if tokens_per_block != self.tokens_per_block or tuple(namespace or ()) != self.namespace:
            return False
        ids = np.asarray(token_ids)
        if ids.ndim != 1:
            return False
        end = len(ids) // self.tokens_per_block * self.tokens_per_block
        return end <= len(self.tokens) and _same_token_prefix(self.tokens, ids, end)

    def match(self, token_ids, tokens_per_block, namespace):
        if not self.covers(token_ids, tokens_per_block, namespace):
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
        return self.prefix.match(self.prefix.tokens[:self.length], self.tokens_per_block, self.prefix.namespace)
