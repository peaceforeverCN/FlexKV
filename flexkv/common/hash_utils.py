import time
from typing import NewType, Optional

import numpy as np

from flexkv import c_ext


HashType = NewType('HashType', int)
HASH_BITS_LEGACY = 64
HASH_BITS_WIDE = 128
XXH64_PROTOCOL = 'xxh64-v1'
XXH3_128_PROTOCOL = 'xxh3-128-v1'


def require_hash128_native():
    # No fallback to XXH64 or to the low word of a wide hash.
    if getattr(c_ext, 'HASH128_ABI', None) != 1:
        raise RuntimeError('XXH3-128 v1 requires a matching FlexKV native extension')


def gen_hashes128(token_ids: np.ndarray, tokens_per_block: int,
                  anchor: Optional[HashType] = None) -> np.ndarray:
    """XXH3-128 chain, one native uint64 [low, high] row per block."""
    require_hash128_native()
    token_ids = np.require(token_ids, requirements=['C', 'A'])
    if token_ids.dtype != np.int64:
        raise TypeError(f'gen_hashes128: token_ids must be int64, got {token_ids.dtype}')
    words = None
    if anchor is not None:
        if isinstance(anchor, (bool, np.bool_)) or not isinstance(anchor, (int, np.integer)):
            raise TypeError('anchor must be an unsigned 128-bit integer')
        anchor_int = int(anchor)
        if not 0 <= anchor_int < (1 << 128):
            raise ValueError('anchor must be an unsigned 128-bit integer')
        words = (anchor_int & ((1 << 64) - 1), anchor_int >> 64)
    return c_ext.gen_hashes128_numpy(token_ids, tokens_per_block, words)


def digest_hash128(data: bytes) -> HashType:
    require_hash128_native()
    lo, hi = c_ext.digest_hash128(data)
    return HashType((hi << 64) | lo)


def hash128_row_to_int(row: np.ndarray) -> HashType:
    return HashType((int(row[1]) << 64) | int(row[0]))


def get_hash_size() -> int:
    return int(c_ext.get_hash_size())

class Hasher:
    def __init__(self) -> None:
        self.hasher = c_ext.Hasher()

    def reset(self) -> None:
        self.hasher.reset()

    def update(self, array: np.ndarray) -> None:
        """Hash a CPU buffer read-only; retain its owner through the native call."""
        array = np.ascontiguousarray(array)
        self.hasher.update_numpy(array)

    def digest(self) -> HashType:
        return HashType(self.hasher.digest())

_HASHER = Hasher()

def hash_array(array: np.ndarray) -> HashType:
    _HASHER.reset()
    _HASHER.update(array)
    return HashType(_HASHER.digest())

def hash_array_with_prefix(array: np.ndarray, prefix: int) -> HashType:
    """Hash array with a prefix value (e.g., device type) to avoid collisions."""
    _HASHER.reset()
    # Add prefix as a single-element array to the hash
    _HASHER.update(np.array([prefix], dtype=np.int64))
    _HASHER.update(array)
    return HashType(_HASHER.digest())

def gen_hashes(token_ids: np.ndarray, tokens_per_block: int, hasher: Optional[Hasher] = None) -> np.ndarray:
    """Read CPU tokens synchronously without copying contiguous read-only inputs."""
    token_ids = np.ascontiguousarray(token_ids)
    if token_ids.dtype != np.int64:
        raise TypeError(f"gen_hashes: token_ids must be int64, got {token_ids.dtype}")
    block_hashes = np.zeros(token_ids.size // tokens_per_block, dtype=np.uint64)
    if hasher is None:
        hasher = Hasher()
    kwargs = {"release_gil": True} if hasher is not _HASHER and token_ids.size >= 4096 else {}
    c_ext.gen_hashes_numpy(hasher.hasher, token_ids, tokens_per_block, block_hashes, **kwargs)
    return block_hashes

if __name__ == "__main__":
    np.random.seed(0)
    token_ids = np.random.randint(0, 10000, (1000, ), dtype=np.int64)
    print(f"token ids length: {token_ids.shape[0]}")
    result = hash_array(token_ids)
    start = time.time()
    for i in range(1):
        result = hash_array(token_ids)
    end = time.time()
    print(f"array hash: {result}, average time: {(end - start)*1000/5}ms")
    # start = time.time()
    # result2 = gen_hashes(token_ids, 16)
    # end = time.time()
    # print(f"block hashes: {result2}, time: {(end - start)*1000}ms")
