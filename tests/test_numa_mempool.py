import numpy as np
import pytest

from flexkv.cache.mempool import Mempool

RANGES = ((0, 8, 0), (8, 16, 1))


def test_local_first_spills_only_after_local_capacity():
    pool = Mempool(16, RANGES)
    np.testing.assert_array_equal(pool.allocate_blocks(6, 1), np.arange(8, 14))
    np.testing.assert_array_equal(pool.allocate_blocks(4, 1), [14, 15, 0, 1])
    assert pool.num_used_blocks == 10


@pytest.mark.parametrize("preferred", [None, 99])
def test_unknown_topology_balances_regions(preferred):
    pool = Mempool(16, RANGES)
    blocks = pool.allocate_blocks(6, preferred)
    assert np.count_nonzero(blocks < 8) == 3
    assert np.count_nonzero(blocks >= 8) == 3


def test_balancing_with_empty_region_and_unequal_capacity():
    pool = Mempool(16, ((0, 2, 0), (2, 9, 1), (9, 16, 2)))
    pool.allocate_blocks(2, 0)
    blocks = pool.allocate_blocks(10)
    assert np.count_nonzero(blocks < 2) == 0
    assert np.count_nonzero((blocks >= 2) & (blocks < 9)) == 5
    assert np.count_nonzero(blocks >= 9) == 5


def test_odd_allocations_rotate_remainder():
    pool = Mempool(16, RANGES)
    assert pool.allocate_blocks(1)[0] < 8
    assert pool.allocate_blocks(1)[0] >= 8


@pytest.mark.parametrize("ranges", [None, (), ((0, 16, 0),)])
def test_legacy_or_single_region(ranges):
    pool = Mempool(16, ranges)
    assert pool.allocate_blocks(0).size == 0
    np.testing.assert_array_equal(pool.allocate_blocks(3, 1), [0, 1, 2])


@pytest.mark.parametrize("ranges", [
    ((0, 7, 0),), ((1, 8, 0),), ((0, 9, 0),), ((0, 8, -1),),
    ((0, 8, 0.5),), ((0, 8, True),), ((False, 8, 0),),
    ((0, 4, 0), (5, 8, 1)), ((0, 5, 0), (4, 8, 1)),
    ((0, 8, "0"),), ((0, 0, 0),),
])
def test_invalid_ranges_never_silently_disable_partition(ranges):
    with pytest.raises(ValueError):
        Mempool(8, ranges)


def test_recycle_duplicates_is_conservative_and_double_free_is_atomic():
    pool = Mempool(16, RANGES)
    allocated = pool.allocate_blocks(4, 1)
    pool.recycle_blocks(np.repeat(allocated[:2], 2))
    before = pool._free_mask.copy()
    remaining = pool.num_free_blocks
    with pytest.raises(ValueError, match="already free"):
        pool.recycle_blocks(allocated)
    np.testing.assert_array_equal(pool._free_mask, before)
    assert pool.num_free_blocks == remaining
    pool.recycle_blocks(allocated[2:])
    assert pool.num_free_blocks == 16


def test_reset_keeps_partition_and_allocation_history():
    pool = Mempool(16, RANGES)
    pool.allocate_blocks(4, 1)
    pool.reset()
    assert pool.numa_block_ranges == RANGES and pool.has_allocated
    assert pool.num_free_blocks == 16
    np.testing.assert_array_equal(pool.allocate_blocks(2, 1), [8, 9])


def test_random_allocate_recycle_preserves_total_and_per_region_counts():
    rng = np.random.default_rng(42)
    pool = Mempool(31, ((0, 3, 0), (3, 13, 1), (13, 31, 2)))
    used = set()
    for _ in range(1500):
        if used and (not pool.num_free_blocks or rng.random() < 0.45):
            count = int(rng.integers(1, len(used) + 1))
            blocks = rng.choice(sorted(used), count, replace=False).astype(np.int64)
            pool.recycle_blocks(blocks)
            used.difference_update(blocks.tolist())
        else:
            count = int(rng.integers(0, pool.num_free_blocks + 1))
            preference = [None, 0, 1, 2, 9][int(rng.integers(5))]
            blocks = pool.allocate_blocks(count, preference)
            assert len(set(blocks.tolist())) == count
            assert not used.intersection(blocks.tolist())
            used.update(blocks.tolist())
        assert pool.num_used_blocks == len(used)
        assert pool.num_free_blocks + len(used) == 31
        for region in pool._regions:
            assert region.num_free == np.count_nonzero(pool._free_mask[region.start:region.end])
