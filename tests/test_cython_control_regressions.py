"""CPU regressions for control paths used by release-Cython modules."""
from types import SimpleNamespace
import threading

import numpy as np
import pytest
import torch

from flexkv.common.block import PreparedPrefix, SequenceMeta
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.prefetch.planner import MooncakeChunkPlanner, PrefetchContext

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("namespace", [None, [], ["tenant"], ("tenant",)])
def test_prepared_prefix_sequence_preserves_namespace_hashes(namespace):
    tokens = np.arange(8, dtype=np.int64)
    prefix = PreparedPrefix(tokens, 4, namespace)
    sequence = prefix.sequence()
    expected = SequenceMeta(tokens, 4, list(namespace) if namespace else None)

    assert prefix.namespace == tuple(namespace or ())
    assert prefix.sequence() is sequence
    np.testing.assert_array_equal(sequence.block_hashes, expected.block_hashes)
    assert sequence.namespace_id == expected.namespace_id
    assert prefix.match(tokens, 4, ["another-tenant"]) is None


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("with_swa", [False, True])
def test_store_batch_preserves_full_and_swa_snapshot_ownership(owned, with_swa):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 4
    connector._pending_store_batch = None
    connector._inflight_stores = {}
    connector._arrival_lookup_enabled = False
    connector._sync_ctx = SimpleNamespace(needs_sync=False, is_sync_leader=False)
    stores = []
    for index in range(2):
        slots = torch.arange(9, dtype=torch.int64) + index * 16
        stores.append(dict(
            rid=f"request-{index}",
            token_ids=np.arange(9, dtype=np.int64),
            kv_indices=slots,
            swa_indices=slots + 32 if with_swa else None,
            namespace=["tenant"],
            owned_cpu_snapshot=owned,
        ))

    batch = connector._prepare_store_batch(stores)

    assert batch.positions == [0, 1]
    for index, store in enumerate(stores):
        snapshot = batch.stores[index]
        np.testing.assert_array_equal(snapshot["token_ids"], store["token_ids"][:8])
        assert not snapshot["token_ids"].flags.writeable
        assert snapshot["namespace"] == ["tenant"]
        assert snapshot["kv_indices"] is batch.prepared[index][0]
        assert torch.equal(snapshot["kv_indices"], store["kv_indices"][:8])
        assert (snapshot["kv_indices"].data_ptr() == store["kv_indices"].data_ptr()) == owned
        if with_swa:
            assert snapshot["swa_indices"] is batch.prepared[index][1]
            assert torch.equal(snapshot["swa_indices"], store["swa_indices"][:8])
            assert (snapshot["swa_indices"].data_ptr() == store["swa_indices"].data_ptr()) == owned
        else:
            assert snapshot["swa_indices"] is None


@pytest.mark.parametrize("exists,matched,checkpoints", [
    ([0, 0, 0, 0], 0, ()),
    ([1, 1, 1, 0], 1, (4,)),
    ([1, 1, 1, 1], 2, (4, 8)),
])
def test_swa_query_publishes_last_available_checkpoint(exists, matched, checkpoints):
    planner = MooncakeChunkPlanner.__new__(MooncakeChunkPlanner)
    planner.block_size = 4
    planner.engine = SimpleNamespace(_runtime=None)
    planner.cache = SimpleNamespace(
        _cache_tree_lock=threading.RLock(),
        cpu_cache_engine=SimpleNamespace(match=lambda sequence: SimpleNamespace(
            num_matched_blocks=0, swa_hit_blocks=0,
        )),
        remote_cache_engine=SimpleNamespace(_build_pool_key=lambda key, pool: str(pool) + key),
    )

    def batch_exists(keys):
        assert len(keys) == 4
        return exists

    planner._query_client = SimpleNamespace(batch_exists_impl=batch_exists)
    context = PrefetchContext(np.arange(8, dtype=np.int64), None, 0, swa_aware=True)

    sequence, count = planner._query_impl(context)

    assert sequence.num_blocks == 2
    assert count == matched
    assert context.confirmed_blocks == matched
    assert context.checkpoints == checkpoints
    assert context.query_published
