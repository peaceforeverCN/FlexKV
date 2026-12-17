"""CPU-only contracts for independent Mamba registration, geometry and launch.

Run: python3 tests/test_mamba_transport_cpu.py
The AST loader executes production declarations without CUDA/PyTorch import
side effects. NumPy tensor doubles and a CPU descriptor interpreter replace
GPU allocation/DMA only; these tests do not certify native CUDA transfers.
"""
import ast
import ctypes
import hashlib
import itertools
import json
import logging
import math
import os
import pickle
import sys
import tempfile
import time
import types
import unittest
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import InitVar, dataclass, field, fields, replace
from enum import Enum, IntEnum, auto
from functools import cached_property
from pathlib import Path
from threading import RLock
from typing import *
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class Size(tuple):
    def numel(self): return math.prod(self)
    def __getitem__(self, key):
        value = super().__getitem__(key)
        return Size(value) if isinstance(key, slice) else value


class Tensor:
    def __init__(self, data, rank=0):
        self.data = np.asarray(data)
        self.device = types.SimpleNamespace(type="cpu", index=rank)
        self.is_cuda = False

    @property
    def shape(self): return self.data.shape
    @property
    def dtype(self): return self.data.dtype
    @property
    def ndim(self): return self.data.ndim
    def __len__(self): return len(self.data)
    def __getitem__(self, key): return Tensor(self.data[key], self.device.index)
    def __array__(self, dtype=None, copy=None): return np.asarray(self.data, dtype=dtype)
    def clone(self): return Tensor(self.data.copy(), self.device.index)
    def numel(self): return self.data.size
    def element_size(self): return self.data.itemsize
    def stride(self, dim=None):
        strides = tuple(s // self.data.itemsize for s in self.data.strides)
        return strides if dim is None else strides[dim]
    def is_contiguous(self): return self.data.flags.c_contiguous
    def view(self, *shape): return Tensor(self.data.reshape(*shape), self.device.index)
    def numpy(self): return self.data
    def data_ptr(self): return self.data.ctypes.data
    def item(self): return self.data.item()
    def to(self, dtype): return Tensor(self.data.astype(dtype, copy=False), self.device.index)


class StripImports(ast.NodeTransformer):
    def visit_Import(self, node): return None
    def visit_ImportFrom(self, node): return None


def load(relative, env, names=None):
    tree = ast.parse((ROOT / relative).read_text())
    if names is not None:
        tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    tree = StripImports().visit(tree)
    tree.body.insert(0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
    ast.fix_missing_locations(tree)
    exec(compile(tree, str(ROOT / relative), "exec"), env)


def environment(module_name="_mamba_transport_spec"):
    module = types.ModuleType(module_name)
    sys.modules[module.__name__] = module
    env = module.__dict__
    env.update({k: v for k, v in globals().items() if not k.startswith("__")})
    torch = types.SimpleNamespace(Tensor=Tensor, Size=Size, dtype=np.dtype,
                                  uint8=np.dtype("uint8"), int64=np.dtype("int64"),
                                  float16=np.dtype("float16"), bfloat16=np.dtype("float16"),
                                  float32=np.dtype("float32"),
                                  float8_e4m3fn=np.dtype("V1"))
    env.update(torch=torch, flexkv_logger=MagicMock(), logger=MagicMock(),
               TransferWorkerBase=object, _SGLANG_REQ_ID_UNSET=object(),
               _INT64=np.dtype("int64"), as_immutable_int64_tokens=lambda x: np.asarray(x, dtype=np.int64),
               RADIX_SWA_WINDOW_BLOCKS=8)
    load("flexkv/external/mooncake_store_keys.py", env, {
        "build_layout_fingerprint", "build_pp_draft_cache_namespace",
    })
    load("flexkv/common/storage.py", env, {"KVCacheLayout", "KVCacheLayoutType"})
    env["GLOBAL_CONFIG_FROM_ENV"] = types.SimpleNamespace(
        enable_layerwise_transfer=False, enable_radixshmem=False,
        cpu_layout_type=env["KVCacheLayoutType"].BLOCKFIRST,
        ssd_layout_type=env["KVCacheLayoutType"].BLOCKFIRST,
        remote_layout_type=env["KVCacheLayoutType"].BLOCKFIRST,
        max_file_size_gb=-1, server_recv_port="ipc:///mamba-test", index_accel=True,
        ssd_io_opt=True, iouring_entries=512, iouring_flags=0,
        kv_shared_across_ranks_mode="sharded")
    load("flexkv/common/config.py", env, {
        "LayerGroupSpec", "LayerMemberMap", "build_layer_member_map", "is_multi_group",
        "ModelConfig", "RankInfo", "MambaPoolConfig", "CacheConfig", "configure_mamba_pool",
        "block_size_in_bytes_for_cache", "recompute_cache_block_counts"})
    load("flexkv/common/pool.py", env, {"PoolId", "PoolEndpoint"})
    load("flexkv/common/transfer.py", env)
    load("flexkv/common/type.py", env, {"PutTokenRange"})
    load("flexkv/storage/storage_engine.py", env, {"StorageEngine", "_resolve_layer_groups", "_resolve_pool", "_pool_from_kwargs"})
    load("flexkv/transfer/template.py", env, {"HostRegion", "GpuRegion", "group_dtype_size",
        "group_chunk_bytes", "compile_host_regions", "compile_stage_host_regions",
        "gpu_strides_from_tensor", "compile_gpu_regions"})
    load("flexkv/transfer/region_batch.py", env, {"RegionSpec"})
    load("flexkv/transfer/workers/gpu_cpu.py", env, {"_Pool", "GPUCPUTransferWorker", "_validate_multi_group_chunk_layout"})
    load("flexkv/transfer/worker_op.py", env, {"WorkerTransferOp"})
    load("flexkv/integration/sglang/pp_prefetch.py", env, {"PPPrefetchMixin"})
    load("flexkv/integration/sglang/connector.py", env, {"FlexKVConnector", "_PendingRetrieve",
        "_CacheOpContext", "_StoreAdmission", "_IndexerBufferGroup", "_status_value", "_is_terminal_status",
        "_arrival_lookup_opt_in"})
    return env


E = environment()
PoolId, TransferType = E["PoolId"], E["TransferType"]


def done(value):
    f = Future()
    f.set_result(value)
    return f


def model_and_cache(slots=0):
    group = E["LayerGroupSpec"]
    model = E["ModelConfig"](num_layers=4, num_kv_heads=1, head_size=8, kv_dim=1, tp_size=2,
        layer_groups=[group(2, 1, 8, [0, 2], dtype=np.dtype("float16"))])
    cache = E["CacheConfig"](tokens_per_block=4, _user_cpu_cache_gb=1 / 1024,
        mamba=E["MambaPoolConfig"](num_cpu_slots=slots))
    groups = [group(2, 1, 12, [1, 3], dtype=np.dtype("float32")),
              group(2, 1, 8, [1, 3], dtype=np.dtype("float16"))]
    return model, cache, groups


def graph(pool=PoolId.MAMBA, direction=TransferType.H2D, gpu=-1, host=0):
    g = E["TransferOpGraph"]()
    src, dst = ([host], [gpu]) if direction == TransferType.H2D else ([gpu], [host])
    op = E["TransferOp"](graph_id=g.graph_id, transfer_type=direction,
        src_block_ids=np.array(src, dtype=np.int64), dst_block_ids=np.array(dst, dtype=np.int64), pool_id=pool)
    g.add_transfer_op(op)
    return g, op


def connector():
    c = E["FlexKVConnector"].__new__(E["FlexKVConnector"])
    c._mamba_state_groups = [{"name": "state"}]
    c._mamba_num_gpu_slots = 100
    c._swa_kv_pool = None
    c.page_size = 4
    c.model_config, c.cache_config, _ = model_and_cache()
    c._sync_ctx = types.SimpleNamespace(is_sync_leader=True, needs_sync=False, pp_size=1,
                                       is_cross_node_pp=False, should_send_slot_mapping_to_remote=False,
                                       all_reduce_minmax_values=lambda values: (values, values))
    c.kv_manager = MagicMock()
    c._inflight_stores = {}
    c._pending_lookups = {"req": 17}
    c._pending_retrieves = []
    c._new_op_context = MagicMock(return_value=types.SimpleNamespace(task_id=-1))
    c._pop_context = MagicMock(return_value=types.SimpleNamespace(task_id=17))
    c._log_cache_op = MagicMock()
    c.defer_retrieve_wait = True
    c.kv_manager.launch.return_value = [17]
    return c


class MambaCapacityTests(unittest.TestCase):
    def test_ratio_actual_dtype_and_tp_budget(self):
        m, c, groups = model_and_cache()
        E["configure_mamba_pool"](m, c, groups)
        snapshot = 2 * (2 * 12 * 4 + 2 * 8 * 2)
        self.assertEqual(c.mamba.snapshot_bytes, snapshot)
        self.assertEqual(c.mamba.num_cpu_slots, int(1024 ** 2 * .1) // snapshot)
        full_bytes = E["block_size_in_bytes_for_cache"](m, c)
        self.assertEqual(c.num_cpu_blocks, (1024 ** 2 - snapshot * c.mamba.num_cpu_slots) // full_bytes)
        self.assertIsNone(c.swa)
        self.assertFalse(E["recompute_cache_block_counts"](m, c))

    def test_explicit_slots_still_consume_full_budget(self):
        m, c, groups = model_and_cache(17)
        E["configure_mamba_pool"](m, c, groups)
        self.assertEqual(c.num_cpu_blocks, (1024 ** 2 - 17 * c.mamba.snapshot_bytes) // 256)

    def test_mla_all_write_is_rejected_but_safe_modes_remain_budgeted(self):
        m, c, groups = model_and_cache(17)
        with patch.object(E["GLOBAL_CONFIG_FROM_ENV"], "kv_shared_across_ranks_mode", "all_write"):
            with self.assertRaisesRegex(ValueError, "all_write"):
                E["configure_mamba_pool"](m, c, groups)
        for mode in ("sharded", "rank0_only"):
            with patch.object(E["GLOBAL_CONFIG_FROM_ENV"], "kv_shared_across_ranks_mode", mode):
                E["configure_mamba_pool"](m, c, groups)
                total = c.num_cpu_blocks * E["block_size_in_bytes_for_cache"](m, c) + 17 * c.mamba.snapshot_bytes
                self.assertLessEqual(total, 1024 ** 2)

    def test_unaligned_state_rows_rejected_before_native_stride_truncation(self):
        m, c, groups = model_and_cache()
        groups[1] = replace(groups[1], head_size=7)
        with self.assertRaisesRegex(ValueError, "8-byte aligned"):
            E["configure_mamba_pool"](m, c, groups)
        self.assertFalse(c.enable_mamba_transfer)

    def test_invalid_capacity_and_modes_fail_closed(self):
        for attr in ("enable_ssd", "enable_remote", "enable_gds", "enable_p2p_cpu", "enable_p2p_ssd"):
            with self.subTest(attr=attr):
                m, c, groups = model_and_cache()
                setattr(c, attr, True)
                with self.assertRaises(ValueError): E["configure_mamba_pool"](m, c, groups)
        m, c, groups = model_and_cache(10 ** 9)
        with self.assertRaises(ValueError): E["configure_mamba_pool"](m, c, groups)
        c.mamba.num_cpu_slots = 0
        c.cpu_mamba_cache_ratio = 1
        with self.assertRaises(ValueError): E["configure_mamba_pool"](m, c, groups)


class MambaUserConfigTests(unittest.TestCase):
    @staticmethod
    def from_json(payload):
        env = E.copy()
        env["flexkv_logger"] = MagicMock()
        load("flexkv/common/config.py", env, {"UserConfig", "load_user_config_from_file",
            "parse_path_list", "convert_to_block_num", "update_default_config_from_user_config"})
        m, c, groups = model_and_cache()
        rank = types.SimpleNamespace(model_config=m, pp_rank=0, num_layers_per_pp_stage=4)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as config_file:
            json.dump(payload, config_file)
            config_file.flush()
            user = env["load_user_config_from_file"](config_file.name)
        before = c.enable_remote
        env["update_default_config_from_user_config"](rank, c, user)
        return env, m, c, groups, user, before

    def test_json_enables_standalone_pcfs_before_capacity_validation(self):
        for mode in ("file_size", "block_num"):
            payload = dict(cpu_cache_gb=1 / 1024, ssd_cache_gb=2 / 1024,
                ssd_cache_dir="ssd0;ssd1", mamba={"num_cpu_slots": 17},
                enable_remote=True, remote_cache_size_mode=mode,
                remote_file_num=2, remote_file_size=512 * 1024 + 19,
                remote_file_prefix="pcfs", num_remote_blocks=1000,
                remote_config_custom=dict(pcfs_fsid=1, pcfs_port=2, pcfs_ip="test", pcfs_parent_nodeid=3))
            if mode == "block_num":
                payload["remote_cache_path"] = ["explicit0", "explicit1"]
            env, m, c, groups, user, before = self.from_json(payload)
            self.assertFalse(before)
            self.assertTrue(c.enable_remote)
            self.assertFalse(c.enable_3rd_remote)
            self.assertFalse(c.enable_kv_sharing)
            self.assertFalse(hasattr(user, "override_enable_remote"))
            self.assertEqual(c.remote_cache_path, payload.get("remote_cache_path", ["pcfs_0", "pcfs_1"]))
            self.assertEqual(c.remote_config_custom, payload["remote_config_custom"])
            E["configure_mamba_pool"](m, c, groups)
            self.assertGreater(c.mamba.num_remote_slots, 0)
            self.assertEqual(c.mamba.num_remote_slots % 2, 0)
            self.assertFalse(E["recompute_cache_block_counts"](m, c))

    def test_json_does_not_need_sharing_and_keeps_unsupported_gate(self):
        payload = dict(cpu_cache_gb=1 / 1024, mamba={}, enable_remote=True,
                       enable_3rd_remote=True, remote_file_num=1,
                       remote_file_size=1024 ** 2, remote_cache_path="pcfs")
        _, m, c, groups, _, _ = self.from_json(payload)
        with self.assertRaisesRegex(ValueError, "3rd_remote"):
            E["configure_mamba_pool"](m, c, groups)
        payload["enable_3rd_remote"] = False
        _, m, c, groups, _, _ = self.from_json(payload)
        E["configure_mamba_pool"](m, c, groups)
        self.assertGreater(c.mamba.num_remote_slots, 0)

    def test_mooncake_log_includes_sidecars_in_prefetch_only_rule(self):
        env, m, c, groups, _, _ = self.from_json(dict(cpu_cache_gb=1 / 1024,
            mamba={}, use_mooncake_store_backend=True, mooncake_store_config_path="store.json"))
        E["configure_mamba_pool"](m, c, groups)
        messages = [call.args[0] for call in env["flexkv_logger"].info.call_args_list]
        message = next(msg for msg in messages if msg.startswith("Mooncake store:"))
        self.assertIn("Full KV and sidecar REMOTE2H is prefetch-only", message)
        self.assertIn("compute GET will force ignore_remote", message)
        self.assertEqual(c.mamba.num_remote_slots, 0)


class MambaColdCapacityTests(unittest.TestCase):
    @staticmethod
    def configure(slots=0, pcfs=True):
        m, c, groups = model_and_cache(slots)
        c.enable_ssd = True
        c.ssd_cache_dir = ["ssd0", "ssd1", "ssd2"]
        c._user_ssd_cache_gb = (2 * 1024 ** 2 + 123) / 1024 ** 3
        c.enable_remote = pcfs
        c.remote_cache_path = ["remote0", "remote1", "remote2"]
        c.remote_file_num = 3
        c.remote_file_size = 512 * 1024 + 73
        c.remote_config_custom = dict(pcfs_fsid=1, pcfs_port=2, pcfs_ip="test", pcfs_parent_nodeid=3)
        return m, c, groups

    def test_auto_tiers_are_budgeted_and_idempotent(self):
        m, c, groups = self.configure()
        E["configure_mamba_pool"](m, c, groups)
        b, s = E["block_size_in_bytes_for_cache"](m, c), c.mamba.snapshot_bytes
        for slots, full, budget in (
                (c.mamba.num_cpu_slots, c.num_cpu_blocks, 1024 ** 2),
                (c.mamba.num_ssd_slots, c.num_ssd_blocks, 2 * 1024 ** 2 + 123),
                (c.mamba.num_remote_slots, c.num_remote_blocks, 3 * c.remote_file_size)):
            self.assertLessEqual(slots * s + full * b, budget)
        for slots in (c.mamba.num_ssd_slots, c.mamba.num_remote_slots,
                      c.num_ssd_blocks, c.num_remote_blocks):
            self.assertEqual(slots % 3, 0)
        self.assertEqual(c.mamba.num_ssd_slots,
                         ((2 * 1024 ** 2 + 123) * c.mamba.num_cpu_slots // (1024 ** 2)) // 3 * 3)
        for _ in range(3):
            self.assertFalse(E["recompute_cache_block_counts"](m, c))
        old = c.mamba.num_ssd_slots
        c._user_ssd_cache_gb *= 2
        self.assertTrue(E["recompute_cache_block_counts"](m, c))
        self.assertGreater(c.mamba.num_ssd_slots, old)

    def test_explicit_slots_and_full_counts_use_each_tier_budget(self):
        m, c, groups = self.configure(17)
        c.mamba.num_ssd_slots, c.mamba.num_remote_slots = 30, 21
        E["configure_mamba_pool"](m, c, groups)
        self.assertEqual((c.mamba.num_cpu_slots, c.mamba.num_ssd_slots, c.mamba.num_remote_slots), (17, 30, 21))
        self.assertEqual(c.num_ssd_blocks, ((2 * 1024 ** 2 + 123 - 30 * 256) // 256) // 3 * 3)
        self.assertEqual(c.num_remote_blocks, ((3 * c.remote_file_size - 21 * 256) // 256) // 3 * 3)
        self.assertFalse(E["recompute_cache_block_counts"](m, c))

    def test_file_count_and_budget_rejections(self):
        for mutate, error in (
                (lambda c: setattr(c.mamba, "num_ssd_slots", 17), "divisible"),
                (lambda c: setattr(c.mamba, "num_remote_slots", 17), "divisible"),
                (lambda c: setattr(c.mamba, "num_ssd_slots", 10 ** 9 * 3), "budget"),
                (lambda c: setattr(c.mamba, "num_remote_slots", 10 ** 9 * 3), "budget"),
                (lambda c: setattr(c, "remote_file_num", 2), "file count"),
                (lambda c: setattr(c, "remote_cache_path", ["same"] * 3), "unique"),
                (lambda c: setattr(c, "remote_cache_path", ["x", "x_mamba", "z"]), "isolated")):
            with self.subTest(error=error):
                m, c, groups = self.configure()
                mutate(c)
                with self.assertRaisesRegex(ValueError, error):
                    E["configure_mamba_pool"](m, c, groups)
                self.assertFalse(c.enable_mamba_transfer)

    def test_remote_block_num_preserves_original_byte_budget(self):
        m, c, groups = self.configure()
        c.remote_cache_size_mode, c.num_remote_blocks = "block_num", 1001
        E["configure_mamba_pool"](m, c, groups)
        self.assertEqual(c.mamba._remote_budget_bytes, 1001 * 256)
        self.assertLessEqual((c.mamba.num_remote_slots + c.num_remote_blocks) * 256, 1001 * 256)
        self.assertFalse(E["recompute_cache_block_counts"](m, c))

    def test_pcfs_prefix_and_explicit_enable_remote(self):
        c = E["CacheConfig"](enable_remote=True)
        self.assertTrue(c.enable_remote)
        self.assertFalse(c.enable_3rd_remote)
        m, c, groups = self.configure()
        c.remote_cache_path, c.remote_file_prefix = None, "cache"
        E["configure_mamba_pool"](m, c, groups)
        self.assertEqual(c.remote_cache_path, ["cache_0", "cache_1", "cache_2"])

    def test_tier_configs_are_independent(self):
        m, c, groups = self.configure()
        E["configure_mamba_pool"](m, c, groups)
        configs = [c.mamba.for_cache_tier(d) for d in
                   (E["DeviceType"].CPU, E["DeviceType"].SSD, E["DeviceType"].REMOTE)]
        self.assertEqual([cfg.num_cpu_slots for cfg in configs],
                         [c.mamba.num_cpu_slots, c.mamba.num_ssd_slots, c.mamba.num_remote_slots])
        self.assertEqual(len({id(c.mamba), *(id(cfg) for cfg in configs)}), 4)
        self.assertFalse(configs[1].pin_memory)
        self.assertFalse(configs[2].pin_memory)
        configs[1].num_cpu_slots = 1
        self.assertNotEqual(c.mamba.num_ssd_slots, 1)
        self.assertIsNone(c.mamba.for_cache_tier(E["DeviceType"].GPU))

    def test_mooncake_has_no_local_remote_slot_quota(self):
        m, c, groups = self.configure()
        c.use_mooncake_store_backend = True
        c.remote_file_size = c.remote_cache_path = None
        E["configure_mamba_pool"](m, c, groups)
        self.assertEqual(c.mamba.num_remote_slots, 0)
        self.assertIsNone(c.mamba.for_cache_tier(E["DeviceType"].REMOTE))
        m, c, groups = self.configure()
        c.use_mooncake_store_backend, c.mamba.num_remote_slots = True, 3
        with self.assertRaisesRegex(ValueError, "cluster-managed"):
            E["configure_mamba_pool"](m, c, groups)

    def test_layerwise_allows_local_tiers_and_mooncake_but_rejects_pcfs(self):
        with patch.object(E["GLOBAL_CONFIG_FROM_ENV"], "enable_layerwise_transfer", True):
            for ssd in (False, True):
                with self.subTest(ssd=ssd):
                    m, c, groups = self.configure(pcfs=False) if ssd else model_and_cache()
                    E["configure_mamba_pool"](m, c, groups)
                    self.assertTrue(c.enable_mamba_transfer)
                    self.assertGreater(c.mamba.num_cpu_slots, 0)
                    self.assertEqual(c.enable_ssd, ssd)
                    if ssd:
                        self.assertGreater(c.mamba.num_ssd_slots, 0)
            for mooncake in (False, True):
                with self.subTest(mooncake=mooncake):
                    m, c, groups = self.configure()
                    c.use_mooncake_store_backend = mooncake
                    if mooncake:
                        c.remote_file_size = c.remote_cache_path = None
                        E["configure_mamba_pool"](m, c, groups)
                        self.assertTrue(c.enable_mamba_transfer)
                        continue
                    with self.assertRaisesRegex(ValueError, "layerwise.*remote|remote.*layerwise"):
                        E["configure_mamba_pool"](m, c, groups)
                    self.assertFalse(c.enable_mamba_transfer)

    def test_unsupported_modes_and_non_blockfirst_fail_closed(self):
        for attr in ("enable_gds", "enable_nixl", "enable_p2p_cpu", "enable_p2p_ssd", "enable_3rd_remote"):
            m, c, groups = self.configure()
            setattr(c, attr, True)
            with self.assertRaises(ValueError): E["configure_mamba_pool"](m, c, groups)
        for attr in ("cp_size", "nnodes"):
            m, c, groups = self.configure()
            setattr(m, attr, 2)
            with self.assertRaisesRegex(ValueError, "CP=nnodes"):
                E["configure_mamba_pool"](m, c, groups)
        m, c, groups = self.configure()
        c.swa = types.SimpleNamespace(enabled=True)
        with self.assertRaisesRegex(ValueError, "SWA"): E["configure_mamba_pool"](m, c, groups)
        c.swa = None
        with patch.object(E["GLOBAL_CONFIG_FROM_ENV"], "enable_radixshmem", True):
            with self.assertRaises(ValueError): E["configure_mamba_pool"](m, c, groups)
        for attr in ("cpu_layout_type", "ssd_layout_type", "remote_layout_type"):
            with patch.object(E["GLOBAL_CONFIG_FROM_ENV"], attr, E["KVCacheLayoutType"].LAYERFIRST):
                with self.assertRaisesRegex(ValueError, "BLOCKFIRST"):
                    E["configure_mamba_pool"](m, c, groups)


class MambaStorageTests(unittest.TestCase):
    def test_storage_allocates_disjoint_actual_budgeted_pools(self):
        m, c, groups = model_and_cache(17)
        allocated = {}
        def allocate(engine, *, device_type, layout, dtype, pool_id=PoolId.FULL_KV, **kwargs):
            allocated[pool_id] = layout.get_total_elements() * dtype.itemsize
            handle = types.SimpleNamespace(kv_layout=layout)
            engine._handles[(E["PoolEndpoint"](pool_id, device_type), 0)] = handle
        with patch.object(E["StorageEngine"], "allocate", allocate):
            storage = E["StorageEngine"](m, c, 4, mamba_layer_groups=groups)
        self.assertEqual(set(allocated), {PoolId.FULL_KV, PoolId.MAMBA})
        self.assertEqual(allocated[PoolId.MAMBA], 17 * c.mamba.snapshot_bytes)
        self.assertLessEqual(sum(allocated.values()), 1024 ** 2)
        self.assertIsNot(storage.get_storage_handle(E["DeviceType"].CPU),
                         storage.get_storage_handle(E["DeviceType"].CPU, pool_id=PoolId.MAMBA))
        before = c.num_cpu_blocks
        for _ in range(3):
            E["configure_mamba_pool"](m, c, groups)
        self.assertEqual(before, c.num_cpu_blocks)
        self.assertEqual(c.mamba.num_cpu_slots, 17)


class MambaColdStorageTests(unittest.TestCase):
    @staticmethod
    def storage(mooncake=False, single_path=False):
        m, c, groups = MambaColdCapacityTests.configure(17)
        c.use_mooncake_store_backend = mooncake
        if single_path:
            c.remote_cache_path, c.remote_file_num = "remote", 1
        allocators = {name: MagicMock() for name in ("CPUAllocator", "SSDAllocator", "RemoteAllocator")}
        allocators["SSDAllocator"].get_file_size_limit.return_value = 1 << 40
        records = []
        def allocate(**kwargs):
            records.append(kwargs)
            layout, dtype = kwargs["layout"], kwargs["dtype"]
            tensor = Tensor(np.zeros(layout.get_total_elements(), dtype=dtype))
            paths = kwargs.get("file_path", [kwargs.get("file_prefix", "cpu")])
            if isinstance(paths, str): paths = [paths]
            return types.SimpleNamespace(kv_layout=layout, dtype=dtype, numa_regions=(),
                get_worker_tensor=lambda: tensor, get_file_list=lambda: paths,
                num_blocks_per_file=layout.num_block, remote_config_custom=kwargs.get("remote_config_custom"))
        for allocator in allocators.values(): allocator.allocate.side_effect = allocate
        with patch.dict(E, allocators):
            storage = E["StorageEngine"](m, c, 4, mamba_layer_groups=groups)
        return m, c, groups, storage, records

    def test_three_tiers_are_byte_identical_and_namespaced(self):
        for single_path in (False, True):
            m, c, groups, storage, records = self.storage(single_path=single_path)
            for tier in (E["DeviceType"].CPU, E["DeviceType"].SSD, E["DeviceType"].REMOTE):
                h = storage.get_storage_handle(tier, pool_id=PoolId.MAMBA)
                self.assertEqual(h.dtype, np.dtype("uint8"))
                self.assertEqual(h.kv_layout.get_block_stride(), c.mamba.snapshot_bytes)
                self.assertEqual(h.kv_layout.tokens_per_block, 1)
                self.assertEqual(h.kv_layout.kv_dim, 1)
                self.assertEqual(h.kv_layout.tp_size, m.tp_size)
                self.assertEqual(h.kv_layout.layer_groups, groups)
                self.assertIsNot(h, storage.get_storage_handle(tier))
            prefixes = [r["file_prefix"] for r in records if "file_prefix" in r]
            self.assertEqual(len(prefixes), 2)
            self.assertEqual(prefixes[1], prefixes[0] + "_mamba")
            remote = [r["file_path"] for r in records if "file_path" in r]
            self.assertEqual(remote[1], "remote_mamba" if single_path else [p + "_mamba" for p in remote[0]])

    def test_mooncake_creates_no_full_or_mamba_remote_files(self):
        _, c, _, storage, records = self.storage(mooncake=True)
        self.assertFalse(any("file_path" in r for r in records))
        self.assertFalse(storage.has_storage_handle(E["DeviceType"].REMOTE, pool_id=PoolId.MAMBA))
        self.assertEqual(c.mamba.num_remote_slots, 0)

    def test_ssd_split_files_do_not_round_past_physical_budget(self):
        _, c, _, storage, _ = self.storage()
        layout = storage.get_storage_handle(E["DeviceType"].SSD, pool_id=PoolId.MAMBA).kv_layout
        allocator = MagicMock()
        allocator.get_file_size_limit.return_value = 1 << 40
        # Deliberately pick a cap that does not divide the device's slot count.
        cap = 5 * c.mamba.snapshot_bytes / 1024 ** 3
        with patch.dict(E, SSDAllocator=allocator):
            actual = storage._budgeted_ssd_file_size(layout, np.dtype("uint8"), c.ssd_cache_dir, cap)
            blocks_per_file = int(actual * 1024 ** 3) // c.mamba.snapshot_bytes
            self.assertLessEqual(actual, cap)
            self.assertEqual((layout.num_block // 3) % blocks_per_file, 0)
            allocator.get_file_size_limit.return_value = 0
            with self.assertRaisesRegex(ValueError, "Insufficient SSD"):
                storage._budgeted_ssd_file_size(layout, np.dtype("uint8"), c.ssd_cache_dir, cap)


def cold_worker_environment():
    class WorkerBase:
        def __init__(self, *args): self.worker_id = args[0]
        def _pin_op_buffer(self): pass
        def _get_layer_ptrs(self, tensor, **kwargs): return np.array([tensor.data_ptr()], dtype=np.int64)
        def _attach_backend(self, backend, geometry):
            self._backend, self.geometry = backend, geometry
            if backend is not None: backend.attach(self, geometry)

    env = E.copy()
    env.update(TransferWorkerBase=WorkerBase, StorageBackend=type("BackendBase", (), {"needs_pinned_block_ids": True}),
               materialize_worker_tensor=lambda t: t, HugePageTensorHandle=type("HugePage", (), {}),
               NullCompressionStrategy=MagicMock(), c_ext=MagicMock())
    env["torch"] = types.SimpleNamespace(**vars(E["torch"]))
    env["torch"].int32 = np.dtype("int32")
    env["torch"].tensor = lambda data, dtype: Tensor(np.array(data, dtype=dtype))
    env["torch"].arange = lambda start, end, dtype: Tensor(np.arange(start, end, dtype=dtype))
    load("flexkv/transfer/geometry.py", env)
    load("flexkv/transfer/workers/cpu_ssd.py", env, {"CPUSSDDiskTransferWorker"})
    load("flexkv/transfer/workers/remote.py", env, {"CPURemoteTransferWorker"})
    load("flexkv/transfer/backends.py", env, {"PcfsRemoteBackend"})
    return env


class MambaColdWorkerTests(unittest.TestCase):
    def test_single_identity_group_is_opaque_only_when_forced(self):
        env = cold_worker_environment()
        group = E["LayerGroupSpec"](4, 1, 8, [0, 1, 2, 3], dtype=np.dtype("float32"))
        layout = E["KVCacheLayout"](type=E["KVCacheLayoutType"].BLOCKFIRST,
            num_layer=4, num_block=6, tokens_per_block=1, num_head=1, head_size=1,
            kv_dim=1, num_kv_heads=2, layer_groups=[group], tp_size=2)
        tensor = Tensor(np.zeros(layout.get_total_elements(), dtype=np.uint8))
        cls = env["CPUSSDDiskTransferWorker"]
        for forced in (False, True):
            worker = cls(0, None, None, None, tensor, {0: ["mamba.bin"]}, layout, layout,
                         np.dtype("uint8"), 6, E["CacheConfig"](),
                         backend=MagicMock(), force_multi_group=forced)
            self.assertEqual(worker.has_multi_group, forced)
            if forced:
                self.assertEqual(worker.block_stride_in_bytes, 256)
                self.assertEqual(worker.geometry.bytes_per_block, 256)
                self.assertIsNone(worker.geometry.cpu.strides)
                self.assertIsNone(worker.geometry.ssd.strides)
            else:
                self.assertIsNotNone(worker.geometry.cpu.strides)
                self.assertIsNone(worker.cpu_kv_layout.layer_groups)

    def test_ssd_native_parameters_copy_complete_tp_snapshot_roundtrip(self):
        env = cold_worker_environment()
        _, c, groups, storage, _ = MambaColdStorageTests.storage()
        cpu = storage.get_storage_handle(E["DeviceType"].CPU, pool_id=PoolId.MAMBA)
        ssd = storage.get_storage_handle(E["DeviceType"].SSD, pool_id=PoolId.MAMBA)
        tensor, size, disk = cpu.get_worker_tensor(), c.mamba.snapshot_bytes, {}
        def native(ioctx, layers, base, disk_ids, cpu_ids, cpu_layer, cpu_kv,
                   disk_layer, disk_kv, chunk, stride, read, per_file, rr, threads, kv_dim, **kwargs):
            self.assertEqual((layers.numpy().tolist(), cpu_layer, disk_layer, chunk, stride, kv_dim),
                             ([0], size, size, size, size, 1))
            self.assertEqual((cpu_kv, disk_kv), (0, 0))
            for di, ci in zip(disk_ids.numpy(), cpu_ids.numpy()):
                ptr = base + int(ci) * stride
                if read: ctypes.memmove(ptr, disk[int(di)], chunk)
                else: disk[int(di)] = ctypes.string_at(ptr, chunk)
        env["transfer_kv_blocks_ssd"] = native
        worker = env["CPUSSDDiskTransferWorker"](0, None, None, None, tensor,
            {0: ["mamba.bin"]}, cpu.kv_layout, ssd.kv_layout, np.dtype("uint8"),
            ssd.num_blocks_per_file, c, force_multi_group=True, tp_group_size=2)
        expected = np.arange(size, dtype=np.uint8)
        tensor.data[size:2 * size] = expected
        worker._issue_ssd_transfer(Tensor([1]), Tensor([4]), False, 0, 4, 1)
        tensor.data[size:2 * size] = 0
        worker._issue_ssd_transfer(Tensor([2]), Tensor([4]), True, 0, 4, 1)
        np.testing.assert_array_equal(tensor.data[2 * size:3 * size], expected)
        self.assertFalse(np.any(tensor.data[:2 * size]))

    def test_pcfs_remote_geometry_and_roundtrip_use_bytes_once(self):
        env = cold_worker_environment()
        _, c, _, storage, _ = MambaColdStorageTests.storage()
        cpu = storage.get_storage_handle(E["DeviceType"].CPU, pool_id=PoolId.MAMBA)
        remote = storage.get_storage_handle(E["DeviceType"].REMOTE, pool_id=PoolId.MAMBA)
        backend = env["PcfsRemoteBackend"](remote.get_file_list(), remote.kv_layout, c.remote_config_custom)
        size, files = c.mamba.snapshot_bytes, {}
        def native(nodeids, layers, base, remote_ids, cpu_ids, cpu_layer, cpu_kv,
                   remote_layer, remote_stride, remote_kv, chunk, num_layers, read, *rest):
            self.assertEqual((num_layers, remote_stride, chunk), (1, size, size))
            self.assertEqual(remote_layer, remote.kv_layout.num_block // len(nodeids) * size)
            self.assertEqual(rest[-1], 1)
            for ri, ci in zip(remote_ids.numpy(), cpu_ids.numpy()):
                ptr = base + int(ci) * chunk
                if read: ctypes.memmove(ptr, files[int(ri)], chunk)
                else: files[int(ri)] = ctypes.string_at(ptr, chunk)
        env["transfer_kv_blocks_remote"] = native
        worker = env["CPURemoteTransferWorker"](0, None, None, None, cpu.get_worker_tensor(),
            cpu.kv_layout, np.dtype("uint8"), backend)
        self.assertEqual(worker.geometry.bytes_per_block, size)
        self.assertEqual(backend.bytes_per_block, size)
        for call in env["c_ext"].Pcfs.return_value.lookup_or_create_file.call_args_list:
            self.assertTrue(call.args[0].endswith("_mamba"))
            self.assertEqual(call.args[1], remote.kv_layout.num_block // 3 * size)
        expected = np.arange(size, dtype=np.uint8)
        worker.cpu_blocks.data[size:2 * size] = expected
        op = types.SimpleNamespace(transfer_type=TransferType.H2REMOTE, src_block_node_ids=None, valid_block_num=1)
        self.assertEqual(backend.transfer(worker, op, Tensor(np.array([1], dtype=np.int64)),
                                         Tensor(np.array([4], dtype=np.int64))), size)
        worker.cpu_blocks.data[size:2 * size] = 0
        op.transfer_type = TransferType.REMOTE2H
        self.assertEqual(backend.transfer(worker, op, Tensor(np.array([4], dtype=np.int64)),
                                         Tensor(np.array([2], dtype=np.int64))), size)
        np.testing.assert_array_equal(worker.cpu_blocks.data[2 * size:3 * size], expected)


class MambaWorkerRegistrationTests(unittest.TestCase):
    @staticmethod
    def engine(mooncake=False, mutate=None, layerwise=False):
        m, c, groups, storage, _ = MambaColdStorageTests.storage(mooncake=mooncake)
        env = E.copy()
        env.update(mp=MagicMock(), TransferScheduler=MagicMock(), SharedOpPool=MagicMock(),
                   GLOBAL_CONFIG_FROM_ENV=types.SimpleNamespace(
                       **(vars(E["GLOBAL_CONFIG_FROM_ENV"]) | {"enable_layerwise_transfer": layerwise})),
                   build_layerwise_eventfd_socket_path=MagicMock(),
                   register_op_to_buffer=MagicMock(), nvtx=MagicMock(),
                   threading=MagicMock(), CompletionContract=types.SimpleNamespace(WHOLE=0, PER_LAYER=1),
                   build_compressors=lambda **kw: {"cpu_ssd": None, "gpu_cpu": None},
                   CPUSSDDiskTransferWorker=MagicMock(), CPURemoteTransferWorker=MagicMock(),
                   PcfsRemoteBackend=MagicMock(), MooncakeStoreBackend=MagicMock(),
                   os=types.SimpleNamespace(pipe=lambda: (-1, -1), getenv=os.getenv))
        env["CPURemoteTransferWorker"].create_worker.side_effect = lambda **kwargs: MagicMock()
        load("flexkv/external/mooncake_store_keys.py", env, {"PoolKind"})
        load("flexkv/transfer/transfer_engine.py", env, {"TransferEngine"})
        def handle(tier, pool=PoolId.FULL_KV):
            return storage.get_storage_handle(tier, pool_id=pool) if storage.has_storage_handle(tier, pool_id=pool) else None
        cpu, ssd, remote = E["DeviceType"].CPU, E["DeviceType"].SSD, E["DeviceType"].REMOTE
        kwargs = dict(gpu_handles={0: [handle(cpu)]}, model_config=m, cache_config=c,
            cpu_handle=handle(cpu), ssd_handle=handle(ssd), remote_handle=handle(remote),
            mamba_cpu_handle=handle(cpu, PoolId.MAMBA), mamba_ssd_handle=handle(ssd, PoolId.MAMBA),
            mamba_remote_handle=handle(remote, PoolId.MAMBA), mamba_layer_groups=groups,
            mamba_gpu_blocks_per_group={0: [[]]}, mamba_gpu_layouts_per_group={0: [[]]})
        if mutate: mutate(kwargs)
        engine = env["TransferEngine"](**kwargs)
        engine._create_gpu_cpu_worker = MagicMock(side_effect=lambda *args, **kw: MagicMock())
        engine._init_workers()
        return env, engine, c

    def test_layerwise_pp4_dispatches_draft_only_on_tail_whole_worker(self):
        keys = [E["WorkerKey"](dp_client_id=0, pp_rank=pp) for pp in range(4)]

        def pp4(kwargs):
            kwargs["model_config"].pp_size = 4
            kwargs["cache_config"].enable_ssd = False
            kwargs["ssd_handle"] = kwargs["mamba_ssd_handle"] = None
            kwargs["cache_config"].mamba.draft_tail_pages = 2
            kwargs["gpu_handles"] = {key: kwargs["gpu_handles"][0] for key in keys}
            for name in ("mamba_gpu_blocks_per_group", "mamba_gpu_layouts_per_group"):
                kwargs[name] = {key: [[]] for key in keys}

        env, engine, _ = self.engine(mooncake=True, mutate=pp4, layerwise=True)
        graph = E["TransferOpGraph"]()
        empty = np.empty(0, dtype=np.int64)
        op = E["TransferOp"](graph_id=graph.graph_id, transfer_type=TransferType.H2D,
            src_block_ids=empty, dst_block_ids=empty, pool_id=PoolId.MAMBA,
            target_pp_rank=3, mamba_draft_only_slot=7, mamba_draft_range=(0, 0, 2))
        graph.add_transfer_op(op)
        graph.set_gpu_blocks(empty, mamba_draft_gpu_blocks=np.array([29, 18], dtype=np.int64))
        engine._assign_op_to_worker(op)

        worker = engine.d2h_workers[keys[-1]]
        replica, = worker.submit_transfer.call_args.args
        self.assertEqual((replica.transfer_type, replica.pool_id), (TransferType.H2D, PoolId.MAMBA))
        self.assertEqual((replica.src_block_ids.size, replica.dst_block_ids.size), (0, 0))
        np.testing.assert_array_equal(replica.mamba_draft_pages, [[7, 0, 29], [7, 1, 18]])
        self.assertEqual(op.pending_count, 1)
        env["register_op_to_buffer"].assert_called_once_with(replica, engine.pin_buffer)
        for key in keys[:-1]:
            engine.d2h_workers[key].submit_transfer.assert_not_called()
        for stage_worker in engine.layerwise_workers.values():
            stage_worker.submit_transfer.assert_not_called()
        self.assertNotIn(TransferType.H2D, engine._workers[PoolId.FULL_KV])
        op.target_pp_rank = 2
        with self.assertRaisesRegex(ValueError, "target_pp_rank=2"):
            engine._assign_op_to_worker(op)

    def test_all_six_routes_use_mamba_storage_without_fallback(self):
        env, engine, c = self.engine()
        routes = engine._workers[PoolId.MAMBA]
        self.assertEqual(set(routes), {TransferType.H2D, TransferType.D2H, TransferType.H2DISK,
                                      TransferType.DISK2H, TransferType.H2REMOTE, TransferType.REMOTE2H})
        self.assertIs(routes[TransferType.H2D], engine._workers[PoolId.FULL_KV][TransferType.H2D])
        ssd_calls = [call.kwargs for call in env["CPUSSDDiskTransferWorker"].create_worker.call_args_list
                     if call.kwargs.get("force_multi_group")]
        self.assertEqual(len(ssd_calls), 2)
        for kw in ssd_calls:
            self.assertEqual(kw["dtype"], np.dtype("uint8"))
            self.assertEqual(kw["cpu_kv_layout"].get_block_stride(), c.mamba.snapshot_bytes)
            self.assertIn("_mamba", kw["ssd_files"][0])
        remote_calls = env["PcfsRemoteBackend"].call_args_list[-2:]
        for call in remote_calls:
            self.assertTrue(all(path.endswith("_mamba") for path in call.kwargs["remote_files"]))
            self.assertFalse(call.kwargs["enable_pcfs_sharing"])
        for direction in routes:
            op = types.SimpleNamespace(pool_id=PoolId.MAMBA, transfer_type=direction)
            self.assertIs(engine._worker_entry_for(op), routes[direction])
        with self.assertRaises(ValueError):
            engine._worker_entry_for(types.SimpleNamespace(pool_id=PoolId.MAMBA, transfer_type=TransferType.DISK2D))

    def test_mooncake_uses_read_only_routes_without_duplicate_segments(self):
        with patch.dict(os.environ, FLEXKV_MOONCAKE_ISOLATE_RW_WORKERS="1"):
            env, engine, _ = self.engine(mooncake=True)
        calls = env["MooncakeStoreBackend"].call_args_list
        self.assertEqual(
            [(c.kwargs["pool_kind"].name, c.kwargs["read_only"],
              c.kwargs["override_global_segment_size"]) for c in calls],
            [("KV", False, None), ("KV", True, 0), ("MAMBA", False, 0), ("MAMBA", True, 0)],
        )
        for pool in (PoolId.FULL_KV, PoolId.MAMBA):
            routes = engine._workers[pool]
            self.assertIsNot(routes[TransferType.H2REMOTE], routes[TransferType.REMOTE2H])
        env["PcfsRemoteBackend"].assert_not_called()

    def test_mooncake_can_reuse_the_writable_worker(self):
        with patch.dict(os.environ, FLEXKV_MOONCAKE_ISOLATE_RW_WORKERS="0"):
            env, engine, _ = self.engine(mooncake=True)
        calls = env["MooncakeStoreBackend"].call_args_list
        self.assertEqual([c.kwargs["read_only"] for c in calls], [False, False])
        for pool in (PoolId.FULL_KV, PoolId.MAMBA):
            routes = engine._workers[pool]
            self.assertIs(routes[TransferType.H2REMOTE], routes[TransferType.REMOTE2H])

    def test_cpu_only_registration_keeps_original_two_routes(self):
        def cpu_only(kwargs):
            kwargs["cache_config"].enable_ssd = False
            kwargs["cache_config"].enable_remote = False
            for name in ("ssd_handle", "remote_handle", "mamba_ssd_handle", "mamba_remote_handle"):
                kwargs[name] = None
        env, engine, _ = self.engine(mutate=cpu_only)
        self.assertEqual(set(engine._workers[PoolId.MAMBA]), {TransferType.H2D, TransferType.D2H})
        env["CPUSSDDiskTransferWorker"].create_worker.assert_not_called()
        env["CPURemoteTransferWorker"].create_worker.assert_not_called()

    def test_transfer_manager_passes_separate_cold_tier_handles(self):
        for mooncake in (False, True):
            m, c, groups, storage, _ = MambaColdStorageTests.storage(mooncake=mooncake)
            env = E.copy()
            wrapper = MagicMock()
            wrapper.has_storage_handle.side_effect = storage.has_storage_handle
            wrapper.get_storage_handle.side_effect = lambda tier, *a, **kw: storage.get_storage_handle(
                E["DeviceType"].CPU if tier == E["DeviceType"].GPU else tier, **kw)
            env.update(StorageEngine=MagicMock(return_value=wrapper), TransferEngine=MagicMock())
            load("flexkv/transfer_manager.py", env, {"TransferManager"})
            manager = env["TransferManager"].__new__(env["TransferManager"])
            manager._register_gpu_blocks_via_socket = MagicMock()
            manager.model_config, manager.cache_config = m, c
            manager.expected_gpus = 2
            layout = storage.get_storage_handle(E["DeviceType"].CPU).kv_layout
            manager.all_gpu_layouts = {0: layout, 1: layout}
            manager.all_gpu_blocks = {0: [], 1: []}
            manager.all_gpu_blocks_per_group = {0: [[]], 1: [[]]}
            manager.all_gpu_layouts_per_group = {0: [layout], 1: [layout]}
            manager.all_mamba_gpu_blocks_per_group = {0: [[]], 1: [[]]}
            manager.all_mamba_gpu_layouts_per_group = {0: [layout], 1: [layout]}
            manager.gpu_device_id_mapping, manager.gpu_worker_key_mapping = {0: 0, 1: 1}, {0: 0, 1: 0}
            manager.all_swa_gpu_blocks = {}
            manager.swa_layer_groups, manager.mamba_layer_groups = None, groups
            manager.initialize_transfer_engine()
            kwargs = env["TransferEngine"].call_args.kwargs
            for name, tier in (("mamba_cpu_handle", E["DeviceType"].CPU),
                               ("mamba_ssd_handle", E["DeviceType"].SSD),
                               ("mamba_remote_handle", E["DeviceType"].REMOTE)):
                expected = (None if mooncake and tier == E["DeviceType"].REMOTE else
                            storage.get_storage_handle(tier, pool_id=PoolId.MAMBA))
                self.assertIs(kwargs[name], expected)
            self.assertEqual(len(kwargs["mamba_gpu_blocks_per_group"][0]), 2)

    def test_missing_pool_handle_and_gds_fail_before_worker_start(self):
        for name in ("mamba_cpu_handle", "mamba_ssd_handle", "mamba_remote_handle"):
            with self.subTest(handle=name):
                with self.assertRaisesRegex(ValueError, "Mamba"):
                    self.engine(mutate=lambda kw: kw.update({name: None}))
        with self.assertRaisesRegex(ValueError, "GDS"):
            self.engine(mutate=lambda kw: setattr(kw["cache_config"], "enable_gds", True))


class MambaGraphTests(unittest.TestCase):
    def test_raw_slot_binding_never_uses_full_or_swa_ids(self):
        g, state = graph()
        full = E["TransferOp"](graph_id=g.graph_id, transfer_type=TransferType.H2D,
            src_block_ids=np.array([2], dtype=np.int64), dst_block_ids=np.array([-1], dtype=np.int64))
        g.add_transfer_op(full)
        with self.assertRaises(ValueError): g.set_gpu_blocks(np.array([8], dtype=np.int64))
        g.set_gpu_blocks(np.array([8], dtype=np.int64), np.array([9], dtype=np.int64), np.array([13], dtype=np.int64))
        self.assertEqual(state.dst_block_ids.tolist(), [13])
        self.assertEqual(full.dst_block_ids.tolist(), [8])
        # Trusted locally constructed payload only; no external pickle input.
        self.assertEqual(pickle.loads(pickle.dumps(E["WorkerTransferOp"](state))).pool_id, PoolId.MAMBA)

    def test_invalid_slot_arrays(self):
        for ids in (np.array([-1], dtype=np.int64), np.array([[1]], dtype=np.int64),
                    np.array([1], dtype=np.int32), np.array([], dtype=np.int64)):
            g, _ = graph()
            with self.assertRaises(ValueError): g.set_gpu_blocks(np.array([], dtype=np.int64), None, ids)

    def test_state_only_put_and_batched_completion(self):
        state, sop = graph(direction=TransferType.D2H, gpu=13)
        full, fop = graph(PoolId.FULL_KV, TransferType.D2H, gpu=7)
        callbacks = {sop.op_id: MagicMock(), fop.op_id: MagicMock()}
        merged, end, cbs = E["merge_to_batch_graph"](1, [state, full], [sop.op_id, fop.op_id], callbacks)
        self.assertEqual(len(merged._op_map[end].predecessors), 2)
        self.assertEqual({merged._op_map[i].pool_id for i in cbs}, {PoolId.FULL_KV, PoolId.MAMBA})
        for cb in cbs.values(): cb()
        for cb in callbacks.values(): cb.assert_called_once()
        only, end, _ = E["merge_to_batch_graph"](2, [state], [sop.op_id], {})
        self.assertEqual(only._op_map[end].pool_id, PoolId.MAMBA)
        with self.assertRaises(ValueError): E["merge_to_batch_graph"](3, [state], [sop.op_id], {}, layerwise_transfer=True)


class MambaGeometryTests(unittest.TestCase):
    def test_full_gqa_separate_kv_tp_descriptor_roundtrip(self):
        group = E["LayerGroupSpec"](2, 2, 8, [0, 2], dtype=np.dtype("float16"))
        layout = E["KVCacheLayout"](type=E["KVCacheLayoutType"].BLOCKFIRST, num_layer=4,
            num_block=4, tokens_per_block=4, num_head=4, head_size=8,
            kv_dim=2, num_kv_heads=4, layer_groups=[group], tp_size=2)
        cpu = Tensor(np.zeros(layout.kv_shape, dtype=np.uint8))
        devices = [[Tensor(np.arange(16 * 2 * 8, dtype=np.float16).reshape(16, 2, 8)
                           + 1000 * rank + 100 * index, rank)
                    for index in range(4)] for rank in range(2)]
        gpu_layouts = [E["KVCacheLayout"](type=E["KVCacheLayoutType"].LAYERFIRST,
            num_layer=2, num_block=4, tokens_per_block=4, num_head=2, head_size=8,
            kv_dim=2, num_kv_heads=4) for _ in range(2)]
        worker = E["GPUCPUTransferWorker"].__new__(E["GPUCPUTransferWorker"])
        worker.num_gpus = worker.tp_group_size = 2
        worker._num_original_layers = 4
        worker.num_kv_heads, worker.kv_dim = 4, 2
        worker._import_tensor_handles = lambda handles: handles
        pool = worker._init_tp_multi_group([devices], [gpu_layouts], layout, [group],
            pool_id=PoolId.FULL_KV, cpu_tensor=cpu, dtype=np.dtype("float16"))
        region = pool.regions[0]
        region.validate(2)
        self.assertEqual(region.num_tensors_per_gpu, 4)
        self.assertEqual(region.num_layers, 2)
        self.assertEqual(region.kv_dim, 2)
        written = set()
        for rank in range(2):
            for kv_idx in range(2):
                for layer in range(2):
                    # Matches gtensor_handler.cuh ptr_at<SGLANG> exactly:
                    # per-rank pointer[kv_idx * num_layers + layer_idx].
                    ptr = region.gpu_block_ptrs_flat[rank * 4 + kv_idx * 2 + layer]
                    src = ptr + region.gpu_block_strides[rank]
                    host = (region.cpu_ptr + 2 * region.cpu_block_stride
                            + rank * region.cpu_tp_stride + layer * region.cpu_layer_stride
                            + kv_idx * region.cpu_kv_stride)
                    size = region.gpu_chunk_sizes[rank]
                    span = set(range(host, host + size))
                    self.assertFalse(written & span)
                    written.update(span)
                    expected = ctypes.string_at(src, size)
                    ctypes.memmove(host, src, size)
                    dst = ptr + 3 * region.gpu_block_strides[rank]
                    ctypes.memmove(dst, host, size)
                    self.assertEqual(ctypes.string_at(dst, size), expected)
        self.assertEqual(len(written), region.cpu_block_stride)
        self.assertTrue(np.any(cpu.data[2]))
        self.assertFalse(np.any(cpu.data[0]))

    def test_mixed_dtype_tp_slices_cpu_descriptor_roundtrip(self):
        m, c, groups = model_and_cache(4)
        E["configure_mamba_pool"](m, c, groups)
        layout = E["KVCacheLayout"](type=E["KVCacheLayoutType"].BLOCKFIRST, num_layer=4,
            num_block=4, tokens_per_block=1, num_head=1, head_size=1,
            kv_dim=1, num_kv_heads=2, layer_groups=groups, tp_size=2)
        cpu = Tensor(np.zeros(layout.kv_shape, dtype=np.uint8))
        devices, layouts = [], []
        for gi, spec in enumerate(groups):
            devices.append([[Tensor(np.arange(5 * spec.head_size, dtype=spec.dtype).reshape(5, 1, -1)
                                    + 100 * rank + 10 * layer + gi, rank)
                             for layer in range(2)] for rank in range(2)])
            layouts.append([E["KVCacheLayout"](type=E["KVCacheLayoutType"].LAYERFIRST, num_layer=2,
                num_block=5, tokens_per_block=1, num_head=1, head_size=spec.head_size,
                kv_dim=1, num_kv_heads=2) for _ in range(2)])
        worker = E["GPUCPUTransferWorker"].__new__(E["GPUCPUTransferWorker"])
        worker.num_gpus = worker.tp_group_size = 2
        worker._num_original_layers = 4
        worker.num_kv_heads = 1  # MLA Full is shared; state must NOT be shared.
        worker.kv_dim = 2  # MHA Full must not turn state into two KV regions.
        worker._import_tensor_handles = lambda handles: handles
        pool = worker._init_tp_multi_group(devices, layouts, layout, groups,
            pool_id=PoolId.MAMBA, cpu_tensor=cpu, dtype=np.dtype("uint8"))
        self.assertEqual(pool.kv_dim, 1)
        self.assertGreater(pool.num_kv_heads, 1)
        self.assertEqual(layout.get_block_stride(), c.mamba.snapshot_bytes)
        for region in pool.regions:
            region.validate(2)
            self.assertEqual(region.kv_dim, 1)
            self.assertGreater(region.num_kv_heads, 1)
            for rank in range(2):
                for layer in range(2):
                    src = region.gpu_block_ptrs_flat[rank * 2 + layer] + region.gpu_block_strides[rank]
                    host = region.cpu_ptr + 2 * region.cpu_block_stride + rank * region.cpu_tp_stride + layer * region.cpu_layer_stride
                    size = region.gpu_chunk_sizes[rank]
                    expected = ctypes.string_at(src, size)
                    ctypes.memmove(host, src, size)
                    dst = region.gpu_block_ptrs_flat[rank * 2 + layer] + 3 * region.gpu_block_strides[rank]
                    ctypes.memmove(dst, host, size)
                    self.assertEqual(ctypes.string_at(dst, size), expected)
        self.assertTrue(np.any(cpu.data[2]))
        self.assertFalse(np.any(cpu.data[0]))


class MambaConnectorTests(unittest.TestCase):
    def registration_connector(self, *, kv_dim=1):
        c = connector()
        m, cache, specs = model_and_cache(17)
        if kv_dim == 2:
            m = replace(m, kv_dim=2, num_kv_heads=4)
        c.model_config, c.cache_config = m, cache
        c.flexkv_config = types.SimpleNamespace(model_config=m)
        @dataclass
        class Rank:
            model_config: object
            num_layers_per_pp_stage: int = 4
            pp_rank: int = 0
            pp_start_layer: int = 0
        c.rank_info = Rank(m)
        c._is_dsv4 = c._chunked_prefetch = c._deduplicate_indexer_group = False
        c._sync_ctx.needs_sync = True
        c._kvcache = types.SimpleNamespace()
        c._attention_layer_ids = [0, 2]
        c._mamba_state_groups = [dict(name=f"state-{i}", layer_ids=[1, 3],
            buffers=[Tensor(np.zeros((100, 2, spec.head_size // 2), dtype=spec.dtype)) for _ in range(2)])
            for i, spec in enumerate(specs[:1])]
        kv = [Tensor(np.zeros((16, 1 if kv_dim == 1 else 2, 8), dtype=np.float16))
              for _ in range(2 * kv_dim)]
        c._label = "test"
        c.tp_client = MagicMock()
        return c, kv

    def test_hybrid_pool_unwraps_full_without_losing_mamba_owner(self):
        path = next((p for name in ("sglang-internal.test", "sglang-internal")
                     if (p := ROOT.parent / name / "python/sglang/srt/mem_cache/memory_pool.py").is_file()), None)
        if path is None:
            self.skipTest("sibling SGLang source required for real HybridLinearKVPool AST")
        env = dict(E, KVCache=object, GB=1024 ** 3, contextmanager=contextmanager)
        load(str(path), env, {"HybridLinearKVPool"})
        for kv_dim in (1, 2):
            with self.subTest(kv_dim=kv_dim):
                c, kv = self.registration_connector(kv_dim=kv_dim)
                full_pool = types.SimpleNamespace(
                    **({"kv_buffer": kv} if kv_dim == 1 else {"k_buffer": kv[:2], "v_buffer": kv[2:]}),
                    get_kv_size_bytes=lambda: 0 if kv_dim == 1 else (0, 0))
                mamba_pool = object()
                hybrid = env["HybridLinearKVPool"](size=12, dtype=kv[0].dtype,
                    page_size=4, head_num=kv[0].shape[1], head_dim=8,
                    full_attention_layer_ids=[0, 2], device="cpu", mamba_pool=mamba_pool,
                    use_mla=kv_dim == 1, full_kv_pool=full_pool)
                c._kvcache = hybrid
                with patch("builtins.print") as debug_print:
                    resolved, indexer = c._resolve_kv_buffers(hybrid)
                debug_print.assert_not_called()
                self.assertIs(c._kvcache, hybrid)
                self.assertIs(c._kvcache.mamba_pool, mamba_pool)
                self.assertEqual(resolved, kv)
                self.assertIsNone(indexer)
                c._configure_mamba_registration(resolved, indexer)
                c._register_standard_to_server(resolved, indexer)
                registration = c.tp_client.register_to_server.call_args.kwargs
                spec, layout = registration["layer_groups"][0], registration["gpu_layouts"][0]
                self.assertEqual(spec.num_layers, 2)
                self.assertEqual(spec.num_kv_heads, kv[0].shape[1])
                self.assertEqual(spec.dtype, kv[0].dtype)
                self.assertEqual(layout.kv_dim, kv_dim)
                self.assertEqual(layout.num_layer, spec.num_layers)
                self.assertEqual(registration["handles_per_group"][0], kv)
                self.assertEqual(len(kv), spec.num_layers * layout.kv_dim)

    def dsa_registration_connector(self, rank, tp_size, dtype):
        c, _ = self.registration_connector()
        c.model_config = replace(c.model_config, tp_size=tp_size, num_layers=6)
        c.rank_info = replace(c.rank_info, model_config=c.model_config, num_layers_per_pp_stage=6)
        c._attention_layer_ids = [0, 2, 5]
        c.page_size = c.cache_config.tokens_per_block = 256
        c.cache_config._user_cpu_cache_gb = 2 / 1024
        c._mamba_state_groups[0]["layer_ids"] = [1, 3]
        for layer, tensor in enumerate(c._mamba_state_groups[0]["buffers"]):
            tensor.device.index = rank
            tensor.data[1].fill(rank * 10 + layer + 1)
        kv = [Tensor(np.full((3 * 256, 1, 512), i + 1, dtype=dtype), rank) for i in range(3)]
        index = [Tensor(np.full((pages, 8448), i + 11, dtype=np.uint8), rank)
                 for i, pages in enumerate((3, 0, 3))]
        c._kvcache = types.SimpleNamespace(use_dsa=True, full_kv_pool=types.SimpleNamespace(
            kv_buffer=kv, index_k_with_scale_buffer=index, index_kpool=4,
            page_size=256, skip_topk_layers=[False, True, False]))
        return c, kv, index

    def test_dsa_and_state_joint_registration_and_descriptor_roundtrip(self):
        for tp_size in (1, 2):
            for dtype in (np.dtype("float16"), np.dtype("uint8")):
                with self.subTest(tp_size=tp_size, dtype=dtype):
                    registrations = []
                    for rank in range(tp_size):
                        c, kv, index = self.dsa_registration_connector(rank, tp_size, dtype)
                        resolved, group = c._resolve_kv_buffers(c._kvcache)
                        c._configure_mamba_registration(resolved, group)
                        c._register_standard_to_server(resolved, group)
                        reg = c.tp_client.register_to_server.call_args.kwargs
                        self.assertEqual(reg["handles_per_group"], [kv, [index[0], index[2]]])
                        self.assertEqual(reg["kv_caches"], kv + [index[0], index[2]])
                        self.assertEqual(reg["gpu_layouts"][0].num_layer, 3)
                        self.assertEqual([g.layer_indices for g in reg["layer_groups"]], [[0, 2, 5], [0, 5]])
                        self.assertEqual(reg["layer_groups"][0].dtype, dtype)
                        self.assertEqual(reg["layer_groups"][1].compress_ratio, 256)
                        self.assertEqual(reg["gpu_layouts"][1].tokens_per_block, 1)
                        self.assertEqual(reg["mamba_layer_groups"][0].layer_indices, [1, 3])
                        registrations.append(reg)

                    worker = E["GPUCPUTransferWorker"].__new__(E["GPUCPUTransferWorker"])
                    worker.num_gpus = worker.tp_group_size = tp_size
                    worker._num_original_layers = 6
                    worker.num_kv_heads = worker.kv_dim = 1
                    worker._import_tensor_handles = lambda handles: handles
                    for is_state in (False, True):
                        prefix = "mamba_" if is_state else ""
                        specs = registrations[0][prefix + "layer_groups"]
                        layouts = list(zip(*(r[prefix + "gpu_layouts"] for r in registrations)))
                        handles = list(zip(*(r[prefix + "handles_per_group"] for r in registrations)))
                        block_bytes = (c.cache_config.mamba.snapshot_bytes if is_state else
                                       tp_size * (3 * 256 * 512 * dtype.itemsize + 2 * 8448))
                        host_layout = E["KVCacheLayout"](
                            type=E["KVCacheLayoutType"].BLOCKFIRST, num_layer=6, num_block=2,
                            tokens_per_block=1 if is_state else 256, num_head=1, head_size=1,
                            kv_dim=1, num_kv_heads=2 if is_state else 1,
                            layer_groups=specs, tp_size=tp_size)
                        self.assertEqual(host_layout.get_block_stride(), block_bytes)
                        host = Tensor(np.zeros(host_layout.kv_shape, dtype=np.uint8))
                        pool = worker._init_tp_multi_group(handles, layouts, host_layout, specs,
                            pool_id=PoolId.MAMBA if is_state else PoolId.FULL_KV,
                            cpu_tensor=host, dtype=dtype)
                        for region in pool.regions:
                            region.validate(tp_size)
                            self.assertEqual(region.num_kv_heads > 1, is_state)
                            copies = []
                            for rank in range(tp_size):
                                for layer in range(region.num_layers):
                                    ptr = region.gpu_block_ptrs_flat[rank * region.num_layers + layer]
                                    src = ptr + region.gpu_block_strides[rank]
                                    dst = ptr + 2 * region.gpu_block_strides[rank]
                                    size = region.gpu_chunk_sizes[rank]
                                    cpu = region.cpu_ptr + region.cpu_block_stride + layer * region.cpu_layer_stride
                                    # Native shared D2H shards each chunk; Mamba uses a separate
                                    # TP slice and both directions transfer the whole slot.
                                    offset = rank * (region.cpu_tp_stride if is_state else size // tp_size)
                                    if is_state:
                                        cpu += offset
                                        ctypes.memmove(cpu, src, size)
                                    else:
                                        ctypes.memmove(cpu + offset, src + offset, size // tp_size)
                                    copies.append((dst, cpu, size, ctypes.string_at(src, size)))
                            for dst, cpu, size, expected in copies:
                                ctypes.memset(dst, 0, size)
                                ctypes.memmove(dst, cpu, size)
                                self.assertEqual(ctypes.string_at(dst, size), expected)
                        self.assertTrue(np.any(host.data[1]))
                        self.assertFalse(np.any(host.data[0]))

    def test_dsa_rejects_missing_short_and_unaligned_indexer(self):
        c, kv, index = self.dsa_registration_connector(0, 2, np.dtype("uint8"))
        pool = c._kvcache.full_kv_pool
        for bad, error in (([], "live Index-K"),
                           ([Tensor(np.zeros((2, 8448), dtype=np.uint8)) for _ in range(3)],
                            "aligned uint8 Index-K"),
                           ([Tensor(np.zeros((3, 8440), dtype=np.uint8)) for _ in range(3)],
                            "aligned shards")):
            with self.subTest(error=error), self.assertRaisesRegex((ValueError, RuntimeError), error):
                pool.index_k_with_scale_buffer = bad
                resolved, group = c._resolve_kv_buffers(c._kvcache)
                c._configure_mamba_registration(resolved, group)
        c.tp_client.register_to_server.assert_not_called()

    def test_pp_dsa_registration_preserves_stage_local_groups_and_remote_tier(self):
        c, _, _ = self.dsa_registration_connector(0, 2, np.dtype("uint8"))
        c.model_config = replace(c.model_config, pp_size=2, num_layers=10)
        c.rank_info = replace(c.rank_info, model_config=c.model_config, pp_rank=1, pp_start_layer=4)
        c._attention_layer_ids = [4, 6, 9]
        c._mamba_state_groups[0]["layer_ids"] = [5, 7]
        c.cache_config.enable_remote = True
        c.cache_config.use_mooncake_store_backend = True
        group_spec = E["LayerGroupSpec"]
        first_stage = ([group_spec(1, 1, 512, [0], dtype=np.dtype("uint8"))],
                       [group_spec(1, 1, 12, [1], dtype=np.dtype("float32"))], 4)
        c._sync_ctx.all_gather_pp = lambda local: [first_stage, local]
        kv, index = c._resolve_kv_buffers(c._kvcache)
        c._configure_mamba_registration(kv, index)
        c._register_standard_to_server(kv, index)
        registration = c.tp_client.register_to_server.call_args.kwargs
        self.assertEqual(c.model_config.pp_stage_group_counts, (1, 2))
        self.assertEqual(c.cache_config.mamba.pp_stage_group_counts, (1, 1))
        self.assertEqual([g.layer_indices for g in registration["layer_groups"]], [[0, 2, 5], [0, 5]])
        self.assertEqual(registration["mamba_layer_groups"][0].layer_indices, [1, 3])
        self.assertTrue(c.cache_config.enable_remote)

    def test_tp2_mha_draft_rows_roundtrip(self):
        for replicated in (False, True):
            with self.subTest(replicated=replicated):
                self._check_tp2_mha_draft_rows_roundtrip(replicated)

    def _check_tp2_mha_draft_rows_roundtrip(self, replicated):
        from flexkv.integration.sglang.draft_cache import build_draft_cache_plan, standard_target_groups

        tp_size, dtype = 2, np.dtype("uint8")
        registrations, expected_drafts = [], []
        for rank in range(tp_size):
            c, _, _ = self.dsa_registration_connector(rank, tp_size, dtype)
            kv, index = c._resolve_kv_buffers(c._kvcache)
            target = c._kvcache.full_kv_pool
            rank_offset = 0 if replicated else rank * 10
            row = np.arange(3 * 256 * 4 * 16, dtype=np.uint16).reshape(3 * 256, 4, 16) % 257
            k = [Tensor((row + 100 + rank_offset + layer).astype(np.float16), rank) for layer in range(2)]
            v = [Tensor((row + 500 + rank_offset + layer).astype(np.float16), rank) for layer in range(2)]
            draft = types.SimpleNamespace(layer_num=2, page_size=256, kv_cache_layout="nhd",
                                          k_buffer=k, v_buffer=v, tp_replicated_draft_kv=replicated)
            plan = build_draft_cache_plan(
                target_pool=target, draft_pools=(draft,), target_layers=3, page_size=256,
                target_groups=standard_target_groups(target, 256, 3, index,
                                                      target_layer_ids=c._attention_layer_ids),
                is_dsv4=False, identity={}, draft_layer_start=6, share_tp_replicas=True,
            )
            self.assertEqual(plan.modes, ["sidecar", "sidecar"])
            c._draft_cache_plan = plan
            c._dsv4_layer_groups = plan.full_groups
            c._dsv4_state_groups = []
            c.model_config = replace(c.model_config, num_layers=plan.transfer_layers, layer_groups=None)
            c.rank_info = replace(c.rank_info, model_config=c.model_config,
                                  num_layers_per_pp_stage=plan.transfer_layers)
            c._configure_mamba_registration(kv, index)
            c._register_to_server([b for g in plan.full_groups for b in g["buffers"]], index)
            reg = c.tp_client.register_to_server.call_args.kwargs
            self.assertEqual([g.layer_indices for g in reg["layer_groups"]], [[0, 2, 5], [0, 5], [6, 7], [6, 7]])
            self.assertEqual([g.tp_replicated for g in reg["layer_groups"]], [False, False, replicated, replicated])
            draft_mode = 1 if replicated else 2
            self.assertEqual([l.num_kv_heads for l in reg["gpu_layouts"]], [1, 1, draft_mode, draft_mode])
            registrations.append(reg)
            expected_drafts.append(k + v)

        worker = E["GPUCPUTransferWorker"].__new__(E["GPUCPUTransferWorker"])
        worker.num_gpus = worker.tp_group_size = tp_size
        worker._num_original_layers = 8
        worker.num_kv_heads = worker.kv_dim = 1
        worker._import_tensor_handles = lambda handles: handles
        specs = registrations[0]["layer_groups"]
        layouts = list(zip(*(r["gpu_layouts"] for r in registrations)))
        handles = list(zip(*(r["handles_per_group"] for r in registrations)))
        host_layout = E["KVCacheLayout"](
            type=E["KVCacheLayoutType"].BLOCKFIRST, num_layer=8, num_block=2, tokens_per_block=256,
            num_head=1, head_size=1, kv_dim=1, num_kv_heads=1, layer_groups=specs, tp_size=tp_size)
        host = Tensor(np.zeros(host_layout.kv_shape, dtype=np.uint8))
        pool = worker._init_tp_multi_group(handles, layouts, host_layout, specs, pool_id=PoolId.FULL_KV,
                                           cpu_tensor=host, dtype=dtype)
        self.assertEqual([region.num_kv_heads > 1 for region in pool.regions],
                         [False, False, not replicated, not replicated])
        spans = [r.num_layers * r.cpu_layer_stride for r in pool.regions]
        self.assertEqual(host_layout.get_block_stride(),
                         tp_size * sum(spans[:2]) + (1 if replicated else tp_size) * sum(spans[2:]))
        self.assertEqual(host_layout.get_block_stride(), E["block_size_in_bytes_for_cache"](
            c.model_config, c.cache_config))
        if replicated:
            self.assertEqual([r.cpu_ptr - host.data_ptr() for r in pool.regions[2:]],
                             [2 * sum(spans[:2]), 2 * sum(spans[:2]) + spans[2]])
        copies = []
        for region in pool.regions:
            region.validate(tp_size)
            private = region.num_kv_heads > 1
            for rank in range(tp_size):
                for layer in range(region.num_layers):
                    ptr = region.gpu_block_ptrs_flat[rank * region.num_layers + layer]
                    src = ptr + region.gpu_block_strides[rank]
                    dst = ptr + 2 * region.gpu_block_strides[rank]
                    size = region.gpu_chunk_sizes[rank]
                    cpu = region.cpu_ptr + region.cpu_block_stride + layer * region.cpu_layer_stride
                    # Native semantics: private rows move whole into the rank's stretch;
                    # shared rows are split across ranks into one copy.
                    if private:
                        cpu += rank * region.cpu_tp_stride
                        ctypes.memmove(cpu, src, size)
                    else:
                        shard = size // tp_size
                        ctypes.memmove(cpu + rank * shard, src + rank * shard, shard)
                    copies.append((dst, cpu, size, ctypes.string_at(src, size)))
        # Restore only after every group and rank was written: any overlapping
        # stretch would have clobbered another member by now.
        for dst, cpu, size, expected in copies:
            ctypes.memset(dst, 0, size)
            ctypes.memmove(dst, cpu, size)
            self.assertEqual(ctypes.string_at(dst, size), expected)
        for rank, buffers in enumerate(expected_drafts):
            for layer, buffer in enumerate(buffers):
                self.assertTrue(np.array_equal(buffer.data[512:768], buffer.data[256:512]),
                                f"rank {rank} draft member {layer} restored foreign bytes")
        self.assertFalse(np.any(host.data[0]))

    def test_pp4_multi_layer_mha_draft_extends_only_the_tail_stage(self):
        results = {}
        for setting, window, mode, joint in (
            (None, 2048, "sharded", True),
            ("1", 2048, "sharded", True),
            ("0", 2048, "sharded", False),
            (None, None, "sharded", False),
            (None, 2049, "sharded", False),
            (None, 2048, "rank0_only", False),
            ("0", 2048, "rank0_only", False),
        ):
            with (self.subTest(setting=setting, window=window, mode=mode), patch.dict(os.environ),
                  patch.object(E["GLOBAL_CONFIG_FROM_ENV"], "kv_shared_across_ranks_mode", mode)):
                if setting is None:
                    os.environ.pop("FLEXKV_MAMBA_DRAFT_TAIL", None)
                else:
                    os.environ["FLEXKV_MAMBA_DRAFT_TAIL"] = setting
                results[setting, window, mode] = self._check_pp4_draft_registration(joint, window, mode)
        self.assertEqual(results[None, 2048, "sharded"], results["1", 2048, "sharded"])
        self.assertNotEqual(results[None, 2048, "sharded"], results["0", 2048, "sharded"])
        self.assertEqual(results[None, None, "sharded"], results["0", 2048, "sharded"])
        self.assertEqual(results[None, 2049, "sharded"], results["0", 2048, "sharded"])
        self.assertEqual(results[None, 2048, "rank0_only"], results["0", 2048, "rank0_only"])

    def test_pp4_cp2_draft_registration(self):
        with patch.dict(os.environ, FLEXKV_MAMBA_DRAFT_TAIL="1"):
            self._check_pp4_draft_registration(True, 2048, "sharded", cp=2)

    def test_pp4_cp2_ring_registration_matches_joint_storage_and_rejects_full_fallback(self):
        with patch.dict(os.environ, FLEXKV_MAMBA_DRAFT_TAIL="1"):
            ring = self._check_pp4_draft_registration(True, 2048, "sharded", cp=2, ring=True)
            shared = self._check_pp4_draft_registration(True, 2048, "sharded", cp=2)
            self.assertEqual(ring, shared)  # same logical L3 identity and byte geometry
        with (patch.dict(os.environ, FLEXKV_MAMBA_DRAFT_TAIL="0"),
              self.assertRaisesRegex(NotImplementedError, "joint Mamba slot")):
            self._check_pp4_draft_registration(False, 2048, "sharded", cp=2, ring=True)

    def test_dflash2_ring_registration_uses_actual_cp_and_fp8_storage_width(self):
        with patch.dict(os.environ, FLEXKV_MAMBA_DRAFT_TAIL="1"):
            for cp in (2, 4):
                with self.subTest(cp=cp):
                    self._check_pp4_draft_registration(
                        True, 2048, "sharded", cp=cp, ring=True, draft_dtype=np.uint8,
                    )

    def test_pp4_publisher_label_is_in_the_registered_namespace(self):
        with patch.dict(os.environ, FLEXKV_MAMBA_DRAFT_TAIL="1",
                        SGLANG_FLEXKV_DECODE_L3_WEIGHTS_ID="same-generation",
                        SGLANG_FLEXKV_DECODE_L3_NAMESPACE_LABEL=""):
            unlabelled, _ = self._check_pp4_draft_registration(True, 2048, "sharded", cp=2)
            os.environ["SGLANG_FLEXKV_DECODE_L3_NAMESPACE_LABEL"] = "previous-release"
            labelled, _ = self._check_pp4_draft_registration(True, 2048, "sharded", cp=2)
        self.assertTrue(unlabelled.startswith("sglang-pp-draft-cache-v1:"))
        self.assertNotIn(":weights:", unlabelled)
        self.assertEqual(labelled, unlabelled + ":label:previous-release")

    def _check_pp4_draft_registration(self, joint, window, mode, cp=1, ring=False, draft_dtype=np.float16):
        from flexkv.integration.sglang.draft_cache import build_draft_cache_plan, standard_target_groups
        from flexkv.external.mooncake_store_keys import build_layout_fingerprint

        dtype = np.dtype("uint8")
        stages, contributions = [], [None] * 4
        args = types.SimpleNamespace(model_path="glm", speculative_algorithm="DFLASH", pp_size=4)

        def capture(rank, contribution):
            contributions[rank] = contribution
            raise StopIteration

        for rank, (start, width) in enumerate(zip((0, 6, 12, 18), (6, 6, 6, 7))):
            c, _, _ = self.dsa_registration_connector(0, 2 if cp == 1 else 1, dtype)
            c.model_config = replace(c.model_config, cp_size=cp, pp_size=4, num_layers=25)
            c.rank_info = E["RankInfo"](c.model_config, pp_rank=rank,
                                       pp_start_layer=start, pp_end_layer=start + width)
            c.flexkv_config.server_recv_port = "ipc:///pp-draft-test"
            c._pp_mamba_draft_cache = True
            c._sync_ctx.pp_cpu_group = object()
            c._sync_ctx.all_reduce_min = lambda value: value
            c._attention_layer_ids = [start + i for i in (0, 2, 5)]
            c._mamba_state_groups[0]["layer_ids"] = [start + i for i in (1, 3)]
            c.cache_config._user_cpu_cache_gb = 32 / 1024
            # Tiers and prefetch are not draft-gated.
            c.cache_config.enable_remote = c._chunked_prefetch = True
            c.cache_config.use_mooncake_store_backend = True
            c._draft_cache_plan = None
            c._dsv4_state_groups = []
            c._draft_kv_pools = ()
            if rank == 3:
                # The ring's independently sized GPU arena need not match the Full pool.
                slots = 12 * 256 if ring else 768
                rows = lambda base: [Tensor(np.full((slots, 2, 16), base + i, dtype=draft_dtype)) for i in range(5)]
                c._draft_kv_pools = (types.SimpleNamespace(
                    layer_num=5, page_size=c.page_size, kv_cache_layout="nhd",
                    k_buffer=rows(40), v_buffer=rows(60), tp_replicated_draft_kv=True),)
                if ring:
                    c._draft_kv_pools[0].draft_ring_meta = types.SimpleNamespace(window_size=window)
                    if draft_dtype == np.uint8:
                        c._draft_kv_pools[0].dflash2_ring_format = (
                            '["torch.float8_e4m3fn","torch.uint8","nhd",256,2048]'
                        )
                elif window is not None:
                    c._draft_kv_pools[0].flexkv_draft_window_tokens = window
            kv, indexer = c._resolve_kv_buffers(c._kvcache)
            c._validate_pp_mamba_draft_cache()
            if rank == 3:
                with patch.dict(E, {"build_draft_cache_plan": build_draft_cache_plan,
                                    "standard_target_groups": standard_target_groups}):
                    c._draft_cache_plan = c._build_local_draft_cache_plan(args, indexer)
                self.assertEqual(c._draft_cache_plan.transfer_layers, 12)
                c._dsv4_layer_groups = c._draft_cache_plan.full_groups
            c._sync_ctx.all_gather_pp = lambda local, rank=rank: capture(rank, local)
            with self.assertRaises(StopIteration):
                c._configure_mamba_registration(kv, indexer)
            stages.append((c, kv, indexer))

        self.assertEqual([contribution[4] for contribution in contributions], [0, 0, 0, 5])
        self.assertEqual([contribution[5] for contribution in contributions], [0, 0, 0, 8 if joint else 0])
        namespaces = set()
        for rank, (c, kv, indexer) in enumerate(stages):
            c._sync_ctx.all_gather_pp = lambda local: contributions
            if not joint and "FLEXKV_MAMBA_DRAFT_TAIL" not in os.environ:
                error = ("requires page-aligned sliding DFlash2 TP replicas" if mode == "sharded"
                         else "requires PP4 and two ranks with sharded draft replicas")
                with (patch.dict(os.environ, FLEXKV_MAMBA_DRAFT_TAIL="1"),
                      self.assertRaisesRegex(ValueError, error)):
                    c._configure_mamba_registration(kv, indexer)
            with patch.dict(E, {"build_layout_fingerprint": build_layout_fingerprint}):
                c._configure_mamba_registration(kv, indexer)
            self.assertEqual(c.model_config.pp_stage_num_layers, (6, 6, 6, 12))
            self.assertEqual(c.model_config.num_layers, 30)
            self.assertEqual(c.rank_info.num_layers_per_pp_stage, 12 if rank == 3 else 6)
            namespaces.add(c.cache_format_namespace)
            if c._draft_cache_plan is not None:
                kv = [b for g in c._dsv4_layer_groups for b in g["buffers"]]
            c._register_to_server(kv, indexer)
            reg = c.tp_client.register_to_server.call_args.kwargs
            self.assertEqual(reg["layer_groups"], c.model_config.pp_stage_layer_groups(rank))
            if joint:
                self.assertTrue(all(g.tp_replicated for g in reg["layer_groups"]))
                self.assertEqual(E["block_size_in_bytes_for_cache"](c.model_config, c.cache_config),
                                 4 * (3 * 256 * 512 + 2 * 8448))
                cfg = c.cache_config.mamba
                self.assertEqual(cfg.draft_tail_pages, 8)
                self.assertEqual(cfg.draft_ring, ring)
                self.assertEqual(cfg.draft_tail_fingerprint, contributions[-1][3])
                self.assertEqual(cfg.pp_stage_group_counts, (1, 1, 1, 17))
                self.assertEqual(c.has_mamba_draft_tail, rank == 3)
                draft_groups = [g for g in cfg.layer_groups if g.tp_replicated]
                self.assertEqual(len(draft_groups), 16)
                draft_bytes = 8 * 2 * 5 * 256 * 2 * 16 * np.dtype(draft_dtype).itemsize
                state_bytes = sum(max(cp, 2) * g.num_layers * g.head_size * g.dtype.itemsize
                                  for g in cfg.layer_groups if not g.tp_replicated)
                self.assertEqual(cfg.snapshot_bytes, state_bytes + draft_bytes)
                if rank == 3:
                    handles = reg["mamba_handles_per_group"][1:]
                    for page in range(8):
                        for kv_idx, buffers in enumerate((c._draft_kv_pools[0].k_buffer,
                                                         c._draft_kv_pools[0].v_buffer)):
                            self.assertEqual([b.data_ptr() for b in handles[2 * page + kv_idx]],
                                             [b.data_ptr() for b in buffers])
            else:
                cfg = c.cache_config.mamba
                self.assertEqual(cfg.draft_tail_pages, 0)
                self.assertEqual(cfg.pp_stage_group_counts, (1, 1, 1, 1))
                self.assertFalse(c.has_mamba_draft_tail)
                if rank == 3:
                    self.assertEqual([g.layer_indices for g in reg["layer_groups"]],
                                     [[0, 2, 5], [0, 5], list(range(7, 12)), list(range(7, 12))])
                    replicas = mode == "sharded"
                    self.assertEqual([g.tp_replicated for g in reg["layer_groups"]],
                                     [replicas] * 4)
                    if replicas:
                        legacy_model = replace(c.model_config, layer_groups=[
                            replace(g, tp_replicated=False) for g in c.model_config.layer_groups])
                        self.assertNotEqual(build_layout_fingerprint(legacy_model, c.cache_config),
                                            build_layout_fingerprint(c.model_config, c.cache_config))
        self.assertEqual(len(namespaces), 1)

        # A tail without draft layers, or a non-tail stage with some, is rejected.
        for bad in ([*contributions[:3], (*contributions[3][:4], 0)],
                    [(*contributions[0][:4], 1), *contributions[1:]]):
            c, kv, indexer = stages[3]
            c._sync_ctx.all_gather_pp = lambda local, bad=bad: bad
            with self.assertRaisesRegex(RuntimeError, "agree with the tail stage"):
                c._configure_mamba_registration(kv, indexer)
        return namespaces.pop(), contributions[-1][3]

    def test_pp4_nextn_registers_tail_only_and_roundtrips_stage_slots(self):
        from flexkv.integration.sglang.draft_cache import build_draft_cache_plan, standard_target_groups
        from flexkv.external.mooncake_store_keys import build_layout_fingerprint

        dtype = np.dtype("uint8")
        stages = []
        contributions = [None] * 4
        args = types.SimpleNamespace(model_path="glm", speculative_algorithm="EAGLE", pp_size=4)

        def capture(rank, contribution):
            contributions[rank] = contribution
            raise StopIteration

        for rank, (start, width) in enumerate(zip((0, 6, 12, 18), (6, 6, 6, 7))):
            c, _, _ = self.dsa_registration_connector(0, 1, dtype)
            c.model_config = replace(c.model_config, pp_size=4, num_layers=25)
            c.rank_info = E["RankInfo"](c.model_config, pp_rank=rank,
                                       pp_start_layer=start, pp_end_layer=start + width)
            c.flexkv_config.server_recv_port = "ipc:///pp-draft-test"
            c._pp_mamba_draft_cache = True
            c._sync_ctx.pp_cpu_group = object()
            c._sync_ctx.all_reduce_min = lambda value: value
            c._attention_layer_ids = [start + i for i in (0, 2, 5)]
            c._mamba_state_groups[0]["layer_ids"] = [start + i for i in (1, 3)]
            c.cache_config._user_cpu_cache_gb = 32 / 1024
            c._draft_cache_plan = None
            c._dsv4_state_groups = []
            c._draft_kv_pools = ()
            if rank == 3:
                c._draft_kv_pools = (types.SimpleNamespace(
                    layer_num=1, page_size=c.page_size,
                    kv_buffer=[Tensor(np.full((768, 1, 512), 47, dtype=np.float16))],
                    index_k_with_scale_buffer=[Tensor(np.full((3, 8448), 97, dtype=dtype))],
                ),)
            kv, indexer = c._resolve_kv_buffers(c._kvcache)
            c._validate_pp_mamba_draft_cache()
            if rank == 3:
                with self.assertRaisesRegex(ValueError, "draft pools only on the tail stage"):
                    with patch.object(c, "_draft_kv_pools", ()):
                        c._validate_pp_mamba_draft_cache()
                with patch.dict(E, {"build_draft_cache_plan": build_draft_cache_plan,
                                    "standard_target_groups": standard_target_groups}):
                    c._draft_cache_plan = c._build_local_draft_cache_plan(args, indexer)
                c._dsv4_layer_groups = c._draft_cache_plan.full_groups
            c._sync_ctx.all_gather_pp = lambda local, rank=rank: capture(rank, local)
            with self.assertRaises(StopIteration):
                c._configure_mamba_registration(kv, indexer)
            stages.append((c, kv, indexer))

        namespaces = set()
        registrations = []
        for rank, (c, kv, indexer) in enumerate(stages):
            c._sync_ctx.all_gather_pp = lambda local: contributions
            with patch.dict(E, {"build_layout_fingerprint": build_layout_fingerprint}):
                c._configure_mamba_registration(kv, indexer)
            self.assertEqual(c.model_config.pp_stage_num_layers, (6, 6, 6, 8))
            self.assertEqual(c.model_config.num_layers, 26)
            self.assertEqual(c.rank_info.num_layers_per_pp_stage, 8 if rank == 3 else 6)
            namespaces.add(c.cache_format_namespace)
            if c._draft_cache_plan is not None:
                kv = [b for g in c._draft_cache_plan.full_groups for b in g["buffers"]]
            c._register_to_server(kv, indexer)
            reg = c.tp_client.register_to_server.call_args.kwargs
            self.assertEqual(reg["layer_groups"], c.model_config.pp_stage_layer_groups(rank))
            self.assertEqual(reg["mamba_layer_groups"][0].layer_indices, [1, 3])
            registrations.append(reg)
        self.assertEqual(len(namespaces), 1)
        self.assertTrue(namespaces.pop().startswith("sglang-pp-draft-cache-v1:"))
        self.assertEqual([len(r["layer_groups"]) for r in registrations], [2, 2, 2, 3])
        self.assertEqual([g.layer_indices for g in registrations[3]["layer_groups"]],
                         [[0, 2, 5], [0, 5, 7], [7]])

        for is_state in (False, True):
            cfg = c.cache_config.mamba if is_state else c.model_config
            host_layout = E["KVCacheLayout"](
                type=E["KVCacheLayoutType"].BLOCKFIRST, num_layer=26, num_block=2,
                tokens_per_block=1 if is_state else c.page_size, num_head=1,
                head_size=1, kv_dim=1, num_kv_heads=2 if is_state else 1,
                layer_groups=cfg.layer_groups, tp_size=1,
            )
            host = Tensor(np.zeros(host_layout.kv_shape, dtype=np.uint8))
            prefix = "mamba_" if is_state else ""
            for rank, reg in enumerate(registrations):
                groups = reg[prefix + "layer_groups"]
                host_regions = E["compile_stage_host_regions"](
                    cfg.layer_groups, cfg.pp_stage_group_slice(rank), host_layout, 1, dtype,
                )
                worker = E["GPUCPUTransferWorker"].__new__(E["GPUCPUTransferWorker"])
                worker.num_gpus = worker.tp_group_size = worker.num_kv_heads = worker.kv_dim = 1
                worker._num_original_layers = c.model_config.pp_stage_num_layers[rank]
                worker._import_tensor_handles = lambda handles: handles
                pool = worker._init_tp_multi_group(
                    [[h] for h in reg[prefix + "handles_per_group"]],
                    [[l] for l in reg[prefix + "gpu_layouts"]], host_layout, groups,
                    pool_id=PoolId.MAMBA if is_state else PoolId.FULL_KV,
                    cpu_tensor=host, dtype=dtype, host_regions_override=host_regions,
                )
                for region_index, region in enumerate(pool.regions):
                    for layer, base in enumerate(region.gpu_block_ptrs_flat):
                        src_slot, dst_slot = rank % 2, (rank + 1) % 2 + 1
                        src = base + src_slot * region.gpu_block_strides[0]
                        dst = base + dst_slot * region.gpu_block_strides[0]
                        size = region.gpu_chunk_sizes[0]
                        cpu = region.cpu_ptr + region.cpu_block_stride + layer * region.cpu_layer_stride
                        # Unique bytes expose accidental cross-stage/group aliasing.
                        pattern = 1 + rank * 37 + region_index * 7 + layer
                        ctypes.memset(src, pattern, size)
                        ctypes.memmove(cpu, src, size)
                        ctypes.memset(dst, 0, size)
                        registrations[rank].setdefault("copies", []).append((dst, cpu, size, pattern))
            for reg in registrations:
                for dst, cpu, size, pattern in reg.pop("copies"):
                    ctypes.memmove(dst, cpu, size)
                    self.assertEqual(ctypes.string_at(dst, size), bytes([pattern]) * size)
            self.assertFalse(np.any(host.data[0]))

    def test_joint_draft_registration_reduces_full_capacity_but_preserves_state_slots(self):
        from flexkv.integration.sglang.draft_cache import build_draft_cache_plan, standard_target_groups

        tp_size = 8
        c, _, _ = self.dsa_registration_connector(0, tp_size, np.dtype("uint8"))
        c.cache_config._user_cpu_cache_gb = 16 / 1024
        kv, index = c._resolve_kv_buffers(c._kvcache)
        c._configure_mamba_registration(kv, index)
        target_bytes = E["block_size_in_bytes_for_cache"](c.model_config, c.cache_config)
        target_blocks = c.cache_config.num_cpu_blocks
        state_slots = c.cache_config.mamba.num_cpu_slots
        target = c._kvcache.full_kv_pool
        draft = types.SimpleNamespace(layer_num=1, page_size=c.page_size, kv_buffer=[
            Tensor(np.zeros((3 * c.page_size, 1, 512), dtype=np.dtype("float16")))])
        plan = build_draft_cache_plan(
            target_pool=target, draft_pools=(draft,), target_layers=3, page_size=c.page_size,
            target_groups=standard_target_groups(target, c.page_size, 3, index,
                                                  target_layer_ids=c._attention_layer_ids),
            is_dsv4=False, identity={}, draft_layer_start=6,
        )
        c._draft_cache_plan = plan
        c._dsv4_layer_groups = plan.full_groups
        c._dsv4_state_groups = []
        c.model_config = replace(c.model_config, num_layers=plan.transfer_layers, layer_groups=None)
        c.rank_info = replace(c.rank_info, model_config=c.model_config, num_layers_per_pp_stage=plan.transfer_layers)
        # Draft rows are Full KV block members: tiers are not draft-gated, and
        # an SSD tier reaches the ordinary Mamba tier configuration.
        c.cache_config.enable_ssd = True
        with self.assertRaisesRegex(ValueError, "Mamba SSD requires a positive byte budget"):
            c._configure_mamba_registration(kv, index)
        c.cache_config.enable_ssd = False
        # Layerwise restore is not draft-gated either: the stage counter view
        # drains the draft tail at the stage's last model layer.
        with patch.object(E["GLOBAL_CONFIG_FROM_ENV"], "enable_layerwise_transfer", True):
            c._configure_mamba_registration(kv, index)
        c._register_to_server([b for group in plan.full_groups for b in group["buffers"]], index)
        registration = c.tp_client.register_to_server.call_args.kwargs
        self.assertEqual([g.layer_indices for g in registration["layer_groups"]], [[0, 2, 5], [0, 5], [6]])
        self.assertEqual(registration["mamba_layer_groups"][0].layer_indices, [1, 3])
        self.assertEqual(E["block_size_in_bytes_for_cache"](c.model_config, c.cache_config),
                         target_bytes + tp_size * c.page_size * 512 * 2)
        self.assertLess(c.cache_config.num_cpu_blocks, target_blocks)
        self.assertEqual(c.cache_config.mamba.num_cpu_slots, state_slots)

    def test_full_registration_rejects_ambiguous_heads_rows_and_kv_order(self):
        c, kv = self.registration_connector(kv_dim=2)
        full_pool = types.SimpleNamespace(k_buffer=kv[:1], v_buffer=kv[1:])
        with self.assertRaisesRegex(ValueError, "one K and one V"):
            c._resolve_kv_buffers(types.SimpleNamespace(full_kv_pool=full_pool))
        for bad in (Tensor(np.zeros((16, 3, 8), dtype=np.float16)),
                    Tensor(np.zeros((16, 2, 16), dtype=np.float16)[:, :, ::2]),
                    Tensor(np.zeros((16, 2, 8), dtype=np.int32))):
            with self.subTest(shape=bad.shape, dtype=bad.dtype):
                with self.assertRaisesRegex(ValueError, "Full KV"):
                    c._configure_mamba_registration([bad] * 4, None)
                c.tp_client.register_to_server.assert_not_called()

    def test_state_view_base_address_must_match_native_alignment(self):
        c, kv = self.registration_connector()
        # Contiguous rows alone do not guarantee an aligned tensor view base.
        state = Tensor(np.zeros(100 * 12 + 1, dtype=np.float32)[1:].reshape(100, 2, 6))
        c._mamba_state_groups[0]["buffers"] = [state, state]
        with self.assertRaisesRegex(ValueError, "8-byte aligned"):
            c._configure_mamba_registration(kv, None)
        c.tp_client.register_to_server.assert_not_called()

    def test_lookup_requests_exact_mamba_aware_match(self):
        c = connector()
        c._pending_lookup_contexts = {}
        c._pop_arrival_lookup = lambda rid: None
        c._prepared_prefix_for = lambda rid: None
        c._release_prefetch_result = MagicMock()
        c.kv_manager.get_match.return_value = (17, 4)
        self.assertEqual(c.lookup_kv([1, 2, 3, 4], np.ones(4, dtype=np.bool_), rid="req"), (17, 4))
        self.assertTrue(c.kv_manager.get_match.call_args.kwargs["mamba_aware"])

    def test_async_state_only_put_and_full_only_put(self):
        for slot in (None, 13):
            with self.subTest(slot=slot):
                c = connector()
                c.kv_manager.put_match_batch_async.return_value = done([(17, np.zeros(4, dtype=np.bool_), True)])
                c.kv_manager.launch_async.return_value = done(None)
                batch = c.submit_store_kv_batch([dict(rid="store", token_ids=[1, 2, 3, 4],
                    kv_indices=Tensor(np.arange(4, dtype=np.int64)), state_slot=slot)])
                self.assertTrue(batch.future.done())
                batch.future.result()  # Surface callback failures before inspecting launch arguments.
                request = c.kv_manager.put_match_batch_async.call_args.args[0][0]
                self.assertEqual(request["mamba_aware"], slot is not None)
                kw = c.kv_manager.launch_async.call_args.kwargs
                self.assertEqual(kw["slot_mappings"][0].size, 0)
                expected = kw["mamba_slot_mappings"][0]
                self.assertEqual(None if expected is None else expected.tolist(), None if slot is None else [13])

    def test_deferred_restore_wait_includes_state(self):
        c = connector()
        self.assertTrue(c.retrieve_kv_launch("req", Tensor(np.arange(4, dtype=np.int64)), state_slot=13))
        self.assertEqual(c.kv_manager.launch.call_args.kwargs["mamba_slot_mappings"][0].tolist(), [13])
        c.kv_manager.wait.assert_not_called()
        c.kv_manager.wait.return_value = {17: types.SimpleNamespace(status="success")}
        self.assertEqual(c.flush_pending_retrieves(), 0)
        self.assertTrue(c.kv_manager.wait.call_args.kwargs["completely"])
        self.assertEqual(c._pending_retrieves, [])

    def test_restore_missing_slot_and_failed_drain_retain_ownership(self):
        c = connector()
        with self.assertRaisesRegex(RuntimeError, "state_slot"):
            c.retrieve_kv_launch("req", Tensor(np.arange(4, dtype=np.int64)))
        c.kv_manager.launch.assert_not_called()
        self.assertEqual(len(c._pending_retrieves), 1)
        c = connector()
        c.retrieve_kv_launch("req", Tensor(np.arange(4, dtype=np.int64)), state_slot=13)
        c.kv_manager.wait.return_value = {}
        with self.assertRaises(RuntimeError): c.flush_pending_retrieves()
        self.assertEqual(len(c._pending_retrieves), 1)

    def test_store_tp_slot_mismatch_rejected_before_reservation(self):
        c = connector()
        c._sync_ctx.needs_sync = True
        c._sync_ctx.all_reduce_min = lambda value, **_: value
        c._sync_ctx.all_reduce_minmax_values = lambda values, **_: ([13], [14])
        with self.assertRaisesRegex(ValueError, "differs"):
            c.submit_store_kv_batch([dict(rid="store", token_ids=[1, 2, 3, 4],
                kv_indices=Tensor(np.arange(4, dtype=np.int64)), state_slot=13)])
        c.kv_manager.put_match_batch_async.assert_not_called()

    def test_cp_full_page_mismatch_rejects_non_layerwise_restore_and_store(self):
        local = Tensor(np.arange(4, dtype=np.int64))
        remote = Tensor(np.arange(4, 8, dtype=np.int64))
        for op in ("restore", "store"):
            with self.subTest(op=op):
                c = connector()
                c.model_config.cp_size = 2
                c._sync_ctx.needs_sync = True
                c._sync_ctx.all_reduce_min = lambda value, **_: value

                def vote(pages):
                    words = np.frombuffer(c._full_page_digest(pages), dtype="<u4").tolist()
                    # Store uses a presence bit and eight words for each of FULL and Draft.
                    return [13, *words] if op == "restore" else [13, 1, *words, *([0] * 9)]

                c._sync_ctx.all_reduce_minmax_values = MagicMock(
                    side_effect=lambda values, **_: (values, vote(remote)))
                with self.assertRaisesRegex((RuntimeError, ValueError), "Full pages"):
                    if op == "restore":
                        c.retrieve_kv_launch("req", local, state_slot=13)
                    else:
                        c.submit_store_kv_batch([dict(rid="store", token_ids=[1, 2, 3, 4],
                                                     kv_indices=local, state_slot=13)])
                c._sync_ctx.all_reduce_minmax_values.assert_called_once_with(vote(local), skip_pp=True)
                self.assertNotEqual(vote(local), vote(remote))
                c.kv_manager.launch.assert_not_called()
                c.kv_manager.put_match_batch_async.assert_not_called()

    def test_registration_uses_attention_subset_and_separate_state_layout(self):
        c, kv = self.registration_connector()
        c._configure_mamba_registration(kv, None)
        c._register_standard_to_server(kv)
        registration = c.tp_client.register_to_server.call_args.kwargs
        self.assertEqual(registration["layer_groups"][0].layer_indices, [0, 2])
        self.assertEqual(registration["gpu_layouts"][0].num_layer, 2)
        self.assertEqual(registration["mamba_gpu_layouts"][0].tokens_per_block, 1)
        self.assertEqual(registration["mamba_layer_groups"][0].compress_ratio, 1)
        self.assertEqual(registration["mamba_handles_per_group"][0][0].shape, (100, 1, 12))
        self.assertIsNone(c.cache_config.swa)
        self.assertTrue(c.cache_config.enable_mamba_transfer)
        for invalid_ids in ([1, 1], [1, 5]):
            c._mamba_state_groups[0]["layer_ids"] = invalid_ids
            with self.assertRaisesRegex(ValueError, "geometry"):
                c._configure_mamba_registration(kv, None)
        c._mamba_state_groups[0]["layer_ids"] = [1, 3]
        with patch.dict(os.environ, {"FLEXKV_SERVER_LAUNCH_MODE": "external"}):
            with self.assertRaisesRegex(ValueError, "external"):
                c._configure_mamba_registration(kv, None)

    def test_slot_validation_and_no_token_page_encoding(self):
        c = connector()
        self.assertEqual(c._mamba_slot_mapping(13).tolist(), [13])
        for slot in (-1, 100, True, 1.5):
            with self.assertRaises(ValueError): c._mamba_slot_mapping(slot)
        c._mamba_state_groups = []
        self.assertIsNone(c._mamba_slot_mapping(None, required=True))
        with self.assertRaises(ValueError): c._mamba_slot_mapping(13)


class MambaLayerwiseConnectorTests(unittest.TestCase):
    """Execute real connector/counter/RPC methods with only device/IPC doubles."""

    def setUp(self):
        self.env = E.copy()
        # Keep the production event state machine and counter registration.
        # Only the Linux eventfd boundary and CUDA handles are replaced.
        self.env["os"] = types.SimpleNamespace(**vars(os))
        self.env["os"].read = MagicMock(side_effect=BlockingIOError)
        self.env["os"].close = MagicMock()
        self.env.update(eventfd=MagicMock(return_value=-1), EFD_SEMAPHORE=1,
                        EFD_NONBLOCK=2, _cudart=None, CMD_LAYERWISE="layerwise")
        load("flexkv/integration/sglang/comm.py", self.env, {
            "FlexKVLayerLoadingEvent", "FlexKVLayerDoneCounter", "FlexKVScatterChannel"})
        load("flexkv/integration/sglang/connector.py", self.env, {
            "FlexKVConnector", "_PendingLayerwiseLaunch", "_CacheOpContext"})
        load("flexkv/server/request.py", self.env, {
            "LaunchPPStageLoadRequest", "LaunchPPStageLoadResponse", "Response",
            "launch_pp_stage_load_reply",
        })
        load("flexkv/server/server.py", self.env, {"KVServer"})

    def make_connector(self, *, pp=True, leader=True):
        cls = self.env["FlexKVConnector"]
        c = cls.__new__(cls)
        c.enable_layerwise = True
        c._mamba_state_groups = [{"name": "state"}]
        c._mamba_num_gpu_slots = 16
        c._swa_kv_pool = None
        c._kvcache = types.SimpleNamespace()
        c.model_config = types.SimpleNamespace(pp_size=2 if pp else 1, nnodes=1)
        c.cache_config = types.SimpleNamespace(tokens_per_block=4)
        c.flexkv_config = types.SimpleNamespace(server_recv_port="ipc:///unused-layerwise-test")
        c.rank_info = types.SimpleNamespace(pp_rank=1 if pp else 0)
        c._batch_mapping_snapshots = not pp
        c._pending_lookups = {"a": 7, "b": 8}
        c._pending_lookup_contexts = {}
        c._prepared_layerwise_loads = {}
        c._pending_layerwise_launch = []
        c._launched_load_tids = []
        c._launched_load_contexts = {}
        c._layerwise_batch_launch_error = None
        c._layerwise_generation = 0
        c._sync_ctx = types.SimpleNamespace(
            is_sync_leader=leader and not pp, is_pp_stage_leader=leader,
            needs_sync=True, needs_sync_without_pp=True, world_rank=1,
            should_send_slot_mapping_to_remote=False,
            scatter=MagicMock(side_effect=lambda value, **_: value),
            all_reduce_min=MagicMock(side_effect=lambda value, **_: value))
        c.layer_done_counter = self.env["FlexKVLayerDoneCounter"](2, num_counters=3)
        for event in c.layer_done_counter.events:
            event._ipc_events = [None, None]
            self.addCleanup(event.close)
        c._pop_context = lambda attr, key, op, tid: self.env["_CacheOpContext"](
            op, str(key), time.perf_counter_ns(), tid)
        c._log_cache_op = MagicMock()
        c.kv_manager = MagicMock()
        c.kv_manager.launch.return_value = [77]
        c._launch_pp_stage_load = MagicMock(side_effect=[107, 108])
        c._wait_pp_stage_load = MagicMock(return_value={})
        c._cancel_pp_stage_load = MagicMock()
        return c

    @staticmethod
    def slots(*, receipt=False):
        value = Tensor(np.arange(4, dtype=np.int64))
        value._version = 0
        if receipt:
            full, swa = value.clone(), Tensor(np.array([], dtype=np.int64))
            full._version = swa._version = 0
            value._l2_cpu_slot_receipt = (lambda: value, value._version, full, swa)
        return value

    def test_pp_stage_keeps_two_signals_and_drains_only_child_tasks(self):
        c = self.make_connector()
        c.kv_manager = None  # Downstream PP stage has no global manager.
        for rid, slot in (("a", 3), ("b", 4)):
            self.assertEqual(c.start_load_kv_layerwise(rid, self.slots(), state_slot=slot), (4, 0))
        c._launch_pp_stage_load.assert_not_called()
        self.assertEqual(c.seal_layerwise_batch(), 0)
        self.assertEqual(c.layer_done_counter.events[0].wait_remaining, [2, 2])
        self.assertEqual([call.args[0] for call in c._launch_pp_stage_load.call_args_list], [7, 8])
        self.assertEqual([call.args[2].tolist() for call in c._launch_pp_stage_load.call_args_list], [[3], [4]])
        for call in c._launch_pp_stage_load.call_args_list:
            self.assertEqual(call.kwargs, {"layerwise_transfer": True, "counter_id": 0})
        for call in c._sync_ctx.scatter.call_args_list + c._sync_ctx.all_reduce_min.call_args_list:
            self.assertTrue(call.kwargs["skip_pp"])
        self.assertEqual(c._launched_load_tids, [107, 108])
        self.assertEqual(c._layerwise_load_tasks, {"a": 107, "b": 108})
        c.drain_launched_loads()
        c._wait_pp_stage_load.assert_called_once_with([107, 108], timeout=0.0)
        c._wait_pp_stage_load.return_value = {107: types.SimpleNamespace(status="success")}
        c.wait_layerwise_load("a")
        self.assertEqual(c._wait_pp_stage_load.call_args.args[0], [107])
        self.assertEqual(c._launched_load_tids, [108])
        self.assertEqual(c._layerwise_load_tasks, {"b": 108})

    def test_pp1_pending_and_prepared_mamba_merge_cache_completion_for_each_rid(self):
        for deferred in (False, True):
            with self.subTest(deferred=deferred):
                c = self.make_connector(pp=False)
                for rid, slot in (("a", 3), ("b", 4)):
                    c.start_load_kv_layerwise(rid, self.slots(receipt=deferred), state_slot=slot,
                                              defer_launch=deferred)
                if deferred:
                    c.flush_layerwise_loads(["a", "b"])
                self.assertEqual(c.seal_layerwise_batch(), 0)
                self.assertEqual(c.layer_done_counter.events[0].wait_remaining, [1, 1])
                launch = c.kv_manager.launch.call_args.kwargs
                self.assertTrue(launch["as_batch"] and launch["layerwise_transfer"])
                self.assertEqual([slots.tolist() for slots in launch["mamba_slot_mappings"]], [[3], [4]])
                c.kv_manager.wait.return_value = {77: types.SimpleNamespace(status="success")}
                c.drain_launched_loads()
                self.assertEqual(c._launched_load_tids, [])
                self.assertEqual(c._layerwise_load_status, {77: "success"})
                c.kv_manager.wait.reset_mock()
                c.wait_layerwise_load("a")
                self.assertEqual(c._layerwise_load_tasks, {"b": 77})
                self.assertEqual(c._layerwise_load_status, {77: "success"})
                c.wait_layerwise_load("b")
                self.assertEqual(c._layerwise_load_tasks, {})
                self.assertEqual(c._layerwise_load_status, {})
                c.kv_manager.wait.assert_not_called()
                c._launch_pp_stage_load.assert_not_called()

    def test_pp_follower_adopts_stage_counter_and_validates_child_ack(self):
        for child_ids in ([107], [-1]):
            with self.subTest(child_ids=child_ids):
                c = self.make_connector(leader=False)
                c.kv_manager = None

                def stage_reply(value, **kwargs):
                    self.assertTrue(kwargs["skip_pp"])
                    if kwargs["channel"] == self.env["FlexKVScatterChannel"].LAYERWISE_MANIFEST:
                        return dict(value, producer_id=1, expected_signal_count=1)
                    return dict(value, task_ids=child_ids)

                c._sync_ctx.scatter.side_effect = stage_reply
                self.assertEqual(c.start_load_kv_layerwise("a", self.slots(), state_slot=3), (4, 1))
                if child_ids == [107]:
                    self.assertEqual(c.seal_layerwise_batch(), 1)
                    self.assertEqual(c.layer_done_counter.events[1].wait_remaining, [1, 1])
                    self.assertEqual(c._pending_layerwise_launch, [])
                else:
                    with self.assertRaisesRegex(RuntimeError, "Invalid PP layerwise launch ACK"):
                        c.seal_layerwise_batch()
                    self.assertTrue(c._layerwise_batch_launch_error)
                    self.assertEqual(len(c._pending_layerwise_launch), 1)
                c._launch_pp_stage_load.assert_not_called()
                self.assertEqual(c._launched_load_tids, [])

    def test_mamba_state_slot_validation_and_stage_tp_agreement_precede_launch(self):
        for state_slot in (None, -1, 16, True, 1.5):
            with self.subTest(state_slot=state_slot):
                c = self.make_connector()
                self.assertEqual(c.start_load_kv_layerwise("a", self.slots(), state_slot=state_slot), (0, -1))
                c._launch_pp_stage_load.assert_not_called()
                c._cancel_pp_stage_load.assert_called_once_with(7, reason="layerwise_preflight")
                self.assertEqual(c.layer_done_counter._open_producer, -1)
        c = self.make_connector()
        c._sync_ctx.scatter.side_effect = lambda value, **_: dict(value, state_slot=4)
        self.assertEqual(c.start_load_kv_layerwise("a", self.slots(), state_slot=3), (0, -1))
        c._launch_pp_stage_load.assert_not_called()
        c._cancel_pp_stage_load.assert_called_once_with(7, reason="layerwise_preflight")
        c.kv_manager.cancel.assert_not_called()
        self.assertEqual(c.layer_done_counter._open_producer, -1)

    def test_pp_cp_full_page_mismatch_aborts_layerwise_before_launch(self):
        c = self.make_connector()
        c.model_config.cp_size = 2
        c.page_size = 4
        remote = Tensor(np.arange(4, 8, dtype=np.int64))
        c._sync_ctx.scatter.side_effect = lambda value, **_: dict(value, page_digest=c._full_page_digest(remote))
        self.assertEqual(c.start_load_kv_layerwise("a", self.slots(), state_slot=3), (0, -1))
        c._launch_pp_stage_load.assert_not_called()
        c._cancel_pp_stage_load.assert_called_once_with(7, reason="layerwise_preflight")

    def test_prepared_mamba_destination_digest_detects_tp_state_slot_mismatch(self):
        c = self.make_connector(pp=False)
        c.start_load_kv_layerwise("a", self.slots(receipt=True), state_slot=3, defer_launch=True)
        member = c._prepared_layerwise_loads["a"]
        c._snapshot_layerwise_mappings([member])
        digest = c._layerwise_destination_digest([member])
        member.mamba_slot_mapping = c._mamba_slot_mapping(4)
        self.assertNotEqual(c._layerwise_destination_digest([member]), digest)
        c._sync_ctx.scatter.side_effect = lambda value, **_: dict(value, destinations=digest)
        with self.assertRaisesRegex(RuntimeError, "destination blocks differ"):
            c.flush_layerwise_loads(["a"])
        c.kv_manager.launch.assert_not_called()
        self.assertIn("a", c._prepared_layerwise_loads)
        self.assertEqual(c.layer_done_counter._open_producer, -1)

    def test_partial_stage_launch_failure_retains_acknowledged_child_and_destinations(self):
        c = self.make_connector()
        c._launch_pp_stage_load.side_effect = [107, RuntimeError("second child rejected")]
        for rid in ("a", "b"):
            c.start_load_kv_layerwise(rid, self.slots(), state_slot=3)
        with self.assertRaisesRegex(RuntimeError, "second child rejected"):
            c.seal_layerwise_batch()
        self.assertEqual(c._launched_load_tids, [107])
        self.assertEqual(c._layerwise_load_tasks, {"a": 107})
        self.assertEqual(len(c._pending_layerwise_launch), 2)
        self.assertTrue(c._sync_ctx.scatter.call_args.kwargs["skip_pp"])
        with self.assertRaisesRegex(RuntimeError, "unknown launch status"):
            c.seal_layerwise_batch()
        with self.assertRaisesRegex(RuntimeError, "unresolved"):
            c.wait_layerwise_load("a")
        c._wait_pp_stage_load.assert_not_called()

    def test_failed_completion_is_cached_and_never_releases_the_restore_lease(self):
        for status in ("failed", "cancelled", "not_found"):
            for swept in (False, True):
                with self.subTest(status=status, swept=swept):
                    c = self.make_connector()
                    c.start_load_kv_layerwise("a", self.slots(), state_slot=3)
                    c.seal_layerwise_batch()
                    c._wait_pp_stage_load.return_value = {107: types.SimpleNamespace(status=status)}
                    if swept:
                        c.drain_launched_loads()
                    for _ in range(2):
                        with self.assertRaisesRegex(RuntimeError, "not successfully drained"):
                            c.wait_layerwise_load("a")
                    c._wait_pp_stage_load.assert_called_once()
                    self.assertEqual(c._layerwise_load_tasks, {"a": 107})
                    self.assertEqual(c._layerwise_load_status, {107: status})
                    self.assertEqual(c._launched_load_tids, [])

    def test_stage_rpc_defaults_and_server_forward_layerwise_counter(self):
        for layerwise in (False, True):
            with self.subTest(layerwise=layerwise):
                c = self.make_connector()
                push, pull = MagicMock(), MagicMock()
                c._get_pp_stage_rpc_sockets = MagicMock(return_value=(push, pull, "ipc:///reply"))
                c._recv_pp_stage_reply = MagicMock(
                    return_value=types.SimpleNamespace(task_id=107, error_msg=None))
                options = dict(layerwise_transfer=True, counter_id=2) if layerwise else {}
                task_id = self.env["FlexKVConnector"]._launch_pp_stage_load(
                    c, 7, self.slots(), c._mamba_slot_mapping(3), **options)
                self.assertEqual(task_id, 107)
                request = push.send_pyobj.call_args.args[0]
                self.assertIsInstance(request, self.env["LaunchPPStageLoadRequest"])
                self.assertIs(request.layerwise_transfer, layerwise)
                self.assertEqual(request.counter_id, 2 if layerwise else 0)
                self.assertEqual(request.mamba_slot_mapping.tolist(), [3])
                server_cls = self.env["KVServer"]
                server = server_cls.__new__(server_cls)
                server.kv_task_engine = types.SimpleNamespace(
                    launch_pp_stage_load=MagicMock(return_value=107), shutdown=MagicMock())
                server._get_pp_reply_zmq = MagicMock()
                server._handle_launch_pp_stage_load_request(request)
                launch = server.kv_task_engine.launch_pp_stage_load.call_args.kwargs
                self.assertEqual((launch["parent_task_id"], launch["pp_rank"]), (7, 1))
                self.assertIs(launch["layerwise_transfer"], layerwise)
                self.assertEqual(launch["counter_id"], 2 if layerwise else 0)
                np.testing.assert_array_equal(launch["mamba_slot_mapping"], [3])
                reply = server._get_pp_reply_zmq.return_value.send_pyobj.call_args.args[0]
                self.assertEqual(reply.task_id, 107)
                self.assertIsNone(reply.error_msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
