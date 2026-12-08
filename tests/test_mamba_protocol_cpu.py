"""CPU-only protocol checks using production method bodies and isolated I/O.

Run with: python3 tests/test_mamba_protocol_cpu.py
This does not exercise CUDA IPC, native radix bindings or model inference.
"""
import ast
import copy
import os
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def methods(path, class_name, names, **bindings):
    tree = ast.parse((ROOT / path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    selected = []
    for name in names:
        node = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name))
        node.decorator_list = []
        selected.append(node)
    cls.body = selected
    cls.bases = []
    cls.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    namespace = {"np": np, "os": os, "Future": Future, "List": list,
                 "torch": SimpleNamespace(Tensor=type("Tensor", (), {})), **bindings}
    exec(compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), namespace)
    return namespace[class_name]


class ManagerProtocolTest(unittest.TestCase):
    def setUp(self):
        cls = methods("flexkv/kvmanager.py", "KVManager", ["get_match", "get_match_async", "put_match", "launch", "launch_async"])
        self.manager = cls()
        self.manager.dp_client_id = 0
        self.manager.cache_config = SimpleNamespace(tokens_per_block=256)
        self.manager._prime_lookup_hashes = Mock()
        self.receiver = SimpleNamespace(get_match=Mock(return_value=(7, np.ones(2, dtype=bool))),
                                        get_match_async=Mock(return_value=Future()),
                                        put_match=Mock(return_value=(8, np.zeros(2, dtype=bool))),
                                        launch_tasks=Mock(return_value=[7]),
                                        launch_tasks_async=Mock(return_value=Future()))
        self.manager.dp_client = self.receiver
        self.manager.kv_task_engine = self.receiver
        self.tokens = np.arange(2)

    def test_prefetch_preserves_mamba_flag_through_client_and_server(self):
        manager = methods("flexkv/kvmanager.py", "KVManager", ["prefetch_async"])()
        client = methods("flexkv/server/client.py", "KVDPClient", ["prefetch_async"],
                         PrefetchRequest=SimpleNamespace)()
        server = methods("flexkv/server/server.py", "KVServer", ["_handle_prefetch_request"])()
        server.kv_task_engine = Mock()
        client.dp_client_id = manager.dp_client_id = 0
        client._get_task_id = lambda: 7
        client.send_to_server = SimpleNamespace(send_pyobj=server._handle_prefetch_request)
        manager.dp_client = client
        manager.kv_task_engine = server.kv_task_engine
        for mode in (False, True):
            manager.server_client_mode = mode
            for enabled in (False, True):
                manager.prefetch_async(self.tokens, namespace=["salt"], mamba_aware=enabled)
                kwargs = server.kv_task_engine.prefetch_async.call_args.kwargs
                self.assertIs(kwargs.get("mamba_aware", False), enabled)
                self.assertEqual(kwargs["namespace"], ["salt"])

    def test_get_preserves_mamba_flag_in_both_modes(self):
        for server in (False, True):
            self.manager.server_client_mode = server
            self.manager.get_match(self.tokens, mamba_aware=True)
            self.assertIs(self.receiver.get_match.call_args.kwargs["mamba_aware"], True)

    def test_plain_get_does_not_add_mamba_requirement(self):
        self.manager.server_client_mode = True
        self.manager.get_match(self.tokens)
        self.assertNotIn("mamba_aware", self.receiver.get_match.call_args.kwargs)

    def test_async_get_preserves_mamba_flag(self):
        for server in (False, True):
            self.manager.server_client_mode = server
            self.manager.get_match_async(self.tokens, mamba_aware=True)
            call = self.receiver.get_match_async if server else self.receiver.get_match
            self.assertIs(call.call_args.kwargs["mamba_aware"], True)

    def test_put_preserves_mamba_flag_in_both_modes(self):
        with patch.dict(os.environ, {"FLEXKV_PREHASH_PUT": "0"}):
            for server in (False, True):
                self.manager.server_client_mode = server
                self.manager.put_match(self.tokens, mamba_aware=True)
                self.assertTrue(self.receiver.put_match.call_args.kwargs["mamba_aware"])

    def test_launch_preserves_raw_slot_ids(self):
        for server in (False, True):
            self.manager.server_client_mode = server
            self.manager.launch(7, self.tokens, mamba_slot_mappings=np.array([19]))
            slots = self.receiver.launch_tasks.call_args.kwargs["mamba_slot_mappings"]
            np.testing.assert_array_equal(slots[0], [19])

    def test_async_launch_preserves_raw_slot_ids(self):
        for server in (False, True):
            self.manager.server_client_mode = server
            self.manager.launch_async(7, self.tokens, mamba_slot_mappings=np.array([19]))
            call = self.receiver.launch_tasks_async if server else self.receiver.launch_tasks
            np.testing.assert_array_equal(call.call_args.kwargs["mamba_slot_mappings"][0], [19])


class SlotBindingTest(unittest.TestCase):
    def setUp(self):
        self.status = SimpleNamespace(UNREADY="unready", READY="ready")
        cls = methods("flexkv/kvtask.py", "KVTaskManager", ["set_slot_mappings", "_set_slot_mapping_impl"], TaskStatus=self.status)
        self.engine = cls()
        self.engine.cache_config = SimpleNamespace(tokens_per_block=256)
        self.engine.cache_engine = SimpleNamespace(slot_mapping_to_block_ids=Mock(side_effect=lambda x, page: x[::page] // page))
        self.graph = SimpleNamespace(set_gpu_blocks=Mock())
        self.task = SimpleNamespace(status="unready", graph=self.graph, swa_slot_mapping=None, mamba_slot_mapping=None)
        self.engine.tasks = {7: self.task}

    def test_mamba_id_is_not_divided_by_page_size(self):
        self.engine.set_slot_mappings([7], [np.arange(512)], mamba_slot_mappings=[np.array([19])])
        np.testing.assert_array_equal(self.graph.set_gpu_blocks.call_args.args[0], [0, 1])
        np.testing.assert_array_equal(self.graph.set_gpu_blocks.call_args.kwargs["mamba_gpu_slots"], [19])
        self.assertEqual(self.engine.cache_engine.slot_mapping_to_block_ids.call_count, 1)
        self.assertEqual(self.task.status, "ready")

    def test_swa_and_mamba_mappings_remain_distinct(self):
        self.engine.set_slot_mappings([7], [np.arange(256)], [np.arange(512, 768)], [np.array([19])])
        np.testing.assert_array_equal(self.graph.set_gpu_blocks.call_args.args[1], [2])
        np.testing.assert_array_equal(self.graph.set_gpu_blocks.call_args.kwargs["mamba_gpu_slots"], [19])

    def test_mismatched_batch_rejected_before_binding(self):
        with self.assertRaises(ValueError):
            self.engine.set_slot_mappings([7], [np.arange(256)], mamba_slot_mappings=[])
        self.graph.set_gpu_blocks.assert_not_called()
        self.assertEqual(self.task.status, "unready")

    def test_invalid_state_slot_rejected(self):
        for invalid in (np.array([-1]), np.array([1.5]), np.array([[19]])):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                self.engine._set_slot_mapping_impl(7, np.arange(256), mamba_slot_mapping=invalid)
        self.graph.set_gpu_blocks.assert_not_called()


class ServerProtocolTest(unittest.TestCase):
    def test_registration_checks_both_independent_pools(self):
        cls = methods("flexkv/server/server.py", "KVServer", ["_handle_register_dp_client_request"])
        server = cls()
        server._verify_model_config = Mock()
        server.context = None
        server.client_manager = SimpleNamespace(register_dp_client=Mock())
        server.kv_task_engine = SimpleNamespace(cache_config=SimpleNamespace(swa=None, mamba=SimpleNamespace(enabled=True)))
        req = SimpleNamespace(model_config=None, dp_client_id=0, client_recv_port="unused", swa_enabled=False, mamba_enabled=False)
        server._handle_register_dp_client_request(req)
        self.assertIn("MAMBA capability mismatch", server._client_registration_errors[0])
        req.mamba_enabled = True
        server._handle_register_dp_client_request(req)
        self.assertNotIn(0, server._client_registration_errors)
        req.swa_enabled = True
        server._handle_register_dp_client_request(req)
        self.assertIn("SWA capability mismatch", server._client_registration_errors[0])

    def test_match_handlers_preserve_mamba_requirement(self):
        cls = methods("flexkv/server/server.py", "KVServer", ["_handle_get_match_request", "_handle_put_match_request"], Response=SimpleNamespace)
        server = cls()
        reply = SimpleNamespace(send_pyobj=Mock())
        server.client_manager = SimpleNamespace(get_zmq=lambda _: reply)
        server.kv_task_engine = SimpleNamespace(get_match=Mock(return_value=(7, 1)), put_match=Mock(return_value=(8, 0)))
        req = SimpleNamespace(token_ids=np.arange(2), token_mask=None, dp_client_id=0, task_id=7,
                              namespace=["salt"], cpu_only=True, swa_aware=False, mamba_aware=True)
        server._handle_get_match_request(req)
        server._handle_put_match_request(req)
        self.assertTrue(server.kv_task_engine.get_match.call_args.kwargs["mamba_aware"])
        self.assertTrue(server.kv_task_engine.put_match.call_args.kwargs["mamba_aware"])

    def test_launch_handler_preserves_raw_mapping(self):
        cls = methods("flexkv/server/server.py", "KVServer", ["_handle_launch_task_request"], Response=SimpleNamespace)
        server = cls()
        server.kv_task_engine = SimpleNamespace(launch_tasks=Mock())
        req = SimpleNamespace(dp_client_id=0, task_ids=[7], slot_mappings=[np.arange(256)], swa_slot_mappings=None,
                              mamba_slot_mappings=[np.array([19])], as_batch=False, batch_id=-1,
                              layerwise_transfer=False, counter_id=0, confirm_launch=False)
        server._handle_launch_task_request(req)
        np.testing.assert_array_equal(server.kv_task_engine.launch_tasks.call_args.kwargs["mamba_slot_mappings"][0], [19])


class RegistrationTest(unittest.TestCase):
    def setUp(self):
        cls = methods(
            "flexkv/server/client.py", "KVTPClient", ["register_to_server"],
            TensorSharedHandle=lambda tensor, device: (tensor, device),
            RegisterTPClientRequest=SimpleNamespace,
            get_gpu_numa_identity=lambda device: ("gpu", "node"),
            zmq=SimpleNamespace(NOBLOCK=1, Again=type("Again", (Exception,), {})),
            flexkv_logger=SimpleNamespace(info=Mock(), error=Mock()),
        )
        self.client = cls()
        self.client.device_id = self.client.dp_client_id = self.client.pp_rank = self.client.intra_client_id = 0
        self.client.send_to_server = SimpleNamespace(send_pyobj=Mock())
        self.tensor = lambda: SimpleNamespace(is_cuda=True, device=SimpleNamespace(type="cuda", index=0))
        self.full = self.tensor()
        self.conv, self.temporal = self.tensor(), self.tensor()
        self.groups = [SimpleNamespace(num_layers=1), SimpleNamespace(num_layers=1)]
        self.layouts = [SimpleNamespace(num_layer=1), SimpleNamespace(num_layer=1)]

    def test_independent_handles_are_exported_and_retained(self):
        self.client.register_to_server(
            [self.full], SimpleNamespace(),
            mamba_layer_groups=self.groups, mamba_gpu_layouts=self.layouts,
            mamba_handles_per_group=[[self.conv], [self.temporal]],
        )
        request = self.client.send_to_server.send_pyobj.call_args.args[0]
        self.assertIsNone(request.swa_handles_per_group)
        self.assertIs(request.mamba_handles_per_group[0][0][0], self.conv)
        self.assertIs(request.mamba_handles_per_group[1][0][0], self.temporal)
        self.assertEqual(len(self.client._exported_handles), 3)

    def test_mla_and_split_gqa_full_buffers_with_mamba(self):
        for kv_dim in (1, 2):
            with self.subTest(kv_dim=kv_dim):
                full = [self.tensor() for _ in range(2 * kv_dim)]
                layout = SimpleNamespace(num_layer=2, kv_dim=kv_dim)
                self.client.register_to_server(
                    full, layout,
                    layer_groups=[SimpleNamespace(num_layers=2)], gpu_layouts=[layout],
                    handles_per_group=[full],
                    mamba_layer_groups=self.groups, mamba_gpu_layouts=self.layouts,
                    mamba_handles_per_group=[[self.conv], [self.temporal]],
                )
                request = self.client.send_to_server.send_pyobj.call_args.args[0]
                self.assertEqual(len(request.handles_per_group[0]), 2 * kv_dim)
                for original, handle in zip(full, request.handles_per_group[0]):
                    self.assertIs(original, handle[0])

    def test_gqa_missing_value_buffers_rejected_before_export(self):
        layout = SimpleNamespace(num_layer=1, kv_dim=2)
        with self.assertRaisesRegex(ValueError, "layer count mismatch"):
            self.client.register_to_server(
                [self.full], layout,
                layer_groups=[SimpleNamespace(num_layers=1)], gpu_layouts=[layout],
                handles_per_group=[[self.full]],
                mamba_layer_groups=self.groups, mamba_gpu_layouts=self.layouts,
                mamba_handles_per_group=[[self.conv], [self.temporal]],
            )
        self.client.send_to_server.send_pyobj.assert_not_called()

    def test_partial_mamba_registration_rejected(self):
        with self.assertRaisesRegex(ValueError, "provided together"):
            self.client.register_to_server([self.full], SimpleNamespace(), mamba_layer_groups=self.groups)
        self.client.send_to_server.send_pyobj.assert_not_called()

    def test_group_layer_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "layer count mismatch"):
            self.client.register_to_server(
                [self.full], SimpleNamespace(),
                mamba_layer_groups=self.groups, mamba_gpu_layouts=self.layouts,
                mamba_handles_per_group=[[self.conv, self.temporal], [self.temporal]],
            )
        self.client.send_to_server.send_pyobj.assert_not_called()


if __name__ == "__main__":
    unittest.main()
