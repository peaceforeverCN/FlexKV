import io
import pickle
import uuid
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from flexkv.common import numa_topology as topology
from flexkv.server import client as client_module
from flexkv.server.request import RegisterTPClientRequest

HOST_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
GPU_UUID = "01234567-89ab-cdef-0123-456789abcdef"
BUS_ID = "0000:af:00.0"
OTHER_BUS_ID = "0000:31:00.0"
_READ_TEXT = topology._read_text


@pytest.fixture(autouse=True)
def no_real_gpu_or_numa(monkeypatch):
    monkeypatch.setattr(topology.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "get_device_properties", Mock(side_effect=RuntimeError("no GPU")))
    monkeypatch.setattr(topology, "_read_text", Mock(side_effect=AssertionError("unexpected filesystem read")))
    monkeypatch.setattr(topology.glob, "glob", lambda _: [])


@pytest.fixture
def files(monkeypatch):
    contents = {topology._BOOT_ID_PATH: HOST_ID + "\n"}
    monkeypatch.setattr(topology, "_read_text", lambda path: contents.get(path))
    return contents


@pytest.mark.parametrize("raw", [BUS_ID, BUS_ID.upper(), BUS_ID.encode(), "0000" + BUS_ID])
def test_pci_properties_identity(monkeypatch, files, raw):
    properties = Mock(return_value=NS(pci_bus_id=raw))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    assert topology.get_gpu_numa_identity(7) == (BUS_ID, HOST_ID)
    properties.assert_called_once_with(7)


@pytest.mark.parametrize("raw_uuid", [
    GPU_UUID, "GPU-" + GPU_UUID.upper(), GPU_UUID.encode(),
    uuid.UUID(GPU_UUID).bytes, uuid.UUID(GPU_UUID),
])
def test_uuid_resolves_actual_visible_gpu_not_physical_ordinal(monkeypatch, files, raw_uuid):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,2")
    paths = [f"/proc/driver/nvidia/gpus/{bus}/information" for bus in (OTHER_BUS_ID, BUS_ID)]
    files[paths[0]] = "GPU UUID: GPU-ffffffff-ffff-ffff-ffff-ffffffffffff\n"
    files[paths[1]] = f"GPU UUID: GPU-{GPU_UUID}\nBus Location: {BUS_ID}\n"
    monkeypatch.setattr(topology.glob, "glob", lambda _: paths)
    properties = Mock(return_value=NS(uuid=raw_uuid))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    assert topology.get_gpu_numa_identity(0) == (BUS_ID, HOST_ID)
    properties.assert_called_once_with(0)


@pytest.mark.parametrize("properties", [NS(), NS(pci_bus_id="../../etc/passwd"), NS(uuid="MIG-GPU-" + GPU_UUID)])
def test_unknown_gpu_has_no_preference(monkeypatch, files, properties):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: properties)
    assert topology.get_gpu_numa_identity(0) == (None, None)


def test_failed_gpu_properties_is_optional(files):
    assert topology.get_gpu_numa_identity(0) == (None, None)


@pytest.mark.parametrize("host", [None, "", "not-a-boot-id"])
def test_missing_host_skips_gpu_probe(monkeypatch, files, host):
    files[topology._BOOT_ID_PATH] = host
    properties = Mock(return_value=NS(pci_bus_id=BUS_ID))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    assert topology.get_gpu_numa_identity(0) == (None, None)
    properties.assert_not_called()


@pytest.mark.parametrize("node,expected", [
    ("0\n", 0), ("2\n", 2), ("-1\n", None), ("+1", None),
    ("invalid", None), ("", None), (None, None),
])
def test_verify_local_sysfs(files, node, expected):
    files[f"{topology._PCI_ROOT}/{BUS_ID}/numa_node"] = node
    assert topology.verify_local_gpu_numa_node(BUS_ID, HOST_ID) == expected


@pytest.mark.parametrize("bus_id", [
    None, 0, "0", "../0000:af:00.0", "0000:af:00.0/numa_node",
    "0000:af:20.0", "0000:af:00.8", "00000000:af:00.0", BUS_ID + "\n",
])
def test_verify_rejects_noncanonical_path_without_read(bus_id):
    assert topology.verify_local_gpu_numa_node(bus_id, HOST_ID) is None
    topology._read_text.assert_not_called()


@pytest.mark.parametrize("host_id", [None, "", "ffffffff-ffff-ffff-ffff-ffffffffffff", HOST_ID.upper(), 0])
def test_remote_host_cannot_choose_local_node(monkeypatch, host_id):
    read = Mock(return_value=HOST_ID)
    monkeypatch.setattr(topology, "_read_text", read)
    assert topology.verify_local_gpu_numa_node(BUS_ID, host_id) is None
    read.assert_called_once_with(topology._BOOT_ID_PATH)


@pytest.mark.parametrize("ambiguous", [False, True])
def test_uuid_mapping_requires_unique_consistent_proc_information(monkeypatch, files, ambiguous):
    paths = [f"/proc/driver/nvidia/gpus/{bus}/information" for bus in (BUS_ID, OTHER_BUS_ID)]
    for path in paths:
        files[path] = f"GPU UUID: GPU-{GPU_UUID}\n"
    if not ambiguous:
        paths = paths[:1]
        files[paths[0]] += f"Bus Location: {OTHER_BUS_ID}\n"
    monkeypatch.setattr(topology.glob, "glob", lambda _: paths)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(uuid=GPU_UUID))
    assert topology.get_gpu_numa_identity(0) == (None, None)


@pytest.mark.parametrize("failure", [PermissionError(), FileNotFoundError(), UnicodeError()])
def test_file_failures_return_none(monkeypatch, failure):
    monkeypatch.setattr(topology, "open", Mock(side_effect=failure), raising=False)
    assert _READ_TEXT("/mock/file") is None


def test_read_only_file_access(monkeypatch):
    opened = Mock(return_value=io.StringIO("2\n"))
    monkeypatch.setattr(topology, "open", opened, raising=False)
    assert _READ_TEXT("/mock/numa_node") == "2\n"
    opened.assert_called_once_with("/mock/numa_node", encoding="utf-8")


def test_non_linux_no_io(monkeypatch):
    monkeypatch.setattr(topology.sys, "platform", "darwin")
    assert topology.get_gpu_numa_identity(0) == (None, None)
    assert topology.verify_local_gpu_numa_node(BUS_ID, HOST_ID) is None


@pytest.mark.parametrize("identity", [(None, None), (BUS_ID, HOST_ID)])
def test_optional_registration_fields_roundtrip(identity):
    request = RegisterTPClientRequest(2, 1, 3, 0, [], "mock-layout")
    assert request.gpu_pci_bus_id is None and request.numa_host_id is None
    request.gpu_pci_bus_id, request.numa_host_id = identity
    restored = pickle.loads(pickle.dumps(request))
    assert restored.registration_key == (2, 3)
    assert (restored.gpu_pci_bus_id, restored.numa_host_id) == identity


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("actual,override", [(3, None), (3, 7), (0, 1)])
def test_registration_probes_exporter_tensor_not_importer_override(monkeypatch, resume, actual, override):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    client = client_module.KVTPClient.__new__(client_module.KVTPClient)
    client.dp_client_id, client.pp_rank, client.intra_client_id, client.device_id = 1, 0, 2, 3
    client.send_to_server = Mock()
    client.gpu_control_socket = Mock()
    client.gpu_control_socket.recv_pyobj.return_value = {"ok": True, "ready": True}
    tensor = NS(is_cuda=True, device=torch.device(f"cuda:{actual}"))
    handle = object()
    export = Mock(return_value=handle)
    identity = Mock(return_value=(BUS_ID, HOST_ID))
    monkeypatch.setattr(client_module, "TensorSharedHandle", export)
    monkeypatch.setattr(client_module, "get_gpu_numa_identity", identity)
    client.register_to_server([tensor], object(), override_device_id=override, resume=resume)
    target = client.device_id if override is None else override
    identity.assert_called_once_with(actual)
    export.assert_called_once_with(tensor, target)
    if resume:
        request = client.gpu_control_socket.send_pyobj.call_args.args[0]["registration"]
        client.send_to_server.send_pyobj.assert_not_called()
    else:
        request = client.send_to_server.send_pyobj.call_args.args[0]
    assert request.device_id == target
    assert (request.gpu_pci_bus_id, request.numa_host_id) == (BUS_ID, HOST_ID)
    assert request.handles == [handle] and client._exported_handles == [handle]


@pytest.mark.parametrize("devices", [(None,), ("cuda:0", "cuda:1"), ("cuda:0", "cpu")])
def test_unknown_or_mixed_exporter_devices_skip_preference(monkeypatch, devices):
    client = client_module.KVTPClient.__new__(client_module.KVTPClient)
    client.dp_client_id, client.pp_rank, client.intra_client_id, client.device_id = 0, 0, 0, 0
    client.send_to_server = Mock()
    tensors = [NS(is_cuda=True, device=torch.device(device) if device else None) for device in devices]
    monkeypatch.setattr(client_module, "TensorSharedHandle", lambda *args: object())
    identity = Mock(side_effect=AssertionError("ambiguous device"))
    monkeypatch.setattr(client_module, "get_gpu_numa_identity", identity)
    client.register_to_server(tensors, object())
    request = client.send_to_server.send_pyobj.call_args.args[0]
    assert request.gpu_pci_bus_id is None and request.numa_host_id is None
    identity.assert_not_called()
