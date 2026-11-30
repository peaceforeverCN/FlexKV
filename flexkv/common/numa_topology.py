"""Read-only, host-verified GPU NUMA identity discovery."""

import glob
import re
import sys
import uuid
from typing import Optional, Tuple

_BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
_GPU_INFORMATION_GLOB = "/proc/driver/nvidia/gpus/*/information"
_PCI_ROOT = "/sys/bus/pci/devices"
_PCI_BDF_RE = re.compile(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[01][0-9a-fA-F]\.[0-7]")
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8") as stream:
            return stream.read(65536)
    except (OSError, UnicodeError):
        return None


def _normalize_pci_bus_id(value: object) -> Optional[str]:
    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except UnicodeError:
            return None
    if not isinstance(value, str):
        return None
    if len(value) == 16 and value[:4] == "0000":
        value = value[4:]
    return value.lower() if _PCI_BDF_RE.fullmatch(value) else None


def _normalize_gpu_uuid(value: object) -> Optional[str]:
    if isinstance(value, uuid.UUID):
        value = str(value)
    elif isinstance(value, bytes):
        if len(value) == 16:
            value = str(uuid.UUID(bytes=value))
        else:
            try:
                value = value.decode("ascii")
            except UnicodeError:
                return None
    if not isinstance(value, str):
        return None
    if value[:4].lower() == "gpu-":
        value = value[4:]
    return value.lower() if _UUID_RE.fullmatch(value) else None


def _local_host_id() -> Optional[str]:
    value = _read_text(_BOOT_ID_PATH)
    if value is None:
        return None
    value = value.strip()
    return value.lower() if _UUID_RE.fullmatch(value) else None


def _pci_bus_id_from_gpu_uuid(gpu_uuid: str) -> Optional[str]:
    try:
        paths = glob.glob(_GPU_INFORMATION_GLOB)
    except OSError:
        return None
    matches = set()
    for path in paths:
        information = _read_text(path)
        if information is None:
            continue
        fields = {}
        for line in information.splitlines():
            key, separator, value = line.partition(":")
            if separator:
                fields[key.strip()] = value.strip()
        if _normalize_gpu_uuid(fields.get("GPU UUID")) != gpu_uuid:
            continue
        directory_bus_id = _normalize_pci_bus_id(path.rsplit("/", 2)[-2])
        if directory_bus_id is None:
            continue
        bus_location = fields.get("Bus Location")
        if bus_location is not None and _normalize_pci_bus_id(bus_location) != directory_bus_id:
            continue
        matches.add(directory_bus_id)
    return next(iter(matches)) if len(matches) == 1 else None


def get_gpu_numa_identity(device_id: int) -> Tuple[Optional[str], Optional[str]]:
    """Resolve an exporter CUDA ordinal, never an importer device override."""
    if sys.platform != "linux":
        return None, None
    host_id = _local_host_id()
    if host_id is None:
        return None, None
    try:
        import torch
        properties = torch.cuda.get_device_properties(device_id)
        bus_id = _normalize_pci_bus_id(getattr(properties, "pci_bus_id", None))
        gpu_uuid = _normalize_gpu_uuid(getattr(properties, "uuid", None)) if bus_id is None else None
    except Exception:
        return None, None
    if bus_id is None and gpu_uuid is not None:
        bus_id = _pci_bus_id_from_gpu_uuid(gpu_uuid)
    return (bus_id, host_id) if bus_id is not None else (None, None)


def verify_local_gpu_numa_node(
    pci_bus_id: Optional[str], host_id: Optional[str],
) -> Optional[int]:
    """Accept a registration only after matching this host and local PCI sysfs."""
    if sys.platform != "linux" or not isinstance(pci_bus_id, str):
        return None
    if not _PCI_BDF_RE.fullmatch(pci_bus_id):
        return None
    local_host_id = _local_host_id()
    if local_host_id is None or not isinstance(host_id, str) or host_id != local_host_id:
        return None
    value = _read_text(f"{_PCI_ROOT}/{pci_bus_id.lower()}/numa_node")
    if value is None or not re.fullmatch(r"[0-9]+", value.strip()):
        return None
    try:
        return int(value.strip())
    except ValueError:
        return None
