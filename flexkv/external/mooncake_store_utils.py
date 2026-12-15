"""
mooncake_store_utils.py
-----------------------
Adapter layer that connects FlexKV to the mooncake-store distributed KV
cache pool (``mooncake.store.MooncakeDistributedStore``).

Three public objects are exposed:

* ``MooncakeStoreConfig``  – plain config dataclass (mirrors ``CacheConfig``
  mooncake-store fields so the worker needs only one argument).
* ``MooncakeStoreClient`` – thin wrapper around
  ``MooncakeDistributedStore`` with FlexKV-friendly helpers.
* ``MooncakeStoreCacheEngine`` – presents a ``match()`` / ``insert()``
  interface compatible with ``CacheEngineAccel`` so it can be used as
  ``remote_cache_engine`` inside the ``KVCacheManager`` factory.
"""

from __future__ import annotations

import math
import os
import re
import threading
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, suppress
from dataclasses import astuple, dataclass, replace
from typing import Optional, Set, Union, Any, List, Tuple, TYPE_CHECKING

import base64
import time
import json
import torch
import requests
import uuid
import numpy as np

from flexkv.common.block import SequenceMeta
from flexkv.common.debug import flexkv_logger
from flexkv.common.type import MatchResultAccel

# from flexkv.common.config import CacheConfig
from flexkv.external.mooncake_store_keys import (
    PoolKind, StoreHash, StoreHashes, XXH64_STORE_PROTOCOL, build_key,
    build_mamba_draft_tail_tag, store_sequence_hashes,
)

if TYPE_CHECKING:
    from flexkv.common.config import CacheConfig

DEFAULT_LOCAL_BUFFER_SIZE = 16 * 1024 * 1024  # 16 MB
SETUP_TIMEOUT = 600
_DECODE_SETUP_TIMEOUT = 5.0  # Optional feature: fail open rather than delaying serving.
_readiness_slots = threading.BoundedSemaphore(8)
_cluster_id_lock = threading.Lock()


def _setup_timeout(default):
    raw = os.getenv("FLEXKV_MOONCAKE_SETUP_TIMEOUT_S")
    if raw:
        try:
            value = float(raw)
            if math.isfinite(value) and value > 0:
                return value
        except ValueError:
            pass
        flexkv_logger.warning("Ignoring invalid FLEXKV_MOONCAKE_SETUP_TIMEOUT_S=%r", raw)
    return default


def _canonical_master_addr(addr: str) -> str:
    addr = addr.strip()
    if not addr.startswith("etcd://"):
        return addr
    endpoints = {part.strip().removeprefix("etcd://").rstrip("/")
                 for part in addr.removeprefix("etcd://").replace(";", ",").split(",")}
    return "etcd://" + ",".join(sorted(endpoints - {""}))


# --- etcd-based master discovery (HA deployments) --------------------------
ETCD_DEFAULT_PORT = 2379
ETCD_REQUEST_TIMEOUT = 3
DEFAULT_CLUSTER_ID = "mooncake_cluster"
# Key the elected master writes itself into; ``cluster_id`` is substituted.
MASTER_VIEW_KEY_TEMPLATE = "mooncake-store/{cluster_id}/master_view"
# Fields to probe when master_view holds a JSON document instead of "host:port".
MASTER_VIEW_ADDRESS_FIELDS = (
    "leader_address",
    "master_address",
    "address",
    "rpc_address",
    "leader",
    "master",
)


def _split_host_port(addr: str) -> Tuple[str, str]:
    """Split ``host:port`` into its parts, tolerating IPv6 and bare hosts."""
    addr = addr.strip()
    if addr.startswith("["):  # [::1]:2379
        closing = addr.find("]")
        if closing != -1:
            host = addr[: closing + 1]
            rest = addr[closing + 1 :]
            return host, rest[1:] if rest.startswith(":") else ""
    if ":" in addr:
        host, _, port = addr.rpartition(":")
        return host, port
    return addr, ""


def _parse_master_view_value(raw: str) -> Optional[str]:
    """Extract the master host from a ``master_view`` value.

    The value is either a plain ``host:port`` string or a JSON document; both
    forms are accepted so the probe keeps working across mooncake versions.
    """
    raw = raw.strip()
    if not raw or raw.startswith("__mooncake_service_warming__:"):
        return None
    if raw.startswith("{"):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        for field_name in MASTER_VIEW_ADDRESS_FIELDS:
            candidate = payload.get(field_name)
            if isinstance(candidate, str) and candidate.strip():
                raw = candidate.strip()
                break
        else:
            return None
    elif raw.startswith("ha::MasterView{"):
        view = re.fullmatch(
            r'ha::MasterView\{\s*leader_address:\s*"([^"]+)"\s*,?\s*view_version:\s*\d+\s*\}', raw
        )
        if view is None:
            return None
        raw = view.group(1)
    endpoint = re.fullmatch(r"(\[[\w:.%\-]+\]|[\w.-]+)(?::\d+)?", raw.strip())
    return endpoint.group(1) if endpoint else None


def _query_etcd_master_view(
    endpoint: str, key: str, timeout_s: float = ETCD_REQUEST_TIMEOUT,
) -> Optional[str]:
    """Read ``key`` through the etcd v3 gRPC-gateway and return the master host.

    Uses the HTTP gateway instead of an etcd client library so the adapter
    keeps its current dependency set (``requests`` only).

    TODO(etcd-auth/tls): this probe is unauthenticated and plaintext-only. It
    works for the current deployment (etcd started with a plain ``http://``
    listener and no ``--auth``), but will BREAK in the following cases:

      * etcd with authentication enabled (``etcd --auth``): ``/v3/kv/range``
        returns HTTP 401, ``raise_for_status()`` throws, ``_resolve_master_host``
        swallows it and keeps returning None -> ``check_server`` waits until
        SETUP_TIMEOUT and then fails, looking exactly like "no master elected".
      * etcd behind TLS (``https://`` endpoint): the request either fails the
        certificate check or, with a bare ``verify=False``, silently trusts an
        unverified peer. mTLS (client-cert required) fails outright.

    Expected fix (implement only when a secured etcd is actually deployed):
      1. Extend ``MooncakeStoreConfig`` with non-secret fields: ``etcd_username``,
         ``etcd_ca_cert``, ``etcd_client_cert``, ``etcd_client_key``,
         ``etcd_tls_verify`` (read from the JSON config). The password/private
         key stay OUT of the JSON and are read from env (e.g.
         ``MC_STORE_ETCD_PASSWORD``) per the secrets-in-env baseline.
      2. TLS: pass ``verify=<ca_path or True>`` and ``cert=(client_cert,
         client_key)`` to every ``requests`` call. Default ``verify`` MUST stay
         truthy; never hardcode ``verify=False``.
      3. Token auth: POST ``{"name","password"}`` to ``/v3/auth/authenticate``,
         cache the returned token, send it as the ``Authorization`` header
         (etcd's gateway expects the bare token, no ``Bearer`` prefix), and on a
         401 re-authenticate once and retry (tokens are TTL-bound).
      All new fields default to the current unauthenticated/plaintext behaviour,
      so enabling them is opt-in and introduces no regression.
    """
    response = requests.post(
        f"{endpoint}/v3/kv/range",
        json={"key": base64.b64encode(key.encode()).decode()},
        timeout=timeout_s,
    )
    response.raise_for_status()
    kvs = response.json().get("kvs") or []
    if not kvs:
        return None
    # The gRPC-gateway omits empty fields, so ``value`` may be absent.
    value = base64.b64decode(kvs[0].get("value", "")).decode(errors="replace")
    return _parse_master_view_value(value)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class MooncakeStoreConfig:
    """All settings required to initialise a ``MooncakeDistributedStore``."""

    master_addr: str = (
        ""  # Address of the Mooncake master / etcd endpoint, e.g. "192.168.1.1:2379".
    )

    metadata_server: str = (
        "P2PHANDSHAKE"  # Metadata server type string passed to the store SDK.
    )

    protocol: str = "rdma"  # Transport protocol: "rdma" or "tcp".

    device_name: str = (
        ""  # RDMA device name, e.g. "mlx5_0". Empty string means auto-select.
    )

    local_hostname: str = ""  # Local IP or hostname for RDMA buffer registration.

    global_segment_size: int = (
        256 * 1024 * 1024 * 1024
    )  # Size (bytes) of the memory segment registered with the store. Default 256 GiB.

    enable_ssd_offload: bool = False  # Enable SSD offload.

    ssd_offload_path: Optional[str] = None  # SSD offload path.

    master_metrics_port: int = 9003  # Master metrics port.

    # Payload byte limits per SDK call; zero preserves unbounded batching.
    # Provider-specific allocation overhead is deliberately not estimated here.
    max_get_batch_bytes: int = 0
    max_put_batch_bytes: int = 0
    cluster_id: str = ""

    def __post_init__(self) -> None:
        self.master_addr = _canonical_master_addr(self.master_addr)
        self.metadata_server = self.metadata_server.strip()
        if not isinstance(self.cluster_id, str) or (
            self.cluster_id and not re.fullmatch(r"[\w.-]+/?", self.cluster_id)
        ):
            raise ValueError("Invalid Mooncake cluster_id")
        for name in ("max_get_batch_bytes", "max_put_batch_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

    @classmethod
    def from_file(
        cls, cache_config, override_global_segment_size: Optional[int] = None
    ) -> MooncakeStoreConfig:
        """Load MooncakeStoreConfig from JSON file.

        Parameters
        ----------
        cache_config:
            FlexKV CacheConfig instance (used to locate the config file path).
        override_global_segment_size:
            If provided, overrides the ``global_segment_size`` from the JSON file.
            Use ``0`` to create a *pure-client* instance that does NOT contribute
            any segment to the cluster pool.  This is useful for sidecar workers
            (e.g. indexer) which only need to read/write data into pre-registered
            buffers and do not need their own storage segment.
        """
        file_path = getattr(cache_config, "mooncake_store_config_path", None)
        if file_path is None:
            file_path = os.getenv("FLEXKV_MOONCAKE_STORE_CONFIG_PATH", None)
            if file_path is None:
                raise ValueError(
                    "Mooncake store config file path not found in cache config or "
                    "environment variable FLEXKV_MOONCAKE_STORE_CONFIG_PATH"
                )
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Mooncake store config file not found: {file_path}"
            )
        with open(file_path) as f:
            config = json.load(f)

        global_segment_size = (
            override_global_segment_size
            if override_global_segment_size is not None
            else config["global_segment_size"] * 1024 * 1024 * 1024
        )
        flexkv_logger.info(
            "[MooncakeStoreConfig] global_segment_size for mooncake store is: %d GB",
            global_segment_size / 1024 / 1024 / 1024,
        )

        return cls(
            master_addr=config["master_addr"],
            metadata_server=config["metadata_server"],
            protocol=config["protocol"],
            device_name=config["device_name"],
            local_hostname=config["local_hostname"],
            global_segment_size=global_segment_size,
            enable_ssd_offload=config["enable_ssd_offload"],
            ssd_offload_path=config["ssd_offload_path"],
            master_metrics_port=config["master_metrics_port"],
            max_get_batch_bytes=config.get("max_get_batch_bytes", 0),
            max_put_batch_bytes=config.get("max_put_batch_bytes", 0),
            cluster_id=config.get("cluster_id", ""),
        )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class MooncakeStoreClient:
    """
    Thin wrapper around ``mooncake.store.MooncakeDistributedStore`` that adds
    FlexKV-specific helpers (register_buffer, batch_put, batch_get, batch_exists).

    The underlying store object is lazily created on first use to allow
    pickling of the config across process boundaries.
    """

    def __init__(
        self, config: MooncakeStoreConfig, query_only: bool = False, *,
        defer_setup: bool = False, background_query_setup: bool = False,
        read_only: bool = False,
    ) -> None:
        if background_query_setup and (not query_only or defer_setup):
            raise ValueError("Background Mooncake setup requires a query-only client")
        self._config = config
        self._pid = os.getpid()
        self._background_query_setup = background_query_setup
        timeout_ms = float(os.getenv("FLEXKV_MOONCAKE_METADATA_TIMEOUT_MS", "1000"))
        cooldown_s = float(os.getenv("FLEXKV_MOONCAKE_METADATA_COOLDOWN_S", "1"))
        if any(not math.isfinite(x) or x < 0 for x in (timeout_ms, cooldown_s)):
            raise ValueError("Mooncake metadata timing must be finite and nonnegative")
        self._metadata_timeout_s = timeout_ms / 1000 or 1.0
        self._metadata = _BoundedMetadata(cooldown_s)
        self._query_setup_lock = threading.Lock()
        self._query_setup = None
        self._query_retry_at = 0.0
        self._query_setup_failed = False
        concurrency = int(os.getenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "1"))
        if not 1 <= concurrency <= 8:
            raise ValueError("FLEXKV_MOONCAKE_GET_CONCURRENCY must be in [1, 8]")
        self._get_concurrency = 1 if query_only else concurrency
        self._get_max_inflight_bytes = int(os.getenv(
            "FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES", str(512 * 1024 * 1024)
        ))
        if self._get_concurrency > 1 and self._get_max_inflight_bytes <= 0:
            raise ValueError("parallel Get requires a positive aggregate byte budget")
        self._get_lock = threading.Lock()
        self._get_closed = False
        self.concurrent_read_batches = read_only and self._get_concurrency > 1
        self._get_batches = {}
        self._get_lanes = tuple(
            StoreRpcLane(f"flexkv-store-read-{i}") for i in range(self._get_concurrency)
        ) if self.concurrent_read_batches else ()
        self._get_executor = (
            ThreadPoolExecutor(max_workers=self._get_concurrency,
                               thread_name_prefix="flexkv-store-get")
            if self._get_concurrency > 1 and not self.concurrent_read_batches else None
        )
        self._store = None  # created lazily in setup()
        self._is_setup = False
        self._query_only = query_only
        self._read_only = read_only
        if defer_setup:
            return
        if background_query_setup:
            self._start_query_setup()
            return
        try:
            self.setup()
            print("client setup done")
            if not (self._query_only or self._read_only):
                self.check_server()
                print("client check server done")
                self.warm_up()
        except BaseException:
            self.shutdown_get_workers()
            raise

    def _start_query_setup(self) -> None:
        with self._query_setup_lock:
            if (self._is_setup or self._query_setup_failed
                    or time.monotonic() < self._query_retry_at
                    or (self._query_setup is not None and not self._query_setup.done())):
                return
            try:
                self._query_setup = StoreRpcLane.start(
                    "flexkv-store-query-setup", self._setup_query_client,
                )
            except RuntimeError:
                self._query_retry_at = time.monotonic() + self._metadata.cooldown_s
                flexkv_logger.warning("Cannot start Mooncake query setup", exc_info=True)

    def _setup_query_client(self) -> None:
        try:
            self.setup()
        except Exception:
            self._is_setup = False
            flexkv_logger.warning("Mooncake query setup failed; bypassing Store", exc_info=True)
            if self._store is not None:
                # Until close is confirmed, never start a second native watcher.
                try:
                    status = self._store.close()
                    if status is not None and status is not True and not (type(status) is int and status == 0):
                        raise RuntimeError(f"Mooncake query close was not confirmed: {status}")
                except Exception:
                    self._query_setup_failed = True
                    flexkv_logger.warning("Cannot drain failed Mooncake query setup", exc_info=True)
                    return
                self._store = None
            self._query_retry_at = time.monotonic() + self._metadata.cooldown_s

    def setup(self) -> None:
        """Initialise the underlying MooncakeDistributedStore.

        Must be called once in the worker process *before* any put/get.
        Importing ``mooncake.store`` is deferred here so that processes that
        do not use the backend are not affected by the import cost.
        """
        if self._is_setup:
            return
        try:
            from mooncake.store import MooncakeDistributedStore  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "mooncake-store Python SDK not found. "
                "Install it with: pip install mooncake-store"
            ) from exc

        cfg = self._config
        self._effective_cluster_id = self._apply_cluster_id(cfg.cluster_id)
        protocol = "rpc_only" if self._query_only else cfg.protocol
        global_segment_size = 0 if (self._query_only or self._read_only) else cfg.global_segment_size
        local_segment_size = 0 if self._query_only else DEFAULT_LOCAL_BUFFER_SIZE
        self._store = MooncakeDistributedStore()
        ret_code = self._store.setup(
            cfg.local_hostname,  # 1: client_hostname
            cfg.metadata_server,  # 2: metadata_server
            global_segment_size,  # 3: global_segment_size
            local_segment_size,  # 4: local_buffer_size (16 MB SDK buffer)
            protocol,  # 5: protocol
            cfg.device_name,  # 6: device_name
            cfg.master_addr,  # 7: master_server_address
            # cfg.enable_ssd_offload,       # 8: enable ssd offload
            # cfg.ssd_offload_path,         # 9: ssd offload path
        )
        if ret_code:
            raise RuntimeError(
                f"[MooncakeStoreClient] MooncakeDistributedStore.setup() failed "
                f"with error code: {ret_code}"
            )
        if self._effective_cluster_id != self._cluster_id():
            raise RuntimeError("MC_STORE_CLUSTER_ID changed during Mooncake Store setup")
        self._is_setup = True
        flexkv_logger.info(
            "[MooncakeStoreClient] Store initialised: "
            f"master_addr={cfg.master_addr}, protocol={protocol}"
        )

    @staticmethod
    def _cluster_id() -> str:
        """Mirror the Mooncake SDK: the client only honours $MC_STORE_CLUSTER_ID
        (falling back to the default) and drops one trailing ``/`` when building
        the master_view key, so reading any other source would probe a key the
        SDK never uses."""
        cluster_id = os.getenv("MC_STORE_CLUSTER_ID", "") or DEFAULT_CLUSTER_ID
        if cluster_id.endswith("/"):
            cluster_id = cluster_id[:-1]
        return cluster_id

    @classmethod
    def _apply_cluster_id(cls, configured: str) -> str:
        with _cluster_id_lock:
            env = os.getenv("MC_STORE_CLUSTER_ID")
            if configured:
                if env and cls._cluster_id() != configured.removesuffix("/"):
                    raise ValueError("Mooncake cluster_id conflicts with MC_STORE_CLUSTER_ID")
                if not env:
                    os.environ["MC_STORE_CLUSTER_ID"] = configured
            return cls._cluster_id()

    def _etcd_endpoints(self) -> List[str]:
        """Return etcd base URLs when ``master_addr`` points at etcd, else [].

        Endpoints may be separated by ``;`` or ``,`` (same as the Mooncake etcd
        wrapper).

        TODO(ha-backend-detection): the Mooncake SDK only enters HA mode for a
        ``<backend>://`` prefix (``ParseHABackendSpec``). Here a bare
        ``<host>:2379`` is also treated as etcd, and other backends such as
        ``redis://`` / ``k8s://`` fall through to direct addressing and spin
        until SETUP_TIMEOUT. Align with the SDK: no ``://`` -> direct master,
        ``etcd://`` -> etcd lookup, any other scheme -> fail fast.
        """
        raw = self._config.master_addr.strip()
        if not raw:
            return []
        is_etcd = raw.startswith("etcd://")
        if is_etcd:
            raw = raw[len("etcd://") :]

        endpoints: List[str] = []
        for entry in raw.replace(";", ",").split(","):
            entry = entry.strip().rstrip("/")
            if not entry:
                continue
            if entry.startswith(("http://", "https://")):
                scheme, _, hostport = entry.partition("://")
            else:
                scheme, hostport = "http", entry
            _, port = _split_host_port(hostport)
            if not port:
                hostport = f"{hostport}:{ETCD_DEFAULT_PORT}"
                port = str(ETCD_DEFAULT_PORT)
            # A bare "<host>:2379" is etcd too, even without the explicit scheme.
            if port == str(ETCD_DEFAULT_PORT):
                is_etcd = True
            endpoints.append(f"{scheme}://{hostport}")

        return endpoints if is_etcd else []

    def _resolve_master_host(self, deadline: Optional[float] = None) -> Optional[str]:
        """Resolve the host exposing the master metrics endpoint.

        With direct addressing ``master_addr`` already is the master. In etcd
        based HA setups it is the etcd endpoint instead, so the elected leader
        must be read from ``mooncake-store/<cluster_id>/master_view``. Returns
        ``None`` while no leader is discoverable so the caller keeps waiting.
        """
        endpoints = self._etcd_endpoints()
        if not endpoints:
            host, _ = _split_host_port(self._config.master_addr)
            return host or None

        cluster = getattr(self, "_effective_cluster_id", None) or self._apply_cluster_id(self._config.cluster_id)
        key = MASTER_VIEW_KEY_TEMPLATE.format(cluster_id=cluster)
        for endpoint in endpoints:
            remaining = min(ETCD_REQUEST_TIMEOUT, deadline - time.monotonic()) if deadline is not None else ETCD_REQUEST_TIMEOUT
            if remaining <= 0:
                break
            try:
                master_host = _query_etcd_master_view(endpoint, key, remaining)
            except Exception as exc:  # unreachable endpoint, try the next one
                # WARNING (not debug): a failing etcd query (endpoint down, HTTP
                # 401 once auth is enabled, TLS error) otherwise gets swallowed
                # into a None return and check_server reports it as "waiting for
                # master election", masking the real cause until SETUP_TIMEOUT.
                # Surfacing it here separates "etcd unreachable/rejected" from
                # "no leader elected yet".
                flexkv_logger.warning(
                    "[MooncakeStoreClient] etcd query failed on %s (key=%s): %s",
                    endpoint,
                    key,
                    exc,
                )
                continue
            if master_host:
                return master_host
        return None

    def check_server(self, *, deadline: Optional[float] = None) -> None:
        if deadline is None:
            deadline = time.monotonic() + _setup_timeout(SETUP_TIMEOUT)
        # requests bounds socket inactivity, not the total DNS/header/body time.
        # The daemon can outlive the wait, but owns no registered memory.
        remaining = deadline - time.monotonic()
        if remaining > 0 and _readiness_slots.acquire(timeout=remaining):
            ready = Future()

            def probe():
                try:
                    ready.set_result(self._check_server_until(deadline))
                except BaseException as exc:
                    ready.set_exception(exc)
                finally:
                    _readiness_slots.release()

            try:
                threading.Thread(target=probe, name="flexkv-mooncake-readiness", daemon=True).start()
            except BaseException:
                _readiness_slots.release()
                raise
            if (wait((ready,), timeout=max(0, deadline - time.monotonic())).done
                and ready.result() and time.monotonic() < deadline):
                flexkv_logger.info("[MooncakeStoreClient] Mooncake store server started successfully.")
                return
        raise ValueError("[MooncakeStoreClient] Launch mooncake store server timeout")

    def _check_server_until(self, deadline: float) -> bool:
        pure_client = self._config.global_segment_size == 0
        while time.monotonic() < deadline:
            host = self._resolve_master_host(deadline)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if host:
                url = f"http://{host}:{self._config.master_metrics_port}/get_all_segments"
                try:
                    response = requests.get(url, timeout=min(3.0, remaining))
                    if (getattr(response, "status_code", 200) == 200
                        and (not pure_client or bool((response.text or "").strip()))):
                        return time.monotonic() < deadline
                except Exception:
                    pass
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(3.0, remaining))
        return False

    def warm_up(self):
        if self._read_only:
            raise RuntimeError("Mooncake client is read-only")
        flexkv_logger.info(
            "[MooncakeStoreClient] Warmup the mooncake store server by writing a 4KB warmup value to the store."
        )
        warmup_key = "flexkv_mooncake_store_warmup_key" + uuid.uuid4().hex
        warmup_value = bytes(4 * 1024)  # 4 KB
        # Retry logic to handle Transfer Engine startup race condition
        max_retries = 10
        retry_delay = 1.0  # seconds
        for attempt in range(max_retries):
            ret = self._store.put(warmup_key, warmup_value)
            if ret == 0:
                break
            flexkv_logger.warning(
                f"[MooncakeStoreClient] Warmup put failed (attempt {attempt + 1}/{max_retries}), "
                f"ret={ret}, retrying in {retry_delay}s..."
            )
            time.sleep(retry_delay)
        else:
            raise RuntimeError(
                f"[MooncakeStoreClient] Warmup put failed after {max_retries} attempts, "
                "Transfer Engine might not be ready"
            )

        assert (
            self._store.is_exist(warmup_key) == 1
        ), "[MooncakeStoreClient] Warmup put failed"
        assert (
            self._store.get(warmup_key) == warmup_value
        ), "[MooncakeStoreClient] Warmup get failed"

    def register_buffer(
        self,
        tensor_or_ptr: Union[torch.Tensor, int],  # ensure the params type
        size: int = 0,
    ) -> None:
        """Register a pinned CPU tensor (or raw ptr + size) with the store for zero-copy RDMA.

        Parameters
        ----------
        tensor_or_ptr:
            Either a ``torch.Tensor`` (ptr and size are derived automatically)
            or a raw integer pointer (``size`` must be provided).
        size:
            Byte size of the region.  Ignored when ``tensor_or_ptr`` is a tensor.
        """
        self._ensure_setup()
        # TODO: we should ensure the tensor is BLOCKFIRST aligned
        # assert
        if isinstance(tensor_or_ptr, torch.Tensor):
            ptr: int = tensor_or_ptr.data_ptr()
            size = tensor_or_ptr.numel() * tensor_or_ptr.element_size()
        else:
            ptr = int(tensor_or_ptr)
        ret_code = self._store.register_buffer(ptr, size)
        if ret_code != 0:
            flexkv_logger.error(
                f"[MooncakeStoreClient] register_buffer failed with error code: {ret_code}"
            )
            raise RuntimeError(
                f"[MooncakeStoreClient] register_buffer failed "
                f"with error code: {ret_code}"
            )
        flexkv_logger.info(
            f"[MooncakeStoreClient] Registered buffer ptr=0x{ptr:x} size={size}"
        )

    def unregister_buffer(self, buffer_or_ptr: Union[torch.Tensor, int]) -> None:
        """Unregister a buffer from the store."""
        self._ensure_setup()
        if isinstance(buffer_or_ptr, torch.Tensor):
            ptr = buffer_or_ptr.data_ptr()
        else:
            ptr = int(buffer_or_ptr)
        ret_code = self._store.unregister_buffer(ptr)
        if ret_code != 0:
            flexkv_logger.error(
                f"[MooncakeStoreClient] unregister_buffer failed with error code: {ret_code}"
            )
            raise RuntimeError(
                f"[MooncakeStoreClient] unregister_buffer failed "
                f"with error code: {ret_code}"
            )
        flexkv_logger.info(f"[MooncakeStoreClient] Unregistered buffer ptr=0x{ptr:x}")

    def put(self, key: str, buffer_ptr: int, buffer_size: int) -> bool:
        """Write a KV block to the store."""
        return self.batch_put([key], [buffer_ptr], [buffer_size])[0]

    def batch_put(
        self,
        key_strs: list[str],
        buffer_ptrs: list[int],
        buffer_sizes: list[int],
    ) -> List[bool]:
        self._ensure_setup()
        self._validate_buffers(key_strs, buffer_ptrs, buffer_sizes)
        if not key_strs:
            return []
        if self._read_only:
            return [False] * len(key_strs)

        exist_results = self.batch_exists_bounded(key_strs)
        if exist_results is None:
            return [False] * len(key_strs)
        results = [code == 1 for code in exist_results]
        missing = [i for i, code in enumerate(exist_results) if code == 0]
        if missing:
            put_results = self.zero_copy_put_impl(
                [key_strs[i] for i in missing],
                [buffer_ptrs[i] for i in missing],
                [buffer_sizes[i] for i in missing],
            )
            for i, code in zip(missing, put_results, strict=True):
                results[i] = code == 0
        return results

    def get(self, key: str, buffer_ptr: int, buffer_size: int) -> bool:
        """Read a KV block from the store."""
        return self.batch_get([key], [buffer_ptr], [buffer_size])[0]

    def batch_get(
        self,
        key_strs: list[str],
        buffer_ptrs: list[int],
        buffer_sizes: list[int],
    ) -> List[bool]:
        """Read blocks, accepting only an exact byte count for each key."""
        if self.concurrent_read_batches:
            pending = self.submit_get(key_strs, buffer_ptrs, buffer_sizes)
            return pending.result()[0] if pending is not None else [False] * len(key_strs)
        with self._get_lock:
            if self._get_closed:
                raise RuntimeError("Mooncake Get workers are closed")
            self._validate_buffers(key_strs, buffer_ptrs, buffer_sizes)
            limit = self._config.max_get_batch_bytes
            if limit and any(size > limit for size in buffer_sizes):
                raise ValueError(f"Mooncake block exceeds the {limit}-byte batch limit")
            self._ensure_setup()
            if self._get_executor is not None:
                return self._parallel_get(key_strs, buffer_ptrs, buffer_sizes, limit)
            get_results = self.zero_copy_get_impl(key_strs, buffer_ptrs, buffer_sizes)
            return [actual == expected for actual, expected in
                    zip(get_results, buffer_sizes, strict=True)]

    def submit_get(self, keys, pointers, sizes):
        """Admit an independent read, without queueing behind another batch."""
        self._validate_buffers(keys, pointers, sizes)
        if not self.concurrent_read_batches:
            raise RuntimeError("Concurrent Mooncake batches require a read-only worker")
        spans = sorted((ptr, ptr + size) for ptr, size in zip(pointers, sizes, strict=True))
        if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
            return None
        cost = sum(((int(size) + 4095) // 4096) * 4096 + 8192 for size in sizes)
        with self._get_lock:
            if self._get_closed:
                raise RuntimeError("Mooncake Get workers are closed")
            self._ensure_setup()
            self._get_batches = {
                future: entry for future, entry in self._get_batches.items() if not future.done()
            }
            if (len(self._get_batches) >= self._get_concurrency
                    or cost + sum(entry[0] for entry in self._get_batches.values())
                    > self._get_max_inflight_bytes):
                return None
            for _, old_spans, _ in self._get_batches.values():
                left = right = 0
                while left < len(spans) and right < len(old_spans):
                    start, end = spans[left]
                    old_start, old_end = old_spans[right]
                    if end <= old_start:
                        left += 1
                    elif old_end <= start:
                        right += 1
                    else:
                        return None
            active = {entry[2] for entry in self._get_batches.values()}
            lane = next(lane for lane in self._get_lanes if lane not in active)
            future = lane.submit(
                math.inf, self._read_batch, list(keys), list(pointers), list(sizes),
            )
            self._get_batches[future] = cost, spans, lane
            return future

    def _read_batch(self, keys, pointers, sizes):
        started = time.perf_counter()
        results = self.zero_copy_get_impl(keys, pointers, sizes)
        return ([actual == expected for actual, expected in zip(results, sizes, strict=True)],
                time.perf_counter() - started)

    def shutdown_get_workers(self) -> None:
        """Drain accepted reads before deregistering their destination buffers."""
        with self._get_lock:
            self._get_closed = True
            if self._get_executor is not None:
                self._get_executor.shutdown(wait=True)
                self._get_executor = None
            if self._get_batches:
                wait(self._get_batches)
                self._get_batches.clear()

    def _parallel_get(self, keys, pointers, sizes, limit):
        if not keys:
            return []
        costs = [((int(size) + 4095) // 4096) * 4096 + 8192 for size in sizes]
        largest = max(costs)
        if largest > self._get_max_inflight_bytes:
            raise ValueError("A Mooncake Get object exceeds the aggregate padded-byte budget")
        concurrency = min(self._get_concurrency, len(keys),
                          self._get_max_inflight_bytes // largest)
        share = self._get_max_inflight_bytes // concurrency
        max_objects = (len(keys) + concurrency - 1) // concurrency
        batches, start = [], 0
        while start < len(keys):
            end, cost, payload = start, 0, 0
            while (end < len(keys) and end - start < max_objects
                   and cost + costs[end] <= share
                   and (not limit or payload + sizes[end] <= limit)):
                cost += costs[end]
                payload += sizes[end]
                end += 1
            batches.append((start, end))
            start = end
        results = [False] * len(keys)
        pending, offset = {}, 0
        try:
            while offset < len(batches) or pending:
                while offset < len(batches) and len(pending) < concurrency:
                    begin, end = batches[offset]
                    future = self._get_executor.submit(
                        self.zero_copy_get_impl,
                        keys[begin:end], pointers[begin:end], sizes[begin:end],
                    )
                    pending[future] = (begin, end)
                    offset += 1
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    begin, end = pending.pop(future)
                    raw = future.result()
                    self._check_result_count(raw, end - begin, "Get")
                    results[begin:end] = [actual == expected for actual, expected in
                                          zip(raw, sizes[begin:end], strict=True)]
        except BaseException:
            for future in pending:
                with suppress(BaseException):
                    future.result()
            raise
        return results

    def batch_exists(self, keys_strs: list[str]) -> int:
        """
        Check existence of multiple keys in the store.
        Returns:
            int: longest prefix of keys that exist in the store.
        """
        results = self.batch_exists_bounded(keys_strs)
        if results is None:
            return 0
        return next((i for i, code in enumerate(results) if code != 1), len(results))

    def exists(self, key: str) -> bool:
        """Check existence of a key in the store."""
        return self.batch_exists([key]) == 1

    def batch_exists_bounded(self, keys, *, wait_for_setup=False):
        """Return 1/0/-1 per key, or None if the metadata RPC is unavailable."""
        if not keys:
            return []
        if self._pid != os.getpid():
            return None
        deadline = time.monotonic() + self._metadata_timeout_s
        if self._background_query_setup:
            self._start_query_setup()
            startup = self._query_setup
            if startup is None:
                return None
            if not startup.done():
                if not wait_for_setup:
                    return None
                try:
                    StoreRpcLane.wait(startup, deadline)
                except Exception:
                    return None
        if not self._is_setup:
            return None
        return self._metadata.query(deadline, self.batch_exists_impl, list(keys))

    @staticmethod
    def _validate_buffers(keys, pointers, sizes) -> None:
        if pointers is None or sizes is None or not (len(keys) == len(pointers) == len(sizes)):
            raise ValueError("Mooncake key, pointer and size counts must match")
        if any(size <= 0 for size in sizes):
            raise ValueError("Mooncake buffer sizes must be positive")

    @staticmethod
    def _check_result_count(results, expected: int, operation: str) -> None:
        if results is None or len(results) != expected:
            actual = None if results is None else len(results)
            raise RuntimeError(
                f"Mooncake {operation} returned {actual} results for {expected} keys"
            )

    def _bounded_io(
        self, operation, keys, pointers, sizes, limit: int, deadline=None, *, get=False, cancel_event=None
    ) -> List[int]:
        self._ensure_setup()
        self._validate_buffers(keys, pointers, sizes)
        # Validate before submitting any slice so an oversized block cannot
        # cause an unnoticed partial write. Keys are never split or retried.
        if limit and any(size > limit for size in sizes):
            raise ValueError(f"Mooncake block exceeds the {limit}-byte batch limit")
        results = []

        def check_stopped():
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Mooncake {'GET' if get else 'PUT'} SDK batch deadline expired")
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Mooncake GET stopped")

        def run_batch(begin, end):
            args = keys[begin:end], pointers[begin:end], sizes[begin:end]
            check_stopped()
            batch = operation(*args)
            # A synchronous native call cannot be preempted. We hold ownership
            # until it returns, then reject any late/cancelled GET result.
            if get:
                check_stopped()
            self._check_result_count(batch, end - begin, operation.__name__)
            results.extend(batch)

        start = batch_bytes = 0
        for end, size in enumerate(sizes):
            if limit and batch_bytes + size > limit:
                run_batch(start, end)
                start, batch_bytes = end, 0
            batch_bytes += size
        if start < len(keys):
            run_batch(start, len(keys))
        return results

    def zero_copy_put_impl(
        self, keys_strs: list[str], buffer_ptrs: list[int], buffer_sizes: list[int], *, deadline=None
    ) -> List[int]:
        """Write byte-bounded batches, preserving the SDK's per-key statuses."""
        if self._read_only:
            raise RuntimeError("Mooncake client is read-only")
        return self._bounded_io(
            self._store.batch_put_from, keys_strs, buffer_ptrs, buffer_sizes,
            self._config.max_put_batch_bytes, deadline,
        )

    def zero_copy_get_impl(
        self, keys_strs: list[str], buffer_ptrs: list[int], buffer_sizes: list[int], *,
        deadline=None, cancel_event=None,
    ) -> List[int]:
        """Read byte-bounded batches, preserving the SDK's per-key byte counts."""
        return self._bounded_io(
            self._store.batch_get_into, keys_strs, buffer_ptrs, buffer_sizes,
            self._config.max_get_batch_bytes, deadline, get=True, cancel_event=cancel_event,
        )

    def batch_exists_impl(self, keys_strs: list[str]) -> List[int]:
        """Return per-key SDK status: 1 exists, 0 missing, -1 error."""
        self._ensure_setup()
        if not keys_strs:
            return []
        results = self._store.batch_is_exist(keys_strs)
        self._check_result_count(results, len(keys_strs), "batch_is_exist")
        return results

    def _ensure_setup(self) -> None:
        if not self._is_setup:
            raise RuntimeError(
                "MooncakeStoreClient.setup() must be called before any I/O. "
                "Call setup() inside the worker process after forking."
            )

    def clear(self) -> None:
        """Clear the store."""
        if self._read_only:
            raise RuntimeError("Mooncake client is read-only")
        self._ensure_setup()
        self._store.remove_all()


class StoreRpcLane:
    """One daemon RPC, no queued backlog. Deadline bounds the wait, not the SDK."""

    def __init__(self, name):
        self._name = name
        self._condition = threading.Condition()
        self._running = self._job = self._thread = None

    def submit(self, deadline, operation, *args, finish=None) -> Future:
        with self._condition:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{self._name} deadline expired before submission")
            if self._running is not None and not self._running.done():
                raise TimeoutError(f"{self._name} already has an outstanding call")
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
                try:
                    self._thread.start()
                except BaseException:
                    self._thread = None
                    raise
            result = Future()
            result.set_running_or_notify_cancel()
            self._running = result
            self._job = (result, operation, args, deadline, finish)
            self._condition.notify()
            return result

    def _run(self):
        while True:
            with self._condition:
                if not self._condition.wait_for(lambda: self._job is not None, timeout=1.0):
                    self._thread = self._running = None
                    return
                result, operation, args, deadline, finish = self._job
                self._job = None
            self._invoke(result, operation, args, deadline, finish)
            del result, operation, args, finish

    @staticmethod
    def _invoke(result, operation, args, deadline=None, finish=None):
        try:
            try:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Mooncake RPC expired before SDK dispatch")
                value = operation(*args)
            finally:
                if finish is not None:
                    finish()
        except BaseException as exc:
            result.set_exception(exc)
        else:
            result.set_result(value)

    @classmethod
    def start(cls, name, operation, *args) -> Future:
        result = Future()
        result.set_running_or_notify_cancel()
        threading.Thread(target=cls._invoke, args=(result, operation, args), name=name, daemon=True).start()
        return result

    @staticmethod
    def wait(future, deadline):
        if not wait((future,), timeout=max(0, deadline - time.monotonic())).done:
            raise TimeoutError("Mooncake RPC deadline expired")
        if time.monotonic() >= deadline:
            raise TimeoutError("Mooncake RPC result arrived past its deadline")
        return future.result()


class _BoundedMetadata:
    """One in-flight metadata call per client, with no payload buffer ownership."""

    def __init__(self, cooldown_s):
        self.cooldown_s = cooldown_s
        self._lane = StoreRpcLane("flexkv-store-metadata")
        self._gate = threading.Lock()
        self._retry_at = 0.0
        self._pending = None

    def query(self, deadline, operation, keys):
        if not self._gate.acquire(blocking=False):
            return None
        try:
            if (time.monotonic() < self._retry_at
                    or (self._pending is not None and not self._pending.done())):
                return None
            try:
                self._pending = self._lane.submit(deadline, operation, keys)
                raw = StoreRpcLane.wait(self._pending, deadline)
                results = [
                    int(code) if isinstance(code, (int, np.integer))
                    and not isinstance(code, bool) and code in (0, 1) else -1
                    for code in raw
                ]
            except Exception:
                self._retry_at = time.monotonic() + self.cooldown_s
                return None
            if -1 in results:
                self._retry_at = time.monotonic() + self.cooldown_s
            return results
        finally:
            self._gate.release()


@dataclass
class _DecodeRegistration:
    tensor: torch.Tensor
    backing: torch.Tensor
    end: int
    registered_end: int
    users: int = 0
    changing: bool = True
    usable: bool = False


_decode_owner_lock = threading.Lock()
_decode_owners = {}


def _reset_decode_locks_after_fork():
    # A lease from the parent is rejected by PID. Keep its references intact
    # in the child rather than invoking an inherited native destructor.
    global _decode_owner_lock, _cluster_id_lock, _readiness_slots
    _decode_owner_lock = threading.Lock()
    _cluster_id_lock = threading.Lock()
    _readiness_slots = threading.BoundedSemaphore(8)


os.register_at_fork(after_in_child=_reset_decode_locks_after_fork)


class _DecodeOwner:
    def __init__(self, config, key):
        self.client = MooncakeStoreClient(config, defer_setup=True)
        self.client.shutdown_get_workers()  # Reader owns native GET concurrency.
        self.lock = threading.Lock()
        self.key = key
        self.refs = 0
        # Keep the tensor even if startup fails after SDK registration and the
        # scheduler loses its lease or the consumer constructor never returns.
        self.registrations = {}
        self.startup = self.shutdown = None
        self.deadline = None
        self.lanes = {kind: StoreRpcLane(f"decode-l3-{kind}") for kind in ("prompt-probe", "put-dedup", "put")}

    def ready(self):
        with self.lock:
            if self.startup is None:
                self.deadline = time.monotonic() + _setup_timeout(_DECODE_SETUP_TIMEOUT)
                self.startup = StoreRpcLane.start("decode-l3-setup", self._setup)
            future, deadline = self.startup, self.deadline
        # A completed successful setup remains usable after the original deadline.
        if future.done():
            future.result()
        else:
            StoreRpcLane.wait(future, deadline)

    def _setup(self):
        client = self.client
        if client._config.global_segment_size == 0:
            client.check_server(deadline=self.deadline)
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Decode L3 Store setup deadline expired")
        client.setup()
        if client._config.global_segment_size != 0:
            client.check_server(deadline=self.deadline)
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Decode L3 Store setup deadline expired")

    def finish_close(self):
        # This lock order is shared by acquisition and closing; nothing performs
        # native I/O under either lock. A closing owner cannot be replaced early.
        with _decode_owner_lock, self.lock:
            if self.shutdown is None:
                self.shutdown = StoreRpcLane.start("decode-l3-close", self._drain_startup_and_close)
            future = self.shutdown
        if not wait((future,), timeout=0.05).done:
            return False
        try:
            future.result()
        except Exception:
            return False
        return True

    def _drain_startup_and_close(self):
        if self.startup is not None:
            with suppress(BaseException):
                self.startup.result()
        self._close_native()
        with _decode_owner_lock:
            if _decode_owners.get(self.key) is self:
                del _decode_owners[self.key]

    def _close_native(self):
        # Even partially initialized SDK objects may own resources.
        store = self.client._store
        if store is not None:
            result = store.close()
            if result is False or (type(result) is int and result != 0):
                raise RuntimeError(f"Mooncake Store close was not confirmed: {result}")
            self.client._store = None
            self.client._is_setup = False


class DecodeL3Store:
    """One scheduler lease on a process-local, compatible native data client.

    SDK data methods are synchronous, including error returns. Any caller
    imposing a deadline must retain the original running operation and arena.
    """

    _GET_MISS_CODES = frozenset({-703, -704, -707, -710, -712, -713, -1100})
    _PROBE_STATUS = {1: "hit", 0: "miss"}

    def __init__(self, config):
        self._pid = os.getpid()
        with _decode_owner_lock:
            cluster = MooncakeStoreClient._apply_cluster_id(config.cluster_id)
            config = replace(config, cluster_id=cluster)
            key = (self._pid, *astuple(config))
            owner = _decode_owners.get(key)
            if owner is None:
                # Another native watcher for this etcd cluster in the same
                # process is unsafe, even if the caller has different options.
                if config.master_addr.startswith("etcd://") and any(
                    k[0] == self._pid and existing.client._config.master_addr.startswith("etcd://")
                    and existing.client._config.cluster_id == cluster
                    for k, existing in _decode_owners.items()
                ):
                    raise RuntimeError("Incompatible Decode L3 Store already owns this etcd cluster")
                owner = _decode_owners[key] = _DecodeOwner(config, key)
            elif owner.refs == 0:
                raise RuntimeError("Decode L3 Store owner is still closing")
            owner.refs += 1
        self._owner = owner
        self._registrations = {}
        self._active = 0
        self._closing = self._released = False
        self._last_lease = False

    @classmethod
    def from_config(cls, cache_config=None):
        # Existing P configurations may describe a segment contributed by P.
        # Decode is a pure client unless explicitly given its own segment size.
        raw = os.getenv("FLEXKV_DECODE_L3_STORE_SEGMENT_GIB", "0")
        segment_gib = int(raw)
        if segment_gib < 0:
            raise ValueError("FLEXKV_DECODE_L3_STORE_SEGMENT_GIB must be nonnegative")
        return cls(MooncakeStoreConfig.from_file(cache_config, override_global_segment_size=segment_gib << 30))

    def _check_pid(self):
        if os.getpid() != self._pid:
            raise RuntimeError("Decode L3 Store lease cannot cross a process boundary")

    def _ensure_setup(self):
        self._owner.ready()

    @contextmanager
    def _use(self, pointers=(), sizes=()):
        self._check_pid()
        owner = self._owner
        with owner.lock:
            if self._closing:
                raise RuntimeError("Decode L3 Store lease is closing")
            borrowed = {}
            for pointer, size in zip(pointers, sizes, strict=True):
                ptr, nbytes = int(pointer), int(size)
                for begin, registration in self._registrations.items():
                    if registration.usable and nbytes > 0 and begin <= ptr and ptr + nbytes <= registration.end:
                        borrowed[begin] = registration
                        break
                else:
                    raise ValueError("Decode L3 buffer is outside a registered, usable arena")
            for registration in borrowed.values():
                registration.users += 1
            self._active += 1
        try:
            self._ensure_setup()
            yield owner.client
        finally:
            with owner.lock:
                for registration in borrowed.values():
                    registration.users -= 1
                self._active -= 1

    def register_buffer(self, tensor, *, backing=None):
        """Register the full backing, but authorize data I/O only within tensor."""
        self._check_pid()
        backing = tensor if backing is None else backing
        start = tensor.data_ptr()
        end, registered_end = start + tensor.nbytes, start + backing.nbytes
        if (not start or end <= start or registered_end < end or backing.data_ptr() != start
                or tensor.device.type != "cpu" or backing.device.type != "cpu"
                or not tensor.is_contiguous() or not backing.is_contiguous()):
            raise ValueError("Expected a nonempty contiguous Decode L3 registration with matching backing")
        with self._use() as client:
            with self._owner.lock:
                if self._closing or any(
                    begin < registered_end and start < registered.registered_end
                    for (_, begin), registered in self._owner.registrations.items()
                ):
                    raise RuntimeError("Cannot register an overlapping Decode L3 arena or a closing lease")
                item = self._registrations[start] = _DecodeRegistration(tensor, backing, end, registered_end)
                self._owner.registrations[(self, start)] = item
            try:
                client.register_buffer(backing)
            except BaseException:
                # A thrown native call might have registered before failing.
                # Keep the original tensor and require explicit unregister.
                with self._owner.lock:
                    item.changing = False
                raise
            with self._owner.lock:
                item.changing = False
                item.usable = True

    def unregister_buffer(self, tensor):
        self._check_pid()
        start = tensor.data_ptr()
        owner = self._owner
        with owner.lock:
            item = self._registrations.get(start)
            if item is None:
                # No native call for this lease if setup/preflight failed.
                return
            if item.tensor is not tensor or item.changing or item.users:
                raise RuntimeError("Decode L3 arena is unknown or still in use")
            item.changing = True
            item.usable = False
        try:
            owner.client.unregister_buffer(item.backing)
        except BaseException:
            with owner.lock:
                item.changing = False
            raise
        with owner.lock:
            del self._registrations[start]
            del owner.registrations[(self, start)]

    supports_get_cancellation = True

    def get_objects(self, keys, pointers, sizes, *, deadline=None, cancel_event=None):
        """Stop at SDK batch boundaries; never return while native GET owns the buffers."""
        with self._use(pointers, sizes) as client:
            codes = client.zero_copy_get_impl(
                keys, pointers, sizes, deadline=deadline, cancel_event=cancel_event,
            )
        result = []
        for code, size in zip(codes, sizes, strict=True):
            if not isinstance(code, (int, np.integer)) or isinstance(code, bool):
                status = "error"
            elif code == size:
                status = "hit"
            elif code in self._GET_MISS_CODES:
                status = "miss"
            elif code >= 0:
                status = "short"
            else:
                status = "error"
            result.append(status)
        return result

    def probe_objects(self, keys):
        with self._use() as client:
            codes = client.batch_exists_impl(keys)
        return [
            self._PROBE_STATUS.get(code, "error")
            if isinstance(code, (int, np.integer)) and not isinstance(code, bool) else "error"
            for code in codes
        ]

    def submit_probe(self, kind, keys, deadline) -> Future:
        if kind not in ("prompt-probe", "put-dedup"):
            raise ValueError(f"Unknown Decode metadata lane: {kind}")
        return self._submit(kind, deadline, self.probe_objects, tuple(keys))

    def _submit(self, kind, deadline, operation, *args):
        self._check_pid()
        with self._owner.lock:
            if self._closing:
                raise RuntimeError("Decode L3 Store lease is closing")
            self._active += 1
        try:
            return self._owner.lanes[kind].submit(deadline, operation, *args, finish=self._complete)
        except BaseException:
            self._complete()
            raise

    def _complete(self):
        with self._owner.lock:
            self._active -= 1

    def submit_put(self, keys, pointers, sizes, deadline) -> Future:
        # Keep lists for the existing SDK batching contract and freeze caller
        # mutations by copying the arguments before handing off to the daemon.
        return self._submit("put", deadline, self._put_objects, list(keys), list(pointers), list(sizes), deadline)

    def put_objects(self, keys, pointers, sizes):
        return self._put_objects(keys, pointers, sizes, None)

    def _put_objects(self, keys, pointers, sizes, deadline):
        with self._use(pointers, sizes) as client:
            codes = client.zero_copy_put_impl(keys, pointers, sizes, deadline=deadline)
        return [
            isinstance(code, (int, np.integer)) and not isinstance(code, bool) and int(code) == 0
            for code in codes
        ]

    def close(self) -> bool:
        self._check_pid()
        owner = self._owner
        with _decode_owner_lock, owner.lock:
            self._closing = True
            if self._active or self._registrations:
                return False
            if not self._released:
                self._released = True
                owner.refs -= 1
                self._last_lease = owner.refs == 0
        return not self._last_lease or owner.finish_close()


# ---------------------------------------------------------------------------
# Cache engine
# ---------------------------------------------------------------------------


class _MooncakeStoreDummyNode:
    """Placeholder node for MooncakeStoreCacheEngine.insert(); unlock is a no-op."""

    def size(self) -> int:
        return 0


class MooncakeStoreCacheEngine:
    """
    Presents the same ``match()`` / ``insert()`` interface as
    ``CacheEngineAccel`` so that it can be dropped in as
    ``KVCacheManager.remote_cache_engine``.

    """

    # Special sentinel returned in matched_pos so the GET path can branch.
    MATCHED_POS = "global"
    # Internal formatter contract; no production capability/config selects wide.
    key_protocol = XXH64_STORE_PROTOCOL

    def __init__(
        self,
        cache_config: CacheConfig,
    ) -> None:
        self.tokens_per_block = cache_config.tokens_per_block
        # PP isolation + layer-range key suffix; see ``build_key`` docstring.
        # Single source of truth = cache_config (filled by
        # update_default_config_from_user_config + transfer_manager).
        self.pp_rank = int(getattr(cache_config, "mooncake_store_pp_rank", 0) or 0)
        self.pp_size = int(getattr(cache_config, "mooncake_store_pp_size", 1) or 1)
        self.node_layer_start = int(
            getattr(cache_config, "mooncake_store_node_layer_start", 0) or 0
        )
        self.node_layer_end = int(
            getattr(cache_config, "mooncake_store_node_layer_end", 0) or 0
        )
        self.total_layers = int(
            getattr(cache_config, "mooncake_store_total_layers", 0) or 0
        )
        self.layout_version = str(
            getattr(cache_config, "mooncake_store_layout_version", "") or ""
        )
        swa_cfg = getattr(cache_config, "swa", None)
        self._swa_enabled = swa_cfg is not None and getattr(swa_cfg, "enabled", False)
        mamba_cfg = getattr(cache_config, "mamba", None)
        self._mamba_enabled = bool(getattr(mamba_cfg, "enabled", False))
        self.mamba_draft_tail_tag = build_mamba_draft_tail_tag(cache_config)
        if self._mamba_enabled and self._swa_enabled:
            raise ValueError("Mooncake joint SWA + Mamba matching is not implemented")

        mooncake_store_config = MooncakeStoreConfig.from_file(cache_config)
        if mooncake_store_config is None:
            raise ValueError(
                "[MooncakeStoreCacheEngine] MooncakeStoreConfig is not found in cache config"
            )
        self.mooncake_store_client = MooncakeStoreClient(
            mooncake_store_config, query_only=True, background_query_setup=True,
        )

        flexkv_logger.info(
            f"[MooncakeStoreCacheEngine] swa_enabled={self._swa_enabled}"
        )

    @property
    def swa_enabled(self) -> bool:
        return self._swa_enabled

    @property
    def mamba_enabled(self) -> bool:
        return getattr(self, "_mamba_enabled", False)

    def _build_pool_key(self, block_hash: StoreHash, kind: PoolKind) -> str:
        return build_key(
            block_hash,
            kind,
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            node_layer_start=self.node_layer_start,
            node_layer_end=self.node_layer_end,
            total_layers=self.total_layers,
            layout_version=self.layout_version or None,
            mamba_draft_tail_tag=getattr(self, "mamba_draft_tail_tag", ""),
            key_protocol=self.key_protocol,
        )

    def _query_statuses(self, keys):
        client = self.mooncake_store_client
        query = getattr(client, "batch_exists_bounded", None)
        return query(keys) if query is not None else client.batch_exists_impl(keys)

    def _longest_kv_prefix(self, exists: List[int], n_blocks: int) -> int:
        matched = 0
        for i in range(n_blocks):
            if exists[i] == 1:
                matched += 1
            else:
                break
        return matched

    def _joint_match_length(self, block_hashes: StoreHashes) -> Tuple[int, int, int]:
        """Return (joint_matched, kv_matched, swa_hit_blocks).

        Semantics
        ---------
        * ``kv_matched``   = longest KV prefix from head (0..N).
        * ``joint_matched`` = **largest** ``L`` in ``[1, kv_matched]`` such that
          ``SWA(hash[L-1])`` exists in the store. 0 when no such L. SWA
          snapshots accumulate historically (a store may hold SWA at multiple
          prefix boundaries laid down by different past writers), so joint
          hit is NOT tied to the tail — we scan the SWA existence window from
          right to left within ``kv_matched`` and stop on the first hit.
        * ``swa_hit_blocks`` mirrors ``joint_matched``: SWA is only usable when
          the full-KV prefix up to it is present.

        Query cost
        ----------
        One RPC ``batch_exists_impl(kv_keys + swa_keys)`` — ``2N`` keys total.

        Example
        -------
        kv_exists  = [1,1,1,1,1]  → kv_matched = 5
        swa_exists = [0,0,1,0,0]  → largest L in [1..5] with swa[L-1]=1 is L=3
        → joint_matched = 3
        """
        n_blocks = len(block_hashes)
        if n_blocks == 0:
            return 0, 0, 0
        kv_keys = [self._build_pool_key(h, PoolKind.KV) for h in block_hashes]
        if not self._swa_enabled:
            kv_matched = self.mooncake_store_client.batch_exists(kv_keys)
            return kv_matched, kv_matched, 0

        swa_keys = [self._build_pool_key(h, PoolKind.SWA) for h in block_hashes]
        flexkv_logger.debug(f"[MooncakeStoreCacheEngine] _joint_match_length kv_keys: {kv_keys}")
        flexkv_logger.debug(f"[MooncakeStoreCacheEngine] _joint_match_length swa_keys: {swa_keys}")
        raw = self._query_statuses(kv_keys + swa_keys)
        if raw is None:
            return 0, 0, 0
        flexkv_logger.debug(f"[MooncakeStoreCacheEngine] _joint_match_length raw: {raw}")
        kv_exists = raw[:n_blocks]
        swa_exists = raw[n_blocks:]
        kv_matched = self._longest_kv_prefix(kv_exists, n_blocks)
        if kv_matched == 0:
            return 0, 0, 0

        # Right-to-left scan for the largest L; short-circuits on the common
        # case (SWA appended near the tail of the KV prefix).
        joint_matched = 0
        for L in range(kv_matched, 0, -1):
            if swa_exists[L - 1] == 1:
                joint_matched = L
                break
        return joint_matched, kv_matched, joint_matched

    def _mamba_match_length(self, block_hashes: StoreHashes) -> Tuple[int, int]:
        """Return Full prefix length and its deepest complete checkpoint.

        A checkpoint is keyed by the same prefix hash as Full, in an independent
        namespace. Never clamp a deeper checkpoint to a shorter Full prefix.
        Existence is advisory: a concurrent remote eviction still has to be
        handled by the transfer completion's per-key success results.
        """
        n = len(block_hashes)
        if not n:
            return 0, 0
        kv_keys = [self._build_pool_key(h, PoolKind.KV) for h in block_hashes]
        state_keys = [self._build_pool_key(h, PoolKind.MAMBA) for h in block_hashes]
        exists = self._query_statuses(kv_keys + state_keys)
        if exists is None:
            return 0, 0
        if len(exists) != 2 * n:
            raise ValueError("Mooncake returned incomplete Mamba existence results")
        full_hit = self._longest_kv_prefix(exists, n)
        state_hit = next((end for end in range(full_hit, 0, -1)
                          if exists[n + end - 1] == 1), 0)
        return full_hit, state_hit

    def mamba_tail_key_exists(self, tail_hash: str) -> bool:
        if not self.mamba_enabled:
            return False
        key = self._build_pool_key(tail_hash, PoolKind.MAMBA)
        return self.mooncake_store_client.batch_exists([key]) > 0

    def swa_tail_key_exists(self, tail_hash: str) -> Optional[bool]:
        if not self._swa_enabled:
            return False
        key = self._build_pool_key(tail_hash, PoolKind.SWA)
        result = self._query_statuses([key])
        return bool(result[0]) if result and result[0] in (0, 1) else None

    def match_swa_from_result(self, match_result, sequence_meta, upper_bound_blocks: int,
                              lock_for_load: bool = False):
        """Mooncake REMOTE tier: SWA is keyed by tail hash, not a mounted slot."""
        # lock_for_load is unused: Mooncake SWA is hash-keyed, so no slot lock is needed.
        swa_hit = int(getattr(match_result, "swa_hit_blocks", 0) or 0) if match_result else 0
        if swa_hit <= 0 or upper_bound_blocks <= 0:
            return 0, -1, None
        swa_hit = min(swa_hit, int(upper_bound_blocks))
        return swa_hit, 0, None

    def match_swa_locked(self, sequence_meta, upper_bound_blocks: int):
        return self.match_swa_from_result(None, sequence_meta, upper_bound_blocks, True)

    def match_swa(self, sequence_meta, upper_bound_blocks: int, lock_for_load: bool = False):
        hit, slot, _ = self.match_swa_locked(sequence_meta, upper_bound_blocks)
        return hit, slot

    def swa_alloc_slot(self) -> int:
        return -1

    def set_swa(self, node, slot: int) -> None:
        pass

    def _drain_swa_slots(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Public interface (matches CacheEngineAccel)
    # ------------------------------------------------------------------

    def match(self, sequence_meta: SequenceMeta) -> MatchResultAccel:
        """KV longest prefix + optional SWA tail joint hit (single RPC)."""
        kind = PoolKind.KV
        if self.mamba_enabled:
            kind = PoolKind.MAMBA
        elif self._swa_enabled:
            kind = PoolKind.SWA
        block_hashes = store_sequence_hashes(sequence_meta, self.key_protocol, kind)
        n_blocks = sequence_meta.num_blocks
        if n_blocks == 0:
            return MatchResultAccel(
                num_matched_blocks=0,
                kv_matched_blocks=0,
                swa_hit_blocks=0,
                last_node=None,
                last_node_matched_length=0,
                physical_blocks=np.arange(0, dtype=np.int64),
                matched_pos=self.MATCHED_POS,
            )

        if self.mamba_enabled:
            full_hit, state_hit = self._mamba_match_length(block_hashes)
            # Like the local radix engine, report Full coverage independently.
            # Mamba-aware planners use only the exact mamba_hit_blocks boundary;
            # Full-only writers can still deduplicate blocks without a state.
            return MatchResultAccel(
                num_matched_blocks=full_hit, kv_matched_blocks=full_hit,
                mamba_hit_blocks=state_hit, last_mamba_node=None,
                last_node=None, last_node_matched_length=full_hit,
                physical_blocks=np.arange(full_hit, dtype=np.int64),
                matched_pos=self.MATCHED_POS,
            )
        joint_matched, kv_matched, swa_hit = self._joint_match_length(block_hashes)

        return MatchResultAccel(
            num_matched_blocks=joint_matched,
            kv_matched_blocks=kv_matched,
            swa_hit_blocks=swa_hit,
            last_node=None,
            last_node_matched_length=joint_matched,
            physical_blocks=np.arange(joint_matched, dtype=np.int64),
            matched_pos=self.MATCHED_POS,
        )

    def insert(
        self,
        sequence_meta: SequenceMeta,
        physical_block_ids,
        num_insert_blocks: int = -1,
        match_result: Optional[MatchResultAccel] = None,
    ) -> _MooncakeStoreDummyNode:
        """No-op. Writes to mooncake-store are performed by the transfer worker."""
        return _MooncakeStoreDummyNode()

    def reset(self) -> None:
        """No-op. The store manages its own state."""
        pass

    def start(self) -> None:
        """Start the cache engine."""
        pass

    def stop(self) -> None:
        """Stop the cache engine."""
        pass

    def lock_node(self, node: Any) -> None:
        pass

    def unlock(self, node: Any) -> None:
        pass

    def insert_and_publish(self, node: Any) -> bool:
        return True

    # TAKE is skipped as the real index is managed by Mooncake-store itself
    def take(
        self,
        num_required_blocks: int,
        protected_node: Optional[Any] = None,
        strict: bool = True,
    ) -> np.ndarray:
        return np.zeros(num_required_blocks, dtype=np.int64)

    def recycle(self, block_ids: np.ndarray) -> None:
        pass
