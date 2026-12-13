"""Zero-patch pluggable ``HiCacheStorage`` adapter for stock ``sglang==0.5.3.post1`` (`C-07`).

Integrates SGLang's host memory pool (L2) with KacheDB's cross-process shared-memory
arena (L3-hot) and Tier 3 NVMe block store (L3-warm) using ``SglangOpaqueKeyV1``
(``key_version = 2``, domain ``KVS2``) and the stock generic ``HiCacheStorage``
callbacks routed by ``sglang.srt.mem_cache.storage.backend_factory``.

Core ``kachedb`` stays ``numpy``-only: ``torch`` and ``blake3`` are imported lazily,
and ``sglang`` is inherited dynamically when installed so CPU/macOS dev and CI tests
run without the ``[sglang]`` extra.
"""

from __future__ import annotations

import inspect
import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Any

from kachedb.descriptor import Kvb1Header, KvLayout, KvTensorDType
from kachedb.exceptions import ConnectionError as KacheConnectionError
from kachedb.exceptions import KacheDBError, KvNamespaceChangedError, ResponseError
from kachedb.exceptions import TimeoutError as KacheTimeoutError
from kachedb.kv.arena import ArenaRegistry
from kachedb.kv.client import CommitGroupInput, HelloInfo, KvControlClient, LeasedBlock
from kachedb.kv.keys import GroupBlockKey, SglangOpaqueKey, validate_namespace
from kachedb.kv.transport import DEFAULT_CONNECT_TIMEOUT_MS, DEFAULT_RPC_TIMEOUT_MS

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

logger = logging.getLogger(__name__)

_MAX_BATCH: int = 256
_DEFAULT_PREFETCH_WAIT_MS: int = 25
_ZERO_32: bytes = b"\x00" * 32
_CLEAR_UNSUPPORTED = "KacheDB HiCache storage does not support clearing a namespace"
_SUPPORTED_HOST_LAYOUTS: frozenset[str] = frozenset(
    ("layer_first", "page_first", "page_first_direct")
)

_TORCH_DTYPE_NAME_TO_KV: dict[str, KvTensorDType] = {
    "torch.float32": KvTensorDType.FP32,
    "float32": KvTensorDType.FP32,
    "fp32": KvTensorDType.FP32,
    "torch.float16": KvTensorDType.FP16,
    "float16": KvTensorDType.FP16,
    "fp16": KvTensorDType.FP16,
    "torch.bfloat16": KvTensorDType.BF16,
    "bfloat16": KvTensorDType.BF16,
    "bf16": KvTensorDType.BF16,
    "torch.float8_e4m3fn": KvTensorDType.FP8E4M3,
    "float8_e4m3fn": KvTensorDType.FP8E4M3,
    "fp8e4m3": KvTensorDType.FP8E4M3,
    "torch.float8_e5m2": KvTensorDType.FP8E5M2,
    "float8_e5m2": KvTensorDType.FP8E5M2,
    "fp8e5m2": KvTensorDType.FP8E5M2,
    "torch.int8": KvTensorDType.INT8,
    "int8": KvTensorDType.INT8,
}

try:
    from sglang.srt.mem_cache.hicache_storage import (
        HiCacheStorage as _SglangHiCacheStorageBase,
    )
except ImportError:

    class _FallbackHiCacheStorage(ABC):
        """Fallback matching ``sglang==0.5.3.post1`` ``HiCacheStorage`` ABC."""

        def register_mem_pool_host(self, mem_pool_host: Any) -> None:
            self.mem_pool_host = mem_pool_host

        @abstractmethod
        def get(
            self,
            key: str,
            target_location: Any = None,
            target_sizes: Any = None,
        ) -> Any:
            raise NotImplementedError

        @abstractmethod
        def batch_get(
            self,
            keys: list[str],
            target_locations: Any = None,
            target_sizes: Any = None,
        ) -> list[Any]:
            raise NotImplementedError

        @abstractmethod
        def set(
            self,
            key: str,
            value: Any = None,
            target_location: Any = None,
            target_sizes: Any = None,
        ) -> bool:
            raise NotImplementedError

        @abstractmethod
        def batch_set(
            self,
            keys: list[str],
            values: Any = None,
            target_locations: Any = None,
            target_sizes: Any = None,
        ) -> bool:
            raise NotImplementedError

        @abstractmethod
        def exists(self, key: str) -> bool:
            raise NotImplementedError

        def batch_exists(self, keys: list[str]) -> int:
            for i, key in enumerate(keys):
                if not self.exists(key):
                    return i
            return len(keys)

        def clear(self) -> None:  # noqa: B027
            """Optional cache clear hook matching stock ``HiCacheStorage.clear``."""

        def get_stats(self) -> Any:
            return None

    _SglangHiCacheStorageBase = _FallbackHiCacheStorage


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for SglangHiCacheConnector tensor transfers. "
            "Install it with: pip install 'kachedb[sglang]' or 'kachedb[torch]'"
        ) from exc
    return torch


def _parse_kv_dtype(raw: Any) -> KvTensorDType:
    if isinstance(raw, KvTensorDType):
        return raw
    key = str(raw).strip().lower()
    dtype = _TORCH_DTYPE_NAME_TO_KV.get(key)
    if dtype is None:
        raise ValueError(
            f"Unsupported SGLang KV dtype {raw!r}: supported dtypes are "
            "float32, float16, bfloat16, float8_e4m3fn, float8_e5m2, int8"
        )
    return dtype


def _kv_dtype_to_torch(dtype: KvTensorDType) -> Any:
    torch = _require_torch()
    mapping: dict[KvTensorDType, Any] = {
        KvTensorDType.FP32: torch.float32,
        KvTensorDType.FP16: torch.float16,
        KvTensorDType.BF16: torch.bfloat16,
        KvTensorDType.INT8: torch.int8,
    }
    if hasattr(torch, "float8_e4m3fn"):
        mapping[KvTensorDType.FP8E4M3] = torch.float8_e4m3fn
    if hasattr(torch, "float8_e5m2"):
        mapping[KvTensorDType.FP8E5M2] = torch.float8_e5m2
    resolved = mapping.get(dtype)
    if resolved is None:
        raise ValueError(f"Installed PyTorch build does not support {dtype.name}")
    return resolved


def _parse_exec_config_digest(raw: Any) -> bytes:
    if isinstance(raw, (bytes, bytearray)):
        digest = bytes(raw)
    elif isinstance(raw, str):
        try:
            digest = bytes.fromhex(raw.strip())
        except ValueError as exc:
            raise ValueError("exec_config_digest must be a 64-character hex string") from exc
    else:
        raise ValueError("KacheDB SglangHiCacheConnector requires canonical exec_config_digest")
    if len(digest) != 32:
        raise ValueError(f"exec_config_digest must encode 32 bytes, got {len(digest)}")
    return digest


def _check_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


def _check_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return val


def _stock_scheduler() -> Any:
    # 0.5.3.post1's backend config omits PP and LoRA. The dynamic factory runs
    # synchronously inside Scheduler.__init__, which has the effective launch args.
    frame = inspect.currentframe()
    try:
        while frame is not None:
            if (
                frame.f_globals.get("__name__") == "sglang.srt.managers.scheduler"
                and frame.f_code.co_name == "__init__"
                and "server_args" in frame.f_locals
            ):
                return frame.f_locals["self"]
            frame = frame.f_back
        return None
    finally:
        del frame


@dataclass(frozen=True, slots=True)
class _PageGeometry:
    """Validated per-page KV geometry for ``SglangOpaqueKeyV1`` (`C-01`, `C-07`)."""

    num_layers: int
    num_heads: int
    head_dim: int
    page_size: int
    dtype: KvTensorDType
    host_layout: str
    storage_dtype: Any = None

    @property
    def layer_bytes(self) -> int:
        return Kvb1Header.checked_payload_bytes(
            1,
            self.num_heads,
            self.page_size,
            self.head_dim,
            self.dtype,
        )

    @property
    def page_elements(self) -> int:
        return 2 * self.num_layers * self.page_size * self.num_heads * self.head_dim

    @property
    def page_bytes(self) -> int:
        return self.page_elements * self.dtype.element_size_bytes()


class _CleanupKind(Enum):
    RELEASE_READ = auto()
    ABORT_WRITE = auto()
    CANCEL_OP = auto()


class _SglangLeaseCleanup:
    """Best-effort immediate lease cleanup with background retry on transient socket loss."""

    def __init__(self, client: KvControlClient, namespace: str) -> None:
        self._client = client
        self._namespace = namespace
        self._lock = threading.Lock()
        self._pending: dict[tuple[int, _CleanupKind], set[int]] = {}
        self._retry_thread: threading.Thread | None = None
        self._closing = False

    def release(self, lease_ids: Sequence[int], epoch: int) -> None:
        self._submit(lease_ids, epoch, _CleanupKind.RELEASE_READ)

    def abort(self, lease_ids: Sequence[int], epoch: int) -> None:
        self._submit(lease_ids, epoch, _CleanupKind.ABORT_WRITE)

    def cancel_failed_op(self, op_id: int, epoch: int) -> None:
        if self._client.op_needs_recovery(op_id, epoch):
            self._enqueue((epoch, _CleanupKind.CANCEL_OP), (op_id,))

    def _send(self, ids: Sequence[int], epoch: int, kind: _CleanupKind) -> None:
        if kind is _CleanupKind.RELEASE_READ:
            self._client.release(self._namespace, ids, boot_epoch_id=epoch)
        elif kind is _CleanupKind.ABORT_WRITE:
            self._client.abort(self._namespace, ids, quiesced=True, boot_epoch_id=epoch)
        else:
            self._client.release_op(ids[0], quiesced=True, max_wait_ms=50, boot_epoch_id=epoch)

    def _submit(self, ids: Sequence[int], epoch: int, kind: _CleanupKind) -> None:
        if not ids:
            return
        for start in range(0, len(ids), _MAX_BATCH):
            batch = ids[start : start + _MAX_BATCH]
            try:
                if self._client.state.negotiated_boot_epoch_id:
                    self._send(batch, epoch, kind)
                    continue
            except (KacheDBError, OSError):
                logger.debug("Deferred SGLang KV lease cleanup for %s", self._client.session_id)
            self._enqueue((epoch, kind), batch)

    def _enqueue(self, key: tuple[int, _CleanupKind], ids: Sequence[int]) -> None:
        with self._lock:
            self._pending.setdefault(key, set()).update(ids)
            if self._retry_thread is None:
                self._retry_thread = threading.Thread(
                    target=self._retry,
                    name="kachedb-sglang-lease-cleanup",
                    daemon=True,
                )
                self._retry_thread.start()

    def _discard(self, key: tuple[int, _CleanupKind], ids: Sequence[int]) -> None:
        with self._lock:
            pending = self._pending.get(key)
            if pending is None:
                return
            pending.difference_update(ids)
            if not pending:
                del self._pending[key]

    def _retry(self) -> None:
        delay = 0.05
        while True:
            time.sleep(delay)
            with self._lock:
                work = [(key, tuple(ids)) for key, ids in self._pending.items()]
            for key, ids in work:
                epoch, kind = key
                try:
                    hello = self._client.hello()
                    if not hello.boot_epoch_id:
                        continue
                    if hello.boot_epoch_id != epoch:
                        self._discard(key, ids)
                        continue
                except (KacheDBError, OSError):
                    continue
                batch_size = 1 if kind is _CleanupKind.CANCEL_OP else _MAX_BATCH
                for start in range(0, len(ids), batch_size):
                    batch = ids[start : start + batch_size]
                    try:
                        self._send(batch, epoch, kind)
                    except (KacheDBError, OSError):
                        continue
                    self._discard(key, batch)
            with self._lock:
                if not self._pending:
                    self._retry_thread = None
                    closing = self._closing
                    break
            delay = min(delay * 2.0, 1.0)
        if closing:
            self._client.close()

    def close(self) -> None:
        with self._lock:
            if self._closing:
                return
            self._closing = True
            if self._retry_thread is not None:
                return
        self._client.close()


class SglangHiCacheConnector(_SglangHiCacheStorageBase):  # type: ignore[misc]
    """Pluggable ``HiCacheStorage`` adapter for stock ``sglang==0.5.3.post1`` (`C-07`).

    Instantiated dynamically by SGLang's ``StorageBackendFactory`` via::

        --hicache-storage-backend dynamic
        --hicache-storage-backend-extra-config '{
            "backend_name": "kachedb",
            "module_path": "kachedb.sglang.hicache",
            "class_name": "SglangHiCacheConnector",
            "socket_path": "/var/run/kachedb/kachedb-kv.sock",
            "namespace": "default",
            "weights_revision": "<model-sha>",
            "exec_config_digest": "<64-hex-chars>"
        }'

    Thread safety
    -------------
    Stock SGLang's ``HiCacheController`` invokes ``batch_exists`` (prefetch thread),
    ``batch_get`` (prefetch I/O aux thread), and ``batch_set`` (backup thread)
    concurrently on one backend instance. This connector uses a pooled
    :class:`~kachedb.kv.client.KvControlClient`, ref-counted :class:`ArenaRegistry`
    views, and lock-synchronized epoch rollovers so all three callbacks execute
    safely in parallel.
    """

    def __init__(
        self,
        storage_config: Any,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        raw_extra: dict[str, Any] = {}
        if isinstance(extra_kwargs, dict):
            raw_extra.update(extra_kwargs)
        cfg_extra = getattr(storage_config, "extra_config", None)
        if isinstance(cfg_extra, dict):
            raw_extra.update(cfg_extra)

        if bool(getattr(storage_config, "is_mla_model", False)):
            raise ValueError(
                "KacheDB SglangHiCacheConnector v1 does not support MLA models "
                "(is_mla_model=True); MHA/GQA K+V layouts are required for KVB1 framing."
            )

        self._namespace = str(raw_extra.get("namespace", "default"))
        validate_namespace(self._namespace)

        self._socket_path = str(raw_extra.get("socket_path", "/var/run/kachedb/kachedb-kv.sock"))

        model_name = getattr(storage_config, "model_name", None) or raw_extra.get("model_id")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(
                "KacheDB SglangHiCacheConnector requires storage_config.model_name "
                "or extra_config['model_id']"
            )
        self._model_id = model_name.strip()

        weights_revision = raw_extra.get("weights_revision")
        if not isinstance(weights_revision, str) or not weights_revision.strip():
            raise ValueError(
                "KacheDB SglangHiCacheConnector requires non-empty extra_config['weights_revision']"
            )
        self._weights_revision = weights_revision.strip()

        self._exec_config_digest = _parse_exec_config_digest(raw_extra.get("exec_config_digest"))
        self._adapter_id = str(raw_extra.get("adapter_id", ""))
        self._adapter_revision = str(raw_extra.get("adapter_revision", ""))

        self._tp_rank = _check_nonneg_int(getattr(storage_config, "tp_rank", 0), "tp_rank")
        self._tp_world_size = _check_positive_int(getattr(storage_config, "tp_size", 1), "tp_size")
        if self._tp_rank >= self._tp_world_size:
            raise ValueError(f"tp_rank ({self._tp_rank}) must be < tp_size ({self._tp_world_size})")

        scheduler = _stock_scheduler()
        if scheduler is not None:
            pp_rank, pp_size = scheduler.pp_rank, scheduler.pp_size
            if scheduler.server_args.enable_lora:
                raise ValueError("SGLang HiCache storage requires LoRA to be disabled")
            if raw_extra.get("pp_rank", pp_rank) != pp_rank or (
                raw_extra.get("pp_world_size", pp_size) != pp_size
            ):
                raise ValueError("Configured PP rank or size disagrees with the SGLang scheduler")
        else:
            pp_rank = raw_extra.get("pp_rank", 0)
            pp_size = raw_extra.get("pp_world_size", 1)
        self._pp_rank = _check_nonneg_int(pp_rank, "pp_rank")
        self._pp_world_size = _check_positive_int(pp_size, "pp_world_size")
        if self._pp_rank >= self._pp_world_size:
            raise ValueError(
                f"pp_rank ({self._pp_rank}) must be < pp_world_size ({self._pp_world_size})"
            )

        prefetch_wait_ms = _check_nonneg_int(
            raw_extra.get("prefetch_wait_ms", _DEFAULT_PREFETCH_WAIT_MS), "prefetch_wait_ms"
        )
        self._prefetch_wait_s = prefetch_wait_ms / 1000.0

        poll_ms = raw_extra.get("prefetch_poll_interval_ms", 2.0)
        if (
            isinstance(poll_ms, bool)
            or not isinstance(poll_ms, (int, float))
            or not math.isfinite(poll_ms)
            or poll_ms <= 0
        ):
            raise ValueError(f"prefetch_poll_interval_ms must be > 0, got {poll_ms!r}")
        self._prefetch_poll_s = float(poll_ms) / 1000.0

        max_connections = _check_positive_int(
            raw_extra.get("max_connections", 8), "max_connections"
        )
        connect_timeout_ms = _check_positive_int(
            raw_extra.get("connect_timeout_ms", DEFAULT_CONNECT_TIMEOUT_MS),
            "connect_timeout_ms",
        )
        rpc_timeout_ms = _check_positive_int(
            raw_extra.get("rpc_timeout_ms", DEFAULT_RPC_TIMEOUT_MS),
            "rpc_timeout_ms",
        )
        session_id = raw_extra.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            raise ValueError("session_id must be a string when provided")

        default_layout = (
            "page_first"
            if bool(getattr(storage_config, "is_page_first_layout", False))
            else "layer_first"
        )
        host_layout = str(raw_extra.get("host_layout", default_layout))
        if host_layout not in _SUPPORTED_HOST_LAYOUTS:
            raise ValueError(
                f"Unsupported host_layout {host_layout!r}; "
                f"expected one of {sorted(_SUPPORTED_HOST_LAYOUTS)}"
            )
        self._host_layout = host_layout
        self._explicit_host_layout = "host_layout" in raw_extra

        self.storage_config = storage_config
        self.mem_pool_host: Any = None
        self._geometry: _PageGeometry | None = self._geometry_from_extra(raw_extra, host_layout)

        injected_client = raw_extra.get("client")
        if injected_client is not None:
            if not isinstance(injected_client, KvControlClient):
                raise TypeError("client must be a KvControlClient instance")
            self._client = injected_client
        else:
            self._client = KvControlClient(
                self._socket_path,
                namespace=self._namespace,
                session_id=session_id,
                max_connections=max_connections,
                connect_timeout_ms=connect_timeout_ms,
                rpc_timeout_ms=rpc_timeout_ms,
            )

        injected_arenas = raw_extra.get("arenas")
        if injected_arenas is not None:
            if not isinstance(injected_arenas, ArenaRegistry):
                raise TypeError("arenas must be an ArenaRegistry instance")
            self._arenas = injected_arenas
        else:
            self._arenas = ArenaRegistry(hook=None)

        self._cleanup = _SglangLeaseCleanup(self._client, self._namespace)
        self._epoch_lock = threading.Lock()
        self._boot_epoch_id: int = 0
        self._kv_mode: str = "disabled"
        self._lifecycle = threading.Condition()
        self._active_callbacks = 0
        self._closing = False
        self._closed = False

        self._metrics_lock = threading.Lock()
        self._kv_client_prefetch_timely_hits = 0
        self._kv_client_prefetch_timeouts = 0
        self._batch_exists_calls = 0
        self._batch_get_calls = 0
        self._batch_set_calls = 0
        self._pages_loaded = 0
        self._pages_missed = 0
        self._pages_stored = 0
        self._write_aborts = 0
        self._read_lease_releases = 0
        if scheduler is not None:
            # The pinned scheduler registers handlers after constructing HiCache. Its
            # default clear handler reports success even when the storage backend fails.
            scheduler.clear_hicache_storage_wrapped = self._reject_storage_clear

    @staticmethod
    def _geometry_from_extra(
        raw_extra: dict[str, Any],
        host_layout: str,
    ) -> _PageGeometry | None:
        geom_keys = ("num_layers", "num_heads", "head_dim", "page_size", "dtype")
        present = [k for k in geom_keys if raw_extra.get(k) is not None]
        if not present:
            return None
        if len(present) != len(geom_keys):
            missing = [k for k in geom_keys if k not in present]
            raise ValueError(f"Incomplete standalone geometry in extra_config; missing {missing}")
        geom = _PageGeometry(
            num_layers=_check_positive_int(raw_extra["num_layers"], "num_layers"),
            num_heads=_check_positive_int(raw_extra["num_heads"], "num_heads"),
            head_dim=_check_positive_int(raw_extra["head_dim"], "head_dim"),
            page_size=_check_positive_int(raw_extra["page_size"], "page_size"),
            dtype=_parse_kv_dtype(raw_extra["dtype"]),
            host_layout=host_layout,
        )
        # Validate per-layer byte math eagerly.
        _ = geom.layer_bytes
        return geom

    # ─── SGLang Host Pool Registration ───────────────────────────────────────

    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        """Bind SGLang's L2 ``HostKVCache`` pool and validate page geometry."""
        layout = str(getattr(mem_pool_host, "layout", self._host_layout))
        if layout not in _SUPPORTED_HOST_LAYOUTS:
            raise ValueError(
                f"Unsupported SGLang HostKVCache layout {layout!r}; "
                f"expected one of {sorted(_SUPPORTED_HOST_LAYOUTS)}"
            )
        storage_dtype = mem_pool_host.dtype
        device_pool = getattr(mem_pool_host, "device_pool", None)
        dtype = _parse_kv_dtype(getattr(device_pool, "dtype", storage_dtype))
        torch = _require_torch()
        if storage_dtype != _kv_dtype_to_torch(dtype) and not (
            dtype in (KvTensorDType.FP8E4M3, KvTensorDType.FP8E5M2) and storage_dtype == torch.uint8
        ):
            raise ValueError(f"Unsupported SGLang storage dtype {storage_dtype} for {dtype.name}")
        geom = _PageGeometry(
            num_layers=_check_positive_int(mem_pool_host.layer_num, "mem_pool_host.layer_num"),
            num_heads=_check_positive_int(mem_pool_host.head_num, "mem_pool_host.head_num"),
            head_dim=_check_positive_int(mem_pool_host.head_dim, "mem_pool_host.head_dim"),
            page_size=_check_positive_int(mem_pool_host.page_size, "mem_pool_host.page_size"),
            dtype=dtype,
            host_layout=layout,
            storage_dtype=storage_dtype,
        )
        _ = geom.layer_bytes
        if self._geometry is not None:
            same_core = (
                self._geometry.num_layers == geom.num_layers
                and self._geometry.num_heads == geom.num_heads
                and self._geometry.head_dim == geom.head_dim
                and self._geometry.page_size == geom.page_size
                and self._geometry.dtype == geom.dtype
            )
            layout_ok = (not self._explicit_host_layout) or (
                self._geometry.host_layout == geom.host_layout
            )
            if not (same_core and layout_ok):
                raise ValueError(
                    f"Registered mem_pool_host geometry {geom} does not match "
                    f"configured extra_config geometry {self._geometry}"
                )
        self._geometry = geom
        self._host_layout = layout
        self.mem_pool_host = mem_pool_host

    def _require_geometry(self) -> _PageGeometry:
        if self._geometry is None:
            raise RuntimeError(
                "SglangHiCacheConnector geometry is not initialized; "
                "call register_mem_pool_host() or pass num_layers/num_heads/head_dim/"
                "page_size/dtype in extra_config."
            )
        return self._geometry

    # ─── Server Handshake & Epoch Management ─────────────────────────────────

    def _ensure_epoch(
        self,
        *,
        force_refresh: bool = False,
        failed_epoch: int | None = None,
        deadline: float | None = None,
    ) -> int:
        if deadline is None:
            self._epoch_lock.acquire()
        elif not self._epoch_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return 0
        try:
            if deadline is not None and time.monotonic() >= deadline:
                return 0
            if self._closed:
                return 0
            if (
                not force_refresh
                and self._boot_epoch_id != 0
                and self._kv_mode != "disabled"
                and self._arenas.get_epoch(self._boot_epoch_id) is not None
            ):
                return self._boot_epoch_id
            if (
                force_refresh
                and failed_epoch is not None
                and self._boot_epoch_id != failed_epoch
                and self._boot_epoch_id != 0
                and self._kv_mode != "disabled"
            ):
                return self._boot_epoch_id

            try:
                hello: HelloInfo = self._client.hello(namespace=self._namespace, deadline=deadline)
            except KacheTimeoutError:
                if deadline is not None:
                    return 0
                self._boot_epoch_id = 0
                self._kv_mode = "disabled"
                return 0
            except (KacheDBError, OSError):
                logger.debug("SGLang KVHELLO handshake failed", exc_info=True)
                self._boot_epoch_id = 0
                self._kv_mode = "disabled"
                return 0

            self._kv_mode = hello.kv_mode
            if hello.kv_mode == "disabled" or hello.boot_epoch_id == 0:
                self._boot_epoch_id = 0
                return 0

            try:
                self._arenas.sync_epoch(hello)
            except Exception:
                logger.debug("SGLang failed to map KacheDB arenas", exc_info=True)
                self._boot_epoch_id = 0
                self._kv_mode = "disabled"
                return 0

            self._boot_epoch_id = hello.boot_epoch_id
            return self._boot_epoch_id
        finally:
            self._epoch_lock.release()

    def _make_opaque_key(self, page_hash: str, geom: _PageGeometry) -> SglangOpaqueKey:
        return SglangOpaqueKey(
            namespace=self._namespace,
            model_id=self._model_id,
            weights_revision=self._weights_revision,
            adapter_id=self._adapter_id,
            adapter_revision=self._adapter_revision,
            exec_config_digest=self._exec_config_digest,
            dtype=geom.dtype,
            kv_layout=KvLayout.SGLANG_HICACHE,
            num_layers=geom.num_layers,
            num_heads=geom.num_heads,
            head_dim=geom.head_dim,
            page_size=geom.page_size,
            tp_rank=self._tp_rank,
            tp_world_size=self._tp_world_size,
            pp_rank=self._pp_rank,
            pp_world_size=self._pp_world_size,
            sglang_page_hash=page_hash,
        )

    # ─── Advisory Existence & NVMe Promotion (`KVSTATUS` / `KVPREFETCH`) ─────

    def exists(self, key: str) -> bool:
        """Advisory single-page existence check (acquires zero physical leases)."""
        return self.batch_exists([key]) == 1

    def batch_exists(self, keys: list[str]) -> int:
        """Return contiguous ``RAM``-ready prefix count (acquires ZERO physical leases).

        Queries ``KVSTATUS``, dispatches ``KVPREFETCH`` for contiguous ``NVME`` pages
        before the first ``MISS``, and polls ``KVSTATUS`` within ``prefetch_wait_ms``.
        """
        with self._callback() as active:
            return self._batch_exists(keys) if active else 0

    def _batch_exists(self, keys: list[str]) -> int:
        with self._metrics_lock:
            self._batch_exists_calls += 1

        if not keys:
            return 0
        # Zero disables promotion polling while preserving the initial RAM probe.
        probe_budget_s = self._prefetch_wait_s or _DEFAULT_PREFETCH_WAIT_MS / 1000.0
        deadline = time.monotonic() + probe_budget_s
        geom = self._require_geometry()
        epoch = self._ensure_epoch(deadline=deadline)
        if epoch == 0:
            return 0

        # Derive contiguous prefix of valid opaque keys (stop on any invalid key).
        digests: list[bytes] = []
        for raw_key in keys:
            if time.monotonic() >= deadline:
                return self._prefetch_timeout(0)
            if not isinstance(raw_key, str) or not raw_key:
                break
            digests.append(self._make_opaque_key(raw_key, geom).digest())
        if not digests:
            return 0

        total_ready = 0

        for start in range(0, len(digests), _MAX_BATCH):
            chunk = digests[start : start + _MAX_BATCH]
            chunk_ready = self._batch_exists_chunk(chunk, deadline, epoch)
            total_ready += chunk_ready
            if chunk_ready < len(chunk):
                break
        return total_ready

    def _prefetch_timeout(self, ready: int) -> int:
        with self._metrics_lock:
            self._kv_client_prefetch_timeouts += 1
        return ready

    def _batch_exists_chunk(
        self,
        chunk: list[bytes],
        deadline: float,
        epoch: int,
    ) -> int:
        hinted: set[bytes] = set()
        waited_for_promotion = False
        promotable_end = len(chunk)
        ram_prefix = 0

        while time.monotonic() < deadline:
            try:
                statuses = self._client.status(
                    self._namespace, chunk[:promotable_end], deadline=deadline
                )
            except KacheTimeoutError:
                return self._prefetch_timeout(ram_prefix)
            except (KacheDBError, OSError):
                logger.debug("SGLang KVSTATUS probe failed", exc_info=True)
                self._ensure_epoch(force_refresh=True, failed_epoch=epoch, deadline=deadline)
                return 0
            if time.monotonic() >= deadline:
                return self._prefetch_timeout(ram_prefix)

            ram_prefix = next(
                (idx for idx, st in enumerate(statuses) if st != "RAM"),
                len(statuses),
            )
            miss_idx = next(
                (idx for idx, st in enumerate(statuses) if st == "MISS"),
                len(statuses),
            )
            promotable_end = miss_idx

            if ram_prefix >= promotable_end:
                if waited_for_promotion and ram_prefix > 0:
                    with self._metrics_lock:
                        self._kv_client_prefetch_timely_hits += 1
                return ram_prefix

            # Contiguous prefix still has NVME or PROMOTING blocks in [ram_prefix : promotable_end].
            cold_new = [
                chunk[i]
                for i in range(ram_prefix, promotable_end)
                if statuses[i] == "NVME" and chunk[i] not in hinted
            ]
            has_promoting = any(
                statuses[i] == "PROMOTING" for i in range(ram_prefix, promotable_end)
            )
            if cold_new:
                try:
                    pf = self._client.prefetch(self._namespace, cold_new, deadline=deadline)
                    hinted.update(cold_new)
                except KacheTimeoutError:
                    return self._prefetch_timeout(ram_prefix)
                except (KacheDBError, OSError):
                    logger.debug("SGLang KVPREFETCH hint failed", exc_info=True)
                    self._ensure_epoch(force_refresh=True, failed_epoch=epoch, deadline=deadline)
                    return ram_prefix
                if pf.queued == 0 and pf.already_ram == 0 and pf.deduped == 0 and not has_promoting:
                    # Server rejected promotion or entries were evicted before prefetch.
                    with self._metrics_lock:
                        self._kv_client_prefetch_timeouts += 1
                    return ram_prefix

            now = time.monotonic()
            if now >= deadline:
                return self._prefetch_timeout(ram_prefix)
            if not self._prefetch_wait_s:
                return ram_prefix

            waited_for_promotion = True
            sleep_s = min(self._prefetch_poll_s, max(0.0, deadline - now))
            if sleep_s > 0.0:
                time.sleep(sleep_s)
        return self._prefetch_timeout(ram_prefix)

    # ─── Lease-Scoped Reads (`KVLEASE` -> SHM Copy -> Immediate `KVRELEASE`) ─

    def get(
        self,
        key: str,
        target_location: Any = None,
        target_sizes: Any = None,
        *,
        target_size: Any = None,
    ) -> Any:
        """Fetch a single cached page into ``target_location``, or return ``None``."""
        effective_size = target_size if target_size is not None else target_sizes
        locs = [target_location] if target_location is not None else None
        sizes = [effective_size] if effective_size is not None else None
        return self.batch_get([key], target_locations=locs, target_sizes=sizes)[0]

    def batch_get(
        self,
        keys: list[str],
        target_locations: Any = None,
        target_sizes: Any = None,
    ) -> list[Any]:
        """Lease contiguous RAM pages (`key_version=2`), copy into targets, release immediately.

        Any page evicted between ``batch_exists`` and ``batch_get`` (and any tail
        beyond the first missing page) returns ``None`` in the corresponding slot.
        """
        with self._callback() as active:
            if not active:
                return [None] * len(keys)
            return self._batch_get(keys, target_locations, target_sizes)

    def _batch_get(self, keys: list[str], target_locations: Any, target_sizes: Any) -> list[Any]:
        with self._metrics_lock:
            self._batch_get_calls += 1

        n = len(keys)
        if n == 0:
            return []
        if target_locations is not None and len(target_locations) != n:
            raise ValueError(
                f"target_locations length ({len(target_locations)}) != keys length ({n})"
            )
        if target_sizes is not None and len(target_sizes) != n:
            raise ValueError(f"target_sizes length ({len(target_sizes)}) != keys length ({n})")

        geom = self._require_geometry()
        results: list[Any] = [None] * n

        epoch = self._ensure_epoch()
        if epoch == 0:
            with self._metrics_lock:
                self._pages_missed += n
            return results

        # Stop before any invalid key while preserving full output list length.
        valid_digests: list[bytes] = []
        for raw_key in keys:
            if not isinstance(raw_key, str) or not raw_key:
                break
            valid_digests.append(self._make_opaque_key(raw_key, geom).digest())

        loaded = 0
        for start in range(0, len(valid_digests), _MAX_BATCH):
            chunk_digests = valid_digests[start : start + _MAX_BATCH]
            chunk_loaded = self._batch_get_chunk(
                chunk_digests=chunk_digests,
                global_offset=start,
                target_locations=target_locations,
                target_sizes=target_sizes,
                results=results,
                geom=geom,
                epoch=epoch,
            )
            loaded += chunk_loaded
            if chunk_loaded < len(chunk_digests):
                break

        with self._metrics_lock:
            self._pages_loaded += loaded
            self._pages_missed += n - loaded
        return results

    def _batch_get_chunk(
        self,
        *,
        chunk_digests: list[bytes],
        global_offset: int,
        target_locations: Any,
        target_sizes: Any,
        results: list[Any],
        geom: _PageGeometry,
        epoch: int,
    ) -> int:
        op_id = self._client.reserve_op_id()
        try:
            reply = self._client.lease(
                self._namespace,
                2,
                _ZERO_32,
                0,
                chunk_digests,
                client_op_id=op_id,
                boot_epoch_id=epoch,
            )
        except (KacheDBError, OSError) as exc:
            logger.debug("SGLang KVLEASE(v2) failed", exc_info=True)
            self._cleanup.cancel_failed_op(op_id, epoch)
            if isinstance(exc, (KacheConnectionError, KacheTimeoutError, OSError)) or (
                isinstance(exc, ResponseError) and "kv_disabled" in str(exc).lower()
            ):
                self._ensure_epoch(force_refresh=True, failed_epoch=epoch)
            return 0

        unreleased: dict[int, list[int]] = {
            block.logical_idx: [g.read_lease_id for g in block.groups] for block in reply.blocks
        }
        copied_count = 0

        try:
            for expected_idx, block in enumerate(reply.blocks):
                if block.logical_idx != expected_idx:
                    logger.warning(
                        "Unexpected KVLEASE logical_idx %d (expected %d)",
                        block.logical_idx,
                        expected_idx,
                    )
                    break

                global_idx = global_offset + expected_idx
                target = target_locations[global_idx] if target_locations is not None else None
                expected_size = target_sizes[global_idx] if target_sizes is not None else None

                try:
                    restored = self._copy_leased_block(
                        block=block,
                        logical_digest=chunk_digests[expected_idx],
                        target=target,
                        expected_size=expected_size,
                        geom=geom,
                        epoch=epoch,
                    )
                except (MemoryError, RuntimeError, ValueError):
                    logger.warning("Could not restore SGLang KV page", exc_info=True)
                    restored = None

                # Immediately release this page's read leases once SHM copy finishes.
                lease_ids = unreleased.pop(block.logical_idx, [])
                if lease_ids:
                    self._cleanup.release(lease_ids, epoch)
                    with self._metrics_lock:
                        self._read_lease_releases += len(lease_ids)

                if restored is None:
                    break

                results[global_idx] = restored
                copied_count += 1
        finally:
            remaining = [lid for ids in unreleased.values() for lid in ids]
            if remaining:
                self._cleanup.release(remaining, epoch)
                with self._metrics_lock:
                    self._read_lease_releases += len(remaining)

        return copied_count

    def _copy_leased_block(
        self,
        *,
        block: LeasedBlock,
        logical_digest: bytes,
        target: Any,
        expected_size: Any,
        geom: _PageGeometry,
        epoch: int,
    ) -> Any:
        expected_groups = len(block.groups)
        if expected_groups <= 0:
            return None

        if expected_size is not None and (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or expected_size != geom.page_bytes
        ):
            logger.warning(
                "SGLang target_size %r != expected page_bytes %d",
                expected_size,
                geom.page_bytes,
            )
            return None

        ordered_groups = sorted(block.groups, key=lambda g: g.layer_group_id)
        if [g.layer_group_id for g in ordered_groups] != list(range(expected_groups)):
            logger.warning("Leased block layer_group_ids are incomplete or duplicate")
            return None

        torch = _require_torch()
        torch_dtype = geom.storage_dtype or _kv_dtype_to_torch(geom.dtype)

        if target is None:
            dst = torch.empty((geom.page_elements,), dtype=torch_dtype, device="cpu")
        else:
            if (
                not hasattr(target, "dtype")
                or not hasattr(target, "numel")
                or not hasattr(target, "element_size")
            ):
                logger.warning("SGLang target_location is not a PyTorch tensor: %r", type(target))
                return None
            if target.device.type != "cpu":
                logger.warning("SGLang target_location must reside on CPU, got %s", target.device)
                return None
            if target.dtype != torch_dtype:
                logger.warning(
                    "SGLang target_location dtype %s != expected %s", target.dtype, torch_dtype
                )
                return None
            if target.numel() * target.element_size() != geom.page_bytes:
                logger.warning(
                    "SGLang target_location byte size %d != expected %d",
                    target.numel() * target.element_size(),
                    geom.page_bytes,
                )
                return None
            dst = target

        # Verify every group header + CRC32 before writing into `dst` so a corrupt tail
        # group never partially mutates the caller's destination buffer.
        verified_groups: list[tuple[GroupBlockKey, bytes]] = []
        for grp in ordered_groups:
            if grp.boot_epoch_id != epoch:
                return None
            group_key = GroupBlockKey.derive(
                logical_digest,
                layer_group_id=grp.layer_group_id,
                expected_groups=expected_groups,
                num_layers=geom.num_layers,
            )
            try:
                with self._arenas.acquire_slot_view(
                    grp.boot_epoch_id, grp.arena_id, grp.slot_idx
                ) as view:
                    raw_header = bytes(view.header_view)
                    header = Kvb1Header.decode(raw_header)
                    if (
                        header.boot_epoch_id != grp.boot_epoch_id
                        or header.generation != grp.generation
                        or header.crc32 != grp.crc32
                        or header.payload_bytes != grp.payload_bytes
                        or header.key_digest != group_key.group_key_digest
                        or header.kv_layout != KvLayout.SGLANG_HICACHE
                        or header.dtype != geom.dtype
                        or header.expected_groups != expected_groups
                        or header.layer_group_id != group_key.layer_group_id
                        or header.layer_start != group_key.layer_start
                        or header.num_layers_in_group != group_key.num_layers_in_group
                        or header.block_size != geom.page_size
                        or header.num_heads != geom.num_heads
                        or header.head_dim != geom.head_dim
                    ):
                        logger.warning("KVB1 header mismatch on leased SGLang page")
                        return None
                    payload_slice = view.payload_view[: grp.payload_bytes]
                    header.verify_payload_crc(raw_header, payload_slice)

                    # Fast zero-intermediate path for contiguous Mode A (layer_first/direct).
                    if (
                        expected_groups == 1
                        and geom.host_layout in ("layer_first", "page_first_direct")
                        and dst.is_contiguous()
                    ):
                        dst_u8 = dst.detach().reshape(-1).view(torch.uint8)
                        dst_mv = memoryview(dst_u8.numpy())
                        try:
                            dst_mv[: grp.payload_bytes] = payload_slice
                        finally:
                            dst_mv.release()
                        return dst

                    verified_groups.append((group_key, bytes(payload_slice)))
            except Exception:
                logger.warning("Failed reading or verifying leased SHM slot", exc_info=True)
                return None

        self._write_groups_into_tensor(dst, verified_groups, geom, torch_dtype)
        return dst

    @staticmethod
    def _write_groups_into_tensor(
        dst: Any,
        groups: list[tuple[GroupBlockKey, bytes]],
        geom: _PageGeometry,
        torch_dtype: Any,
    ) -> None:
        torch = _require_torch()
        if geom.host_layout == "page_first":
            # SGLang `page_first` flat layout: (2, page_size, num_layers, num_heads, head_dim)
            work = dst if dst.is_contiguous() else dst.contiguous()
            dst_view = work.reshape(
                2, geom.page_size, geom.num_layers, geom.num_heads, geom.head_dim
            )
            for group_key, raw in groups:
                grp_tensor = (
                    torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                    .view(torch_dtype)
                    .reshape(
                        2,
                        group_key.num_layers_in_group,
                        geom.page_size,
                        geom.num_heads,
                        geom.head_dim,
                    )
                )
                l_start = group_key.layer_start
                l_end = l_start + group_key.num_layers_in_group
                dst_view[:, :, l_start:l_end, :, :].copy_(grp_tensor.permute(0, 2, 1, 3, 4))
            if work is not dst:
                dst.copy_(work)
            return

        # `layer_first` and `page_first_direct` both flatten (2, num_layers, page_size, H, D)
        work = dst if dst.is_contiguous() else dst.contiguous()
        dst_view = work.reshape(2, geom.num_layers, geom.page_size, geom.num_heads, geom.head_dim)
        for group_key, raw in groups:
            grp_tensor = (
                torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                .view(torch_dtype)
                .reshape(
                    2,
                    group_key.num_layers_in_group,
                    geom.page_size,
                    geom.num_heads,
                    geom.head_dim,
                )
            )
            l_start = group_key.layer_start
            l_end = l_start + group_key.num_layers_in_group
            dst_view[:, l_start:l_end, :, :, :].copy_(grp_tensor)
        if work is not dst:
            dst.copy_(work)

    # ─── Writes (`KVALLOC` -> SHM Write -> `KVCOMMIT` / `KVABORT`) ───────────

    def set(
        self,
        key: str,
        value: Any = None,
        target_location: Any = None,
        target_sizes: Any = None,
    ) -> bool:
        """Persist a single KV page tensor to KacheDB (`key_version=2`)."""
        if value is None:
            return False
        sizes = [target_sizes] if target_sizes is not None else None
        locs = [target_location] if target_location is not None else None
        return self.batch_set([key], [value], target_locations=locs, target_sizes=sizes)

    def batch_set(
        self,
        keys: list[str],
        values: Any = None,
        target_locations: Any = None,
        target_sizes: Any = None,
    ) -> bool:
        """Store a batch of SGLang KV pages into KacheDB shared memory (`C-07`).

        Each page commits atomically. Returns ``True`` when all pages commit in one server epoch.
        """
        with self._callback() as active:
            if not active:
                return not keys
            return self._batch_set(keys, values, target_sizes)

    def _batch_set(self, keys: list[str], values: Any, target_sizes: Any) -> bool:
        with self._metrics_lock:
            self._batch_set_calls += 1

        if not keys:
            return True
        if values is None:
            return False
        if len(values) != len(keys):
            raise ValueError(f"values length ({len(values)}) != keys length ({len(keys)})")
        if target_sizes is not None and len(target_sizes) != len(keys):
            raise ValueError(
                f"target_sizes length ({len(target_sizes)}) != keys length ({len(keys)})"
            )

        geom = self._require_geometry()
        epoch = self._ensure_epoch()
        if epoch == 0:
            return False

        plan = self._plan_groups(epoch, geom)
        if plan is None:
            return False
        size_class, expected_groups = plan

        for idx, (raw_key, value) in enumerate(zip(keys, values, strict=True)):
            expected_size = target_sizes[idx] if target_sizes is not None else None
            stored, new_epoch = self._store_page(
                raw_key=raw_key,
                value=value,
                expected_size=expected_size,
                geom=geom,
                epoch=epoch,
                size_class=size_class,
                expected_groups=expected_groups,
            )
            if not stored and new_epoch not in (0, epoch):
                # A restart invalidates the pages already committed by this batch.
                if idx:
                    return False
                epoch = new_epoch
                plan = self._plan_groups(epoch, geom)
                if plan is None:
                    return False
                size_class, expected_groups = plan
                stored, _ = self._store_page(
                    raw_key=raw_key,
                    value=value,
                    expected_size=expected_size,
                    geom=geom,
                    epoch=epoch,
                    size_class=size_class,
                    expected_groups=expected_groups,
                )
            if not stored:
                return False
            with self._metrics_lock:
                self._pages_stored += 1
        return True

    def _plan_groups(self, epoch: int, geom: _PageGeometry) -> tuple[int, int] | None:
        active = self._arenas.get_epoch(epoch)
        if active is None:
            return None
        arena_caps = {
            arena.info.size_class: arena.info.max_payload_bytes
            for arena in active.mapped_arenas.values()
        }
        max_layers = max(arena_caps.values(), default=0) // geom.layer_bytes
        if max_layers <= 0:
            logger.warning(
                "One SGLang KV layer (%d bytes) exceeds every configured slab class",
                geom.layer_bytes,
            )
            return None
        expected_groups = (geom.num_layers + max_layers - 1) // max_layers
        if expected_groups > _MAX_BATCH:
            logger.warning("SGLang page requires %d > %d layer groups", expected_groups, _MAX_BATCH)
            return None
        largest_group_bytes = (
            (geom.num_layers + expected_groups - 1) // expected_groups
        ) * geom.layer_bytes
        candidates = [cls for cls, cap in arena_caps.items() if cap >= largest_group_bytes]
        if not candidates:
            return None
        return min(candidates), expected_groups

    def _prepare_group_sources(
        self,
        value: Any,
        geom: _PageGeometry,
        expected_groups: int,
    ) -> list[tuple[int, int, Any]]:
        """Validate ``value`` and return contiguous uint8 CPU tensors per layer group."""
        torch = _require_torch()
        torch_dtype = geom.storage_dtype or _kv_dtype_to_torch(geom.dtype)
        if (
            value is None
            or not hasattr(value, "dtype")
            or not hasattr(value, "numel")
            or not hasattr(value, "element_size")
        ):
            raise ValueError(f"SGLang value must be a PyTorch tensor, got {type(value)!r}")
        if value.dtype != torch_dtype:
            raise ValueError(f"SGLang value dtype {value.dtype} != expected {torch_dtype}")
        if value.numel() * value.element_size() != geom.page_bytes:
            raise ValueError(
                f"SGLang value byte size {value.numel() * value.element_size()} "
                f"!= expected {geom.page_bytes}"
            )

        src = value.detach()
        if src.device.type != "cpu":
            src = src.cpu()
        src = src.contiguous()

        # Fast path: single group in canonical `(2, num_layers, page_size, H, D)` layout.
        if expected_groups == 1 and geom.host_layout in ("layer_first", "page_first_direct"):
            return [(0, geom.num_layers, src.reshape(-1).view(torch.uint8))]

        if geom.host_layout == "page_first":
            shaped = src.reshape(2, geom.page_size, geom.num_layers, geom.num_heads, geom.head_dim)
        else:
            shaped = src.reshape(2, geom.num_layers, geom.page_size, geom.num_heads, geom.head_dim)

        out: list[tuple[int, int, Any]] = []
        base = geom.num_layers // expected_groups
        rem = geom.num_layers % expected_groups
        for gid in range(expected_groups):
            l_start = gid * base + min(gid, rem)
            l_count = base + (1 if gid < rem else 0)
            l_end = l_start + l_count
            if geom.host_layout == "page_first":
                grp_tensor = shaped[:, :, l_start:l_end, :, :].permute(0, 2, 1, 3, 4).contiguous()
            else:
                grp_tensor = shaped[:, l_start:l_end, :, :, :].contiguous()
            out.append((l_start, l_count, grp_tensor.reshape(-1).view(torch.uint8)))
        return out

    def _store_page(
        self,
        *,
        raw_key: str,
        value: Any,
        expected_size: Any,
        geom: _PageGeometry,
        epoch: int,
        size_class: int,
        expected_groups: int,
    ) -> tuple[bool, int]:
        if not isinstance(raw_key, str) or not raw_key:
            return False, epoch
        if expected_size is not None and (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or expected_size != geom.page_bytes
        ):
            return False, epoch

        try:
            group_sources = self._prepare_group_sources(value, geom, expected_groups)
            opaque_key = self._make_opaque_key(raw_key, geom)
            digest = opaque_key.digest()
            meta_bytes = opaque_key.encode_canonical()
        except Exception:
            logger.warning("Invalid SGLang page key or tensor for set()", exc_info=True)
            return False, epoch

        alloc_op_id = self._client.reserve_op_id()
        try:
            leases = self._client.alloc(
                self._namespace,
                size_class,
                expected_groups,
                client_op_id=alloc_op_id,
                boot_epoch_id=epoch,
            )
        except (KacheDBError, OSError) as exc:
            logger.debug("SGLang KVALLOC failed for page %s", raw_key, exc_info=True)
            self._cleanup.cancel_failed_op(alloc_op_id, epoch)
            if isinstance(exc, (KacheConnectionError, KacheTimeoutError, OSError)):
                new_epoch = self._ensure_epoch(force_refresh=True, failed_epoch=epoch)
                return False, new_epoch
            if isinstance(exc, ResponseError) and "kv_disabled" in str(exc).lower():
                new_epoch = self._ensure_epoch(force_refresh=True, failed_epoch=epoch)
                return False, new_epoch
            return False, epoch

        committed = False
        commit_op_id = None
        try:
            if len(leases) != expected_groups or any(
                lease.boot_epoch_id != epoch for lease in leases
            ):
                raise ValueError("KVALLOC returned unexpected lease count or epoch")

            commits: list[CommitGroupInput] = []
            for gid, (lease, (l_start, l_count, src_u8)) in enumerate(
                zip(leases, group_sources, strict=True)
            ):
                group_key = GroupBlockKey.derive(
                    digest,
                    layer_group_id=gid,
                    expected_groups=expected_groups,
                    num_layers=geom.num_layers,
                )
                assert group_key.layer_start == l_start
                assert group_key.num_layers_in_group == l_count
                src_mv = memoryview(src_u8.numpy())
                try:
                    payload_bytes = len(src_mv)
                    with self._arenas.acquire_slot_view(
                        lease.boot_epoch_id, lease.arena_id, lease.slot_idx
                    ) as view:
                        view.payload_view[:payload_bytes] = src_mv
                        header = Kvb1Header.build(
                            key_digest=group_key.group_key_digest,
                            dtype=geom.dtype,
                            kv_layout=KvLayout.SGLANG_HICACHE,
                            layer_group_id=group_key.layer_group_id,
                            expected_groups=group_key.expected_groups,
                            layer_start=group_key.layer_start,
                            num_layers_in_group=group_key.num_layers_in_group,
                            block_size=geom.page_size,
                            num_heads=geom.num_heads,
                            head_dim=geom.head_dim,
                            boot_epoch_id=lease.boot_epoch_id,
                            generation=lease.generation,
                            payload=view.payload_view[:payload_bytes],
                        )
                        encoded_header = header.encode()
                        view.header_view[: len(encoded_header)] = encoded_header
                    commits.append(
                        CommitGroupInput(
                            write_lease_id=lease.lease_id,
                            layer_group_id=gid,
                            payload_bytes=payload_bytes,
                            crc32=header.crc32,
                        )
                    )
                finally:
                    src_mv.release()

            commit_op_id = self._client.reserve_op_id()
            self._client.commit(
                self._namespace,
                2,
                digest,
                expected_groups,
                meta_bytes,
                commits,
                client_op_id=commit_op_id,
                boot_epoch_id=epoch,
            )
            committed = True
            return True, epoch
        except KvNamespaceChangedError:
            logger.debug("Namespace invalidated during KV save for page %s", raw_key)
            return False, epoch
        except Exception as exc:
            logger.debug("SGLang KV write/commit aborted for page %s", raw_key, exc_info=True)
            if commit_op_id is not None:
                self._cleanup.cancel_failed_op(commit_op_id, epoch)
            if isinstance(exc, (KacheConnectionError, KacheTimeoutError, OSError)):
                new_epoch = self._ensure_epoch(force_refresh=True, failed_epoch=epoch)
                return False, new_epoch
            return False, epoch
        finally:
            if not committed:
                self._cleanup.abort([lease.lease_id for lease in leases], epoch)
                with self._metrics_lock:
                    self._write_aborts += len(leases)

    # ─── Observability & Lifecycle ───────────────────────────────────────────

    def clear(self) -> None:
        """Use the daemon's explicit namespace admin command for invalidation."""
        raise NotImplementedError(_CLEAR_UNSUPPORTED)

    @staticmethod
    def _reject_storage_clear(_request: Any) -> Any:
        from sglang.srt.managers.io_struct import ClearHiCacheReqOutput

        logger.warning(_CLEAR_UNSUPPORTED)
        return ClearHiCacheReqOutput(success=False)

    def get_stats(self) -> None:
        """Leave stock SGLang's storage histograms unset."""
        return None

    def client_metrics(self) -> dict[str, int | str]:
        """Return client-side connector metrics snapshot."""
        with self._metrics_lock:
            return {
                "kv_mode": self._kv_mode,
                "boot_epoch_id": self._boot_epoch_id,
                "kv_client_prefetch_timely_hits": self._kv_client_prefetch_timely_hits,
                "kv_client_prefetch_timeouts": self._kv_client_prefetch_timeouts,
                "batch_exists_calls": self._batch_exists_calls,
                "batch_get_calls": self._batch_get_calls,
                "batch_set_calls": self._batch_set_calls,
                "pages_loaded": self._pages_loaded,
                "pages_missed": self._pages_missed,
                "pages_stored": self._pages_stored,
                "write_aborts": self._write_aborts,
                "read_lease_releases": self._read_lease_releases,
            }

    @contextmanager
    def _callback(self) -> Iterator[bool]:
        with self._lifecycle:
            active = not self._closing
            if active:
                self._active_callbacks += 1
        try:
            yield active
        finally:
            if active:
                with self._lifecycle:
                    self._active_callbacks -= 1
                    if not self._active_callbacks:
                        self._lifecycle.notify_all()

    def close(self) -> None:
        """Drain active callbacks before unmapping arenas and retiring the client."""
        with self._lifecycle:
            if self._closing:
                self._lifecycle.wait_for(lambda: self._closed)
                return
            self._closing = True
            self._lifecycle.wait_for(lambda: not self._active_callbacks)
        try:
            with self._epoch_lock:
                self._boot_epoch_id = 0
            try:
                self._arenas.close()
            finally:
                self._cleanup.close()
        finally:
            with self._lifecycle:
                self._closed = True
                self._lifecycle.notify_all()

    def __enter__(self) -> SglangHiCacheConnector:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
