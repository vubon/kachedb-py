"""Tiered KV connector for the pinned vLLM 0.11.1 v1 API."""

from __future__ import annotations

import contextlib
import logging
import socket
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Empty, SimpleQueue
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

from kachedb.descriptor import KvLayout, KvTensorDType
from kachedb.kv import EngineScheme, KvControlClient
from kachedb.kv.dma import DmaError, TorchCudaBackend
from kachedb.kv.keys import LogicalBlockKey

from ._tiered import (
    LoadRequest,
    PrefixLookup,
    PrefixReader,
    RankLease,
    SaveRequest,
    WorkerTransfers,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TieredConnectorMetadata(KVConnectorMetadata):  # type: ignore[misc]
    loads: tuple[LoadRequest, ...]
    saves: tuple[SaveRequest, ...]
    forget_loads: tuple[str, ...]


@dataclass(slots=True)
class Lookup:
    deadline: float
    leases: Future[tuple[RankLease, ...]] = field(default_factory=Future)
    _completed_at: float | None = field(init=False, default=None)
    _lock: threading.Lock = field(init=False, default_factory=threading.Lock)

    def complete(self, ranks: tuple[RankLease, ...]) -> bool:
        """Publish the outcome and return whether it missed the deadline."""
        with self._lock:
            self._completed_at = time.monotonic()
            late = self._completed_at >= self.deadline
            self.leases.set_result(() if late else ranks)
            return late

    def poll(self) -> tuple[RankLease, ...] | None:
        with self._lock:
            if self._completed_at is not None:
                return self.leases.result()
            return () if time.monotonic() >= self.deadline else None


class VllmKvConnector(KVConnectorBase_V1):  # type: ignore[misc]
    """vLLM v1 scheduler/worker adapter over the hierarchical KV control plane."""

    def __init__(self, vllm_config: Any, role: KVConnectorRole, kv_cache_config: Any) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        transfer = vllm_config.kv_transfer_config
        extra = transfer.kv_connector_extra_config
        self._namespace = str(extra.get("namespace", "default"))
        self._socket = str(extra.get("socket_path", "/var/run/kachedb/kachedb-kv.sock"))
        self._prefetch_s = int(extra.get("prefetch_wait_ms", 25)) / 1000
        staging_mib = int(extra.get("kv_staging_max_mb", 512))
        if staging_mib < 0 or self._prefetch_s < 0:
            raise ValueError("KacheDB staging and prefetch limits must be nonnegative")
        self._staging = staging_mib * 1024**2
        self._wakeup_path = extra.get("_kachedb_wakeup_path")
        self._max_lookups = vllm_config.scheduler_config.max_num_seqs
        self._lookup_slots = threading.BoundedSemaphore(self._max_lookups)
        self._block_size = vllm_config.cache_config.block_size
        self._identities = self._rank_identities(vllm_config, extra)
        self._rank = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kachedb-vllm")
        self._reader: PrefixReader | None = None
        if role == KVConnectorRole.SCHEDULER:
            clients = tuple(self._new_client() for _ in self._identities)
            self._reader = PrefixReader(clients, self._namespace)
        self._worker: WorkerTransfers | None = None
        self._backend: TorchCudaBackend | None = None
        self._caches: tuple[Any, ...] = ()
        self._lookups: dict[str, Lookup] = {}
        self._queued_loads: list[LoadRequest] = []
        self._queued_saves: list[SaveRequest] = []
        self._scheduler_loads: dict[str, LoadRequest] = {}
        self._cancelled_loads: set[str] = set()
        self._worker_loads: dict[str, Future[set[int]]] = {}
        self._completed_loads: set[str] = set()
        self._forget_loads: set[str] = set()
        self._worker_saves: dict[str, Future[None]] = {}
        self._ready_saves: SimpleQueue[str] = SimpleQueue()
        self._invalid: set[int] = set()
        self._applied_meta: TieredConnectorMetadata | None = None
        self._closed = False
        self._metrics_lock = threading.Lock()
        self.kv_offload_unsupported_mode_skips = 0
        self.kv_client_prefetch_timely_hits = 0
        self.kv_client_prefetch_timeouts = 0
        self.kv_client_late_lease_releases = 0
        self.kv_client_local_hit_redundant_releases = 0
        self.kv_invalidated_load_blocks = 0

    def client_metrics(self) -> dict[str, int | str]:
        dma = getattr(self._worker, "dma", None)
        with self._metrics_lock:
            return {
                "kv_client_prefetch_timely_hits": self.kv_client_prefetch_timely_hits,
                "kv_client_prefetch_timeouts": self.kv_client_prefetch_timeouts,
                "kv_client_late_lease_releases": self.kv_client_late_lease_releases,
                "kv_client_local_hit_redundant_releases": (
                    self.kv_client_local_hit_redundant_releases
                ),
                "kv_client_dma_path": dma.dma_path if dma is not None else "pinned_staging",
                "kv_staging_exhausted_drops": dma.staging_exhausted_drops if dma is not None else 0,
                "kv_offload_unsupported_mode_skips": self.kv_offload_unsupported_mode_skips,
                "kv_dma_presubmit_errors": dma.dma_presubmit_errors if dma is not None else 0,
                "kv_dma_postsubmit_quarantines": (
                    dma.dma_postsubmit_quarantines if dma is not None else 0
                ),
                "kv_invalidated_load_blocks": self.kv_invalidated_load_blocks,
                "kv_rank_trim_releases": (
                    self._reader.rank_trim_releases if self._reader is not None else 0
                ),
            }

    def _new_client(self) -> KvControlClient:
        return KvControlClient(self._socket, namespace=self._namespace, max_connections=1)

    def _rank_identities(self, config: Any, extra: dict[str, Any]) -> tuple[LogicalBlockKey, ...]:
        model = config.model_config
        parallel = config.parallel_config
        if getattr(parallel, "decode_context_parallel_size", 1) != 1:
            raise ValueError("KacheDB vLLM v1 requires decode_context_parallel_size=1")
        if parallel.pipeline_parallel_size != 1:
            raise ValueError("KacheDB vLLM v1 currently requires pipeline_parallel_size=1")
        revision = extra.get("weights_revision") or model.revision
        digest = extra.get("exec_config_digest")
        if not revision or not isinstance(digest, str):
            raise ValueError("KacheDB requires weights_revision and a canonical exec_config_digest")
        config_digest = bytes.fromhex(digest)
        if len(config_digest) != 32:
            raise ValueError("exec_config_digest must encode 32 bytes")
        dtype = {
            "torch.float32": KvTensorDType.FP32,
            "torch.float16": KvTensorDType.FP16,
            "torch.bfloat16": KvTensorDType.BF16,
        }.get(str(model.dtype))
        if dtype is None or config.cache_config.cache_dtype != "auto":
            raise ValueError("KacheDB requires unquantized KV tensors with cache_dtype=auto")
        return tuple(
            LogicalBlockKey(
                self._namespace,
                EngineScheme.VLLM_FIXED_BLOCK,
                str(model.model),
                str(revision),
                "",
                "",
                config_digest,
                bytes(32),
                dtype,
                KvLayout.VLLM_V1,
                model.get_num_layers(parallel),
                model.get_num_kv_heads(parallel),
                model.get_head_size(),
                self._block_size,
                rank,
                parallel.tensor_parallel_size,
                0,
                1,
                0,
                bytes(32),
                [],
            )
            for rank in range(parallel.tensor_parallel_size)
        )

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: Any) -> str:
        return "NHD"

    @staticmethod
    def _supports_request(request: Any) -> bool:
        return not (
            request.lora_request
            or request.mm_features
            or request.pooling_params
            or getattr(request, "cache_salt", None)
            or getattr(request, "prompt_embeds", None) is not None
        )

    def prepare_request(self, request: Any) -> None:
        """Called by the scheduler's admission hook, outside readiness polling."""
        reader = self._reader
        if (
            reader is None
            or not self._supports_request(request)
            or getattr(request, "skip_reading_prefix_cache", False)
            or len(self._lookups) >= self._max_lookups
            or request.request_id in self._lookups
        ):
            return
        tokens = tuple(request.all_token_ids[:-1])
        if len(tokens) < self._block_size or not self._lookup_slots.acquire(blocking=False):
            return
        lookup = Lookup(time.monotonic() + self._prefetch_s)
        try:
            self._executor.submit(self._run_lookup, reader, lookup, tokens)
        except RuntimeError:
            self._lookup_slots.release()
            raise
        self._lookups[request.request_id] = lookup

    def _run_lookup(self, reader: PrefixReader, lookup: Lookup, tokens: tuple[int, ...]) -> None:
        try:
            try:
                result = reader.lookup(self._identities, tokens, lookup.deadline)
            except Exception:
                logger.debug("KV prefix lookup failed", exc_info=True)
                result = PrefixLookup()
            ranks = result.ranks
            if lookup.complete(ranks):
                with self._metrics_lock:
                    self.kv_client_prefetch_timeouts += 1
                    self.kv_client_late_lease_releases += sum(len(rank.blocks) for rank in ranks)
                if ranks:
                    reader.release(ranks)
        finally:
            self._lookup_slots.release()
        # A slow advisory RPC cannot consume this request's readiness budget.
        if result.promotion_hints:
            reader.prefetch_suffix(result)

    def get_num_new_matched_tokens(
        self,
        request: Any,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        lookup = self._lookups.get(request.request_id)
        if lookup is None or getattr(request, "skip_reading_prefix_cache", False):
            return 0, False
        ranks = lookup.poll()
        if ranks is None:
            return None, False
        if not ranks or num_computed_tokens % self._block_size:
            return 0, False
        external = max(0, len(ranks[0].blocks) * self._block_size - num_computed_tokens)
        return external, external > 0

    def _release_lookup(self, lookup: Lookup, *, count_redundant: bool = False) -> None:
        reader = self._reader
        if reader is None:
            return

        def _release() -> None:
            ranks = lookup.leases.result()
            if not ranks:
                return
            released_blocks = sum(len(rank.blocks) for rank in ranks)
            if released_blocks and count_redundant:
                with self._metrics_lock:
                    self.kv_client_local_hit_redundant_releases += released_blocks
            reader.release(ranks)

        self._executor.submit(_release)

    def update_state_after_alloc(
        self,
        request: Any,
        blocks: Any,
        num_external_tokens: int,
    ) -> None:
        lookup = self._lookups.pop(request.request_id, None)
        reader = self._reader
        if lookup is None or reader is None:
            return
        if not num_external_tokens:
            self._release_lookup(lookup, count_redundant=True)
            return
        ranks = lookup.leases.result()
        if not ranks:
            raise RuntimeError("vLLM external allocation requested with no leased prefix")
        last = len(ranks[0].blocks)
        if num_external_tokens % self._block_size:
            self._release_lookup(lookup)
            raise RuntimeError("vLLM external token count is not aligned to block_size")
        first = last - num_external_tokens // self._block_size
        if not 0 <= first < last:
            self._release_lookup(lookup)
            raise RuntimeError("vLLM external token count exceeds leased prefix length")
        (ids,) = blocks.get_block_ids()
        target_ids = tuple(ids[first:last])
        if len(target_ids) != last - first:
            self._release_lookup(lookup)
            raise RuntimeError("vLLM allocation did not supply enough external KV blocks")
        with self._metrics_lock:
            self.kv_client_prefetch_timely_hits += 1
            if first > 0:
                self.kv_client_local_hit_redundant_releases += sum(
                    min(first, len(rank.blocks)) for rank in ranks
                )
        if first > 0:
            self._executor.submit(reader.release, ranks, stop=first)
        load = LoadRequest(
            request.request_id,
            target_ids,
            tuple(RankLease(r.session, r.epoch, r.keys[first:], r.blocks[first:]) for r in ranks),
        )
        self._queued_loads.append(load)
        self._scheduler_loads[request.request_id] = load

    def build_connector_meta(self, scheduler_output: Any) -> TieredConnectorMetadata:
        result = TieredConnectorMetadata(
            tuple(self._queued_loads), tuple(self._queued_saves), tuple(self._forget_loads)
        )
        self._queued_loads.clear()
        self._queued_saves.clear()
        self._forget_loads.clear()
        return result

    def _drop_load(self, request_id: str) -> None:
        load = self._scheduler_loads.pop(request_id, None)
        if load is not None and self._reader is not None:
            self._executor.submit(self._reader.release, load.ranks)
            self._forget_loads.add(request_id)

    def update_connector_output(self, connector_output: Any) -> None:
        # Every rank reports receive completion for the aggregator. A cancelled
        # request must not enter vLLM's ready-to-schedule set afterward.
        if connector_output.finished_recving:
            connector_output.finished_recving = (
                connector_output.finished_recving - self._cancelled_loads
            ) or None
        for request_id in connector_output.finished_recving or ():
            self._drop_load(request_id)
        for request_id in connector_output.finished_sending or ():
            if request_id in self._cancelled_loads:
                self._cancelled_loads.remove(request_id)
                self._drop_load(request_id)

    def request_finished(self, request: Any, block_ids: list[int]) -> tuple[bool, None]:
        request_id = request.request_id
        lookup = self._lookups.pop(request_id, None)
        if lookup is not None:
            self._release_lookup(lookup)
        if request_id in self._scheduler_loads:
            # vLLM must retain the destination blocks until all workers finish DMA.
            self._cancelled_loads.add(request_id)
            return True, None
        if not self._supports_request(request) or not block_ids:
            return False, None
        if not self._wakeup_path:
            self.kv_offload_unsupported_mode_skips += 1
            return False, None
        ready_tokens = min(request.num_computed_tokens, len(request.all_token_ids))
        count = min(len(block_ids), ready_tokens // self._block_size)
        if not count:
            return False, None
        # Send identity and tokens to the worker. Hashing and socket I/O run there.
        self._queued_saves.append(
            SaveRequest(
                request_id,
                tuple(block_ids[:count]),
                self._identities,
                tuple(request.all_token_ids[: count * self._block_size]),
            )
        )
        return True, None

    def has_cancelled_loads(self) -> bool:
        return bool(self._cancelled_loads)

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.model_executor.models.utils import extract_layer_index

        ordered = sorted(kv_caches, key=extract_layer_index)
        self._caches = tuple(kv_caches[name] for name in ordered)
        if len(self._caches) != self._identities[0].num_layers or any(
            not cache.is_cuda or cache.device != self._caches[0].device for cache in self._caches
        ):
            raise ValueError("KacheDB requires a homogeneous, full-attention KV cache")
        self._rank = get_tensor_model_parallel_rank()
        self._backend = TorchCudaBackend(self._caches[0].device)

    def _transfers(self) -> WorkerTransfers:
        if self._backend is None:
            raise RuntimeError("register KV cache buffers before starting transfers")
        if self._worker is None:
            self._worker = WorkerTransfers(
                self._new_client(), self._namespace, self._backend, self._staging
            )
        return self._worker

    def _pending_metadata(self) -> TieredConnectorMetadata | None:
        if hasattr(self, "has_connector_metadata") and not self.has_connector_metadata():
            return None
        meta = self._get_connector_metadata()
        return meta if isinstance(meta, TieredConnectorMetadata) else None

    def _apply_metadata(self, meta: TieredConnectorMetadata) -> None:
        if meta is self._applied_meta:
            return
        self._applied_meta = meta
        self._completed_loads.difference_update(meta.forget_loads)
        for load in meta.loads:
            self._worker_loads[load.request_id] = self._executor.submit(self._load, load)
        for save in meta.saves:
            if self._backend is None:
                raise RuntimeError("register KV cache buffers before starting saves")
            producer = self._backend.producer_event()
            future = self._executor.submit(self._save, save, producer)
            self._worker_saves[save.request_id] = future
            future.add_done_callback(self._wake_on_save_error)

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, TieredConnectorMetadata):
            raise TypeError("expected TieredConnectorMetadata")
        self._apply_metadata(meta)

    def _load(self, load: LoadRequest) -> set[int]:
        return self._transfers().load(load, self._rank, self._caches)

    def _wake(self) -> None:
        if self._wakeup_path:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
                    s.setblocking(False)
                    s.sendto(b"\x01", self._wakeup_path)
            except BlockingIOError:
                # A full queue already contains a wake-up.
                pass
            except OSError:
                logger.exception("Could not notify vLLM of a completed KV transfer")

    def _save(self, save: SaveRequest, producer: Any) -> None:
        announced = False

        def ready() -> None:
            nonlocal announced
            if not announced:
                announced = True
                self._ready_saves.put(save.request_id)
                self._wake()

        try:
            self._transfers().save(save, self._rank, self._caches, producer, ready)
        except DmaError as exc:
            if not exc.quiesced:
                raise
            ready()
        except Exception:
            logger.warning("KacheDB save failed for %s", save.request_id, exc_info=True)
            ready()
        else:
            ready()

    def _wake_on_save_error(self, future: Future[None]) -> None:
        if future.exception() is not None:
            self._wake()

    def wait_for_layer_load(self, layer_name: str) -> None:
        # Only finished_recving makes the loaded request schedulable.
        pass

    def save_kv_layer(
        self, layer_name: str, kv_layer: Any, attn_metadata: Any, **kwargs: Any
    ) -> None:
        # A save is scheduled on request completion with its producing-stream event.
        pass

    def wait_for_save(self) -> None:
        pass

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        meta = self._pending_metadata()
        if meta is not None:
            self._apply_metadata(meta)
        sending: set[str] = set()
        receiving: set[str] = set()
        self._cancelled_loads.update(
            finished_req_ids & (self._worker_loads.keys() | self._completed_loads)
        )
        for rid, future in tuple(self._worker_loads.items()):
            if future.done():
                self._worker_loads.pop(rid)
                invalid = future.result()
                self._completed_loads.add(rid)
                receiving.add(rid)
                if invalid and rid not in self._cancelled_loads:
                    self._invalid.update(invalid)
                    with self._metrics_lock:
                        self.kv_invalidated_load_blocks += len(invalid)
        stopped = self._completed_loads & self._cancelled_loads
        self._completed_loads.difference_update(stopped)
        self._cancelled_loads.difference_update(stopped)
        sending.update(stopped)
        for rid, save in tuple(self._worker_saves.items()):
            if save.done():
                self._worker_saves.pop(rid)
                save.result()
        with contextlib.suppress(Empty):
            while True:
                sending.add(self._ready_saves.get_nowait())
        return sending or None, receiving or None

    def get_block_ids_with_load_errors(self) -> set[int]:
        result, self._invalid = self._invalid, set()
        return result

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        lookups = list(self._lookups.values())
        self._lookups.clear()
        for lookup in lookups:
            self._release_lookup(lookup)
        for request_id in tuple(self._scheduler_loads):
            self._drop_load(request_id)
        self._executor.shutdown()
        if self._reader is not None:
            self._reader.close()
        if self._worker is not None:
            self._worker.close()
