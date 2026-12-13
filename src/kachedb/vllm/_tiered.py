"""Engine-neutral lease and transfer operations for the vLLM v1 connector."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import TYPE_CHECKING, Any

from kachedb.descriptor import Kvb1Header, KvLayout
from kachedb.exceptions import KacheDBError, KvNamespaceChangedError
from kachedb.kv import CommitGroupInput, GroupBlockKey, KvControlClient
from kachedb.kv.arena import ArenaRegistry
from kachedb.kv.dma import CudaDma, DmaError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from kachedb.kv.client import HandoffResult, LeasedBlock, WriteLeaseHandle
    from kachedb.kv.dma import CudaBackend
    from kachedb.kv.keys import LogicalBlockKey

logger = logging.getLogger(__name__)
_BATCH = 256
_ZERO_DIGEST = bytes(32)


class _CleanupKind(Enum):
    RELEASE_READ = auto()
    ABORT_WRITE = auto()
    QUARANTINE_WRITE = auto()
    CANCEL_OP = auto()


class LeaseCleanup:
    """Retry cleanup on the original client and server epoch, even when idle."""

    def __init__(self, clients: tuple[KvControlClient, ...], namespace: str) -> None:
        self._clients = clients
        self._namespace = namespace
        self._lock = threading.Lock()
        self._pending: dict[tuple[KvControlClient, int, _CleanupKind], set[int]] = {}
        self._retry_thread: threading.Thread | None = None
        self._closing = False

    def release(self, client: KvControlClient, ids: Sequence[int], epoch: int) -> None:
        self._submit(client, ids, epoch, _CleanupKind.RELEASE_READ)

    def abort(
        self, client: KvControlClient, ids: Sequence[int], epoch: int, *, quiesced: bool
    ) -> None:
        kind = _CleanupKind.ABORT_WRITE if quiesced else _CleanupKind.QUARANTINE_WRITE
        self._submit(client, ids, epoch, kind)

    def cancel_pending(self, client: KvControlClient) -> None:
        # The host worker never submits CUDA for a mutation whose reply was lost.
        # An ambiguous commit here also follows a completed D2H fence.
        for op_id, op in client.pending_ops.items():
            if op.boot_epoch_id is not None:
                self._enqueue((client, op.boot_epoch_id, _CleanupKind.CANCEL_OP), (op_id,))

    def _send(
        self, client: KvControlClient, ids: Sequence[int], epoch: int, kind: _CleanupKind
    ) -> None:
        if kind is _CleanupKind.RELEASE_READ:
            client.release(self._namespace, ids, boot_epoch_id=epoch)
        elif kind is _CleanupKind.CANCEL_OP:
            client.release_op(ids[0], quiesced=True, max_wait_ms=50, boot_epoch_id=epoch)
        else:
            client.abort(
                self._namespace,
                ids,
                quiesced=kind is _CleanupKind.ABORT_WRITE,
                boot_epoch_id=epoch,
            )

    def _submit(
        self, client: KvControlClient, ids: Sequence[int], epoch: int, kind: _CleanupKind
    ) -> None:
        for start in range(0, len(ids), _BATCH):
            batch = ids[start : start + _BATCH]
            try:
                if client.state.negotiated_boot_epoch_id:
                    self._send(client, batch, epoch, kind)
                    continue
            except (KacheDBError, OSError):
                logger.debug("Deferred KV lease cleanup for session %s", client.session_id)
            self._enqueue((client, epoch, kind), batch)

    def _enqueue(self, key: tuple[KvControlClient, int, _CleanupKind], ids: Sequence[int]) -> None:
        with self._lock:
            self._pending.setdefault(key, set()).update(ids)
            if self._retry_thread is None:
                self._retry_thread = threading.Thread(
                    target=self._retry, name="kachedb-lease-cleanup", daemon=True
                )
                self._retry_thread.start()

    def _discard(self, key: tuple[KvControlClient, int, _CleanupKind], ids: Sequence[int]) -> None:
        with self._lock:
            pending = self._pending[key]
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
                client, epoch, kind = key
                try:
                    hello = client.hello()
                    if not hello.boot_epoch_id:
                        # An unavailable daemon does not prove the old epoch is gone.
                        continue
                    if hello.boot_epoch_id != epoch:
                        self._discard(key, ids)
                        continue
                except (KacheDBError, OSError):
                    continue
                batch_size = 1 if kind is _CleanupKind.CANCEL_OP else _BATCH
                for start in range(0, len(ids), batch_size):
                    batch = ids[start : start + batch_size]
                    try:
                        self._send(client, batch, epoch, kind)
                    except (KacheDBError, OSError):
                        continue
                    self._discard(key, batch)
            with self._lock:
                if not self._pending:
                    self._retry_thread = None
                    closing = self._closing
                    break
            delay = min(delay * 2, 1.0)
        if closing:
            self._close_clients()

    def _close_clients(self) -> None:
        for client in self._clients:
            client.close()

    def close(self) -> None:
        with self._lock:
            if self._closing:
                return
            self._closing = True
            if self._retry_thread is not None:
                # The daemon retry thread still owns the original holder session.
                return
        self._close_clients()


@dataclass(frozen=True, slots=True)
class BlockKey:
    metadata: LogicalBlockKey
    digest: bytes


def block_keys(identity: LogicalBlockKey, tokens: Sequence[int]) -> tuple[BlockKey, ...]:
    result: list[BlockKey] = []
    parent = _ZERO_DIGEST
    block_size = identity.block_size
    for start in range(0, len(tokens) - block_size + 1, block_size):
        key = replace(
            identity,
            position_start=start,
            parent_logical_digest=parent,
            tokens=list(tokens[start : start + block_size]),
        )
        parent = key.digest()
        result.append(BlockKey(key, parent))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class RankLease:
    session: str
    epoch: int
    keys: tuple[BlockKey, ...]
    blocks: tuple[LeasedBlock, ...]


@dataclass(frozen=True, slots=True)
class PrefixLookup:
    ranks: tuple[RankLease, ...] = ()
    promotion_hints: tuple[tuple[KvControlClient, list[bytes]], ...] = ()


@dataclass(frozen=True, slots=True)
class LoadRequest:
    request_id: str
    block_ids: tuple[int, ...]
    ranks: tuple[RankLease, ...]


@dataclass(frozen=True, slots=True)
class SaveRequest:
    request_id: str
    block_ids: tuple[int, ...]
    ranks: tuple[LogicalBlockKey, ...]
    tokens: tuple[int, ...]


class PrefixReader:
    """Acquire the first common ready prefix within the prefetch budget."""

    def __init__(self, clients: tuple[KvControlClient, ...], namespace: str) -> None:
        self.clients = clients
        self.namespace = namespace
        self.rank_trim_releases = 0
        self._cleanup = LeaseCleanup(clients, namespace)

    def lookup(
        self,
        identities: tuple[LogicalBlockKey, ...],
        tokens: tuple[int, ...],
        deadline: float,
    ) -> PrefixLookup:
        acquired: list[RankLease] = []
        try:
            keys = tuple(block_keys(identity, tokens) for identity in identities)
            if not keys or not all(keys):
                return PrefixLookup()
            epochs = tuple(client.hello() for client in self.clients)
            if any(hello.kv_mode == "disabled" for hello in epochs):
                return PrefixLookup()
            while time.monotonic() < deadline:
                ready_counts: list[int] = []
                hints: list[tuple[KvControlClient, list[bytes]]] = []
                for client, rank_keys in zip(self.clients, keys, strict=True):
                    ready = 0
                    for start in range(0, len(rank_keys), _BATCH):
                        if time.monotonic() >= deadline:
                            return PrefixLookup()
                        digests = [key.digest for key in rank_keys[start : start + _BATCH]]
                        states = client.status(self.namespace, digests)
                        ready_in_batch = next(
                            (index for index, state in enumerate(states) if state != "RAM"),
                            len(states),
                        )
                        ready += ready_in_batch
                        if ready_in_batch == len(states):
                            continue
                        if not ready and states[0] == "MISS":
                            return PrefixLookup()
                        end = states.index("MISS") if "MISS" in states else len(states)
                        cold = [
                            digests[i] for i in range(ready_in_batch, end) if states[i] == "NVME"
                        ]
                        if cold:
                            hints.append((client, cold))
                        break
                    ready_counts.append(ready)
                if all(ready_counts):
                    break
                for client, cold in hints:
                    if time.monotonic() >= deadline:
                        return PrefixLookup()
                    client.prefetch(self.namespace, cold)
                time.sleep(min(0.005, max(deadline - time.monotonic(), 0)))
            else:
                return PrefixLookup()

            for client, hello, rank_keys, ready in zip(
                self.clients, epochs, keys, ready_counts, strict=True
            ):
                blocks: list[LeasedBlock] = []
                acquired.append(RankLease(client.session_id, hello.boot_epoch_id, rank_keys, ()))
                for start in range(0, ready, _BATCH):
                    if time.monotonic() >= deadline:
                        self.release(acquired)
                        return PrefixLookup(promotion_hints=tuple(hints))
                    segment = rank_keys[start : min(start + _BATCH, ready)]
                    reply = client.lease(
                        self.namespace,
                        1,
                        segment[0].metadata.parent_logical_digest,
                        segment[0].metadata.position_start,
                        [key.digest for key in segment],
                        boot_epoch_id=hello.boot_epoch_id,
                    )
                    blocks.extend(reply.blocks)
                    acquired[-1] = replace(acquired[-1], blocks=tuple(blocks))
                    if len(reply.blocks) < len(segment):
                        break
            count = min(len(rank.blocks) for rank in acquired)
            trimmed = sum(len(rank.blocks) - count for rank in acquired)
            if trimmed > 0:
                self.rank_trim_releases += trimmed
            self.release(acquired, start=count)
            ranks = tuple(
                replace(rank, keys=rank.keys[:count], blocks=rank.blocks[:count])
                for rank in acquired
            )
            return PrefixLookup(ranks, tuple(hints))
        except Exception:
            logger.debug("KV prefix lookup failed", exc_info=True)
            self.release(acquired)
            for client in self.clients:
                self._cleanup.cancel_pending(client)
            return PrefixLookup()

    def prefetch_suffix(self, lookup: PrefixLookup) -> None:
        for client, cold in lookup.promotion_hints:
            try:
                client.prefetch(self.namespace, cold)
            except (KacheDBError, OSError):
                logger.debug("Could not hint NVMe suffix promotion", exc_info=True)

    def release(
        self, ranks: Sequence[RankLease], *, start: int = 0, stop: int | None = None
    ) -> None:
        for client, rank in zip(self.clients, ranks, strict=False):
            ids = [
                group.read_lease_id for block in rank.blocks[start:stop] for group in block.groups
            ]
            self._cleanup.release(client, ids, rank.epoch)

    def close(self) -> None:
        self._cleanup.close()


class WorkerTransfers:
    """One host worker owns this object's socket, mmap hooks and transfer stream."""

    def __init__(
        self, client: KvControlClient, namespace: str, backend: CudaBackend, staging_bytes: int
    ) -> None:
        self.client = client
        self.namespace = namespace
        self.dma = CudaDma(backend, staging_max_bytes=staging_bytes)
        self.arenas = ArenaRegistry(self.dma)
        self._cleanup = LeaseCleanup((client,), namespace)

    @staticmethod
    def _tensors(caches: tuple[Any, ...], block_id: int, key: LogicalBlockKey) -> tuple[Any, ...]:
        expected = (key.block_size, key.num_heads, key.head_dim)
        if len(caches) != key.num_layers:
            raise ValueError("vLLM layers do not match KVB1 key")
        names = {1: "torch.float32", 2: "torch.float16", 3: "torch.bfloat16"}
        result: list[Any] = []
        for cache in caches:
            if (
                cache.ndim != 5
                or cache.shape[0] != 2
                or tuple(cache.shape[2:]) != expected
                or names.get(key.dtype) != str(cache.dtype)
                or not 0 <= block_id < cache.shape[1]
            ):
                raise ValueError("expected a homogeneous full-attention (2, blocks, N, H, D) cache")
            result.extend((cache[0, block_id], cache[1, block_id]))
        return tuple(result)

    def _release(self, lease_ids: Sequence[int], epoch: int) -> None:
        self._cleanup.release(self.client, lease_ids, epoch)

    def load(self, task: LoadRequest, rank_index: int, caches: tuple[Any, ...]) -> set[int]:
        """Hand off each block before DMA, or invalidate the unverified tail."""
        rank = task.ranks[rank_index]
        try:
            hello = self.client.hello()
            if hello.kv_mode == "disabled" or hello.boot_epoch_id != rank.epoch:
                return set(task.block_ids)
            self.arenas.sync_epoch(hello)
        except Exception:
            logger.debug("Could not map the leased epoch", exc_info=True)
            return set(task.block_ids)

        for index, (block_id, key, block) in enumerate(
            zip(task.block_ids, rank.keys, rank.blocks, strict=True)
        ):
            leases: list[HandoffResult] = []
            handled = 0
            try:
                tensors = self._tensors(caches, block_id, key.metadata)
                leases = self.client.handoff(
                    self.namespace,
                    rank.session,
                    [group.read_lease_id for group in block.groups],
                    boot_epoch_id=rank.epoch,
                )
                if (
                    sorted(lease.layer_group_id for lease in leases)
                    != list(range(len(block.groups)))
                    or {lease.read_lease_id for lease in leases}
                    != {group.read_lease_id for group in block.groups}
                    or any(lease.boot_epoch_id != rank.epoch for lease in leases)
                ):
                    raise ValueError("handoff did not return the expected layer groups and epoch")
                for lease in leases:
                    handled += 1
                    self._load_group(lease, key, tensors, len(leases))
            except DmaError as exc:
                if not exc.quiesced:
                    # The worker must terminate before those destination pages can be reused.
                    raise
                self._release([lease.read_lease_id for lease in leases[handled:]], rank.epoch)
                return set(task.block_ids[index:])
            except Exception:
                for lease in leases[handled:]:
                    self._release([lease.read_lease_id], lease.boot_epoch_id)
                self._cleanup.cancel_pending(self.client)
                logger.debug("KV cache load failed for %s", task.request_id, exc_info=True)
                return set(task.block_ids[index:])
        return set()

    def _load_group(
        self, lease: HandoffResult, key: BlockKey, tensors: tuple[Any, ...], groups: int
    ) -> None:
        slot = None
        released = False
        safe = True

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                self._release([lease.read_lease_id], lease.boot_epoch_id)

        try:
            slot = self.arenas.acquire_slot_view(
                lease.boot_epoch_id, lease.arena_id, lease.slot_idx
            )
            raw_header = bytes(slot.header_view)
            header = Kvb1Header.decode(raw_header)
            group = GroupBlockKey.derive(
                key.digest,
                layer_group_id=lease.layer_group_id,
                expected_groups=groups,
                num_layers=key.metadata.num_layers,
            )
            if (
                header.boot_epoch_id != lease.boot_epoch_id
                or header.generation != lease.generation
                or header.crc32 != lease.crc32
                or header.payload_bytes != lease.payload_bytes
                or header.key_digest != group.group_key_digest
                or header.kv_layout != KvLayout.VLLM_V1
                or header.expected_groups != groups
                or header.layer_group_id != group.layer_group_id
                or header.layer_start != group.layer_start
                or header.num_layers_in_group != group.num_layers_in_group
                or header.block_size != key.metadata.block_size
                or header.num_heads != key.metadata.num_heads
                or header.head_dim != key.metadata.head_dim
                or header.dtype != key.metadata.dtype
            ):
                raise ValueError("leased KVB1 header does not match the expected block")
            header.verify_payload_crc(raw_header, slot.payload_view[: lease.payload_bytes])
            start = group.layer_start * 2
            end = start + group.num_layers_in_group * 2
            self.dma.transfer(
                slot, lease.payload_bytes, tensors[start:end], load=True, on_staged_load=release
            )
        except DmaError as exc:
            safe = exc.quiesced
            raise
        finally:
            if safe:
                if slot is not None:
                    slot.release()
                release()

    def save(
        self,
        task: SaveRequest,
        rank_index: int,
        caches: tuple[Any, ...],
        producer_event: Any,
        ready: Callable[[], None],
    ) -> None:
        hello = self.client.hello()
        if hello.kv_mode == "disabled":
            return
        self.arenas.sync_epoch(hello)
        blocks = list(
            zip(task.block_ids, block_keys(task.ranks[rank_index], task.tokens), strict=True)
        )
        for index, (block_id, key) in enumerate(blocks):
            try:
                self._save_block(
                    block_id,
                    key,
                    caches,
                    hello.boot_epoch_id,
                    producer_event,
                    ready if index == len(blocks) - 1 else None,
                )
            except KvNamespaceChangedError:
                logger.debug("Namespace invalidated during KV save for %s", task.request_id)
                break
            except DmaError as exc:
                if not exc.quiesced:
                    raise
                logger.debug("CUDA save aborted for %s", task.request_id, exc_info=True)
                break
            except Exception:
                self._cleanup.cancel_pending(self.client)
                logger.debug("KV save aborted for %s", task.request_id, exc_info=True)
                break

    def _save_block(
        self,
        block_id: int,
        key: BlockKey,
        caches: tuple[Any, ...],
        epoch: int,
        producer_event: Any,
        on_staged_save: Callable[[], None] | None,
    ) -> None:
        tensors = self._tensors(caches, block_id, key.metadata)
        identity = key.metadata
        layer_size = Kvb1Header.checked_payload_bytes(
            1, identity.num_heads, identity.block_size, identity.head_dim, identity.dtype
        )
        active = self.arenas.get_epoch(epoch)
        if active is None:
            raise ValueError("write arena epoch has retired")
        arena_caps = {
            arena.info.size_class: arena.info.max_payload_bytes
            for arena in active.mapped_arenas.values()
        }
        max_layers = max(arena_caps.values(), default=0) // layer_size
        if not max_layers:
            raise ValueError("one vLLM layer does not fit any configured slab class")
        groups = (identity.num_layers + max_layers - 1) // max_layers
        if groups > _BATCH:
            raise ValueError("vLLM block requires more than 256 layer groups")
        largest = ((identity.num_layers + groups - 1) // groups) * layer_size
        size_class = min(cls for cls, capacity in arena_caps.items() if capacity >= largest)
        leases = self.client.alloc(self.namespace, size_class, groups, boot_epoch_id=epoch)
        committed = False
        unsafe_lease = None
        try:
            if len(leases) != groups or any(lease.boot_epoch_id != epoch for lease in leases):
                raise ValueError("write leases belong to a different epoch or group count")
            commits = []
            for gid, lease in enumerate(leases):
                group = GroupBlockKey.derive(
                    key.digest,
                    layer_group_id=gid,
                    expected_groups=groups,
                    num_layers=identity.num_layers,
                )
                start = group.layer_start * 2
                end = start + group.num_layers_in_group * 2
                try:
                    commits.append(
                        self._save_group(
                            lease,
                            identity,
                            group,
                            tensors[start:end],
                            group.num_layers_in_group * layer_size,
                            producer_event,
                            on_staged_save if gid == groups - 1 else None,
                        )
                    )
                except DmaError as exc:
                    if not exc.quiesced:
                        unsafe_lease = lease.lease_id
                    raise
            self.client.commit(
                self.namespace,
                1,
                key.digest,
                groups,
                identity.encode_canonical(),
                commits,
                boot_epoch_id=epoch,
            )
            committed = True
        finally:
            if not committed:
                for lease in leases:
                    self._cleanup.abort(
                        self.client,
                        [lease.lease_id],
                        lease.boot_epoch_id,
                        quiesced=lease.lease_id != unsafe_lease,
                    )

    def _save_group(
        self,
        lease: WriteLeaseHandle,
        identity: LogicalBlockKey,
        group: GroupBlockKey,
        tensors: tuple[Any, ...],
        size: int,
        producer_event: Any,
        on_staged_save: Callable[[], None] | None,
    ) -> CommitGroupInput:
        slot = self.arenas.acquire_slot_view(lease.boot_epoch_id, lease.arena_id, lease.slot_idx)
        safe = True
        try:
            self.dma.transfer(
                slot,
                size,
                tensors,
                load=False,
                producer_event=producer_event,
                on_staged_save=on_staged_save,
            )
            header = Kvb1Header.build(
                key_digest=group.group_key_digest,
                dtype=identity.dtype,
                kv_layout=identity.kv_layout,
                layer_group_id=group.layer_group_id,
                expected_groups=group.expected_groups,
                layer_start=group.layer_start,
                num_layers_in_group=group.num_layers_in_group,
                block_size=identity.block_size,
                num_heads=identity.num_heads,
                head_dim=identity.head_dim,
                boot_epoch_id=lease.boot_epoch_id,
                generation=lease.generation,
                payload=slot.payload_view[:size],
            )
            slot.header_view[:] = header.encode()
            return CommitGroupInput(lease.lease_id, group.layer_group_id, size, header.crc32)
        except DmaError as exc:
            safe = exc.quiesced
            raise
        finally:
            if safe:
                slot.release()

    def close(self) -> None:
        self.dma.close()
        self.arenas.close()
        self._cleanup.close()
