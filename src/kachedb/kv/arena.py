"""
Per-boot shared-memory ``ArenaRegistry``, ``MappedArenaEpoch`` lifecycle, and
ref-counted ``SlotViewGuard`` with ``ArenaEpochLifecycleHook`` support (`C-05`, `BR3.4`).
"""

from __future__ import annotations

import contextlib
import mmap
import os
import stat
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Protocol, overload

from kachedb.descriptor import KVB1_HEADER_BYTES, Kvb1Header
from kachedb.exceptions import ProtocolError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import TracebackType

    from kachedb.kv.client import HelloInfo

_SIZE_CLASS_GEOMETRY: dict[int, tuple[int, int]] = {
    # size_class -> (slot_stride, class_max_payload)
    0: (69632, 65536),
    1: (266240, 262144),
    2: (2101248, 2097152),
}
_RETAINED_MAPPINGS_LOCK = threading.Lock()
_RETAINED_MAPPINGS: dict[int, tuple[ArenaRegistry, MappedArenaEpoch]] = {}


class RolloverState(str, Enum):
    """Lifecycle state of a client-mapped arena epoch (`entities.md`)."""

    ACTIVE = "Active"
    DRAINING = "Draining"
    UNMAPPED = "Unmapped"
    RETAINED_UNQUIESCED = "RetainedUnquiesced"


@dataclass(frozen=True, slots=True)
class ArenaInfo:
    """Single arena descriptor negotiated via ``KVHELLO`` (`C-03`)."""

    arena_id: int
    size_class: int
    shm_path: str
    total_bytes: int
    slots_base_offset: int
    slot_stride: int
    slot_count: int
    header_bytes: int
    payload_offset: int

    def validate_geometry(self) -> None:
        if self.arena_id < 0:
            raise ProtocolError(f"Invalid negative arena_id: {self.arena_id}")
        if self.size_class not in _SIZE_CLASS_GEOMETRY:
            raise ProtocolError(
                f"Invalid arena size_class {self.size_class} (expected one of 0, 1, 2)"
            )
        expected_stride, class_max_payload = _SIZE_CLASS_GEOMETRY[self.size_class]
        if self.slots_base_offset != 4096:
            raise ProtocolError(
                f"Invalid arena slots_base_offset {self.slots_base_offset} (expected 4096)"
            )
        if self.header_bytes != KVB1_HEADER_BYTES:
            raise ProtocolError(
                f"Invalid arena header_bytes {self.header_bytes} (expected {KVB1_HEADER_BYTES})"
            )
        if self.payload_offset != 4096:
            raise ProtocolError(
                f"Invalid arena payload_offset {self.payload_offset} (expected 4096)"
            )
        if self.slot_stride != expected_stride:
            raise ProtocolError(
                f"Invalid arena slot_stride {self.slot_stride} for size_class={self.size_class} "
                f"(expected {expected_stride})"
            )
        if self.payload_offset + class_max_payload > self.slot_stride:
            raise ProtocolError(
                f"Invalid arena payload bounds: payload_offset({self.payload_offset}) + "
                f"class_max_payload({class_max_payload}) > slot_stride({self.slot_stride})"
            )
        expected_total = self.slots_base_offset + self.slot_count * self.slot_stride
        if self.slot_count <= 0 or self.slot_stride <= self.payload_offset:
            raise ProtocolError(
                f"Invalid arena slot_count={self.slot_count} slot_stride={self.slot_stride}"
            )
        if expected_total != self.total_bytes:
            raise ProtocolError(
                f"Malformed arena geometry for arena_id={self.arena_id}: "
                f"slots_base_offset({self.slots_base_offset}) + "
                f"slot_count({self.slot_count}) * slot_stride({self.slot_stride}) "
                f"!= total_bytes({self.total_bytes})"
            )

    @property
    def max_payload_bytes(self) -> int:
        return self.slot_stride - self.payload_offset


@dataclass(slots=True)
class MappedArena:
    """Single read/write ``MAP_SHARED`` memory mapping for one arena."""

    info: ArenaInfo
    buf: mmap.mmap
    closed: bool = False

    def close(self) -> None:
        if not self.closed:
            self.buf.close()
            self.closed = True


@dataclass(slots=True)
class MappedArenaEpoch:
    """Client-mapped `/dev/shm` arena set for one server ``boot_epoch_id`` (`C-05`)."""

    boot_epoch_id: int
    mapped_arenas: dict[int, MappedArena] = field(default_factory=dict)
    active_cpu_views: int = 0
    cuda_registered: bool = False
    rollover_state: RolloverState = RolloverState.ACTIVE
    _unmapping: bool = False


class ArenaEpochLifecycleHook(Protocol):
    """Optional CUDA/DMA lifecycle hook invoked around arena map and unmap (`C-05`)."""

    def on_post_map(self, epoch: MappedArenaEpoch) -> None:
        """Called after CPU ``mmap`` succeeds (e.g. ``cudaHostRegister`` in U4)."""
        ...

    def on_pre_unmap(self, epoch: MappedArenaEpoch) -> bool:
        """Called when ``active_cpu_views == 0`` before ``munmap``.

        Returning ``False`` retains the old mapping un-unmapped (`RetainedUnquiesced`)
        rather than risking DMA corruption / ``SIGSEGV``.
        """
        ...


class SlotViewGuard:
    """Reference-counted zero-copy view into one shared-memory KV slot.

    Holding this guard prevents ``ArenaRegistry`` from calling ``munmap`` on the
    underlying ``MappedArenaEpoch`` during server restarts/rollovers.
    """

    __slots__ = (
        "_arena",
        "_epoch",
        "_header_view",
        "_lock",
        "_payload_view",
        "_registry",
        "_released",
        "arena_id",
        "boot_epoch_id",
        "slot_idx",
        "slot_offset",
    )

    def __init__(
        self,
        registry: ArenaRegistry,
        epoch: MappedArenaEpoch,
        arena: MappedArena,
        slot_idx: int,
    ) -> None:
        self._registry = registry
        self._epoch = epoch
        self._arena = arena
        self._lock = threading.Lock()
        self.boot_epoch_id = epoch.boot_epoch_id
        self.arena_id = arena.info.arena_id
        self.slot_idx = slot_idx
        self.slot_offset = arena.info.slots_base_offset + slot_idx * arena.info.slot_stride
        mv = memoryview(arena.buf)
        try:
            hdr_start = self.slot_offset
            hdr_end = hdr_start + KVB1_HEADER_BYTES
            pay_start = self.slot_offset + arena.info.payload_offset
            pay_end = self.slot_offset + arena.info.slot_stride
            self._header_view: memoryview | None = mv[hdr_start:hdr_end]
            self._payload_view: memoryview | None = mv[pay_start:pay_end]
        finally:
            mv.release()
        self._released = False

    @property
    def header_view(self) -> memoryview:
        if self._released or self._header_view is None:
            raise RuntimeError("SlotViewGuard has already been released")
        return self._header_view

    @property
    def payload_view(self) -> memoryview:
        if self._released or self._payload_view is None:
            raise RuntimeError("SlotViewGuard has already been released")
        return self._payload_view

    def write_kvb1(
        self,
        header: Kvb1Header,
        payload: bytes | bytearray | memoryview,
    ) -> None:
        """Write payload at ``+4096`` followed by 128-byte ``KVB1`` header at ``+0``."""
        if header.boot_epoch_id != self.boot_epoch_id:
            raise ValueError(
                f"KVB1 boot_epoch_id mismatch: "
                f"header={header.boot_epoch_id} expected={self.boot_epoch_id}"
            )
        raw_mv = memoryview(payload)
        byte_mv = raw_mv.cast("B")
        try:
            pay_len = len(byte_mv)
            if pay_len != header.payload_bytes:
                raise ValueError(
                    f"payload length {pay_len} != header.payload_bytes {header.payload_bytes}"
                )
            if pay_len > self._arena.info.max_payload_bytes:
                raise ValueError(
                    f"payload length {pay_len} exceeds arena max "
                    f"{self._arena.info.max_payload_bytes}"
                )
            self.payload_view[:pay_len] = byte_mv
            self.header_view[:KVB1_HEADER_BYTES] = header.encode()
        finally:
            byte_mv.release()
            raw_mv.release()

    def read_and_verify_kvb1(self, expected_generation: int) -> tuple[Kvb1Header, bytes]:
        """Copy header + payload from shared memory and verify epoch, generation, and CRC32."""
        hdr_raw = bytes(self.header_view[:KVB1_HEADER_BYTES])
        hdr = Kvb1Header.decode(hdr_raw)
        if hdr.boot_epoch_id != self.boot_epoch_id:
            raise ValueError(
                f"KVB1 boot_epoch_id mismatch: "
                f"header={hdr.boot_epoch_id} expected={self.boot_epoch_id}"
            )
        if hdr.generation != expected_generation:
            raise ValueError(
                f"KVB1 generation mismatch: header={hdr.generation} expected={expected_generation}"
            )
        if hdr.payload_bytes > self._arena.info.max_payload_bytes:
            raise ValueError("KVB1 payload_bytes exceeds arena slot payload capacity")
        payload_bytes = bytes(self.payload_view[: hdr.payload_bytes])
        hdr.verify_payload_crc(hdr_raw, payload_bytes)
        return hdr, payload_bytes

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            hdr = self._header_view
            pay = self._payload_view
            self._header_view = None
            self._payload_view = None
        if hdr is not None:
            hdr.release()
        if pay is not None:
            pay.release()
        self._registry._release_slot_view(self._epoch)

    def __enter__(self) -> SlotViewGuard:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()


class ArenaRegistry:
    """Manages client-side ``mmap`` arenas across server ``boot_epoch_id`` rollovers (`C-05`)."""

    def __init__(self, hook: ArenaEpochLifecycleHook | None = None) -> None:
        self._hook = hook
        self._lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._active_epoch: MappedArenaEpoch | None = None
        self._epochs: dict[int, MappedArenaEpoch] = {}

    @property
    def active_epoch(self) -> MappedArenaEpoch | None:
        with self._lock:
            return self._active_epoch

    def get_epoch(self, boot_epoch_id: int) -> MappedArenaEpoch | None:
        with self._lock:
            return self._epochs.get(boot_epoch_id)

    @overload
    def sync_epoch(self, boot_epoch_or_hello: HelloInfo) -> MappedArenaEpoch: ...

    @overload
    def sync_epoch(
        self,
        boot_epoch_or_hello: int,
        arenas: Sequence[ArenaInfo],
    ) -> MappedArenaEpoch: ...

    def sync_epoch(
        self,
        boot_epoch_or_hello: HelloInfo | int,
        arenas: Sequence[ArenaInfo] | None = None,
    ) -> MappedArenaEpoch:
        """Validate and map arenas for ``boot_epoch_id``, draining any prior epoch (`BR3.4`).

        Accepts either ``sync_epoch(hello_info)`` or ``sync_epoch(boot_epoch_id, arenas)``.
        """
        if arenas is None:
            if isinstance(boot_epoch_or_hello, int) or not (
                hasattr(boot_epoch_or_hello, "boot_epoch_id")
                and hasattr(boot_epoch_or_hello, "arenas")
            ):
                raise TypeError("sync_epoch expects (hello_info) or (boot_epoch_id, arenas)")
            boot_epoch_id = int(boot_epoch_or_hello.boot_epoch_id)
            arena_list = list(boot_epoch_or_hello.arenas)
        else:
            if not isinstance(boot_epoch_or_hello, int) or isinstance(boot_epoch_or_hello, bool):
                raise TypeError("boot_epoch_id must be an int when arenas are provided")
            boot_epoch_id = boot_epoch_or_hello
            arena_list = list(arenas)

        if boot_epoch_id <= 0:
            raise ProtocolError(f"Invalid boot_epoch_id: {boot_epoch_id}")

        seen_ids: set[int] = set()
        for info in arena_list:
            info.validate_geometry()
            if info.arena_id in seen_ids:
                raise ProtocolError(f"Duplicate arena_id {info.arena_id} in epoch {boot_epoch_id}")
            seen_ids.add(info.arena_id)

        with self._sync_lock:
            with self._lock:
                existing = self._epochs.get(boot_epoch_id)
                if existing is not None and existing.rollover_state == RolloverState.ACTIVE:
                    return existing

            mapped: dict[int, MappedArena] = {}
            try:
                for info in arena_list:
                    mapped[info.arena_id] = _open_and_mmap_arena(info)
            except Exception:
                for ma in mapped.values():
                    with contextlib.suppress(Exception):
                        ma.close()
                raise

            new_epoch = MappedArenaEpoch(
                boot_epoch_id=boot_epoch_id,
                mapped_arenas=mapped,
                active_cpu_views=0,
                cuda_registered=False,
                rollover_state=RolloverState.ACTIVE,
            )

            # Invoke optional lifecycle hook (`on_post_map`). Failure degrades cleanly to CPU-only!
            if self._hook is not None:
                try:
                    self._hook.on_post_map(new_epoch)
                    new_epoch.cuda_registered = True
                except Exception:
                    new_epoch.cuda_registered = False

            with self._lock:
                prev = self._active_epoch
                if prev is not None:
                    prev.rollover_state = RolloverState.DRAINING
                self._active_epoch = new_epoch
                self._epochs[boot_epoch_id] = new_epoch
            if prev is not None:
                self._try_unmap_epoch(prev)
            return new_epoch

    def acquire_slot_view(
        self,
        boot_epoch_id: int,
        arena_id: int,
        slot_idx: int,
    ) -> SlotViewGuard:
        """Acquire a ref-counted zero-copy :class:`SlotViewGuard` for one slot."""
        with self._lock:
            epoch = self._epochs.get(boot_epoch_id)
            if epoch is None or epoch.rollover_state != RolloverState.ACTIVE:
                raise KeyError(f"Arena epoch {boot_epoch_id} is not active")
            arena = epoch.mapped_arenas.get(arena_id)
            if arena is None or arena.closed:
                raise KeyError(f"Arena {arena_id} not found in epoch {boot_epoch_id}")
            if not (0 <= slot_idx < arena.info.slot_count):
                raise IndexError(
                    f"slot_idx {slot_idx} out of range for arena {arena_id} "
                    f"(slot_count={arena.info.slot_count})"
                )
            epoch.active_cpu_views += 1

        try:
            return SlotViewGuard(self, epoch, arena, slot_idx)
        except Exception:
            self._release_slot_view(epoch)
            raise

    def _release_slot_view(self, epoch: MappedArenaEpoch) -> None:
        should_try_unmap = False
        with self._lock:
            epoch.active_cpu_views = max(0, epoch.active_cpu_views - 1)
            if epoch.rollover_state == RolloverState.DRAINING and epoch.active_cpu_views == 0:
                should_try_unmap = True
        if should_try_unmap:
            self._try_unmap_epoch(epoch)

    def try_finalize_draining(self) -> None:
        """Retry ``on_pre_unmap`` on any draining/retained epochs with zero active CPU views."""
        with self._lock:
            candidates = [
                ep
                for ep in self._epochs.values()
                if ep.rollover_state in (RolloverState.DRAINING, RolloverState.RETAINED_UNQUIESCED)
                and ep.active_cpu_views == 0
            ]
        for ep in candidates:
            self._try_unmap_epoch(ep)

    @staticmethod
    def try_finalize_retained() -> None:
        """Retry quiescence checks for process-retained mappings, including closed registries."""
        with _RETAINED_MAPPINGS_LOCK:
            retained = list(_RETAINED_MAPPINGS.values())
        for registry, epoch in retained:
            registry._try_unmap_epoch(epoch)

    def _try_unmap_epoch(self, epoch: MappedArenaEpoch) -> None:
        with self._lock:
            if (
                epoch.active_cpu_views > 0
                or epoch.rollover_state == RolloverState.UNMAPPED
                or epoch._unmapping
            ):
                return
            epoch._unmapping = True

        try:
            if self._hook is not None:
                try:
                    quiesced = bool(self._hook.on_pre_unmap(epoch))
                except Exception:
                    quiesced = False
                if not quiesced:
                    with self._lock:
                        self._retain_epoch(epoch)
                    return

            with self._lock:
                current_state: RolloverState = epoch.rollover_state
                if epoch.active_cpu_views > 0 or current_state == RolloverState.UNMAPPED:
                    return
                epoch.cuda_registered = False
                had_buffer_error = False
                for ma in epoch.mapped_arenas.values():
                    try:
                        ma.close()
                    except BufferError:
                        had_buffer_error = True
                if had_buffer_error:
                    self._retain_epoch(epoch)
                    return
                epoch.rollover_state = RolloverState.UNMAPPED
                with _RETAINED_MAPPINGS_LOCK:
                    _RETAINED_MAPPINGS.pop(id(epoch), None)
                if self._active_epoch is epoch:
                    self._active_epoch = None
        finally:
            with self._lock:
                epoch._unmapping = False

    def _retain_epoch(self, epoch: MappedArenaEpoch) -> None:
        epoch.rollover_state = RolloverState.RETAINED_UNQUIESCED
        with _RETAINED_MAPPINGS_LOCK:
            _RETAINED_MAPPINGS[id(epoch)] = (self, epoch)

    def close(self) -> None:
        """Transition all epochs to ``Draining`` and unmap every quiesced epoch."""
        with self._lock:
            self._active_epoch = None
            epochs = list(self._epochs.values())
            for ep in epochs:
                if ep.rollover_state == RolloverState.ACTIVE:
                    ep.rollover_state = RolloverState.DRAINING
        for ep in epochs:
            self._try_unmap_epoch(ep)


def _open_and_mmap_arena(info: ArenaInfo) -> MappedArena:
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | os.O_CLOEXEC
    fd = os.open(info.shm_path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ProtocolError(f"Arena path '{info.shm_path}' is not a regular file")
        if st.st_uid != os.geteuid():
            raise PermissionError(
                f"Arena path '{info.shm_path}' UID {st.st_uid} != client EUID {os.geteuid()}"
            )
        if (st.st_mode & 0o077) != 0:
            raise PermissionError(
                f"Arena path '{info.shm_path}' has unsafe mode {oct(stat.S_IMODE(st.st_mode))} "
                "(must not be group/world accessible)"
            )
        if st.st_size != info.total_bytes:
            raise ProtocolError(
                f"Arena '{info.shm_path}' file size {st.st_size} != expected {info.total_bytes}"
            )
        buf = mmap.mmap(
            fd,
            info.total_bytes,
            mmap.MAP_SHARED,
            mmap.PROT_READ | mmap.PROT_WRITE,
        )
        return MappedArena(info=info, buf=buf)
    finally:
        os.close(fd)
