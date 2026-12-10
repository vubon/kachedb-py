"""CUDA copies for leased KVB1 payloads. Call the blocking methods on a host worker."""

from __future__ import annotations

import ctypes
import logging
import threading
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .arena import MappedArenaEpoch, SlotViewGuard

logger = logging.getLogger(__name__)


class Submission(str, Enum):
    PRE_SUBMIT = "PreSubmit"
    SUBMITTED = "Submitted"
    UNKNOWN = "Unknown"


class DmaError(RuntimeError):
    def __init__(self, submission: Submission, *, quiesced: bool) -> None:
        super().__init__(f"CUDA transfer failed ({submission.value}, quiesced={quiesced})")
        self.submission = submission
        self.quiesced = quiesced


class StagingExhaustedError(RuntimeError):
    """The requested pinned bytes exceed the worker's staging budget."""


@dataclass(slots=True)
class PinnedBuffer:
    owner: Any
    view: memoryview


class CudaBackend(Protocol):
    """Small injectable boundary for executing real or mocked CUDA copies."""

    def register(self, address: int, size: int) -> bool: ...
    def unregister(self, address: int) -> bool: ...
    def pin(self, size: int) -> PinnedBuffer: ...
    def stream(self) -> Any: ...
    def event(self) -> Any: ...
    def wait(self, stream: Any, event: Any) -> None: ...
    def record(self, stream: Any, event: Any) -> None: ...
    def finish(self, event: Any) -> None: ...
    def fence(self, stream: Any) -> None: ...
    def copy(
        self, stream: Any, host: memoryview, tensors: Sequence[Any], *, load: bool
    ) -> None: ...


class TorchCudaBackend:
    """PyTorch copies on a dedicated stream and optional CUDA host registration."""

    def __init__(self, device: Any) -> None:
        import torch

        self._torch = torch
        self._device = device
        runtime = None
        for lib_name in ("libcudart.so.12", None):
            try:
                candidate = ctypes.CDLL(lib_name)
                candidate.cudaHostRegister.argtypes = (
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_uint,
                )
                candidate.cudaHostRegister.restype = ctypes.c_int
                candidate.cudaHostUnregister.argtypes = (ctypes.c_void_p,)
                candidate.cudaHostUnregister.restype = ctypes.c_int
                runtime = candidate
                break
            except (OSError, AttributeError):
                continue
        self._runtime = runtime

    def register(self, address: int, size: int) -> bool:
        # Portable registration makes the mapping visible to every CUDA context.
        if self._runtime is None:
            return False
        with self._torch.cuda.device(self._device):
            return int(self._runtime.cudaHostRegister(address, size, 1)) == 0

    def unregister(self, address: int) -> bool:
        if self._runtime is None:
            return False
        with self._torch.cuda.device(self._device):
            return int(self._runtime.cudaHostUnregister(address)) == 0

    def pin(self, size: int) -> PinnedBuffer:
        tensor = self._torch.empty(size, dtype=self._torch.uint8, pin_memory=True)
        return PinnedBuffer(tensor, memoryview(cast("Any", tensor.numpy())))

    def stream(self) -> Any:
        return self._torch.cuda.Stream(device=self._device)  # type: ignore[no-untyped-call]

    def event(self) -> Any:
        return self._torch.cuda.Event()  # type: ignore[no-untyped-call]

    def producer_event(self) -> Any:
        event = self.event()
        event.record(self._torch.cuda.current_stream(self._device))
        return event

    def wait(self, stream: Any, event: Any) -> None:
        stream.wait_event(event)

    def record(self, stream: Any, event: Any) -> None:
        event.record(stream)

    def finish(self, event: Any) -> None:
        event.synchronize()

    def fence(self, stream: Any) -> None:
        stream.synchronize()

    def copy(self, stream: Any, host: memoryview, tensors: Sequence[Any], *, load: bool) -> None:
        offset = 0
        with self._torch.inference_mode(), self._torch.cuda.stream(stream):
            for device_tensor in tensors:
                size = device_tensor.numel() * device_tensor.element_size()
                cpu_tensor = self._torch.frombuffer(
                    host[offset : offset + size], dtype=device_tensor.dtype
                ).view(device_tensor.shape)
                if load:
                    device_tensor.copy_(cpu_tensor, non_blocking=True)
                else:
                    cpu_tensor.copy_(device_tensor, non_blocking=True)
                offset += size


# A failed stream fence leaves these buffers owned until process teardown.
_UNQUIESCED: list[tuple[object, ...]] = []


class CudaDma:
    """Arena lifecycle hook and paired SHM/staging transport."""

    def __init__(self, backend: CudaBackend, *, staging_max_bytes: int = 512 * 1024**2) -> None:
        if staging_max_bytes < 0:
            raise ValueError("staging budget must be nonnegative")
        self._backend = backend
        self._stream = backend.stream()
        self._staging_max_bytes = staging_max_bytes
        self._staging_bytes = 0
        self._pooled_bytes = 0
        self._staging_pool: dict[int, list[PinnedBuffer]] = {}
        self._staging_lock = threading.Lock()
        self._registered: dict[int, dict[int, int]] = {}
        self._registration_lock = threading.Lock()
        self._broken = False
        self.staging_exhausted_drops = 0
        self.dma_presubmit_errors = 0
        self.dma_postsubmit_quarantines = 0

    def _acquire_staging(self, size: int) -> PinnedBuffer:
        with self._staging_lock:
            bucket = self._staging_pool.get(size)
            if bucket:
                buf = bucket.pop()
                if not bucket:
                    self._staging_pool.pop(size, None)
                self._pooled_bytes -= size
                self._staging_bytes += size
                return buf
            if self._staging_bytes + size > self._staging_max_bytes:
                self.staging_exhausted_drops += 1
                raise StagingExhaustedError("pinned staging budget exhausted")
            while (
                self._staging_bytes + self._pooled_bytes + size > self._staging_max_bytes
                and self._staging_pool
            ):
                pooled_size, pooled_bucket = next(iter(self._staging_pool.items()))
                evicted = pooled_bucket.pop()
                if not pooled_bucket:
                    self._staging_pool.pop(pooled_size, None)
                evicted.view.release()
                # Drop the pin owner before making its budget available to another caller.
                del evicted
                self._pooled_bytes -= pooled_size
            self._staging_bytes += size
        try:
            return self._backend.pin(size)
        except Exception:
            with self._staging_lock:
                self._staging_bytes -= size
            raise

    def _release_staging(self, size: int, buf: PinnedBuffer) -> None:
        return_to_pool = False
        with self._staging_lock:
            self._staging_bytes -= size
            if (
                not self._broken
                and self._staging_bytes + self._pooled_bytes + size <= self._staging_max_bytes
            ):
                self._staging_pool.setdefault(size, []).append(buf)
                self._pooled_bytes += size
                return_to_pool = True
        if not return_to_pool:
            buf.view.release()

    def close(self) -> None:
        with self._staging_lock:
            pooled = [buf for bucket in self._staging_pool.values() for buf in bucket]
            self._staging_pool.clear()
            self._pooled_bytes = 0
        for buf in pooled:
            buf.view.release()

    @property
    def dma_path(self) -> str:
        with self._registration_lock:
            return "direct_shm" if any(self._registered.values()) else "pinned_staging"

    def on_post_map(self, epoch: MappedArenaEpoch) -> None:
        with self._registration_lock:
            registered = self._registered.setdefault(epoch.boot_epoch_id, {})
            try:
                if not self._broken:
                    for arena_id, arena in epoch.mapped_arenas.items():
                        if arena_id in registered:
                            continue
                        address = ctypes.addressof(ctypes.c_ubyte.from_buffer(arena.buf))
                        if self._backend.register(address, arena.info.total_bytes):
                            registered[arena_id] = address
            except Exception:
                logger.debug("Using staging for unregistered arenas", exc_info=True)
            finally:
                epoch.cuda_registered = bool(registered)

    def on_pre_unmap(self, epoch: MappedArenaEpoch) -> bool:
        with self._registration_lock:
            registered = self._registered.get(epoch.boot_epoch_id, {})
            for arena_id, address in tuple(registered.items()):
                if self._backend.unregister(address):
                    del registered[arena_id]
            if registered:
                return False
            self._registered.pop(epoch.boot_epoch_id, None)
            epoch.cuda_registered = False
            return True

    def is_direct(self, slot: SlotViewGuard) -> bool:
        with self._registration_lock:
            return slot.arena_id in self._registered.get(slot.boot_epoch_id, {})

    def transfer(
        self,
        slot: SlotViewGuard,
        size: int,
        tensors: Sequence[Any],
        *,
        load: bool,
        producer_event: Any = None,
        on_staged_load: Callable[[], None] | None = None,
        on_staged_save: Callable[[], None] | None = None,
    ) -> None:
        """Copy a payload and return only once the transfer event has completed.

        For staged loads the optional callback releases the read hold after the
        host copy. For staged saves it can free GPU pages after D2H, while the
        pinned buffer still owns the bytes needed for the SHM write.
        """
        if self._broken:
            self.dma_presubmit_errors += 1
            raise DmaError(Submission.PRE_SUBMIT, quiesced=True)
        if size <= 0 or size > len(slot.payload_view):
            self.dma_presubmit_errors += 1
            raise ValueError("DMA payload is outside the slot")
        if size != sum(int(t.numel()) * int(t.element_size()) for t in tensors):
            self.dma_presubmit_errors += 1
            raise ValueError("CUDA tensor geometry does not match KVB1 payload length")
        direct = self.is_direct(slot)
        staging: PinnedBuffer | None = None
        submission = Submission.PRE_SUBMIT
        transfer_done = False
        retained = False
        try:
            if direct:
                host = slot.payload_view[:size]
            else:
                staging = self._acquire_staging(size)
                host = staging.view
                if load:
                    host[:] = slot.payload_view[:size]
                    if on_staged_load is not None:
                        on_staged_load()
            event = self._backend.event()
            if producer_event is not None:
                self._backend.wait(self._stream, producer_event)
            submission = Submission.UNKNOWN
            self._backend.copy(self._stream, host, tensors, load=load)
            submission = Submission.SUBMITTED
            self._backend.record(self._stream, event)
            self._backend.finish(event)
            # Any subsequent failure is safe with respect to this transfer.
            submission = Submission.PRE_SUBMIT
            transfer_done = True
            if staging is not None and not load:
                if on_staged_save is not None:
                    on_staged_save()
                slot.payload_view[:size] = host
        except Exception as exc:
            if submission is Submission.PRE_SUBMIT:
                if not transfer_done:
                    self.dma_presubmit_errors += 1
                raise
            try:
                self._backend.fence(self._stream)
            except Exception:
                retained = True
                self._broken = True
                self.dma_postsubmit_quarantines += 1
                _UNQUIESCED.append((self, slot, host, staging, tuple(tensors), producer_event))
                logger.exception("CUDA stream fence failed, retaining leased buffers")
            raise DmaError(submission, quiesced=not retained) from exc
        finally:
            if staging is not None and not retained:
                self._release_staging(size, staging)
