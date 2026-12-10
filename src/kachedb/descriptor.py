"""
Binary codecs for KacheDB KV-cache headers matching ``kachedb-proto-tensor``.

Provides:
- Legacy 64-byte :class:`TensorBlockDescriptor` (backward compatibility).
- Frozen 128-byte little-endian :class:`Kvb1Header` (`C-01`, IEEE 802.3 CRC32).
- Strict :class:`KvTensorDType` (`1=FP32..6=INT8`, rejecting `INT4` and unknown
  dtypes without silent `FP16` fallback).
"""

from __future__ import annotations

import ctypes
import struct
import zlib
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, ClassVar

#: Legacy magic sentinel value: ``KACH`` in little-endian ASCII bytes.
TENSOR_DESCRIPTOR_MAGIC: int = 0x4B41_4348

#: Frozen `KVB1` magic bytes at offset `0..4`.
KVB1_MAGIC: bytes = b"KVB1"
#: Frozen `KVB1` header size in bytes.
KVB1_HEADER_BYTES: int = 128
#: Maximum supported single-slot payload size (2 MiB).
KVB1_MAX_PAYLOAD_BYTES: int = 2 * 1024 * 1024

_KVB1_BODY_STRUCT = struct.Struct("<BBHHHHHHHIIQQ")
_ZERO_44 = b"\x00" * 44


class TensorDType(IntEnum):
    """Original dtype tags in the 64-byte KACH descriptor.

    Matches the dtypes supported by vLLM PagedAttention and PyTorch.
    """

    FP32 = 0
    """32-bit IEEE 754 float (4 bytes per element)."""

    FP16 = 1
    """16-bit IEEE 754 half-precision float (2 bytes per element)."""

    BF16 = 2
    """16-bit brain float (2 bytes per element). Default for LLaMA/Gemma."""

    FP8E4M3 = 3
    """8-bit float, E4M3 encoding (1 byte per element)."""

    FP8E5M2 = 4
    """8-bit float, E5M2 encoding (1 byte per element)."""

    INT8 = 5
    """8-bit signed integer (1 byte per element)."""

    INT4 = 6
    """4-bit integer, packed 2 per byte (0.5 bytes per element)."""

    def element_size_bytes(self) -> int:
        """Return the storage size in bytes for one element of this dtype."""
        if self == TensorDType.FP32:
            return 4
        if self in (TensorDType.FP16, TensorDType.BF16):
            return 2
        return 1  # FP8*, INT8, INT4 (INT4 packs 2 per byte)


class KvTensorDType(IntEnum):
    """Supported numeric precision types for LLM KV-cache tensors (`C-01` / `BR4.2`).

    Discriminant codes `1..6` match Rust ``kachedb-proto-tensor::KvTensorDType``.
    ``INT4`` and unrecognized discriminants are explicitly rejected.
    """

    FP32 = 1
    """32-bit IEEE 754 float (4 bytes per element)."""

    FP16 = 2
    """16-bit IEEE 754 half-precision float (2 bytes per element)."""

    BF16 = 3
    """16-bit brain float (2 bytes per element). Default for LLaMA/Gemma."""

    FP8E4M3 = 4
    """8-bit float, E4M3 encoding (1 byte per element)."""

    FP8E5M2 = 5
    """8-bit float, E5M2 encoding (1 byte per element)."""

    INT8 = 6
    """8-bit signed integer (1 byte per element)."""

    def element_size_bytes(self) -> int:
        """Return the storage size in bytes for one element of this dtype."""
        if self == KvTensorDType.FP32:
            return 4
        if self in (KvTensorDType.FP16, KvTensorDType.BF16):
            return 2
        return 1


class KvLayout(IntEnum):
    """Canonical KV tensor layout discriminant (`C-01`)."""

    NHD = 1
    HND = 2
    VLLM_V1 = 3
    SGLANG_HICACHE = 4


@dataclass(frozen=True, slots=True)
class Kvb1Header:
    """Frozen 128-byte little-endian ``KVB1`` slot header (`C-01`)."""

    key_digest: bytes
    dtype: KvTensorDType
    kv_layout: KvLayout
    layer_group_id: int
    expected_groups: int
    layer_start: int
    num_layers_in_group: int
    block_size: int
    num_heads: int
    head_dim: int
    payload_bytes: int
    boot_epoch_id: int
    generation: int
    crc32: int

    @staticmethod
    def checked_payload_bytes(
        num_layers_in_group: int,
        num_heads: int,
        block_size: int,
        head_dim: int,
        dtype: KvTensorDType,
    ) -> int:
        """Compute checked `2 * num_layers_in_group * num_heads * block_size * head_dim * elem`."""
        if num_layers_in_group <= 0 or num_heads <= 0 or block_size <= 0 or head_dim <= 0:
            raise ValueError("KVB1 geometry dimensions must be >= 1")
        total = (
            2 * num_layers_in_group * num_heads * block_size * head_dim * dtype.element_size_bytes()
        )
        if total > KVB1_MAX_PAYLOAD_BYTES:
            raise ValueError(
                f"KVB1 payload_bytes {total} exceeds max class payload {KVB1_MAX_PAYLOAD_BYTES}"
            )
        return total

    @classmethod
    def build(
        cls,
        *,
        key_digest: bytes,
        dtype: KvTensorDType,
        kv_layout: KvLayout,
        layer_group_id: int,
        expected_groups: int,
        layer_start: int,
        num_layers_in_group: int,
        block_size: int,
        num_heads: int,
        head_dim: int,
        boot_epoch_id: int,
        generation: int,
        payload: bytes | bytearray | memoryview,
    ) -> Kvb1Header:
        """Construct a validated ``Kvb1Header`` with computed IEEE 802.3 CRC32."""
        if len(key_digest) != 32:
            raise ValueError(f"key_digest must be 32 bytes, got {len(key_digest)}")
        try:
            dtype_enum = KvTensorDType(dtype)
        except ValueError as exc:
            raise ValueError(f"Unsupported KVB1 dtype discriminant: {dtype}") from exc
        try:
            layout_enum = KvLayout(kv_layout)
        except ValueError as exc:
            raise ValueError(f"Unsupported KVB1 kv_layout discriminant: {kv_layout}") from exc
        if expected_groups <= 0 or not (0 <= layer_group_id < expected_groups):
            raise ValueError("expected_groups >= 1 and 0 <= layer_group_id < expected_groups")
        expected_payload = cls.checked_payload_bytes(
            num_layers_in_group,
            num_heads,
            block_size,
            head_dim,
            dtype_enum,
        )
        raw_mv = memoryview(payload)
        byte_mv = raw_mv.cast("B")
        try:
            if len(byte_mv) != expected_payload:
                raise ValueError(
                    f"payload_bytes mismatch: expected {expected_payload}, got {len(byte_mv)}"
                )
            draft = cls(
                key_digest=bytes(key_digest),
                dtype=dtype_enum,
                kv_layout=layout_enum,
                layer_group_id=layer_group_id,
                expected_groups=expected_groups,
                layer_start=layer_start,
                num_layers_in_group=num_layers_in_group,
                block_size=block_size,
                num_heads=num_heads,
                head_dim=head_dim,
                payload_bytes=expected_payload,
                boot_epoch_id=boot_epoch_id,
                generation=generation,
                crc32=0,
            )
            raw_wo_crc = draft.encode()[:124]
            crc = zlib.crc32(raw_wo_crc)
            crc = zlib.crc32(byte_mv, crc) & 0xFFFF_FFFF
        finally:
            byte_mv.release()
            raw_mv.release()
        return cls(
            key_digest=draft.key_digest,
            dtype=draft.dtype,
            kv_layout=draft.kv_layout,
            layer_group_id=draft.layer_group_id,
            expected_groups=draft.expected_groups,
            layer_start=draft.layer_start,
            num_layers_in_group=draft.num_layers_in_group,
            block_size=draft.block_size,
            num_heads=draft.num_heads,
            head_dim=draft.head_dim,
            payload_bytes=draft.payload_bytes,
            boot_epoch_id=draft.boot_epoch_id,
            generation=draft.generation,
            crc32=crc,
        )

    def encode(self) -> bytes:
        """Serialize this header into the frozen 128-byte little-endian wire layout."""
        if len(self.key_digest) != 32:
            raise ValueError(f"key_digest must be 32 bytes, got {len(self.key_digest)}")
        prefix = KVB1_MAGIC + struct.pack("<HH", KVB1_HEADER_BYTES, 0) + self.key_digest
        body = _KVB1_BODY_STRUCT.pack(
            int(KvTensorDType(self.dtype)),
            int(KvLayout(self.kv_layout)),
            self.layer_group_id,
            self.expected_groups,
            self.layer_start,
            self.num_layers_in_group,
            self.block_size,
            self.num_heads,
            self.head_dim,
            self.payload_bytes,
            0,  # reserved_u32
            self.boot_epoch_id,
            self.generation,
        )
        return prefix + body + _ZERO_44 + struct.pack("<I", self.crc32)

    @classmethod
    def decode(cls, source: bytes | bytearray | memoryview) -> Kvb1Header:
        """Decode and validate a 128-byte ``KVB1`` header."""
        raw_mv = memoryview(source)
        mv = raw_mv.cast("B")
        try:
            if len(mv) < KVB1_HEADER_BYTES:
                raise ValueError(f"KVB1 header requires 128 bytes, got {len(mv)}")
            if bytes(mv[0:4]) != KVB1_MAGIC:
                raise ValueError(f"Invalid KVB1 magic: {bytes(mv[0:4])!r}")
            header_bytes, flags = struct.unpack_from("<HH", mv, 4)
            if header_bytes != KVB1_HEADER_BYTES:
                raise ValueError(f"Invalid KVB1 header_bytes: {header_bytes}")
            if flags != 0:
                raise ValueError(f"Invalid KVB1 flags: expected 0, got {flags}")

            key_digest = bytes(mv[8:40])
            (
                dtype_raw,
                layout_raw,
                layer_group_id,
                expected_groups,
                layer_start,
                num_layers_in_group,
                block_size,
                num_heads,
                head_dim,
                payload_bytes,
                reserved_u32,
                boot_epoch_id,
                generation,
            ) = _KVB1_BODY_STRUCT.unpack_from(mv, 40)

            try:
                dtype = KvTensorDType(dtype_raw)
            except ValueError as exc:
                raise ValueError(f"Unsupported KVB1 dtype discriminant: {dtype_raw}") from exc

            try:
                kv_layout = KvLayout(layout_raw)
            except ValueError as exc:
                raise ValueError(f"Unsupported KVB1 kv_layout discriminant: {layout_raw}") from exc

            if reserved_u32 != 0:
                raise ValueError(f"Non-zero reserved_u32 at offset 60: {reserved_u32}")
            if bytes(mv[80:124]) != _ZERO_44:
                raise ValueError("Non-zero reserved bytes in offset 80..124")
            if expected_groups <= 0 or layer_group_id >= expected_groups:
                raise ValueError("Invalid layer_group_id / expected_groups")

            computed = cls.checked_payload_bytes(
                num_layers_in_group,
                num_heads,
                block_size,
                head_dim,
                dtype,
            )
            if payload_bytes != computed:
                raise ValueError(
                    f"payload_bytes mismatch: header={payload_bytes}, computed={computed}"
                )

            (crc32,) = struct.unpack_from("<I", mv, 124)
            return cls(
                key_digest=key_digest,
                dtype=dtype,
                kv_layout=kv_layout,
                layer_group_id=layer_group_id,
                expected_groups=expected_groups,
                layer_start=layer_start,
                num_layers_in_group=num_layers_in_group,
                block_size=block_size,
                num_heads=num_heads,
                head_dim=head_dim,
                payload_bytes=payload_bytes,
                boot_epoch_id=boot_epoch_id,
                generation=generation,
                crc32=crc32,
            )
        finally:
            mv.release()
            raw_mv.release()

    def verify_payload_crc(
        self,
        header_bytes: bytes | bytearray | memoryview,
        payload: bytes | bytearray | memoryview,
    ) -> None:
        """Verify IEEE 802.3 CRC32 over ``header_bytes[0..124] || payload[0..payload_bytes]``."""
        raw_hmv = memoryview(header_bytes)
        raw_pmv = memoryview(payload)
        hmv = raw_hmv.cast("B")
        pmv = raw_pmv.cast("B")
        try:
            if len(hmv) < KVB1_HEADER_BYTES:
                raise ValueError(f"KVB1 header requires 128 bytes, got {len(hmv)}")
            if len(pmv) < self.payload_bytes:
                raise ValueError(
                    f"payload shorter than header payload_bytes ({len(pmv)} < {self.payload_bytes})"
                )
            crc = zlib.crc32(hmv[:124])
            crc = zlib.crc32(pmv[: self.payload_bytes], crc) & 0xFFFF_FFFF
            if crc != self.crc32:
                raise ValueError(
                    f"KVB1 CRC32 mismatch: expected 0x{self.crc32:08x}, actual 0x{crc:08x}"
                )
        finally:
            pmv.release()
            hmv.release()
            raw_pmv.release()
            raw_hmv.release()


class TensorBlockDescriptor(ctypes.Structure):
    """64-byte cache-line aligned legacy descriptor at the start of a KV-cache slab block."""

    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("layer_id", ctypes.c_uint16),
        ("num_layers", ctypes.c_uint16),
        ("block_size", ctypes.c_uint16),
        ("num_heads", ctypes.c_uint16),
        ("head_dim", ctypes.c_uint16),
        ("dtype", ctypes.c_uint8),
        ("_reserved", ctypes.c_uint8 * 7),
        ("sequence_prefix_hash", ctypes.c_uint64),
        ("payload_bytes", ctypes.c_uint32),
        ("_cacheline_pad", ctypes.c_uint8 * 28),
    ]

    def is_valid(self) -> bool:
        """Return ``True`` if the magic sentinel matches ``0x4B414348``."""
        return bool(self.magic == TENSOR_DESCRIPTOR_MAGIC)

    def compute_shape(self) -> tuple[int, int, int, int, int]:
        """Return the 5D tensor shape: ``(2, num_layers, num_heads, block_size, head_dim)``."""
        return (
            2,
            int(self.num_layers),
            int(self.num_heads),
            int(self.block_size),
            int(self.head_dim),
        )

    def to_bytes(self) -> bytes:
        """Serialize the 64-byte descriptor to raw bytes."""
        return bytes(self)

    @classmethod
    def from_bytes(cls, source: bytes) -> TensorBlockDescriptor:
        """Construct a descriptor from a 64-byte buffer."""
        if len(source) < 64:
            raise ValueError(f"Descriptor requires 64 bytes, got {len(source)}")
        obj = cls()
        ctypes.memmove(ctypes.byref(obj), source[:64], 64)
        return obj


class TensorCodec:
    """Serialize PyTorch tensors with the original ``KACH`` dtype tags."""

    _DTYPE_MAP: ClassVar[dict[Any, tuple[TensorDType, int]]] = {}

    @classmethod
    def _init_map(cls) -> None:
        if cls._DTYPE_MAP:
            return
        try:
            import torch

            mapping: dict[Any, tuple[TensorDType, int]] = {
                torch.float32: (TensorDType.FP32, 4),
                torch.float16: (TensorDType.FP16, 2),
                torch.bfloat16: (TensorDType.BF16, 2),
                torch.int8: (TensorDType.INT8, 1),
                torch.uint8: (TensorDType.FP8E4M3, 1),
            }
            if hasattr(torch, "float8_e4m3fn"):
                mapping[torch.float8_e4m3fn] = (TensorDType.FP8E4M3, 1)
            if hasattr(torch, "float8_e5m2"):
                mapping[torch.float8_e5m2] = (TensorDType.FP8E5M2, 1)
            cls._DTYPE_MAP = mapping
        except ImportError:
            pass

    @classmethod
    def serialize_tensor(cls, tensor: Any) -> tuple[bytes, TensorDType, int]:
        """Convert a contiguous PyTorch tensor into raw memory bytes.

        Raises
        ------
        ValueError
            If ``tensor.dtype`` is unsupported.
        """
        cls._init_map()
        import torch

        dtype_info = cls._DTYPE_MAP.get(tensor.dtype)
        if dtype_info is None:
            raise ValueError(
                f"Unsupported tensor dtype '{tensor.dtype}': supported dtypes are "
                "float32, float16, bfloat16, float8_e4m3fn, float8_e5m2, int8"
            )
        dtype_enum, bytes_per_elem = dtype_info
        t = tensor.detach().contiguous().cpu()

        if t.dtype in (
            torch.bfloat16,
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e5m2", None),
        ):
            raw_bytes = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        else:
            raw_bytes = t.numpy().tobytes()

        return raw_bytes, dtype_enum, bytes_per_elem

    @classmethod
    def deserialize_tensor(
        cls,
        buffer: bytearray | memoryview | bytes,
        offset: int,
        shape: tuple[int, ...],
        dtype: Any,
        device: str = "cpu",
    ) -> Any:
        """Construct a zero-copy PyTorch tensor from raw memory buffer."""
        cls._init_map()
        import numpy as np
        import torch

        if dtype not in cls._DTYPE_MAP:
            raise ValueError(f"Unsupported tensor dtype: {dtype}")

        if isinstance(buffer, bytes) or getattr(buffer, "readonly", False):
            buffer = bytearray(buffer)

        num_elements = int(np.prod(shape))

        tensor = (
            torch.frombuffer(
                buffer,
                dtype=dtype,
                count=num_elements,
                offset=offset,
            )
            .reshape(shape)
            .clone()
        )

        if device != "cpu" and torch.cuda.is_available():
            tensor = tensor.to(device, non_blocking=True)

        return tensor
