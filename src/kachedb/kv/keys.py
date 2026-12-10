"""
Canonical BLAKE3 KV-cache key derivations (`KVEC1`, `KVL1`, `KVS2`, `KVG1`)
and deterministic Mode A/B layer-group partitioning (`C-01`).

``blake3`` is imported lazily so importing core ``kachedb`` remains strictly
``numpy``-only (`C-05`, `BR10.1`).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from kachedb.descriptor import KvLayout, KvTensorDType

DOMAIN_EXEC_CONFIG: bytes = b"KVEC1"
DOMAIN_LOGICAL_V1: bytes = b"KVL1"
DOMAIN_SGLANG_V2: bytes = b"KVS2"
DOMAIN_GROUP_V1: bytes = b"KVG1"
_ZERO_32: bytes = b"\x00" * 32


def _require_blake3() -> Any:
    try:
        import blake3
    except ImportError as exc:
        raise ImportError(
            "blake3 is required for kachedb.kv key derivation. "
            "Install it with: pip install 'kachedb[kv]'"
        ) from exc
    return blake3


class EngineScheme(IntEnum):
    """Canonical KV engine block-keying scheme (`C-01`)."""

    VLLM_FIXED_BLOCK = 1
    SGLANG_OPAQUE = 2
    CANONICAL_16TOK = 3


_INVALID_NAMESPACE_BYTES: frozenset[int] = frozenset((0x00, 0x09, 0x0A, 0x0C, 0x0D, 0x20))
_U16_MAX: int = 0xFFFF
_U32_MAX: int = 0xFFFF_FFFF
_U64_MAX: int = 0xFFFF_FFFF_FFFF_FFFF


def _check_u16(val: int, name: str, *, min_val: int = 0) -> None:
    if isinstance(val, bool) or not (min_val <= val <= _U16_MAX):
        raise ValueError(f"{name} must be in {min_val}..={_U16_MAX}, got {val!r}")


def validate_namespace(namespace: str) -> None:
    """Validate KV namespace (`1..=256` UTF-8 bytes without ASCII whitespace or NUL)."""
    raw = namespace.encode("utf-8")
    if not raw or len(raw) > 256 or any(b in _INVALID_NAMESPACE_BYTES for b in raw):
        raise ValueError("namespace must be 1..=256 bytes without ASCII whitespace or NUL")


def _encode_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    if len(raw) > 0xFFFF:
        raise ValueError("canonical string exceeds 65535 bytes")
    return struct.pack("<H", len(raw)) + raw


def _encode_u32_slice(values: list[int] | tuple[int, ...]) -> bytes:
    if len(values) > 0xFFFF:
        raise ValueError("canonical u32 slice exceeds 65535 elements")
    parts = [struct.pack("<H", len(values))]
    for v in values:
        if not (0 <= v <= 0xFFFF_FFFF):
            raise ValueError(f"u32 element out of range: {v}")
        parts.append(struct.pack("<I", v))
    return b"".join(parts)


class _Cursor:
    __slots__ = ("_data", "_pos")

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        self._data = memoryview(data)
        self._pos = 0

    def take(self, n: int) -> bytes:
        end = self._pos + n
        if end > len(self._data):
            raise ValueError("unexpected EOF decoding canonical key")
        chunk = bytes(self._data[self._pos : end])
        self._pos = end
        return chunk

    def read_u8(self) -> int:
        return self.take(1)[0]

    def read_u16(self) -> int:
        val: int = struct.unpack("<H", self.take(2))[0]
        return val

    def read_u32(self) -> int:
        val: int = struct.unpack("<I", self.take(4))[0]
        return val

    def read_u64(self) -> int:
        val: int = struct.unpack("<Q", self.take(8))[0]
        return val

    def read_str(self) -> str:
        length = self.read_u16()
        return self.take(length).decode("utf-8")

    def read_u32_slice(self) -> list[int]:
        count = self.read_u16()
        return [self.read_u32() for _ in range(count)]

    def ensure_eof(self) -> None:
        if self._pos != len(self._data):
            raise ValueError(f"trailing {len(self._data) - self._pos} bytes in canonical key")


@dataclass(frozen=True, slots=True)
class ExecConfigInput:
    """Execution config inputs hashed under BLAKE3 domain ``KVEC1``."""

    rope_type: str
    rope_base: float
    rope_factors: list[int]
    sliding_window: int
    softcap: float
    attn_variant: int
    pos_emb_scheme: int
    kv_scale_mode: int
    static_scales: list[tuple[float, float]]

    def encode_canonical(self) -> bytes:
        if len(self.static_scales) > 0xFFFF:
            raise ValueError("static_scales length exceeds 65535")
        rope_base_bits = struct.unpack("<Q", struct.pack("<d", self.rope_base))[0]
        softcap_bits = struct.unpack("<I", struct.pack("<f", self.softcap))[0]
        parts = [
            _encode_str(self.rope_type),
            struct.pack("<Q", rope_base_bits),
            _encode_u32_slice(self.rope_factors),
            struct.pack("<II", self.sliding_window, softcap_bits),
            struct.pack(
                "<BBBH",
                self.attn_variant,
                self.pos_emb_scheme,
                self.kv_scale_mode,
                len(self.static_scales),
            ),
        ]
        for k_scale, v_scale in self.static_scales:
            k_bits = struct.unpack("<I", struct.pack("<f", k_scale))[0]
            v_bits = struct.unpack("<I", struct.pack("<f", v_scale))[0]
            parts.append(struct.pack("<II", k_bits, v_bits))
        return b"".join(parts)

    def digest(self) -> bytes:
        blake3 = _require_blake3()
        raw: bytes = blake3.blake3(DOMAIN_EXEC_CONFIG + self.encode_canonical()).digest()
        return raw


@dataclass(frozen=True, slots=True)
class LogicalBlockKey:
    """Canonical version-1 logical KV block identity (``BLAKE3("KVL1" || bytes)``)."""

    namespace: str
    engine_scheme: EngineScheme
    model_id: str
    weights_revision: str
    adapter_id: str
    adapter_revision: str
    exec_config_digest: bytes
    multimodal_hash: bytes
    dtype: KvTensorDType
    kv_layout: KvLayout
    num_layers: int
    num_heads: int
    head_dim: int
    block_size: int
    tp_rank: int
    tp_world_size: int
    pp_rank: int
    pp_world_size: int
    position_start: int
    parent_logical_digest: bytes
    tokens: list[int]

    def validate(self) -> None:
        validate_namespace(self.namespace)
        try:
            scheme = EngineScheme(self.engine_scheme)
        except ValueError as exc:
            raise ValueError(f"Unsupported engine_scheme: {self.engine_scheme!r}") from exc
        if scheme not in (
            EngineScheme.VLLM_FIXED_BLOCK,
            EngineScheme.CANONICAL_16TOK,
        ):
            raise ValueError("LogicalBlockKeyV1 engine_scheme must be 1 or 3")
        try:
            KvTensorDType(self.dtype)
        except ValueError as exc:
            raise ValueError(f"Unsupported dtype: {self.dtype!r}") from exc
        try:
            layout = KvLayout(self.kv_layout)
        except ValueError as exc:
            raise ValueError(f"Unsupported kv_layout: {self.kv_layout!r}") from exc
        if layout not in (KvLayout.NHD, KvLayout.HND, KvLayout.VLLM_V1):
            raise ValueError("LogicalBlockKeyV1 kv_layout must be NHD, HND, or VLLM_V1")
        if len(self.exec_config_digest) != 32:
            raise ValueError("exec_config_digest must be 32 bytes")
        if len(self.multimodal_hash) != 32:
            raise ValueError("multimodal_hash must be 32 bytes")
        if len(self.parent_logical_digest) != 32:
            raise ValueError("parent_logical_digest must be 32 bytes")
        _check_u16(self.num_layers, "num_layers", min_val=1)
        _check_u16(self.num_heads, "num_heads", min_val=1)
        _check_u16(self.head_dim, "head_dim", min_val=1)
        _check_u16(self.block_size, "block_size", min_val=1)
        _check_u16(self.tp_world_size, "tp_world_size", min_val=1)
        _check_u16(self.pp_world_size, "pp_world_size", min_val=1)
        _check_u16(self.tp_rank, "tp_rank", min_val=0)
        _check_u16(self.pp_rank, "pp_rank", min_val=0)
        if not (0 <= self.tp_rank < self.tp_world_size) or not (
            0 <= self.pp_rank < self.pp_world_size
        ):
            raise ValueError("Invalid geometry or parallelism rank in LogicalBlockKey")
        if isinstance(self.position_start, bool) or not (0 <= self.position_start <= _U64_MAX):
            raise ValueError(
                f"position_start must be in 0..={_U64_MAX}, got {self.position_start!r}"
            )
        is_zero_parent = self.parent_logical_digest == _ZERO_32
        if (self.position_start == 0) != is_zero_parent:
            raise ValueError("position_start == 0 iff parent_logical_digest is all zeros")
        if not (1 <= len(self.tokens) <= self.block_size):
            raise ValueError("1 <= len(tokens) <= block_size violated")
        for token in self.tokens:
            if isinstance(token, bool) or not (0 <= token <= _U32_MAX):
                raise ValueError(f"token must be in 0..={_U32_MAX}, got {token!r}")

    def encode_canonical(self) -> bytes:
        self.validate()
        return b"".join(
            [
                struct.pack("<B", 1),
                _encode_str(self.namespace),
                struct.pack("<B", int(self.engine_scheme)),
                _encode_str(self.model_id),
                _encode_str(self.weights_revision),
                _encode_str(self.adapter_id),
                _encode_str(self.adapter_revision),
                self.exec_config_digest,
                self.multimodal_hash,
                struct.pack(
                    "<BBHHHHHHHHQ",
                    int(self.dtype),
                    int(self.kv_layout),
                    self.num_layers,
                    self.num_heads,
                    self.head_dim,
                    self.block_size,
                    self.tp_rank,
                    self.tp_world_size,
                    self.pp_rank,
                    self.pp_world_size,
                    self.position_start,
                ),
                self.parent_logical_digest,
                _encode_u32_slice(self.tokens),
            ]
        )

    @classmethod
    def decode_canonical(cls, data: bytes | bytearray | memoryview) -> LogicalBlockKey:
        cur = _Cursor(data)
        version = cur.read_u8()
        if version != 1:
            raise ValueError(f"Expected key_version 1, got {version}")
        namespace = cur.read_str()
        engine_scheme = EngineScheme(cur.read_u8())
        model_id = cur.read_str()
        weights_revision = cur.read_str()
        adapter_id = cur.read_str()
        adapter_revision = cur.read_str()
        exec_config_digest = cur.take(32)
        multimodal_hash = cur.take(32)
        dtype = KvTensorDType(cur.read_u8())
        kv_layout = KvLayout(cur.read_u8())
        num_layers = cur.read_u16()
        num_heads = cur.read_u16()
        head_dim = cur.read_u16()
        block_size = cur.read_u16()
        tp_rank = cur.read_u16()
        tp_world_size = cur.read_u16()
        pp_rank = cur.read_u16()
        pp_world_size = cur.read_u16()
        position_start = cur.read_u64()
        parent_logical_digest = cur.take(32)
        tokens = cur.read_u32_slice()
        cur.ensure_eof()
        key = cls(
            namespace=namespace,
            engine_scheme=engine_scheme,
            model_id=model_id,
            weights_revision=weights_revision,
            adapter_id=adapter_id,
            adapter_revision=adapter_revision,
            exec_config_digest=exec_config_digest,
            multimodal_hash=multimodal_hash,
            dtype=dtype,
            kv_layout=kv_layout,
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            block_size=block_size,
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
            pp_rank=pp_rank,
            pp_world_size=pp_world_size,
            position_start=position_start,
            parent_logical_digest=parent_logical_digest,
            tokens=tokens,
        )
        key.validate()
        return key

    def digest(self) -> bytes:
        blake3 = _require_blake3()
        raw: bytes = blake3.blake3(DOMAIN_LOGICAL_V1 + self.encode_canonical()).digest()
        return raw


@dataclass(frozen=True, slots=True)
class SglangOpaqueKey:
    """Canonical version-2 opaque page identity (``BLAKE3("KVS2" || bytes)``)."""

    namespace: str
    model_id: str
    weights_revision: str
    adapter_id: str
    adapter_revision: str
    exec_config_digest: bytes
    dtype: KvTensorDType
    kv_layout: KvLayout
    num_layers: int
    num_heads: int
    head_dim: int
    page_size: int
    tp_rank: int
    tp_world_size: int
    pp_rank: int
    pp_world_size: int
    sglang_page_hash: str

    def validate(self) -> None:
        validate_namespace(self.namespace)
        try:
            KvTensorDType(self.dtype)
        except ValueError as exc:
            raise ValueError(f"Unsupported dtype: {self.dtype!r}") from exc
        try:
            layout = KvLayout(self.kv_layout)
        except ValueError as exc:
            raise ValueError(f"Unsupported kv_layout: {self.kv_layout!r}") from exc
        if layout != KvLayout.SGLANG_HICACHE:
            raise ValueError("SglangOpaqueKeyV1 kv_layout must be SGLANG_HICACHE (4)")
        if len(self.exec_config_digest) != 32:
            raise ValueError("exec_config_digest must be 32 bytes")
        _check_u16(self.num_layers, "num_layers", min_val=1)
        _check_u16(self.num_heads, "num_heads", min_val=1)
        _check_u16(self.head_dim, "head_dim", min_val=1)
        _check_u16(self.page_size, "page_size", min_val=1)
        _check_u16(self.tp_world_size, "tp_world_size", min_val=1)
        _check_u16(self.pp_world_size, "pp_world_size", min_val=1)
        _check_u16(self.tp_rank, "tp_rank", min_val=0)
        _check_u16(self.pp_rank, "pp_rank", min_val=0)
        if not (0 <= self.tp_rank < self.tp_world_size) or not (
            0 <= self.pp_rank < self.pp_world_size
        ):
            raise ValueError("Invalid geometry or parallelism rank in SglangOpaqueKey")
        if not self.sglang_page_hash:
            raise ValueError("sglang_page_hash must be non-empty")

    def encode_canonical(self) -> bytes:
        self.validate()
        return b"".join(
            [
                struct.pack("<B", 2),
                _encode_str(self.namespace),
                struct.pack("<B", int(EngineScheme.SGLANG_OPAQUE)),
                _encode_str(self.model_id),
                _encode_str(self.weights_revision),
                _encode_str(self.adapter_id),
                _encode_str(self.adapter_revision),
                self.exec_config_digest,
                struct.pack(
                    "<BBHHHHHHHH",
                    int(self.dtype),
                    int(self.kv_layout),
                    self.num_layers,
                    self.num_heads,
                    self.head_dim,
                    self.page_size,
                    self.tp_rank,
                    self.tp_world_size,
                    self.pp_rank,
                    self.pp_world_size,
                ),
                _encode_str(self.sglang_page_hash),
            ]
        )

    @classmethod
    def decode_canonical(cls, data: bytes | bytearray | memoryview) -> SglangOpaqueKey:
        cur = _Cursor(data)
        version = cur.read_u8()
        if version != 2:
            raise ValueError(f"Expected key_version 2, got {version}")
        namespace = cur.read_str()
        engine_scheme = EngineScheme(cur.read_u8())
        if engine_scheme != EngineScheme.SGLANG_OPAQUE:
            raise ValueError("SglangOpaqueKeyV1 engine_scheme must be 2")
        model_id = cur.read_str()
        weights_revision = cur.read_str()
        adapter_id = cur.read_str()
        adapter_revision = cur.read_str()
        exec_config_digest = cur.take(32)
        dtype = KvTensorDType(cur.read_u8())
        kv_layout = KvLayout(cur.read_u8())
        num_layers = cur.read_u16()
        num_heads = cur.read_u16()
        head_dim = cur.read_u16()
        page_size = cur.read_u16()
        tp_rank = cur.read_u16()
        tp_world_size = cur.read_u16()
        pp_rank = cur.read_u16()
        pp_world_size = cur.read_u16()
        sglang_page_hash = cur.read_str()
        cur.ensure_eof()
        key = cls(
            namespace=namespace,
            model_id=model_id,
            weights_revision=weights_revision,
            adapter_id=adapter_id,
            adapter_revision=adapter_revision,
            exec_config_digest=exec_config_digest,
            dtype=dtype,
            kv_layout=kv_layout,
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            page_size=page_size,
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
            pp_rank=pp_rank,
            pp_world_size=pp_world_size,
            sglang_page_hash=sglang_page_hash,
        )
        key.validate()
        return key

    def digest(self) -> bytes:
        blake3 = _require_blake3()
        raw: bytes = blake3.blake3(DOMAIN_SGLANG_V2 + self.encode_canonical()).digest()
        return raw


def compute_layer_group_range(
    num_layers: int,
    expected_groups: int,
    layer_group_id: int,
) -> tuple[int, int]:
    """Deterministic Mode A/B layer partition formula (`C-01`, `BR2.3`)."""
    if num_layers <= 0 or expected_groups <= 0 or expected_groups > num_layers:
        raise ValueError("Require 1 <= expected_groups <= num_layers")
    if not (0 <= layer_group_id < expected_groups):
        raise ValueError("Require 0 <= layer_group_id < expected_groups")
    base = num_layers // expected_groups
    rem = num_layers % expected_groups
    layer_start = layer_group_id * base + min(layer_group_id, rem)
    layer_count = base + (1 if layer_group_id < rem else 0)
    return layer_start, layer_count


@dataclass(frozen=True, slots=True)
class GroupBlockKey:
    """Physical per-layer-group digest (``BLAKE3("KVG1" || logical || g_le16 || G_le16)``)."""

    group_key_digest: bytes
    logical_or_opaque_digest: bytes
    layer_group_id: int
    expected_groups: int
    layer_start: int
    num_layers_in_group: int

    @classmethod
    def derive(
        cls,
        logical_or_opaque_digest: bytes,
        *,
        layer_group_id: int,
        expected_groups: int,
        num_layers: int,
    ) -> GroupBlockKey:
        if len(logical_or_opaque_digest) != 32:
            raise ValueError("logical_or_opaque_digest must be 32 bytes")
        layer_start, num_layers_in_group = compute_layer_group_range(
            num_layers, expected_groups, layer_group_id
        )
        blake3 = _require_blake3()
        digest: bytes = blake3.blake3(
            DOMAIN_GROUP_V1
            + logical_or_opaque_digest
            + struct.pack("<HH", layer_group_id, expected_groups)
        ).digest()
        return cls(
            group_key_digest=digest,
            logical_or_opaque_digest=logical_or_opaque_digest,
            layer_group_id=layer_group_id,
            expected_groups=expected_groups,
            layer_start=layer_start,
            num_layers_in_group=num_layers_in_group,
        )
