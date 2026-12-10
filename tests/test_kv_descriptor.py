"""Cross-language golden KVB1 binary header and strict KvTensorDType contract tests (C-01)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from kachedb.descriptor import (
    KVB1_HEADER_BYTES,
    KVB1_MAGIC,
    Kvb1Header,
    KvLayout,
    KvTensorDType,
    TensorCodec,
    TensorDType,
)

FIXTURE_PATH = Path(__file__).with_name("fixtures") / "kvb1_golden.txt"


def _load_fixtures() -> dict[str, bytes]:
    data: dict[str, bytes] = {}
    for line in FIXTURE_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        k, v = stripped.split("=", 1)
        data[k] = bytes.fromhex(v)
    return data


def test_strict_tensor_dtype_codes_and_rejections() -> None:
    assert KvTensorDType.FP32 == 1 and KvTensorDType.FP32.element_size_bytes() == 4
    assert KvTensorDType.FP16 == 2 and KvTensorDType.FP16.element_size_bytes() == 2
    assert KvTensorDType.BF16 == 3 and KvTensorDType.BF16.element_size_bytes() == 2
    assert KvTensorDType.FP8E4M3 == 4 and KvTensorDType.FP8E4M3.element_size_bytes() == 1
    assert KvTensorDType.FP8E5M2 == 5 and KvTensorDType.FP8E5M2.element_size_bytes() == 1
    assert KvTensorDType.INT8 == 6 and KvTensorDType.INT8.element_size_bytes() == 1
    assert not hasattr(KvTensorDType, "INT4")

    for invalid_code in (0, 7, 255):
        with pytest.raises(ValueError):
            KvTensorDType(invalid_code)


def test_tensor_codec_rejects_unknown_torch_dtype_without_fp16_fallback() -> None:
    torch = pytest.importorskip("torch")
    t_f64 = torch.ones((2, 4), dtype=torch.float64)
    with pytest.raises(ValueError, match="Unsupported"):
        TensorCodec.serialize_tensor(t_f64)


@pytest.mark.parametrize(
    ("fixture_key", "dtype", "layout", "payload_key"),
    [
        ("FP16_HDR", KvTensorDType.FP16, KvLayout.NHD, "PAYLOAD_16B"),
        ("BF16_HDR", KvTensorDType.BF16, KvLayout.VLLM_V1, "PAYLOAD_16B"),
        ("FP8E4M3_HDR", KvTensorDType.FP8E4M3, KvLayout.SGLANG_HICACHE, "PAYLOAD_8B"),
    ],
)
def test_golden_kvb1_encode_decode_parity(
    fixture_key: str,
    dtype: KvTensorDType,
    layout: KvLayout,
    payload_key: str,
) -> None:
    fx = _load_fixtures()
    payload = fx[payload_key]
    hdr = Kvb1Header.build(
        key_digest=fx["KVG1_MODE_A"],
        dtype=dtype,
        kv_layout=layout,
        layer_group_id=0,
        expected_groups=1,
        layer_start=0,
        num_layers_in_group=1,
        block_size=2,
        num_heads=1,
        head_dim=2,
        boot_epoch_id=1_700_000_000_001,
        generation=7,
        payload=payload,
    )
    raw = hdr.encode()
    assert len(raw) == KVB1_HEADER_BYTES == 128
    assert raw[:4] == KVB1_MAGIC
    assert raw == fx[fixture_key]

    decoded = Kvb1Header.decode(raw)
    assert decoded == hdr
    decoded.verify_payload_crc(raw, payload)


def test_golden_kvb1_fault_vectors_rejected() -> None:
    fx = _load_fixtures()
    p16 = fx["PAYLOAD_16B"]

    # 1. Corrupted payload triggers CRC mismatch
    hdr = Kvb1Header.decode(fx["FP16_HDR"])
    bad_payload = bytearray(p16)
    bad_payload[0] ^= 0x01
    with pytest.raises(ValueError, match="CRC32"):
        hdr.verify_payload_crc(fx["FP16_HDR"], bytes(bad_payload))

    # 2. Non-zero reserved_u32 (offset 60..64)
    with pytest.raises(ValueError, match="reserved"):
        Kvb1Header.decode(fx["RES4_HDR"])

    # 3. Non-zero reserved_44b (offset 80..124)
    with pytest.raises(ValueError, match="reserved"):
        Kvb1Header.decode(fx["RES44_HDR"])

    # 4. Rejected dtype discriminants (0 and 7)
    with pytest.raises(ValueError, match="dtype"):
        Kvb1Header.decode(fx["BAD_DT0_HDR"])
    with pytest.raises(ValueError, match="dtype"):
        Kvb1Header.decode(fx["BAD_DT7_HDR"])

    # 5. Truncated buffer
    with pytest.raises(ValueError, match="128"):
        Kvb1Header.decode(b"KVB1" + b"\x00" * 10)

    # 6. Bad payload_bytes mismatch vs checked geometry
    tampered = bytearray(fx["FP16_HDR"])
    struct.pack_into("<I", tampered, 56, 32)
    with pytest.raises(ValueError, match="payload_bytes"):
        Kvb1Header.decode(bytes(tampered))


def test_kvb1_typed_2d_numpy_memoryview_and_strict_enum_encode_guards() -> None:
    # 2D uint16 NumPy array -> 2 * 4 * 2 = 16 bytes
    arr = np.arange(8, dtype=np.uint16).reshape(2, 4)
    mv_2d = memoryview(arr)
    hdr = Kvb1Header.build(
        key_digest=b"\x22" * 32,
        dtype=KvTensorDType.FP16,
        kv_layout=KvLayout.NHD,
        layer_group_id=0,
        expected_groups=1,
        layer_start=0,
        num_layers_in_group=1,
        block_size=2,
        num_heads=1,
        head_dim=2,
        boot_epoch_id=12345,
        generation=3,
        payload=mv_2d,
    )
    raw = hdr.encode()
    hdr_arr = np.frombuffer(raw, dtype=np.uint32).reshape(4, 8)
    decoded = Kvb1Header.decode(memoryview(hdr_arr))
    assert decoded == hdr
    decoded.verify_payload_crc(memoryview(hdr_arr), mv_2d)

    # Invalid raw enum values raise ValueError (not AttributeError)
    with pytest.raises(ValueError, match="dtype"):
        Kvb1Header.build(
            key_digest=b"\x22" * 32,
            dtype=7,  # type: ignore[arg-type]
            kv_layout=KvLayout.NHD,
            layer_group_id=0,
            expected_groups=1,
            layer_start=0,
            num_layers_in_group=1,
            block_size=2,
            num_heads=1,
            head_dim=2,
            boot_epoch_id=1,
            generation=1,
            payload=b"\x00" * 16,
        )
    with pytest.raises(ValueError, match="kv_layout"):
        Kvb1Header.build(
            key_digest=b"\x22" * 32,
            dtype=KvTensorDType.FP16,
            kv_layout=99,  # type: ignore[arg-type]
            layer_group_id=0,
            expected_groups=1,
            layer_start=0,
            num_layers_in_group=1,
            block_size=2,
            num_heads=1,
            head_dim=2,
            boot_epoch_id=1,
            generation=1,
            payload=b"\x00" * 16,
        )

    # Kvb1Header.encode validates key_digest length == 32
    bad_hdr = Kvb1Header(
        key_digest=b"\x00" * 16,
        dtype=KvTensorDType.FP16,
        kv_layout=KvLayout.NHD,
        layer_group_id=0,
        expected_groups=1,
        layer_start=0,
        num_layers_in_group=1,
        block_size=2,
        num_heads=1,
        head_dim=2,
        payload_bytes=16,
        boot_epoch_id=1,
        generation=1,
        crc32=0,
    )
    with pytest.raises(ValueError, match="32 bytes"):
        bad_hdr.encode()


def test_tensor_codec_deserialize_rejects_unsupported_dtypes_and_handles_grad_and_0d_bf16() -> None:
    torch = pytest.importorskip("torch")

    # deserialize_tensor rejects unsupported dtypes (float64, int32)
    buf = bytearray(64)
    for bad_dtype in (torch.float64, torch.int32):
        with pytest.raises(ValueError, match="Unsupported tensor dtype"):
            TensorCodec.deserialize_tensor(buf, offset=0, shape=(2, 2), dtype=bad_dtype)

    # serialize_tensor handles requires_grad=True and 0-D scalar bfloat16 cleanly
    t_grad = torch.ones((2, 2), dtype=torch.float32, requires_grad=True)
    raw_g, dt_g, sz_g = TensorCodec.serialize_tensor(t_grad)
    assert dt_g is TensorDType.FP32 and sz_g == 4 and len(raw_g) == 16

    t_scalar_bf16 = torch.tensor(1.5, dtype=torch.bfloat16)
    raw_s, dt_s, sz_s = TensorCodec.serialize_tensor(t_scalar_bf16)
    assert dt_s is TensorDType.BF16 and sz_s == 2 and len(raw_s) == 2
