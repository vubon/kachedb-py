"""Cross-language golden canonical key derivation tests (KVEC1, KVL1, KVS2, KVG1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from kachedb.descriptor import KvLayout, KvTensorDType
from kachedb.kv.keys import (
    EngineScheme,
    ExecConfigInput,
    GroupBlockKey,
    LogicalBlockKey,
    SglangOpaqueKey,
    compute_layer_group_range,
    validate_namespace,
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


def test_golden_exec_config_logical_sglang_and_group_keys() -> None:
    fx = _load_fixtures()

    ec = ExecConfigInput(
        rope_type="llama3",
        rope_base=500_000.0,
        rope_factors=[1, 8],
        sliding_window=0,
        softcap=0.0,
        attn_variant=1,
        pos_emb_scheme=1,
        kv_scale_mode=1,
        static_scales=[(1.0, 1.0), (0.5, 0.25)],
    )
    ec_digest = ec.digest()
    assert ec_digest == fx["EC_DIGEST"]

    l1 = LogicalBlockKey(
        namespace="default",
        engine_scheme=EngineScheme.VLLM_FIXED_BLOCK,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        weights_revision="rev-abc123",
        adapter_id="",
        adapter_revision="",
        exec_config_digest=ec_digest,
        multimodal_hash=b"\x00" * 32,
        dtype=KvTensorDType.BF16,
        kv_layout=KvLayout.VLLM_V1,
        num_layers=32,
        num_heads=8,
        head_dim=128,
        block_size=16,
        tp_rank=0,
        tp_world_size=1,
        pp_rank=0,
        pp_world_size=1,
        position_start=0,
        parent_logical_digest=b"\x00" * 32,
        tokens=[128_000, 9_906, 11, 1_917],
    )
    encoded_l1 = l1.encode_canonical()
    assert LogicalBlockKey.decode_canonical(encoded_l1) == l1
    assert l1.digest() == fx["KVL1_DIGEST"]

    s2 = SglangOpaqueKey(
        namespace="default",
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        weights_revision="rev-abc123",
        adapter_id="",
        adapter_revision="",
        exec_config_digest=ec_digest,
        dtype=KvTensorDType.BF16,
        kv_layout=KvLayout.SGLANG_HICACHE,
        num_layers=32,
        num_heads=8,
        head_dim=128,
        page_size=16,
        tp_rank=0,
        tp_world_size=1,
        pp_rank=0,
        pp_world_size=1,
        sglang_page_hash="sglang-page-hash-0001",
    )
    encoded_s2 = s2.encode_canonical()
    assert SglangOpaqueKey.decode_canonical(encoded_s2) == s2
    assert s2.digest() == fx["KVS2_DIGEST"]

    # Mode A (<= 2 MiB single group)
    assert compute_layer_group_range(32, 1, 0) == (0, 32)
    ga = GroupBlockKey.derive(l1.digest(), layer_group_id=0, expected_groups=1, num_layers=32)
    assert ga.group_key_digest == fx["KVG1_MODE_A"]

    # Mode B uneven split: 32 layers across 3 groups -> (0, 11), (11, 11), (22, 10)
    expected = [
        (0, 11, fx["KVG1_MODE_B0"]),
        (11, 11, fx["KVG1_MODE_B1"]),
        (22, 10, fx["KVG1_MODE_B2"]),
    ]
    for g_id, (exp_start, exp_cnt, exp_digest) in enumerate(expected):
        gk = GroupBlockKey.derive(
            l1.digest(), layer_group_id=g_id, expected_groups=3, num_layers=32
        )
        assert (gk.layer_start, gk.num_layers_in_group) == (exp_start, exp_cnt)
        assert gk.group_key_digest == exp_digest


def test_logical_block_key_root_and_token_validation() -> None:
    with pytest.raises(ValueError, match="parent_logical_digest"):
        LogicalBlockKey(
            namespace="default",
            engine_scheme=EngineScheme.VLLM_FIXED_BLOCK,
            model_id="m",
            weights_revision="r",
            adapter_id="",
            adapter_revision="",
            exec_config_digest=b"\x01" * 32,
            multimodal_hash=b"\x00" * 32,
            dtype=KvTensorDType.BF16,
            kv_layout=KvLayout.VLLM_V1,
            num_layers=1,
            num_heads=1,
            head_dim=16,
            block_size=4,
            tp_rank=0,
            tp_world_size=1,
            pp_rank=0,
            pp_world_size=1,
            position_start=0,
            parent_logical_digest=b"\xaa" * 32,
            tokens=[1, 2],
        ).encode_canonical()

    with pytest.raises(ValueError, match="tokens"):
        LogicalBlockKey(
            namespace="default",
            engine_scheme=EngineScheme.VLLM_FIXED_BLOCK,
            model_id="m",
            weights_revision="r",
            adapter_id="",
            adapter_revision="",
            exec_config_digest=b"\x01" * 32,
            multimodal_hash=b"\x00" * 32,
            dtype=KvTensorDType.BF16,
            kv_layout=KvLayout.VLLM_V1,
            num_layers=1,
            num_heads=1,
            head_dim=16,
            block_size=2,
            tp_rank=0,
            tp_world_size=1,
            pp_rank=0,
            pp_world_size=1,
            position_start=0,
            parent_logical_digest=b"\x00" * 32,
            tokens=[1, 2, 3],
        ).encode_canonical()


def test_validate_namespace_utf8_parity_with_rust() -> None:
    # UTF-8 strings containing continuation bytes 0xA0 ('à' = C3 A0) and 0x85 ('Å' = C3 85)
    # MUST be accepted to match Rust's `b == 0 || b.is_ascii_whitespace()`.
    validate_namespace("café-à-Å")
    validate_namespace("tenant/prod-1")

    for invalid in ("", "has space", "has\ttab", "has\nnewline", "has\rcr", "has\x0cff", "a\x00b"):
        with pytest.raises(ValueError, match="namespace"):
            validate_namespace(invalid)

    with pytest.raises(ValueError, match="namespace"):
        validate_namespace("a" * 257)


def test_keys_reject_invalid_raw_enums_and_integer_overflows_with_value_error() -> None:
    base_kwargs = {
        "namespace": "default",
        "engine_scheme": EngineScheme.VLLM_FIXED_BLOCK,
        "model_id": "m",
        "weights_revision": "r",
        "adapter_id": "",
        "adapter_revision": "",
        "exec_config_digest": b"\x01" * 32,
        "multimodal_hash": b"\x00" * 32,
        "dtype": KvTensorDType.BF16,
        "kv_layout": KvLayout.VLLM_V1,
        "num_layers": 1,
        "num_heads": 1,
        "head_dim": 16,
        "block_size": 4,
        "tp_rank": 0,
        "tp_world_size": 1,
        "pp_rank": 0,
        "pp_world_size": 1,
        "position_start": 0,
        "parent_logical_digest": b"\x00" * 32,
        "tokens": [1, 2],
    }

    with pytest.raises(ValueError, match="dtype"):
        LogicalBlockKey(**{**base_kwargs, "dtype": 7}).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kv_layout"):
        LogicalBlockKey(**{**base_kwargs, "kv_layout": 99}).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="engine_scheme"):
        LogicalBlockKey(**{**base_kwargs, "engine_scheme": 99}).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_layers"):
        LogicalBlockKey(**{**base_kwargs, "num_layers": 0x10000}).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="token"):
        LogicalBlockKey(**{**base_kwargs, "tokens": [0x1_0000_0000]}).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="token"):
        LogicalBlockKey(**{**base_kwargs, "tokens": [-1]}).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="position_start"):
        LogicalBlockKey(
            **{
                **base_kwargs,
                "position_start": 1 << 64,
                "parent_logical_digest": b"\xaa" * 32,
            }  # type: ignore[arg-type]
        ).validate()

    sg_kwargs = {
        "namespace": "default",
        "model_id": "m",
        "weights_revision": "r",
        "adapter_id": "",
        "adapter_revision": "",
        "exec_config_digest": b"\x01" * 32,
        "dtype": KvTensorDType.BF16,
        "kv_layout": KvLayout.SGLANG_HICACHE,
        "num_layers": 1,
        "num_heads": 1,
        "head_dim": 16,
        "page_size": 4,
        "tp_rank": 0,
        "tp_world_size": 1,
        "pp_rank": 0,
        "pp_world_size": 1,
        "sglang_page_hash": "page-1",
    }
    with pytest.raises(ValueError, match="dtype"):
        SglangOpaqueKey(**{**sg_kwargs, "dtype": 7}).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="page_size"):
        SglangOpaqueKey(**{**sg_kwargs, "page_size": 0x10000}).validate()  # type: ignore[arg-type]
