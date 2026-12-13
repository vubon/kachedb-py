"""Unit and live cross-process tests for Unit 5 ``SglangHiCacheConnector`` (`C-07`).

Covers:
- Stock ``sglang==0.5.3.post1`` dynamic ``StorageBackendFactory`` registration
  (``issubclass(..., HiCacheStorage)``, two-arg ``__init__(storage_config, kwargs)``,
  and ``register_mem_pool_host(mem_pool_host)``).
- Advisory zero-lease ``batch_exists`` / ``exists`` with NVMe prefetch polling and
  timeout accounting.
- Lease-scoped ``batch_get`` / ``get`` with ``KVLEASE(key_version=2, 0x00*32, 0)``,
  immediate ``KVRELEASE``, and probe-to-copy eviction returning ``[tensor_0, None]``.
- ``batch_set`` / ``set`` with ``KVALLOC`` / ``KVCOMMIT`` and ``KVABORT(quiesced=1)``
  on failure, Mode A & Mode B (multi-layer-group) packing, all 3 SGLang host layouts
  (``layer_first``, ``page_first``, ``page_first_direct``), and all 6 ``KVB1`` dtypes.
- Live cross-process ``kachedb-server`` E2E tests (multi-page ``page_size > 1``,
  zero-leak ``batch_exists``, probe-to-copy eviction, cold-RAM NVMe promotion,
  3-thread concurrent ``HiCacheController`` access, and server restart rollover).
"""

from __future__ import annotations

import importlib
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("blake3")

from kachedb.exceptions import ResponseError  # noqa: E402
from kachedb.exceptions import TimeoutError as KacheTimeoutError  # noqa: E402
from kachedb.kv import (  # noqa: E402
    ArenaInfo,
    ExecConfigInput,
    HelloInfo,
    KvControlClient,
    LeasedBlock,
    PrefetchCounts,
    ReadGroupHandle,
    WriteLeaseHandle,
)
from kachedb.sglang import (  # noqa: E402
    KacheDBRadixAdapter,
    KacheDBSGLangConnector,
    RadixNodeDescriptor,
    SglangHiCacheConnector,
)
from kachedb.sglang import hicache as hicache_mod  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SERVER_BIN = REPO_ROOT / "kachedb" / "target" / "debug" / "kachedb-server"

_EXEC_DIGEST_HEX: str = (
    ExecConfigInput(
        rope_type="llama3",
        rope_base=500000.0,
        rope_factors=[8, 1, 4],
        sliding_window=0,
        softcap=0.0,
        attn_variant=1,
        pos_emb_scheme=1,
        kv_scale_mode=0,
        static_scales=[],
    )
    .digest()
    .hex()
)


@dataclass
class _FakeHiCacheStorageConfig:
    tp_rank: int = 0
    tp_size: int = 1
    is_mla_model: bool = False
    is_page_first_layout: bool = False
    model_name: str | None = "meta-llama/Llama-3.1-8B-Instruct"
    extra_config: dict[str, Any] | None = None


class _FakeMHATokenToKVPoolHost:
    """Faithful replica of stock ``sglang==0.5.3.post1`` ``MHATokenToKVPoolHost``."""

    def __init__(
        self,
        *,
        num_pages: int,
        page_size: int,
        layer_num: int,
        head_num: int,
        head_dim: int,
        dtype: Any,
        layout: str = "layer_first",
    ) -> None:
        self.page_num = num_pages
        self.page_size = page_size
        self.size = num_pages * page_size
        self.layer_num = layer_num
        self.head_num = head_num
        self.head_dim = head_dim
        self.dtype = dtype
        self.layout = layout
        self.device = "cpu"
        self.pin_memory = False
        if layout == "layer_first":
            self.kv_buffer = torch.zeros(
                (2, layer_num, self.size, head_num, head_dim), dtype=dtype, device="cpu"
            )
        elif layout == "page_first":
            self.kv_buffer = torch.zeros(
                (2, self.size, layer_num, head_num, head_dim), dtype=dtype, device="cpu"
            )
        elif layout == "page_first_direct":
            self.kv_buffer = torch.zeros(
                (2, num_pages, layer_num, page_size, head_num, head_dim),
                dtype=dtype,
                device="cpu",
            )
        else:
            raise ValueError(f"Unsupported layout: {layout}")

    def get_data_page(self, index: int, flat: bool = True) -> Any:
        if self.layout == "layer_first":
            data_page = self.kv_buffer[:, :, index : index + self.page_size, :, :]
        elif self.layout == "page_first":
            data_page = self.kv_buffer[:, index : index + self.page_size, :, :, :]
        else:
            real_index = index // self.page_size
            data_page = self.kv_buffer[:, real_index : real_index + 1, :, :, :, :]
        return data_page.flatten() if flat else data_page

    def get_dummy_flat_data_page(self) -> Any:
        return torch.zeros(
            (2, self.layer_num, self.page_size, self.head_num, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        ).flatten()

    def set_from_flat_data_page(self, index: int, data_page: Any) -> None:
        if self.layout == "layer_first":
            self.kv_buffer[:, :, index : index + self.page_size, :, :] = data_page.reshape(
                2, self.layer_num, self.page_size, self.head_num, self.head_dim
            )
        elif self.layout == "page_first":
            self.kv_buffer[:, index : index + self.page_size, :, :, :] = data_page.reshape(
                2, self.page_size, self.layer_num, self.head_num, self.head_dim
            )
        else:
            real_index = index // self.page_size
            self.kv_buffer[:, real_index : real_index + 1, :, :, :, :] = data_page.reshape(
                2, 1, self.layer_num, self.page_size, self.head_num, self.head_dim
            )


def _rand_tensor(shape: tuple[int, ...], dtype: Any, seed: int) -> Any:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dtype == torch.int8:
        return torch.randint(-120, 120, shape, generator=gen, dtype=torch.int8)
    if dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    ):
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    return torch.randn(shape, generator=gen, dtype=dtype)


def _tensor_bytes(tensor: Any) -> bytes:
    return bytes(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())


class _FakeKvClient(KvControlClient):
    """In-memory ``KvControlClient`` fake backed by real temporary mmap arena files."""

    def __init__(self, tmp_path: Path, *, size_class: int = 0, slot_count: int = 16) -> None:
        super().__init__(tmp_path / "unused.sock", namespace="default", session_id="fake-sglang")
        self._tmp_path = tmp_path
        self.boot_epoch_id = 101
        self.kv_mode = "nvme"
        stride = {0: 69632, 1: 266240, 2: 2101248}[size_class]
        total_bytes = 4096 + slot_count * stride
        arena_path = tmp_path / f"fake_arena_{size_class}.arena"
        with open(arena_path, "wb") as f:
            f.truncate(total_bytes)
        os.chmod(arena_path, 0o600)
        self.arena_info = ArenaInfo(
            arena_id=size_class,
            size_class=size_class,
            shm_path=str(arena_path),
            total_bytes=total_bytes,
            slots_base_offset=4096,
            slot_stride=stride,
            slot_count=slot_count,
            header_bytes=128,
            payload_offset=4096,
        )
        self._next_slot = 0
        self._next_lease = 1
        self._next_gen = 1
        self.active_read_leases: set[int] = set()
        self.active_write_leases: set[int] = set()
        self.aborted_write_leases: list[tuple[int, bool]] = []
        self.released_read_leases: list[int] = []
        self.lease_calls: int = 0
        self.status_calls: int = 0
        self.prefetch_calls: list[list[bytes]] = []
        self.commit_fail_on: set[bytes] = set()
        # digest -> (tier_state, list[(arena_id, slot_idx, gen, gid, payload_bytes, crc32)])
        self.blocks: dict[bytes, tuple[str, list[tuple[int, int, int, int, int, int]]]] = {}
        self.write_slots: dict[int, tuple[int, int, int]] = {}
        # Optional scripted status sequence per digest for polling tests.
        self.scripted_statuses: dict[bytes, list[str]] = {}
        self.prefetch_reply_override: PrefetchCounts | None = None

    def hello(
        self, proto_ver: int = 1, namespace: str | None = None, *, deadline: float | None = None
    ) -> HelloInfo:
        if self.kv_mode == "disabled":
            self._state.negotiated_kv_mode = "disabled"
            self._state.negotiated_boot_epoch_id = 0
            return HelloInfo(
                proto_ver=1, boot_epoch_id=0, kv_mode="disabled", lease_ttl_ms=0, arenas=[]
            )
        self._state.negotiated_kv_mode = self.kv_mode  # type: ignore[assignment]
        self._state.negotiated_boot_epoch_id = self.boot_epoch_id
        return HelloInfo(
            proto_ver=1,
            boot_epoch_id=self.boot_epoch_id,
            kv_mode=self.kv_mode,  # type: ignore[arg-type]
            lease_ttl_ms=30000,
            arenas=[self.arena_info],
        )

    def status(
        self, namespace: str, logical_key_digests: Any, *, deadline: float | None = None
    ) -> list[Any]:
        self.status_calls += 1
        out: list[str] = []
        for digest in logical_key_digests:
            if self.scripted_statuses.get(digest):
                st = self.scripted_statuses[digest].pop(0)
                if not self.scripted_statuses[digest]:
                    self.scripted_statuses[digest].append(st)
                out.append(st)
            elif digest in self.blocks:
                out.append(self.blocks[digest][0])
            else:
                out.append("MISS")
        return out

    def prefetch(
        self, namespace: str, logical_key_digests: Any, *, deadline: float | None = None
    ) -> PrefetchCounts:
        digests = list(logical_key_digests)
        self.prefetch_calls.append(digests)
        if self.prefetch_reply_override is not None:
            return self.prefetch_reply_override
        queued = 0
        already_ram = 0
        missing = 0
        for d in digests:
            if d in self.scripted_statuses:
                queued += 1
            elif d in self.blocks:
                tier, groups = self.blocks[d]
                if tier == "RAM":
                    already_ram += 1
                else:
                    self.blocks[d] = ("RAM", groups)
                    queued += 1
            else:
                missing += 1
        return PrefetchCounts(
            queued=queued, already_ram=already_ram, deduped=0, missing=missing, rejected=0
        )

    def alloc(
        self,
        namespace: str,
        size_class: int,
        count: int,
        client_op_id: int | None = None,
        *,
        boot_epoch_id: int | None = None,
    ) -> list[WriteLeaseHandle]:
        if size_class != self.arena_info.size_class:
            raise ResponseError("ERR kv_invalid_size_class")
        handles: list[WriteLeaseHandle] = []
        for _ in range(count):
            if self._next_slot >= self.arena_info.slot_count:
                raise ResponseError("ERR kv_ram_exhausted")
            slot_idx = self._next_slot
            self._next_slot += 1
            lid = self._next_lease
            self._next_lease += 1
            gen = self._next_gen
            self._next_gen += 1
            self.active_write_leases.add(lid)
            self.write_slots[lid] = (self.arena_info.arena_id, slot_idx, gen)
            handles.append(
                WriteLeaseHandle(
                    boot_epoch_id=self.boot_epoch_id,
                    arena_id=self.arena_info.arena_id,
                    slot_idx=slot_idx,
                    generation=gen,
                    lease_id=lid,
                    lease_ttl_ms=30000,
                )
            )
        return handles

    def commit(
        self,
        namespace: str,
        key_version: int,
        logical_key_digest: bytes,
        expected_groups: int,
        manifest_meta_bytes: bytes,
        group_commits: Any,
        client_op_id: int | None = None,
        *,
        boot_epoch_id: int | None = None,
    ) -> int:
        assert key_version == 2
        if logical_key_digest in self.commit_fail_on:
            raise ResponseError("ERR kv_metadata_exhausted")
        groups: list[tuple[int, int, int, int, int, int]] = []
        for gc in group_commits:
            arena_id, slot_idx, gen = self.write_slots.pop(gc.write_lease_id)
            self.active_write_leases.discard(gc.write_lease_id)
            groups.append((arena_id, slot_idx, gen, gc.layer_group_id, gc.payload_bytes, gc.crc32))
        self.blocks[logical_key_digest] = ("RAM", groups)
        return 1

    def abort(
        self,
        namespace: str,
        write_lease_ids: Any,
        *,
        quiesced: bool,
        boot_epoch_id: int,
    ) -> int:
        count = 0
        for lid in write_lease_ids:
            self.aborted_write_leases.append((lid, quiesced))
            if lid in self.active_write_leases:
                self.active_write_leases.remove(lid)
                self.write_slots.pop(lid, None)
                count += 1
        return count

    def lease(
        self,
        namespace: str,
        key_version: int,
        expected_prev_digest: bytes,
        expected_start_pos: int,
        logical_key_digests: Any,
        client_op_id: int | None = None,
        *,
        boot_epoch_id: int | None = None,
    ) -> Any:
        from kachedb.kv.client import LeaseBatchResult

        self.lease_calls += 1
        assert key_version == 2
        assert expected_prev_digest == b"\x00" * 32
        assert expected_start_pos == 0

        leased_blocks: list[LeasedBlock] = []
        for idx, digest in enumerate(logical_key_digests):
            entry = self.blocks.get(digest)
            if entry is None or entry[0] != "RAM":
                break
            _, groups = entry
            handles: list[ReadGroupHandle] = []
            for arena_id, slot_idx, gen, gid, payload_bytes, crc32 in groups:
                rlid = self._next_lease
                self._next_lease += 1
                self.active_read_leases.add(rlid)
                handles.append(
                    ReadGroupHandle(
                        read_lease_id=rlid,
                        arena_id=arena_id,
                        slot_idx=slot_idx,
                        generation=gen,
                        layer_group_id=gid,
                        payload_bytes=payload_bytes,
                        crc32=crc32,
                        boot_epoch_id=self.boot_epoch_id,
                    )
                )
            leased_blocks.append(
                LeasedBlock(logical_idx=idx, manifest_gen=1, lease_ttl_ms=30000, groups=handles)
            )
        return LeaseBatchResult(
            contiguous_ready_blocks=len(leased_blocks),
            blocks=leased_blocks,
        )

    def release(
        self,
        namespace: str,
        read_lease_ids: Any,
        *,
        boot_epoch_id: int,
    ) -> int:
        count = 0
        for lid in read_lease_ids:
            self.released_read_leases.append(lid)
            if lid in self.active_read_leases:
                self.active_read_leases.remove(lid)
                count += 1
        return count

    def close(self) -> None:
        pass


# ─── Unit / Contract Tests (No kachedb-server Binary Required) ────────────────


def test_dynamic_backend_factory_registration_matches_sglang_0_5_3_post1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact ``sglang==0.5.3.post1`` ``StorageBackendFactory._create_dynamic_backend``."""

    # Inject synthetic `sglang.srt.mem_cache.hicache_storage` matching v0.5.3.post1.
    class FakeHiCacheStorage(ABC):
        def register_mem_pool_host(self, mem_pool_host: Any) -> None:
            self.mem_pool_host = mem_pool_host

        @abstractmethod
        def get(self, key: str, target_location: Any = None, target_sizes: Any = None) -> Any: ...

        @abstractmethod
        def batch_get(
            self, keys: list[str], target_locations: Any = None, target_sizes: Any = None
        ) -> Any: ...

        @abstractmethod
        def set(
            self,
            key: str,
            value: Any = None,
            target_location: Any = None,
            target_sizes: Any = None,
        ) -> bool: ...

        @abstractmethod
        def batch_set(
            self,
            keys: list[str],
            values: Any = None,
            target_locations: Any = None,
            target_sizes: Any = None,
        ) -> bool: ...

        @abstractmethod
        def exists(self, key: str) -> bool: ...

        def batch_exists(self, keys: list[str]) -> int:
            return 0

    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    mc_pkg = types.ModuleType("sglang.srt.mem_cache")
    hcs_mod = types.ModuleType("sglang.srt.mem_cache.hicache_storage")
    hcs_mod.HiCacheStorage = FakeHiCacheStorage  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sglang", sglang_pkg)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt_pkg)
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache", mc_pkg)
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.hicache_storage", hcs_mod)

    reloaded = importlib.reload(hicache_mod)
    try:
        backend_cls = reloaded.SglangHiCacheConnector
        assert issubclass(backend_cls, FakeHiCacheStorage)

        fake_client = _FakeKvClient(tmp_path)
        cfg = _FakeHiCacheStorageConfig(
            tp_rank=0,
            tp_size=2,
            is_mla_model=False,
            is_page_first_layout=False,
            model_name="meta-llama/Llama-3.1-8B-Instruct",
            extra_config={
                "backend_name": "kachedb",
                "module_path": "kachedb.sglang.hicache",
                "class_name": "SglangHiCacheConnector",
                "weights_revision": "sha-test",
                "exec_config_digest": _EXEC_DIGEST_HEX,
                "client": fake_client,
            },
        )
        # Stock backend_factory.py calls `backend_class(storage_config, kwargs)` positionally!
        backend = backend_cls(cfg, {})
        try:
            pool = _FakeMHATokenToKVPoolHost(
                num_pages=4,
                page_size=4,
                layer_num=2,
                head_num=2,
                head_dim=8,
                dtype=torch.float16,
                layout="layer_first",
            )
            backend.register_mem_pool_host(pool)
            assert backend.mem_pool_host is pool
        finally:
            backend.close()
    finally:
        monkeypatch.undo()
        importlib.reload(hicache_mod)


def test_config_validation_and_backward_compat_exports(tmp_path: Path) -> None:
    """Reject MLA / missing metadata / bad dtypes; preserve legacy sglang exports."""
    assert KacheDBSGLangConnector is not None
    assert KacheDBRadixAdapter is not None
    assert RadixNodeDescriptor is not None

    with pytest.raises(ValueError, match="MLA"):
        SglangHiCacheConnector(
            _FakeHiCacheStorageConfig(
                is_mla_model=True,
                extra_config={
                    "weights_revision": "r1",
                    "exec_config_digest": _EXEC_DIGEST_HEX,
                },
            )
        )

    with pytest.raises(ValueError, match="weights_revision"):
        SglangHiCacheConnector(
            _FakeHiCacheStorageConfig(extra_config={"exec_config_digest": _EXEC_DIGEST_HEX})
        )

    with pytest.raises(ValueError, match="exec_config_digest"):
        SglangHiCacheConnector(_FakeHiCacheStorageConfig(extra_config={"weights_revision": "r1"}))

    with pytest.raises(ValueError, match="Unsupported SGLang KV dtype"):
        SglangHiCacheConnector(
            _FakeHiCacheStorageConfig(
                extra_config={
                    "weights_revision": "r1",
                    "exec_config_digest": _EXEC_DIGEST_HEX,
                    "num_layers": 2,
                    "num_heads": 2,
                    "head_dim": 8,
                    "page_size": 4,
                    "dtype": "int4",
                }
            )
        )

    # Disabled / unreachable server degrades cleanly to misses with zero errors.
    fake_client = _FakeKvClient(tmp_path)
    fake_client.kv_mode = "disabled"
    with SglangHiCacheConnector(
        _FakeHiCacheStorageConfig(
            extra_config={
                "weights_revision": "r1",
                "exec_config_digest": _EXEC_DIGEST_HEX,
                "num_layers": 2,
                "num_heads": 2,
                "head_dim": 8,
                "page_size": 4,
                "dtype": torch.float16,
                "client": fake_client,
            }
        )
    ) as conn:
        t = _rand_tensor((2 * 2 * 4 * 2 * 8,), torch.float16, 1)
        assert conn.batch_set(["p0"], [t]) is False
        assert conn.batch_exists(["p0"]) == 0
        assert conn.exists("p0") is False
        assert conn.batch_get(["p0"], [torch.zeros_like(t)]) == [None]
        assert conn.get("p0", torch.zeros_like(t)) is None


def test_stock_scheduler_identity_and_unsupported_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reproduce the pinned call chain without importing SGLang's CUDA runtime.
    scope = {
        "__name__": "sglang.srt.managers.scheduler",
        "connector": SglangHiCacheConnector,
    }
    exec(
        "class Scheduler:\n"
        "    def __init__(self, server_args, pp_rank, config):\n"
        "        self.server_args = server_args\n"
        "        self.pp_rank = pp_rank\n"
        "        self.pp_size = server_args.pp_size\n"
        "        self.storage = self.init_storage(config)\n"
        "        self.clear_handler = self.clear_hicache_storage_wrapped\n"
        "    def init_storage(self, config):\n"
        "        return connector(config)\n"
        "    def clear_hicache_storage_wrapped(self, request):\n"
        "        raise AssertionError('stock handler would report a false success')\n",
        scope,
    )
    io_struct = types.ModuleType("sglang.srt.managers.io_struct")
    monkeypatch.setattr(io_struct, "ClearHiCacheReqOutput", types.SimpleNamespace, raising=False)
    monkeypatch.setitem(sys.modules, io_struct.__name__, io_struct)
    scheduler = scope["Scheduler"]
    raw_extra = {
        "weights_revision": "r1",
        "exec_config_digest": _EXEC_DIGEST_HEX,
        "num_layers": 2,
        "num_heads": 1,
        "head_dim": 4,
        "page_size": 2,
        "dtype": torch.float16,
    }
    cfg = _FakeHiCacheStorageConfig(extra_config=raw_extra)
    args = types.SimpleNamespace(pp_size=2, enable_lora=False)
    worker = scheduler(args, 0, cfg)
    with worker.storage as first, scheduler(args, 1, cfg).storage as second:
        first_key = first._make_opaque_key("same-tokens", first._require_geometry())
        second_key = second._make_opaque_key("same-tokens", second._require_geometry())
        assert (first_key.pp_rank, second_key.pp_rank, second_key.pp_world_size) == (0, 1, 2)
        assert first_key.digest() != second_key.digest()
        assert first.get_stats() is None
        assert first.client_metrics()["pages_loaded"] == 0
        assert worker.clear_handler(object()).success is False
        with pytest.raises(NotImplementedError, match="does not support clearing"):
            first.clear()

    raw_extra["pp_rank"] = 0
    with pytest.raises(ValueError, match="disagrees with the SGLang scheduler"):
        scheduler(args, 1, cfg)
    args.enable_lora = True
    with pytest.raises(ValueError, match="requires LoRA to be disabled"):
        scheduler(args, 0, cfg)


def test_base_sdk_import_skips_incompatible_sglang_runtime() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib.abc, sys\n"
            "class BrokenSglang(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname == 'sglang':\n"
            "            raise RuntimeError('cannot initialize SGLang')\n"
            "sys.meta_path.insert(0, BrokenSglang())\n"
            "from kachedb import KacheClient\n"
            "from kachedb.sglang import KacheDBSGLangConnector\n"
            "assert 'kachedb.sglang.hicache' not in sys.modules\n",
        ],
        check=True,
        timeout=5,
    )


def test_batch_exists_acquires_zero_leases_and_polls_nvme_promotion(tmp_path: Path) -> None:
    """Verify advisory ``batch_exists`` acquires zero leases, polls NVMe->RAM, and times out."""
    fake_client = _FakeKvClient(tmp_path)
    with SglangHiCacheConnector(
        _FakeHiCacheStorageConfig(
            extra_config={
                "weights_revision": "r1",
                "exec_config_digest": _EXEC_DIGEST_HEX,
                "num_layers": 2,
                "num_heads": 2,
                "head_dim": 8,
                "page_size": 4,
                "dtype": torch.float16,
                "prefetch_wait_ms": 100,
                "prefetch_poll_interval_ms": 1.0,
                "client": fake_client,
            }
        )
    ) as conn:
        geom = conn._require_geometry()
        d0 = conn._make_opaque_key("page-0", geom).digest()
        d1 = conn._make_opaque_key("page-1", geom).digest()
        d2 = conn._make_opaque_key("page-2", geom).digest()

        # page-0 already RAM, page-1 NVME -> PROMOTING -> RAM, page-2 MISS.
        fake_client.scripted_statuses[d0] = ["RAM"]
        fake_client.scripted_statuses[d1] = ["NVME", "PROMOTING", "RAM"]
        fake_client.scripted_statuses[d2] = ["MISS"]

        ready = conn.batch_exists(["page-0", "page-1", "page-2"])
        assert ready == 2
        assert fake_client.lease_calls == 0
        assert not fake_client.active_read_leases
        assert fake_client.prefetch_calls == [[d1]]
        assert conn.client_metrics()["kv_client_prefetch_timely_hits"] == 1

        # Timeout path: page-1 stays PROMOTING past deadline.
        fake_client.scripted_statuses[d0] = ["RAM"]
        fake_client.scripted_statuses[d1] = ["NVME", "PROMOTING"]
        conn._prefetch_wait_s = 0.005
        ready_timeout = conn.batch_exists(["page-0", "page-1"])
        assert ready_timeout == 1
        assert fake_client.lease_calls == 0
        assert conn.client_metrics()["kv_client_prefetch_timeouts"] == 1

        # A zero wait still checks RAM but skips promotion polling.
        conn._prefetch_wait_s = 0
        fake_client.scripted_statuses[d1] = ["PROMOTING", "RAM"]
        calls = fake_client.status_calls
        assert conn.batch_exists(["page-0", "page-1"]) == 1
        assert fake_client.status_calls == calls + 1


def test_prefetch_deadline_rejects_late_reply_and_preserves_ram_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeKvClient(tmp_path)
    with SglangHiCacheConnector(
        _FakeHiCacheStorageConfig(
            extra_config={
                "weights_revision": "r1",
                "exec_config_digest": _EXEC_DIGEST_HEX,
                "num_layers": 2,
                "num_heads": 1,
                "head_dim": 4,
                "page_size": 2,
                "dtype": torch.float16,
                "client": fake,
            }
        )
    ) as conn:
        now = 10.0
        calls: list[float] = []

        def wait(seconds: float) -> None:
            nonlocal now
            now += seconds

        def late_status(*_args: Any, deadline: float) -> list[str]:
            calls.append(deadline)
            if len(calls) == 1:
                return ["RAM", "PROMOTING"]
            wait(0.030)
            return ["RAM", "RAM"]

        monkeypatch.setattr(
            hicache_mod, "time", types.SimpleNamespace(monotonic=lambda: now, sleep=wait)
        )
        monkeypatch.setattr(fake, "status", late_status)
        assert conn.batch_exists(["hot", "warming"]) == 1
        assert calls == [10.025, 10.025]
        assert conn.client_metrics()["kv_client_prefetch_timeouts"] == 1
        assert conn.client_metrics()["kv_client_prefetch_timely_hits"] == 0


def test_probe_to_copy_eviction_and_write_abort_on_commit_failure(tmp_path: Path) -> None:
    """Verify ``[tensor_0, None]`` on probe-to-copy eviction and ``KVABORT(quiesced=1)``."""
    fake_client = _FakeKvClient(tmp_path)
    with SglangHiCacheConnector(
        _FakeHiCacheStorageConfig(
            extra_config={
                "weights_revision": "r1",
                "exec_config_digest": _EXEC_DIGEST_HEX,
                "num_layers": 2,
                "num_heads": 2,
                "head_dim": 8,
                "page_size": 4,
                "dtype": torch.float16,
                "client": fake_client,
            }
        )
    ) as conn:
        t0 = _rand_tensor((2 * 2 * 4 * 2 * 8,), torch.float16, 10)
        t1 = _rand_tensor((2 * 2 * 4 * 2 * 8,), torch.float16, 11)
        assert conn.batch_set(["p0", "p1"], [t0, t1]) is True
        assert conn.batch_exists(["p0", "p1"]) == 2
        assert fake_client.lease_calls == 0

        # Simulate eviction of p1 between batch_exists and batch_get.
        geom = conn._require_geometry()
        d1 = conn._make_opaque_key("p1", geom).digest()
        fake_client.blocks.pop(d1)

        dst0 = torch.zeros_like(t0)
        dst1 = torch.zeros_like(t1)
        out = conn.batch_get(["p0", "p1"], [dst0, dst1], target_sizes=[geom.page_bytes] * 2)
        assert len(out) == 2
        assert out[0] is dst0
        assert out[1] is None
        assert torch.equal(dst0, t0)
        assert not fake_client.active_read_leases

        # Verify single-key get/set/exists and wrong target_size rejection.
        t2 = _rand_tensor((2 * 2 * 4 * 2 * 8,), torch.float16, 12)
        assert conn.set("p2", t2) is True
        assert conn.exists("p2") is True
        auto_alloc = conn.get("p2")
        assert auto_alloc is not None and torch.equal(auto_alloc, t2)
        assert conn.get("p2", torch.zeros_like(t2), target_size=geom.page_bytes - 2) is None
        assert not fake_client.active_read_leases

        # Verify KVABORT(quiesced=1) when KVCOMMIT fails.
        d3 = conn._make_opaque_key("p3", geom).digest()
        fake_client.commit_fail_on.add(d3)
        assert conn.set("p3", t2) is False
        assert not fake_client.active_write_leases
        assert fake_client.aborted_write_leases
        assert all(quiesced is True for _, quiesced in fake_client.aborted_write_leases)
        assert int(conn.client_metrics()["write_aborts"]) >= 1


@pytest.mark.parametrize("layout", ["layer_first", "page_first", "page_first_direct"])
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int8,
        *(
            [torch.float8_e4m3fn, torch.float8_e5m2]
            if hasattr(torch, "float8_e4m3fn") and hasattr(torch, "float8_e5m2")
            else []
        ),
    ],
)
def test_all_host_layouts_dtypes_and_mode_b_layer_groups(
    tmp_path: Path, layout: str, dtype: Any
) -> None:
    """Verify bit-exact Mode A & Mode B round-trip across all 3 SGLang host layouts and 6 dtypes."""
    # Force Mode B (expected_groups = 3 over 5 layers -> group layer counts 2, 2, 1)
    # when 1 layer = 2 * 1 * 4 * 16 * 128 * elem_bytes:
    # For 1-byte dtypes, choose head_dim=128, num_heads=16, page_size=8 => 1 layer = 32 KiB
    # so 5 layers = 160 KiB > 64 KiB class -> expected_groups = 3 (max_layers=2 per 64 KiB slot)!
    elem = torch.empty((), dtype=dtype).element_size()
    # Keep per-layer bytes = 32 KiB for every dtype so 5 layers = 160 KiB -> 3 groups in 64 KiB!
    head_dim = 128 // elem
    pool = _FakeMHATokenToKVPoolHost(
        num_pages=4,
        page_size=8,
        layer_num=5,
        head_num=16,
        head_dim=head_dim,
        dtype=torch.uint8 if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else dtype,
        layout=layout,
    )
    pool.device_pool = types.SimpleNamespace(dtype=dtype)
    fake_client = _FakeKvClient(tmp_path, size_class=0, slot_count=32)
    cfg = _FakeHiCacheStorageConfig(
        is_page_first_layout=(layout != "layer_first"),
        extra_config={
            "weights_revision": "r-mode-b",
            "exec_config_digest": _EXEC_DIGEST_HEX,
            "client": fake_client,
        },
    )
    with SglangHiCacheConnector(cfg, {}) as conn:
        conn.register_mem_pool_host(pool)

        # Populate pages 0 and 1 in host pool (page_size = 8 tokens per page).
        assert conn._require_geometry().dtype == hicache_mod._parse_kv_dtype(dtype)
        p0_src = _rand_tensor(pool.get_data_page(0).shape, dtype, 100).view(pool.dtype)
        p1_src = _rand_tensor(pool.get_data_page(8).shape, dtype, 101).view(pool.dtype)
        pool.set_from_flat_data_page(0, p0_src)
        pool.set_from_flat_data_page(8, p1_src)

        vals = [pool.get_data_page(0), pool.get_data_page(8)]
        assert conn.batch_set(["h0", "h1"], vals) is True

        # Verify Mode B produced 3 layer groups per page (2 + 2 + 1 = 5 layers).
        geom = conn._require_geometry()
        d0 = conn._make_opaque_key("h0", geom).digest()
        assert len(fake_client.blocks[d0][1]) == 3

        assert conn.batch_exists(["h0", "h1"]) == 2
        dsts = [pool.get_dummy_flat_data_page(), pool.get_dummy_flat_data_page()]
        restored = conn.batch_get(["h0", "h1"], dsts)
        assert restored[0] is dsts[0] and restored[1] is dsts[1]

        pool.set_from_flat_data_page(16, restored[0])
        pool.set_from_flat_data_page(24, restored[1])
        assert _tensor_bytes(pool.get_data_page(16)) == _tensor_bytes(p0_src)
        assert _tensor_bytes(pool.get_data_page(24)) == _tensor_bytes(p1_src)
        assert not fake_client.active_read_leases
        assert not fake_client.active_write_leases


# ─── Live Cross-Process kachedb-server E2E Tests ──────────────────────────────


def _server_bin() -> Path:
    env_bin = os.environ.get("KACHEDB_SERVER_BIN")
    path = Path(env_bin) if env_bin else DEFAULT_SERVER_BIN
    if not path.is_file() or not os.access(path, os.X_OK):
        if env_bin:
            pytest.fail(f"KACHEDB_SERVER_BIN is not an executable file at {path}")
        pytest.skip(f"kachedb-server binary not found at {path}")
    return path.resolve()


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_unix(sock_path: Path, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(0.2)
                    s.connect(str(sock_path))
                    return
            except OSError:
                pass
        time.sleep(0.05)
    raise TimeoutError(f"kachedb-server Unix socket {sock_path} did not open in {timeout}s")


class _LiveKvServer:
    def __init__(
        self,
        *,
        work_dir: Path,
        instance_id: str,
        nvme_enabled: bool = True,
        ram_max_mb: int = 2,
        nvme_max_mb: int = 8,
        high_watermark: int = 50,
        low_watermark: int = 25,
    ) -> None:
        self.work_dir = work_dir
        self.port = _free_tcp_port()
        self.shm_dir = work_dir / "shm"
        self.sock_dir = work_dir / "sock"
        self.nvme_dir = work_dir / "nvme"
        self.shm_dir.mkdir(parents=True, exist_ok=True)
        self.sock_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.sock_dir, 0o700)
        self.sock_path = self.sock_dir / "kv.sock"

        conf_path = work_dir / f"kachedb_{instance_id}.conf"
        conf_path.write_text(
            f"""
bind 127.0.0.1
port {self.port}
workers 1
pool-mb 4
shm no
snapshot no
appendonly no
instance-id {instance_id}
kv-cache-enabled yes
kv-unix-socket {self.sock_path}
kv-shm-dir {self.shm_dir}
kv-ram-max-mb {ram_max_mb}
kv-ram-class-weights 64KB:100,256KB:0,2MB:0
kv-ram-high-watermark {high_watermark}
kv-ram-low-watermark {low_watermark}
kv-ram-promotion-reserve-pct 15
kv-nvme-enabled {"yes" if nvme_enabled else "no"}
kv-nvme-dir {self.nvme_dir}
kv-nvme-max-mb {nvme_max_mb}
kv-nvme-io-threads 2
kv-nvme-direct-io no
""",
            encoding="utf-8",
        )
        self.proc = subprocess.Popen(
            [str(_server_bin()), "--config", str(conf_path)],
            cwd=work_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_unix(self.sock_path)
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2.0)


@pytest.fixture()
def short_work_dir() -> Iterator[Path]:
    root = "/dev/shm" if sys.platform == "linux" else "/tmp"
    d = Path(tempfile.mkdtemp(prefix=f"kdb_u5_{os.getpid()}_", dir=root))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_live_sglang_multi_page_zero_leak_and_mode_b(short_work_dir: Path) -> None:
    """Live server E2E: >=2 pages with page_size > 1, zero-leak batch_exists, and Mode B groups."""
    srv = _LiveKvServer(
        work_dir=short_work_dir,
        instance_id="u5mp",
        nvme_enabled=False,
        ram_max_mb=2,
    )
    try:
        # 5 layers * 2 * 8 tokens * 16 heads * 64 dim * 2B (FP16) = 160 KiB -> 3 Mode B groups!
        pool = _FakeMHATokenToKVPoolHost(
            num_pages=6,
            page_size=8,
            layer_num=5,
            head_num=16,
            head_dim=64,
            dtype=torch.float16,
            layout="page_first",
        )
        cfg = _FakeHiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            is_page_first_layout=True,
            model_name="meta-llama/Llama-3.1-8B-Instruct",
            extra_config={
                "socket_path": str(srv.sock_path),
                "namespace": "sglang_u5",
                "weights_revision": "rev-live-1",
                "exec_config_digest": _EXEC_DIGEST_HEX,
                "prefetch_wait_ms": 50,
            },
        )
        with SglangHiCacheConnector(cfg, {}) as conn:
            conn.register_mem_pool_host(pool)

            src_pages = []
            for p in range(3):
                t = _rand_tensor(pool.get_data_page(p * 8).shape, torch.float16, 200 + p)
                pool.set_from_flat_data_page(p * 8, t)
                src_pages.append(t)

            keys = ["page-hash-0", "page-hash-1", "page-hash-2"]
            assert conn.batch_set(keys, [pool.get_data_page(p * 8) for p in range(3)]) is True

            # Call batch_exists repeatedly WITHOUT follow-up batch_get -> zero active leases!
            for _ in range(5):
                assert conn.batch_exists([*keys, "page-hash-missing"]) == 3

            stats = conn._client.stats()
            assert int(stats["kv_active_leases"]) == 0
            assert int(stats["kv_tier2_held_bytes"]) == 0

            # Restore all 3 pages via batch_get and assert bit-exact parity + zero leases!
            dsts = [pool.get_dummy_flat_data_page() for _ in range(3)]
            got = conn.batch_get(keys, dsts)
            assert all(g is d for g, d in zip(got, dsts, strict=True))
            for p in range(3):
                pool.set_from_flat_data_page((p + 3) * 8, got[p])
                assert torch.equal(pool.get_data_page((p + 3) * 8), src_pages[p])

            stats_after = conn._client.stats()
            assert int(stats_after["kv_active_leases"]) == 0
            assert int(stats_after["kv_tier2_held_bytes"]) == 0
    finally:
        srv.stop()


def test_live_sglang_probe_to_copy_eviction_returns_partial_none(short_work_dir: Path) -> None:
    """Live server E2E: page evicted between ``batch_exists`` and ``batch_get`` returns ``None``."""
    # RAM-only server with ~15 64 KiB slots: fill until page-1 is evicted while keeping page-0 hot.
    srv = _LiveKvServer(
        work_dir=short_work_dir,
        instance_id="u5evict",
        nvme_enabled=False,
        ram_max_mb=1,
    )
    try:
        pool = _FakeMHATokenToKVPoolHost(
            num_pages=4,
            page_size=4,
            layer_num=2,
            head_num=4,
            head_dim=16,
            dtype=torch.float16,
            layout="layer_first",
        )
        cfg = _FakeHiCacheStorageConfig(
            extra_config={
                "socket_path": str(srv.sock_path),
                "namespace": "sglang_evict",
                "weights_revision": "rev-evict",
                "exec_config_digest": _EXEC_DIGEST_HEX,
            }
        )
        with SglangHiCacheConnector(cfg, {}) as conn:
            conn.register_mem_pool_host(pool)
            t0 = _rand_tensor(pool.get_data_page(0).shape, torch.float16, 300)
            t1 = _rand_tensor(pool.get_data_page(4).shape, torch.float16, 301)
            assert conn.batch_set(["ev-0", "ev-1"], [t0, t1]) is True
            assert conn.batch_exists(["ev-0", "ev-1"]) == 2

            # Hold ev-0 via a second OS-authenticated client while filling RAM so
            # RAM-only eviction deterministically evicts ev-1 while keeping ev-0 resident.
            geom = conn._require_geometry()
            d0 = conn._make_opaque_key("ev-0", geom).digest()
            d1 = conn._make_opaque_key("ev-1", geom).digest()
            holder = KvControlClient(srv.sock_path, namespace="sglang_evict", session_id="pin-ev0")
            try:
                holder_hello = holder.hello()
                pin_reply = holder.lease(
                    "sglang_evict",
                    2,
                    b"\x00" * 32,
                    0,
                    [d0],
                    boot_epoch_id=holder_hello.boot_epoch_id,
                )
                assert pin_reply.contiguous_ready_blocks == 1
                pin_ids = [g.read_lease_id for g in pin_reply.blocks[0].groups]
                try:
                    evicted = False
                    for i in range(40):
                        filler = _rand_tensor(pool.get_data_page(0).shape, torch.float16, 400 + i)
                        conn.set(f"filler-{i}", filler)
                        sts = conn._client.status("sglang_evict", [d0, d1])
                        if sts == ["RAM", "MISS"]:
                            evicted = True
                            break
                    assert evicted, "Expected ev-1 to be evicted while ev-0 stayed pinned in RAM"
                finally:
                    holder.release(
                        "sglang_evict", pin_ids, boot_epoch_id=holder_hello.boot_epoch_id
                    )
            finally:
                holder.close()

            dst0 = pool.get_dummy_flat_data_page()
            dst1 = pool.get_dummy_flat_data_page()
            out = conn.batch_get(["ev-0", "ev-1"], [dst0, dst1])
            assert out[0] is dst0
            assert out[1] is None
            assert torch.equal(dst0, t0)
            assert int(conn._client.stats()["kv_active_leases"]) == 0
    finally:
        srv.stop()


def test_live_sglang_cold_ram_nvme_promotion_restore(short_work_dir: Path) -> None:
    """Live server E2E: NVMe-only pages promote via ``batch_exists`` and copy via ``batch_get``."""
    srv = _LiveKvServer(
        work_dir=short_work_dir,
        instance_id="u5nvme",
        nvme_enabled=True,
        ram_max_mb=1,  # 15 slots; high=50%, low=25% spills cold pages to Tier 3 NVMe.
        nvme_max_mb=8,
        high_watermark=50,
        low_watermark=25,
    )
    try:
        pool = _FakeMHATokenToKVPoolHost(
            num_pages=4,
            page_size=4,
            layer_num=2,
            head_num=4,
            head_dim=16,
            dtype=torch.bfloat16,
            layout="layer_first",
        )
        cfg = _FakeHiCacheStorageConfig(
            extra_config={
                "socket_path": str(srv.sock_path),
                "namespace": "sglang_nvme",
                "weights_revision": "rev-nvme",
                "exec_config_digest": _EXEC_DIGEST_HEX,
                "prefetch_wait_ms": 2000,
                "prefetch_poll_interval_ms": 5.0,
            }
        )
        with SglangHiCacheConnector(cfg, {}) as conn:
            conn.register_mem_pool_host(pool)
            geom = conn._require_geometry()

            pages: dict[str, Any] = {}
            ordered_keys: list[str] = []
            for i in range(10):
                k = f"nvme-pg-{i}"
                t = _rand_tensor(pool.get_data_page(0).shape, torch.bfloat16, 500 + i)
                assert conn.set(k, t) is True
                pages[k] = t
                ordered_keys.append(k)

            # Wait until >= 2 pages are strictly NVME-resident (cold in RAM).
            digests = [conn._make_opaque_key(k, geom).digest() for k in ordered_keys]
            nvme_keys: list[str] = []
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                statuses = conn._client.status("sglang_nvme", digests)
                nvme_keys = [
                    k for k, st in zip(ordered_keys, statuses, strict=True) if st == "NVME"
                ]
                if len(nvme_keys) >= 2:
                    break
                time.sleep(0.05)

            assert len(nvme_keys) >= 2, f"Expected >=2 NVME-resident pages, got {nvme_keys!r}"
            target_keys = nvme_keys[:2]

            # Advisory batch_exists triggers KVPREFETCH and waits for RAM promotion (0 leases).
            ready = conn.batch_exists(target_keys)
            assert ready == 2
            assert int(conn._client.stats()["kv_active_leases"]) == 0
            assert int(conn.client_metrics()["kv_client_prefetch_timely_hits"]) >= 1

            # Lease-scoped batch_get restores both promoted pages bit-for-bit and releases leases.
            dsts = [pool.get_dummy_flat_data_page(), pool.get_dummy_flat_data_page()]
            restored = conn.batch_get(target_keys, dsts)
            assert restored[0] is dsts[0] and restored[1] is dsts[1]
            for k, dst in zip(target_keys, dsts, strict=True):
                assert torch.equal(dst, pages[k])

            srv_stats = conn._client.stats()
            assert int(srv_stats["kv_active_leases"]) == 0
            assert int(srv_stats["kv_spills_total"]) >= 2
            assert int(srv_stats["kv_promotions_total"]) >= 2
            assert int(srv_stats["kv_promotions_leased_total"]) >= 2
    finally:
        srv.stop()


def test_live_sglang_concurrent_controller_threads_and_epoch_rollover(
    short_work_dir: Path,
) -> None:
    """Live server E2E: concurrent exists/get/set threads + clean recovery after server restart."""
    srv1 = _LiveKvServer(
        work_dir=short_work_dir,
        instance_id="u5conc1",
        nvme_enabled=False,
        ram_max_mb=2,
    )
    srv2: _LiveKvServer | None = None
    try:
        pool = _FakeMHATokenToKVPoolHost(
            num_pages=4,
            page_size=4,
            layer_num=2,
            head_num=2,
            head_dim=16,
            dtype=torch.float16,
            layout="page_first_direct",
        )
        cfg = _FakeHiCacheStorageConfig(
            is_page_first_layout=True,
            extra_config={
                "socket_path": str(srv1.sock_path),
                "namespace": "sglang_conc",
                "weights_revision": "rev-conc",
                "exec_config_digest": _EXEC_DIGEST_HEX,
                "max_connections": 6,
            },
        )
        with SglangHiCacheConnector(cfg, {}) as conn:
            conn.register_mem_pool_host(pool)

            seed_keys = [f"seed-{i}" for i in range(4)]
            seed_vals = [
                _rand_tensor(pool.get_data_page(0).shape, torch.float16, 600 + i) for i in range(4)
            ]
            assert conn.batch_set(seed_keys, seed_vals) is True
            epoch1 = int(conn.client_metrics()["boot_epoch_id"])
            assert epoch1 > 0

            errors: list[BaseException] = []
            barrier = threading.Barrier(3)

            def run_exists() -> None:
                try:
                    barrier.wait(timeout=5.0)
                    for _ in range(15):
                        assert conn.batch_exists(seed_keys) == 4
                except BaseException as exc:  # pragma: no cover - assertion path
                    errors.append(exc)

            def run_get() -> None:
                try:
                    barrier.wait(timeout=5.0)
                    for _ in range(15):
                        dsts = [pool.get_dummy_flat_data_page() for _ in range(4)]
                        got = conn.batch_get(seed_keys, dsts)
                        for idx, (g, s) in enumerate(zip(got, seed_vals, strict=True)):
                            assert g is dsts[idx] and torch.equal(g, s)
                except BaseException as exc:  # pragma: no cover - assertion path
                    errors.append(exc)

            def run_set() -> None:
                try:
                    barrier.wait(timeout=5.0)
                    for i in range(6):
                        t = _rand_tensor(pool.get_data_page(0).shape, torch.float16, 700 + i)
                        assert conn.set(f"writer-{i}", t) is True
                except BaseException as exc:  # pragma: no cover - assertion path
                    errors.append(exc)

            with ThreadPoolExecutor(max_workers=3) as ex:
                futs = [ex.submit(run_exists), ex.submit(run_get), ex.submit(run_set)]
                for f in futs:
                    f.result()

            assert not errors, f"Concurrent HiCacheController errors: {errors!r}"
            assert int(conn._client.stats()["kv_active_leases"]) == 0

            # Restart server on same Unix socket path -> new boot_epoch_id rollover!
            srv1.stop()
            srv2 = _LiveKvServer(
                work_dir=short_work_dir,
                instance_id="u5conc2",
                nvme_enabled=False,
                ram_max_mb=2,
            )
            # First call after restart detects epoch drop cleanly (miss), then remaps.
            assert conn.batch_exists(seed_keys) == 0
            # Next write/read works seamlessly on the new boot_epoch_id!
            after_t = _rand_tensor(pool.get_data_page(0).shape, torch.float16, 800)
            assert conn.set("post-restart-0", after_t) is True
            epoch2 = int(conn.client_metrics()["boot_epoch_id"])
            assert epoch2 != epoch1 and epoch2 > 0
            dst_after = pool.get_dummy_flat_data_page()
            assert conn.get("post-restart-0", dst_after) is dst_after
            assert torch.equal(dst_after, after_t)
            assert int(conn._client.stats()["kv_active_leases"]) == 0
    finally:
        srv1.stop()
        if srv2 is not None:
            srv2.stop()


def _live_fault_config(server: _LiveKvServer) -> _FakeHiCacheStorageConfig:
    return _FakeHiCacheStorageConfig(
        extra_config={
            "socket_path": str(server.sock_path),
            "namespace": "sglang_faults",
            "weights_revision": "fault-test",
            "exec_config_digest": _EXEC_DIGEST_HEX,
            "num_layers": 2,
            "num_heads": 1,
            "head_dim": 4,
            "page_size": 2,
            "dtype": torch.float16,
        }
    )


def test_sglang_stale_save_returns_false_and_aborts(
    short_work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kachedb.kv import KvAdminClient, KvNamespaceChangedError, UnsupportedByServer

    server = _LiveKvServer(
        work_dir=short_work_dir, instance_id="sglang-namespace", nvme_enabled=False
    )
    try:
        with (
            SglangHiCacheConnector(_live_fault_config(server)) as conn,
            KvAdminClient(server.sock_path) as admin,
        ):
            client = conn._client
            client.hello(namespace="sglang_faults")
            try:
                before = admin.namespace_info("sglang_faults")
            except UnsupportedByServer:
                pytest.skip("Test requires a server with namespace invalidation")
            commit = client.commit
            calls = []

            def invalidate_before_commit(*args: Any, **kwargs: Any) -> int:
                calls.append(args[2])
                admin.invalidate_namespace(
                    "sglang_faults", expected_boot_token=before.boot_token, expected_generation=1
                )
                with pytest.raises(KvNamespaceChangedError) as failure:
                    commit(*args, **kwargs)
                raise failure.value

            monkeypatch.setattr(client, "commit", invalidate_before_commit)
            value = torch.ones(32, dtype=torch.float16)
            assert conn.batch_set(["stale-page"], [value]) is False
            assert len(calls) == 1
            assert client.stats()["kv_active_leases"] == 0
            assert client.status("sglang_faults", calls) == ["MISS"]
    finally:
        server.stop()


def test_live_failed_read_only_cancels_its_own_lease_and_close_drains_writer(
    short_work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _LiveKvServer(work_dir=short_work_dir, instance_id="u5fault", nvme_enabled=False)
    value = torch.ones(32, dtype=torch.float16)
    allocated = threading.Event()
    allow_write = threading.Event()
    read_reclaimed = threading.Event()
    closing = threading.Event()
    cancelled: list[int] = []
    read_ops: list[int] = []

    try:
        with (
            SglangHiCacheConnector(_live_fault_config(server)) as conn,
            KvControlClient(server.sock_path) as monitor,
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            assert conn.set("seed", value)
            client = conn._client
            execute = client._execute

            def inject(args: list[str | bytes], **kwargs: Any) -> Any:
                reply = execute(args, **kwargs)
                if args[0] == "KVALLOC":
                    allocated.set()
                    assert allow_write.wait(5)
                elif args[0] == "KVLEASE":
                    read_ops.append(int(args[2]))
                    raise KacheTimeoutError("lost read lease reply")
                elif args[0] == "KVRELEASE_OP":
                    cancelled.append(int(args[2]))
                    read_reclaimed.set()
                return reply

            def close_connector() -> None:
                closing.set()
                conn.close()

            monkeypatch.setattr(client, "_execute", inject)
            writer = executor.submit(conn.set, "healthy-write", value)
            try:
                assert allocated.wait(5)
                assert conn.get("seed") is None
                assert read_reclaimed.wait(5)
                assert cancelled == read_ops
                assert monitor.stats()["kv_active_leases"] == 1
                closer = executor.submit(close_connector)
                assert closing.wait(5)
                with pytest.raises(TimeoutError):
                    closer.result(timeout=0.05)
            finally:
                allow_write.set()
            assert writer.result(timeout=5)
            closer.result(timeout=5)
            assert monitor.stats()["kv_active_leases"] == 0
            key = conn._make_opaque_key("healthy-write", conn._require_geometry()).digest()
            assert monitor.status("sglang_faults", [key]) == ["RAM"]
    finally:
        server.stop()


@pytest.mark.parametrize("alloc_reply", [[b"malformed-handle"], []], ids=["malformed", "missing"])
def test_live_malformed_alloc_reply_is_recovered(
    short_work_dir: Path, monkeypatch: pytest.MonkeyPatch, alloc_reply: list[bytes]
) -> None:
    server = _LiveKvServer(work_dir=short_work_dir, instance_id="u5proto", nvme_enabled=False)
    reclaimed = threading.Event()
    allow_reclaim = threading.Event()
    closed = threading.Event()
    try:
        with (
            SglangHiCacheConnector(_live_fault_config(server)) as conn,
            KvControlClient(server.sock_path) as monitor,
        ):
            client = conn._client
            execute = client._execute
            close = client.close

            def inject(args: list[str | bytes], **kwargs: Any) -> Any:
                if args[0] == "KVRELEASE_OP":
                    assert allow_reclaim.wait(5)
                reply = execute(args, **kwargs)
                if args[0] == "KVALLOC":
                    # Valid RESP, but no write lease handle the SDK can decode or abort directly.
                    return alloc_reply
                if args[0] == "KVRELEASE_OP":
                    assert reply == 1
                    reclaimed.set()
                return reply

            def close_client() -> None:
                close()
                closed.set()

            monkeypatch.setattr(client, "_execute", inject)
            monkeypatch.setattr(client, "close", close_client)
            try:
                assert conn.set("malformed", torch.ones(32, dtype=torch.float16)) is False
                assert monitor.stats()["kv_active_leases"] == 1
                conn.close()
                assert not closed.is_set()
            finally:
                allow_reclaim.set()
            assert reclaimed.wait(5)
            assert closed.wait(5)
            assert monitor.stats()["kv_active_leases"] == 0
            assert not client.pending_ops
    finally:
        server.stop()


def test_live_batch_set_reports_failure_if_server_restarts_between_pages(
    short_work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _LiveKvServer(work_dir=short_work_dir, instance_id="u5batch1", nvme_enabled=False)
    second: _LiveKvServer | None = None
    value = torch.ones(32, dtype=torch.float16)
    keys = ["first", "second"]
    try:
        with SglangHiCacheConnector(_live_fault_config(first)) as conn:
            client = conn._client
            alloc = client.alloc
            attempts = 0

            def restart_between_pages(*args: Any, **kwargs: Any) -> list[WriteLeaseHandle]:
                nonlocal attempts, second
                attempts += 1
                if attempts == 2:
                    first.stop()
                    second = _LiveKvServer(
                        work_dir=short_work_dir, instance_id="u5batch2", nvme_enabled=False
                    )
                return alloc(*args, **kwargs)

            monkeypatch.setattr(client, "alloc", restart_between_pages)
            assert conn.batch_set(keys, [value, value]) is False
            assert attempts == 2
            assert second is not None
            digests = [
                conn._make_opaque_key(key, conn._require_geometry()).digest() for key in keys
            ]
            assert client.status("sglang_faults", digests) == ["MISS", "MISS"]
            assert conn.batch_set(keys, [value, value])
            assert client.status("sglang_faults", digests) == ["RAM", "RAM"]
    finally:
        first.stop()
        if second is not None:
            second.stop()


def test_live_restore_conversion_failure_returns_only_the_copied_prefix(
    short_work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _LiveKvServer(work_dir=short_work_dir, instance_id="u5copy", nvme_enabled=False)
    cfg = _live_fault_config(server)
    assert cfg.extra_config is not None
    cfg.extra_config["host_layout"] = "page_first"
    try:
        with SglangHiCacheConnector(cfg) as conn:
            value = torch.ones(32, dtype=torch.float16)
            keys = ["p0", "p1", "p2"]
            assert conn.batch_set(keys, [value] * len(keys))
            frombuffer = torch.frombuffer
            copies = 0

            def fail_second_page(*args: Any, **kwargs: Any) -> Any:
                nonlocal copies
                copies += 1
                if copies == 2:
                    raise MemoryError("could not allocate conversion buffer")
                return frombuffer(*args, **kwargs)

            targets = [torch.zeros_like(value) for _ in keys]
            with monkeypatch.context() as fault:
                fault.setattr(torch, "frombuffer", fail_second_page)
                result = conn.batch_get(keys, targets)
            assert result[0] is targets[0]
            assert torch.equal(result[0], value)
            assert result[1:] == [None, None]
            assert conn._client.stats()["kv_active_leases"] == 0
            assert torch.equal(conn.get("p1"), value)
    finally:
        server.stop()
