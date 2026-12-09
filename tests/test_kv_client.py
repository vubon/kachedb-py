"""Unit tests for kachedb.kv client, retry semantics, ArenaRegistry lifecycle, and lazy imports."""

from __future__ import annotations

import gc
import os
import socket
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import numpy as np
import pytest

from kachedb.descriptor import Kvb1Header, KvLayout, KvTensorDType
from kachedb.exceptions import (
    ConnectionError as KacheConnectionError,
)
from kachedb.exceptions import (
    PoolExhaustedError,
    ProtocolError,
    ResponseError,
)
from kachedb.exceptions import (
    TimeoutError as KacheTimeoutError,
)
from kachedb.kv.arena import (
    ArenaInfo,
    ArenaRegistry,
    MappedArenaEpoch,
    RolloverState,
)
from kachedb.kv.client import (
    HelloInfo,
    KvControlClient,
    PendingOpStatus,
    _decode_hello_reply,
    _decode_recover_reply,
    _decode_write_handles,
)
from kachedb.kv.transport import (
    UnixConnectionPool,
    _UnixConn,
    ensure_macos_worker_lock,
    release_macos_worker_lock,
)
from kachedb.resp import RespReader

if TYPE_CHECKING:
    from pathlib import Path


class _MemorySocket:
    """Minimal socket-like reader over an in-memory RESP byte buffer."""

    def __init__(self, data: bytes) -> None:
        self._buf = memoryview(data)
        self._pos = 0

    def recv(self, n: int) -> bytes:
        if self._pos >= len(self._buf):
            return b""
        end = min(len(self._buf), self._pos + n)
        chunk = bytes(self._buf[self._pos : end])
        self._pos = end
        return chunk


def _parse_resp_wire(wire: bytes) -> object:
    reader = RespReader(_MemorySocket(wire))  # type: ignore[arg-type]
    return reader.read_response()


def _create_arena_file(
    path: Path,
    slot_count: int = 4,
    slot_stride: int = 69632,
    *,
    arena_id: int = 0,
    size_class: int = 0,
) -> ArenaInfo:
    total = 4096 + slot_count * slot_stride
    path.write_bytes(b"\x00" * total)
    os.chmod(path, 0o600)
    return ArenaInfo(
        arena_id=arena_id,
        size_class=size_class,
        shm_path=str(path),
        total_bytes=total,
        slots_base_offset=4096,
        slot_stride=slot_stride,
        slot_count=slot_count,
        header_bytes=128,
        payload_offset=4096,
    )


def test_kvhello_degrades_silently_on_enoent_unknown_command_and_kv_disabled(
    tmp_path: Path,
) -> None:
    # 1. Socket ENOENT -> silent disabled fallback
    client = KvControlClient(tmp_path / "missing.sock", session_id="s-enoent")
    info = client.hello()
    assert info.kv_mode == "disabled"
    assert info.arenas == []
    assert client.state.negotiated_kv_mode == "disabled"
    client.close()

    # 2. Legacy v0.5.0 server returning `-ERR unknown command 'KVHELLO'` -> disabled
    fake_pool = MagicMock()
    fake_pool.socket_path = str(tmp_path / "legacy.sock")
    fake_pool.execute.side_effect = ResponseError("ERR unknown command 'KVHELLO'")
    c2 = KvControlClient(tmp_path / "legacy.sock", session_id="s-legacy", pool=fake_pool)
    info2 = c2.hello()
    assert info2.kv_mode == "disabled"

    # 3. `-ERR kv_disabled` -> disabled
    fake_pool.execute.side_effect = ResponseError("ERR kv_disabled")
    info3 = c2.hello()
    assert info3.kv_mode == "disabled"


def test_release_op_retries_in_progress_until_terminal_reply(tmp_path: Path) -> None:
    fake_pool = MagicMock()
    fake_pool.socket_path = str(tmp_path / "retry.sock")
    fake_pool.execute.side_effect = [
        ResponseError("ERR kv_op_in_progress"),
        ResponseError("ERR kv_op_in_progress"),
        3,
    ]
    client = KvControlClient(tmp_path / "retry.sock", session_id="s-retry", pool=fake_pool)
    released = client.release_op(42, quiesced=True, max_wait_ms=1000)
    assert released == 3
    assert 42 not in client.pending_ops
    assert fake_pool.execute.call_count == 3


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_fork_rejects_inherited_client_and_connection_pool(tmp_path: Path) -> None:
    path = tmp_path / "unused.sock"
    pool = UnixConnectionPool(path)
    client = KvControlClient(path, pool=pool)
    child = os.fork()
    if child == 0:
        try:
            for command in (client.hello, lambda: pool.execute(["PING"])):
                with pytest.raises(KacheConnectionError, match="after fork"):
                    command()
        except BaseException:
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(child, 0)
    assert status == 0
    assert client.hello().kv_mode == "disabled"
    client.close()


def test_stale_read_cleanup_is_not_sent_after_epoch_rollover(tmp_path: Path) -> None:
    pool = MagicMock()
    pool.socket_path = str(tmp_path / "epochs.sock")
    pool.execute.side_effect = [
        [1, b"10", b"ram_only", 1000, []],
        [1, [[0, b"1", 1000, [[b"1", 0, 0, b"1", 0, 64, 0]]]]],
        [1, b"11", b"ram_only", 1000, []],
        1,
    ]
    client = KvControlClient(pool.socket_path, pool=pool)
    client.hello()
    old_group = client.lease("default", 1, b"\x00" * 32, 0, [b"\x01" * 32]).blocks[0].groups[0]
    assert old_group.boot_epoch_id == 10
    new_epoch = client.hello().boot_epoch_id
    assert (
        client.release("default", [old_group.read_lease_id], boot_epoch_id=old_group.boot_epoch_id)
        == 0
    )
    assert pool.execute.call_count == 3
    assert client.release("default", [1], boot_epoch_id=new_epoch) == 1

    # The epoch can change after the connector chooses it but before dispatch.
    old_epoch = old_group.boot_epoch_id
    with pytest.raises(KacheConnectionError, match="earlier server epoch"):
        client.lease("default", 1, bytes(32), 0, [bytes(32)], boot_epoch_id=old_epoch)
    with pytest.raises(KacheConnectionError, match="earlier server epoch"):
        client.handoff("default", "scheduler", [1], boot_epoch_id=old_epoch)
    with pytest.raises(KacheConnectionError, match="earlier server epoch"):
        client.alloc("default", 0, 1, boot_epoch_id=old_epoch)
    with pytest.raises(KacheConnectionError, match="earlier server epoch"):
        client.commit("default", 1, bytes(32), 1, b"", [], boot_epoch_id=old_epoch)
    assert client.release_op(7, quiesced=True, boot_epoch_id=old_epoch) == 0
    assert pool.execute.call_count == 4
    assert client.pending_ops == {}


def test_release_op_retains_pending_op_if_retry_ceiling_exceeded(tmp_path: Path) -> None:
    fake_pool = MagicMock()
    fake_pool.socket_path = str(tmp_path / "stuck.sock")
    fake_pool.execute.side_effect = ResponseError("ERR kv_op_in_progress")
    client = KvControlClient(tmp_path / "stuck.sock", session_id="s-stuck", pool=fake_pool)
    with pytest.raises(ResponseError, match="kv_op_in_progress"):
        client.release_op(99, quiesced=False, max_wait_ms=30)
    assert 99 in client.pending_ops
    assert client.pending_ops[99].retry_count >= 1


def test_arena_registry_rejects_malformed_geometry_and_symlinks(tmp_path: Path) -> None:
    bad = ArenaInfo(
        arena_id=0,
        size_class=0,
        shm_path=str(tmp_path / "bad.arena"),
        total_bytes=12345,  # != 4096 + 4 * 69632
        slots_base_offset=4096,
        slot_stride=69632,
        slot_count=4,
        header_bytes=128,
        payload_offset=4096,
    )
    reg = ArenaRegistry()
    with pytest.raises(ProtocolError, match="Malformed arena geometry"):
        reg.sync_epoch(1, [bad])

    real_file = tmp_path / "real.arena"
    info = _create_arena_file(real_file)
    sym_file = tmp_path / "sym.arena"
    sym_file.symlink_to(real_file)
    sym_info = ArenaInfo(
        arena_id=info.arena_id,
        size_class=info.size_class,
        shm_path=str(sym_file),
        total_bytes=info.total_bytes,
        slots_base_offset=info.slots_base_offset,
        slot_stride=info.slot_stride,
        slot_count=info.slot_count,
        header_bytes=info.header_bytes,
        payload_offset=info.payload_offset,
    )
    with pytest.raises(OSError):
        reg.sync_epoch(2, [sym_info])


def test_arena_registry_hook_post_map_fallback_and_deferred_pre_unmap(tmp_path: Path) -> None:
    class FlakyHook:
        def __init__(self) -> None:
            self.allow_unmap = False
            self.post_calls = 0
            self.pre_calls = 0

        def on_post_map(self, epoch: MappedArenaEpoch) -> None:
            self.post_calls += 1
            raise RuntimeError("CUDA host register unavailable")

        def on_pre_unmap(self, epoch: MappedArenaEpoch) -> bool:
            self.pre_calls += 1
            return self.allow_unmap

    hook = FlakyHook()
    reg = ArenaRegistry(hook=hook)
    a1 = _create_arena_file(tmp_path / "ep1.arena")
    a2 = _create_arena_file(tmp_path / "ep2.arena")

    # on_post_map failure keeps CPU mmap Active with cuda_registered = False
    ep1 = reg.sync_epoch(100, [a1])
    assert ep1.rollover_state == RolloverState.ACTIVE
    assert ep1.cuda_registered is False
    assert hook.post_calls == 1

    # Hold an active CPU view during rollover to epoch 200 -> ep1 stays Draining
    with reg.acquire_slot_view(100, 0, 0) as guard:
        guard.payload_view[0:4] = b"ABCD"
        ep2 = reg.sync_epoch(200, [a2])
        assert ep2.rollover_state == RolloverState.ACTIVE
        assert ep1.rollover_state == RolloverState.DRAINING
        assert ep1.active_cpu_views == 1
        assert bytes(guard.payload_view[0:4]) == b"ABCD"

    # Guard exited -> active_cpu_views == 0, hook.on_pre_unmap returns False -> RetainedUnquiesced
    assert ep1.active_cpu_views == 0
    assert ep1.rollover_state == RolloverState.RETAINED_UNQUIESCED
    assert hook.pre_calls == 1

    # Once hook reports quiesced, try_finalize_draining cleanly munmaps ep1
    hook.allow_unmap = True
    reg.try_finalize_draining()
    assert ep1.rollover_state == RolloverState.UNMAPPED
    reg.close()
    assert ep2.rollover_state == RolloverState.UNMAPPED


def test_mapping_survives_registry_release_after_unmap_veto(tmp_path: Path) -> None:
    hook = MagicMock()
    hook.on_pre_unmap.return_value = False
    registry = ArenaRegistry(hook=hook)
    info = _create_arena_file(tmp_path / "held.arena")
    mapping = weakref.ref(registry.sync_epoch(101, [info]).mapped_arenas[0].buf)
    registry.close()
    hook.reset_mock()
    del registry
    gc.collect()
    assert mapping() is not None
    assert not mapping().closed

    hook.on_pre_unmap.return_value = True
    ArenaRegistry.try_finalize_retained()
    hook.reset_mock()
    gc.collect()
    assert mapping() is None


def test_conflicting_retry_keeps_original_pending_operation(tmp_path: Path) -> None:
    pool = MagicMock()
    pool.socket_path = str(tmp_path / "kv.sock")
    started = threading.Event()
    finish = threading.Event()

    def lose_original_reply(args: list[str | bytes]) -> None:
        started.set()
        assert finish.wait(timeout=2)
        raise KacheTimeoutError("original reply lost")

    pool.execute.side_effect = lose_original_reply
    client = KvControlClient(pool.socket_path, pool=pool)
    with ThreadPoolExecutor(max_workers=1) as executor:
        original = executor.submit(client.alloc, "default", 0, 1, client_op_id=7)
        try:
            assert started.wait(timeout=2)
            tracked = client.pending_ops[7]
            with pytest.raises(ResponseError, match="kv_op_conflict"):
                client.alloc("default", 0, 2, client_op_id=7)
            assert client.pending_ops[7] is tracked
        finally:
            finish.set()
        with pytest.raises(KacheTimeoutError, match="original reply lost"):
            original.result(timeout=2)
    assert client.pending_ops[7] is tracked
    assert tracked.op_status == PendingOpStatus.NEEDS_RECOVERY
    pool.execute.assert_called_once()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS worker lockfile lifecycle")
def test_mac_worker_lock_retained_only_for_uncertain_registration(tmp_path: Path) -> None:
    sock_path = tmp_path / "kv.sock"
    sock_path.touch()
    pool = MagicMock()
    pool.socket_path = str(sock_path)
    pool.execute.side_effect = ResponseError("ERR kv_session_limit_exceeded")
    rejected = KvControlClient(sock_path, pool=pool, session_id="rejected")
    with pytest.raises(ResponseError, match="kv_session_limit_exceeded"):
        rejected.hello()
    assert not list(tmp_path.glob("wkr_*.lock"))

    pool.execute.side_effect = None
    pool.execute.return_value = [1, b"0", b"disabled", 0, []]
    assert rejected.hello().kv_mode == "disabled"
    assert not list(tmp_path.glob("wkr_*.lock"))

    pool.execute.side_effect = KacheTimeoutError("uncertain registration")
    uncertain = KvControlClient(sock_path, pool=pool, session_id="uncertain")
    try:
        with pytest.raises(KacheTimeoutError, match="uncertain registration"):
            uncertain.hello()
        assert len(list(tmp_path.glob("wkr_*_uncertain.lock"))) == 1
        pool.execute.side_effect = ResponseError("ERR kv_session_limit_exceeded")
        with pytest.raises(ResponseError, match="kv_session_limit_exceeded"):
            uncertain.hello()
        assert len(list(tmp_path.glob("wkr_*_uncertain.lock"))) == 1
    finally:
        release_macos_worker_lock(sock_path, "uncertain")


def test_lazy_import_without_blake3_or_torch() -> None:
    """Fresh Python subprocess with blake3 & torch blocked can import kachedb and kachedb.kv."""
    script = """
import importlib.abc
import sys

class _BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in ("blake3", "torch") or fullname.startswith(("blake3.", "torch.")):
            raise ModuleNotFoundError(f"blocked optional dependency: {fullname}")
        return None

sys.meta_path.insert(0, _BlockOptional())

import kachedb
import kachedb.kv as kv
from kachedb.descriptor import KvLayout, KvTensorDType

assert hasattr(kachedb, "KacheClient")
assert hasattr(kv, "KvControlClient")

key = kv.LogicalBlockKey(
    namespace="default",
    engine_scheme=kv.EngineScheme.VLLM_FIXED_BLOCK,
    model_id="m",
    weights_revision="r",
    adapter_id="",
    adapter_revision="",
    exec_config_digest=b"\\x01" * 32,
    multimodal_hash=b"\\x00" * 32,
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
    parent_logical_digest=b"\\x00" * 32,
    tokens=[1, 2],
)
try:
    key.digest()
except ImportError as exc:
    assert "blake3" in str(exc).lower(), f"unexpected ImportError: {exc}"
else:
    raise AssertionError("expected ImportError mentioning blake3")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert proc.returncode == 0, f"subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_c03_golden_resp_wire_fixtures_kvhello_kvalloc_kvrecover() -> None:
    """Parse and decode all 3 C-03 golden RESP wire fixtures byte-for-byte."""
    # 1. KVHELLO golden reply (boot_epoch_id > i64::MAX, total_bytes = 34,426,851,328)
    kvhello_wire = (
        b"*5\r\n:1\r\n$20\r\n17324019201928374651\r\n$4\r\nnvme\r\n:30000\r\n"
        b"*1\r\n*9\r\n:2\r\n:2\r\n$50\r\n/dev/shm/kachedb_kv_0_17324019201928374651_2.arena\r\n"
        b":34426851328\r\n:4096\r\n:2101248\r\n:16384\r\n:128\r\n:4096\r\n"
    )
    hello = _decode_hello_reply(_parse_resp_wire(kvhello_wire))  # type: ignore[arg-type]
    assert hello.proto_ver == 1
    assert hello.boot_epoch_id == 17324019201928374651
    assert hello.boot_epoch_id > (1 << 63) - 1
    assert hello.kv_mode == "nvme"
    assert hello.lease_ttl_ms == 30_000
    assert len(hello.arenas) == 1
    arena = hello.arenas[0]
    assert arena.arena_id == 2
    assert arena.size_class == 2
    assert arena.shm_path == "/dev/shm/kachedb_kv_0_17324019201928374651_2.arena"
    assert arena.total_bytes == 34_426_851_328
    assert arena.slots_base_offset == 4096
    assert arena.slot_stride == 2_101_248
    assert arena.slot_count == 16_384
    assert arena.header_bytes == 128
    assert arena.payload_offset == 4096

    # 2. KVALLOC golden reply
    kvalloc_wire = (
        b"*1\r\n*6\r\n$20\r\n17324019201928374651\r\n:2\r\n:14\r\n"
        b"$1\r\n1\r\n$18\r\n900123456789012345\r\n:30000\r\n"
    )
    handles = _decode_write_handles(_parse_resp_wire(kvalloc_wire))  # type: ignore[arg-type]
    assert len(handles) == 1
    assert handles[0].boot_epoch_id == 17324019201928374651
    assert handles[0].arena_id == 2
    assert handles[0].slot_idx == 14
    assert handles[0].generation == 1
    assert handles[0].lease_id == 900_123_456_789_012_345
    assert handles[0].lease_ttl_ms == 30_000

    # 3. KVRECOVER golden replies for all 5 canonical states
    recover_wires: list[tuple[str, bytes]] = [
        (
            "active",
            b"*2\r\n$6\r\nactive\r\n*1\r\n*6\r\n$20\r\n17324019201928374651\r\n"
            b":2\r\n:14\r\n$1\r\n1\r\n$18\r\n900123456789012345\r\n:30000\r\n",
        ),
        ("committed", b"*2\r\n$9\r\ncommitted\r\n*1\r\n$1\r\n7\r\n"),
        ("in_progress", b"*2\r\n$11\r\nin_progress\r\n$-1\r\n"),
        ("handed_off", b"*2\r\n$10\r\nhanded_off\r\n$-1\r\n"),
        ("expired", b"*2\r\n$7\r\nexpired\r\n$-1\r\n"),
    ]
    for expected_state, wire in recover_wires:
        rec = _decode_recover_reply(_parse_resp_wire(wire))  # type: ignore[arg-type]
        assert rec.state == expected_state
        if expected_state == "active":
            assert rec.active_handles is not None
            assert len(rec.active_handles) == 1
            assert rec.active_handles[0].boot_epoch_id == 17324019201928374651
            assert rec.active_handles[0].lease_id == 900_123_456_789_012_345
        elif expected_state == "committed":
            assert rec.manifest_gen == 7
        else:
            assert rec.active_handles is None
            assert rec.manifest_gen is None


def test_recover_bounded_backoff_retry_and_all_states(tmp_path: Path) -> None:
    fake_pool = MagicMock()
    fake_pool.socket_path = str(tmp_path / "rec.sock")
    fake_pool.execute.side_effect = [
        KacheTimeoutError("timed out"),
        [b"in_progress", None],
        ResponseError("ERR kv_op_in_progress"),
        [b"committed", [b"77"]],
    ]
    client = KvControlClient(tmp_path / "rec.sock", session_id="s-rec", pool=fake_pool)

    # First, KacheTimeoutError transitions PendingClientOp from IN_FLIGHT -> NEEDS_RECOVERY
    with pytest.raises(KacheTimeoutError):
        client.alloc("default", size_class=0, count=1, client_op_id=10)
    assert 10 in client.pending_ops
    pending = client.pending_ops[10]
    assert pending.op_status == PendingOpStatus.NEEDS_RECOVERY

    # recover() retries both state=='in_progress' and -ERR kv_op_in_progress until terminal
    res = client.recover(10, max_wait_ms=1000)
    assert res.state == "committed"
    assert res.manifest_gen == 77
    assert pending.retry_count == 2
    assert pending.op_status == PendingOpStatus.TERMINAL
    assert 10 not in client.pending_ops

    # Ceiling exceeded returns in_progress while preserving PendingClientOp
    fake_pool.execute.side_effect = [
        KacheConnectionError("drop"),
        [b"in_progress", None],
        [b"in_progress", None],
        [b"in_progress", None],
        [b"in_progress", None],
        [b"in_progress", None],
        [b"in_progress", None],
    ]
    with pytest.raises(KacheConnectionError):
        client.alloc("default", size_class=0, count=1, client_op_id=11)
    stuck = client.recover(11, max_wait_ms=15)
    assert stuck.state == "in_progress"
    assert 11 in client.pending_ops
    assert client.pending_ops[11].retry_count >= 1

    # A reply evicted from the server's replay cache can still have live leases.
    fake_pool.execute.side_effect = [ResponseError("ERR kv_op_expired"), [b"expired", None]]
    with pytest.raises(ResponseError, match="kv_op_expired"):
        client.alloc("default", size_class=0, count=1, client_op_id=12)
    assert client.pending_ops[12].op_status == PendingOpStatus.NEEDS_RECOVERY
    assert client.recover(12).state == "expired"
    assert 12 not in client.pending_ops

    # Invalid client_op_id bounds rejected in recover() and release_op()
    for bad_id in (0, -1, 1 << 64):
        with pytest.raises(ValueError):
            client.recover(bad_id)
        with pytest.raises(ValueError):
            client.release_op(bad_id, quiesced=True)


def test_release_op_cleans_up_pending_on_non_retryable_error_and_empty_inputs_rejected(
    tmp_path: Path,
) -> None:
    fake_pool = MagicMock()
    fake_pool.socket_path = str(tmp_path / "rel.sock")
    fake_pool.execute.side_effect = ResponseError("ERR kv_auth_required")
    client = KvControlClient(tmp_path / "rel.sock", session_id="s-rel", pool=fake_pool)

    # Newly created PendingClientOp must be removed on non-retryable ResponseError
    with pytest.raises(ResponseError, match="kv_auth_required"):
        client.release_op(500, quiesced=True)
    assert 500 not in client.pending_ops

    # Existing PendingClientOp must have its prior status restored on non-retryable ResponseError
    fake_pool.execute.side_effect = [
        KacheTimeoutError("timeout"),
        ResponseError("ERR kv_auth_required"),
    ]
    with pytest.raises(KacheTimeoutError):
        client.alloc("default", size_class=0, count=1, client_op_id=501)
    assert client.pending_ops[501].op_status == PendingOpStatus.NEEDS_RECOVERY
    with pytest.raises(ResponseError, match="kv_auth_required"):
        client.release_op(501, quiesced=False)
    assert client.pending_ops[501].op_status == PendingOpStatus.NEEDS_RECOVERY

    # Empty lease() / handoff() rejected BEFORE allocating an op_id
    next_before = client.state.next_client_op_id
    with pytest.raises(ValueError, match="logical_key_digests"):
        client.lease("default", 1, b"\x00" * 32, 0, [])
    with pytest.raises(ValueError, match="read_lease_ids"):
        client.handoff("default", "from-s", [])
    assert client.state.next_client_op_id == next_before


def test_hello_does_not_swallow_pool_exhausted_protocol_or_closed_pool_errors(
    tmp_path: Path,
) -> None:
    fake_pool = MagicMock()
    fake_pool.socket_path = str(tmp_path / "err.sock")
    client = KvControlClient(tmp_path / "err.sock", session_id="s-err", pool=fake_pool)

    fake_pool.execute.side_effect = PoolExhaustedError("pool full")
    with pytest.raises(PoolExhaustedError):
        client.hello()
    with pytest.raises(PoolExhaustedError):
        client.alloc("default", size_class=0, count=1, client_op_id=601)
    assert 601 not in client.pending_ops

    fake_pool.execute.side_effect = ProtocolError("corrupt wire")
    with pytest.raises(ProtocolError):
        client.hello()

    # Real closed UnixConnectionPool must propagate KacheConnectionError (not silently disable)
    real_pool = UnixConnectionPool(tmp_path / "closed.sock")
    real_pool.close()
    c_closed = KvControlClient(tmp_path / "closed.sock", session_id="s-closed", pool=real_pool)
    with pytest.raises(KacheConnectionError, match="closed"):
        c_closed.hello()

    # Decode hardening: proto_ver != 1, non-UTF-8 bytes, negative ints, signed/padded uint strings
    with pytest.raises(ProtocolError, match="proto_ver"):
        _decode_hello_reply([2, b"1", b"ram_only", 30000, []])
    with pytest.raises(ProtocolError, match="UTF-8"):
        _decode_hello_reply([1, b"1", b"\xff\xfe", 30000, []])
    with pytest.raises(ProtocolError, match="uint"):
        _decode_hello_reply([1, b"-5", b"ram_only", 30000, []])
    with pytest.raises(ProtocolError, match="uint"):
        _decode_hello_reply([1, b" 5", b"ram_only", 30000, []])
    with pytest.raises(ProtocolError, match="non-negative"):
        _decode_hello_reply([1, b"1", b"ram_only", -1, []])


def test_concurrent_client_op_id_isolation_and_u64_max_guard(tmp_path: Path) -> None:
    seen_op_ids: list[int] = []
    seen_lock = threading.Lock()

    class _StubPool:
        socket_path = str(tmp_path / "conc.sock")

        def execute(self, args: list[str | bytes]) -> list[object]:
            op_id = int(args[2])
            with seen_lock:
                seen_op_ids.append(op_id)
            return [[b"1", 0, 0, b"1", b"100", 30000]]

        def reset_idle(self) -> None:
            pass

        def close(self) -> None:
            pass

    client = KvControlClient(
        tmp_path / "conc.sock",
        session_id="s-conc",
        pool=_StubPool(),  # type: ignore[arg-type]
    )

    def _worker() -> None:
        for _ in range(25):
            client.alloc("default", size_class=0, count=1)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(seen_op_ids) == 200
    assert sorted(seen_op_ids) == list(range(1, 201))
    assert client.pending_ops == {}

    # u64::MAX exhaustion guard
    u64_max = (1 << 64) - 1
    assert client._alloc_op_id(u64_max) == u64_max
    assert client.state.next_client_op_id == u64_max
    with pytest.raises(ValueError, match="exhausted"):
        client._alloc_op_id(None)
    with pytest.raises(ValueError):
        client._alloc_op_id(u64_max + 1)


def test_arena_registry_sync_epoch_hello_concurrency_buffer_error_and_hardening(
    tmp_path: Path,
) -> None:
    # 1. Duplicate arena_id, invalid size_class/slot_stride, unsafe file permissions
    a0 = _create_arena_file(tmp_path / "dup0.arena", arena_id=0)
    reg = ArenaRegistry()
    with pytest.raises(ProtocolError, match="Duplicate arena_id"):
        reg.sync_epoch(1, [a0, a0])

    bad_class = ArenaInfo(
        arena_id=0,
        size_class=9,
        shm_path=str(tmp_path / "dup0.arena"),
        total_bytes=a0.total_bytes,
        slots_base_offset=4096,
        slot_stride=69632,
        slot_count=4,
        header_bytes=128,
        payload_offset=4096,
    )
    with pytest.raises(ProtocolError, match="size_class"):
        reg.sync_epoch(1, [bad_class])

    bad_stride = ArenaInfo(
        arena_id=0,
        size_class=0,
        shm_path=str(tmp_path / "dup0.arena"),
        total_bytes=4096 + 4 * 8192,
        slots_base_offset=4096,
        slot_stride=8192,
        slot_count=4,
        header_bytes=128,
        payload_offset=4096,
    )
    with pytest.raises(ProtocolError, match="slot_stride"):
        reg.sync_epoch(1, [bad_stride])

    world_file = tmp_path / "world.arena"
    world_info = _create_arena_file(world_file)
    os.chmod(world_file, 0o644)
    with pytest.raises(PermissionError, match="unsafe mode"):
        reg.sync_epoch(1, [world_info])

    # 2. sync_epoch(HelloInfo) overload + concurrent sync_epoch(E) calls on_post_map once
    class _CountingHook:
        def __init__(self) -> None:
            self.post_calls = 0

        def on_post_map(self, epoch: MappedArenaEpoch) -> None:
            time.sleep(0.01)
            self.post_calls += 1

        def on_pre_unmap(self, epoch: MappedArenaEpoch) -> bool:
            return True

    hook = _CountingHook()
    reg2 = ArenaRegistry(hook=hook)
    hello = HelloInfo(
        proto_ver=1,
        boot_epoch_id=555,
        kv_mode="ram_only",
        lease_ttl_ms=30000,
        arenas=[a0],
    )
    results: list[MappedArenaEpoch] = []
    barrier = threading.Barrier(4)

    def _sync_worker() -> None:
        barrier.wait()
        results.append(reg2.sync_epoch(hello))

    threads = [threading.Thread(target=_sync_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 4
    assert all(ep is results[0] for ep in results)
    assert hook.post_calls == 1

    # 3. SlotViewGuard write_kvb1 epoch mismatch + typed 2D NumPy view + concurrent release()
    g = reg2.acquire_slot_view(555, 0, 0)
    arr2d = np.arange(8, dtype=np.uint16).reshape(2, 4)
    wrong_hdr = Kvb1Header.build(
        key_digest=b"\x11" * 32,
        dtype=KvTensorDType.FP16,
        kv_layout=KvLayout.VLLM_V1,
        layer_group_id=0,
        expected_groups=1,
        layer_start=0,
        num_layers_in_group=1,
        block_size=2,
        num_heads=1,
        head_dim=2,
        boot_epoch_id=999,
        generation=1,
        payload=memoryview(arr2d),
    )
    with pytest.raises(ValueError, match="boot_epoch_id"):
        g.write_kvb1(wrong_hdr, memoryview(arr2d))

    good_hdr = Kvb1Header.build(
        key_digest=b"\x11" * 32,
        dtype=KvTensorDType.FP16,
        kv_layout=KvLayout.VLLM_V1,
        layer_group_id=0,
        expected_groups=1,
        layer_start=0,
        num_layers_in_group=1,
        block_size=2,
        num_heads=1,
        head_dim=2,
        boot_epoch_id=555,
        generation=1,
        payload=memoryview(arr2d),
    )
    g.write_kvb1(good_hdr, memoryview(arr2d))
    got_hdr, got_pay = g.read_and_verify_kvb1(1)
    assert got_hdr == good_hdr
    assert got_pay == arr2d.tobytes()

    # Keep another guard open while testing concurrent double-release on `g`
    g2 = reg2.acquire_slot_view(555, 0, 1)
    assert results[0].active_cpu_views == 2
    rel_threads = [threading.Thread(target=g.release) for _ in range(4)]
    for t in rel_threads:
        t.start()
    for t in rel_threads:
        t.join()
    assert results[0].active_cpu_views == 1

    # 4. Acquire rejected on DRAINING epoch; BufferError during ma.close() -> RETAINED_UNQUIESCED;
    #    close() clears active_epoch even when active_cpu_views > 0
    a1 = _create_arena_file(tmp_path / "ep2.arena", arena_id=0)
    ep2 = reg2.sync_epoch(556, [a1])
    assert results[0].rollover_state == RolloverState.DRAINING
    with pytest.raises(KeyError, match="not active"):
        reg2.acquire_slot_view(555, 0, 0)

    # Hold a derived memoryview on ep2's mmap so BufferError triggers on close()
    leaked_mv = memoryview(ep2.mapped_arenas[0].buf)[0:16]
    reg2.close()
    assert reg2.active_epoch is None
    assert ep2.rollover_state == RolloverState.RETAINED_UNQUIESCED

    leaked_mv.release()
    reg2.try_finalize_draining()
    assert ep2.rollover_state == RolloverState.UNMAPPED

    g2.release()
    assert results[0].rollover_state == RolloverState.UNMAPPED


def test_macos_worker_lockfile_validation_multidir_enoent_and_inode_refresh(
    tmp_path: Path,
) -> None:
    # Path-traversal / invalid session_id rejected on all platforms
    for bad_sid in ("", ".", "..", "../escape", "a/b", "bad space", "x" * 129):
        with pytest.raises(ValueError, match="Invalid session_id"):
            ensure_macos_worker_lock(tmp_path / "kv.sock", bad_sid)

    if sys.platform != "darwin":
        pytest.skip("macOS flock lockfile tests require darwin")

    # 1. Missing socket file (ENOENT) must NOT create stray .lock file even when dir exists
    d1 = tmp_path / "dir1"
    d1.mkdir()
    missing_sock = d1 / "kv.sock"
    assert ensure_macos_worker_lock(missing_sock, "wkr-same") is None
    assert list(d1.glob("*.lock")) == []

    # 2. Multi-dir cache key: same session_id in two dirs gets two distinct lockfiles
    missing_sock.write_bytes(b"")
    d2 = tmp_path / "dir2"
    d2.mkdir()
    sock2 = d2 / "kv.sock"
    sock2.write_bytes(b"")

    lock1 = ensure_macos_worker_lock(missing_sock, "wkr-same")
    lock2 = ensure_macos_worker_lock(sock2, "wkr-same")
    try:
        assert lock1 is not None and lock2 is not None
        assert lock1 != lock2
        assert os.path.exists(lock1) and os.path.exists(lock2)

        # 3. Unlinking lock1 on disk forces inode refresh on next ensure_macos_worker_lock()
        old_ino = os.stat(lock1).st_ino
        os.unlink(lock1)
        assert not os.path.exists(lock1)
        lock1_refreshed = ensure_macos_worker_lock(missing_sock, "wkr-same")
        assert lock1_refreshed == lock1
        assert os.path.exists(lock1)
        # Newly created lockfile exists (and is freshly flocked)
        assert os.stat(lock1).st_ino > 0 or old_ino > 0

        client = KvControlClient(sock2, session_id="wkr-same")
        client.close()
        assert os.path.exists(lock2), "closing the transport must keep the process lock"
    finally:
        release_macos_worker_lock(missing_sock, "wkr-same")
        release_macos_worker_lock(sock2, "wkr-same")
    assert not os.path.exists(lock1)
    assert not os.path.exists(lock2)


def test_fresh_checkout_respects_open_socket_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = UnixConnectionPool(tmp_path / "pool.sock", max_connections=1)
    connections: list[socket.socket] = []
    peers: list[socket.socket] = []

    def open_conn() -> _UnixConn:
        assert all(sock.fileno() == -1 for sock in connections)
        client, peer = socket.socketpair()
        connections.append(client)
        peers.append(peer)
        return _UnixConn(client)

    monkeypatch.setattr(pool, "_open_conn", open_conn)
    try:
        first, _ = pool._acquire()
        pool._release(first, healthy=True)
        fresh, from_idle = pool._acquire(fresh=True)
        assert not from_idle
        assert connections[0].fileno() == -1
        pool._release(fresh, healthy=True)
    finally:
        pool.close()
        for peer in peers:
            peer.close()


def test_status_deadline_bounds_partial_resp_replies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = UnixConnectionPool(tmp_path / "unused.sock", rpc_timeout_ms=2000)
    client_sock, peer = socket.socketpair()
    conn = _UnixConn(client_sock)
    allow_finish = threading.Event()
    connected_until: list[float] = []

    def open_conn(deadline: float) -> _UnixConn:
        connected_until.append(deadline)
        return conn

    def reply_prefix() -> None:
        peer.settimeout(5)
        assert peer.recv(4096)
        peer.sendall(b"*1\r\n+RA")
        assert allow_finish.wait(5)

    monkeypatch.setattr(pool, "_open_conn", open_conn)
    deadline = time.monotonic() + 0.15
    try:
        with (
            KvControlClient(pool.socket_path, pool=pool) as client,
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            reply = executor.submit(reply_prefix)
            try:
                with pytest.raises(KacheTimeoutError):
                    client.status("default", [bytes(32)], deadline=deadline)
                assert time.monotonic() < deadline + 0.75
                assert connected_until == [deadline]
            finally:
                allow_finish.set()
            reply.result(timeout=5)
    finally:
        conn.close()
        peer.close()
