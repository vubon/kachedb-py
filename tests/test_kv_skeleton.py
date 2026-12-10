"""Cross-process Milestone 0 walking-skeleton E2E tests against live kachedb-server."""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

from kachedb import KacheClient
from kachedb.descriptor import Kvb1Header, KvLayout, KvTensorDType
from kachedb.exceptions import ConnectionError as KacheConnectionError
from kachedb.exceptions import ResponseError
from kachedb.kv import (
    ArenaRegistry,
    CommitGroupInput,
    EngineScheme,
    ExecConfigInput,
    GroupBlockKey,
    KvControlClient,
    LogicalBlockKey,
    RolloverState,
    SglangOpaqueKey,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SERVER_BIN = REPO_ROOT / "kachedb" / "target" / "debug" / "kachedb-server"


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


def _wait_tcp(port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"kachedb-server TCP port {port} did not open in {timeout}s")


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


class _RunningServer:
    def __init__(
        self,
        *,
        work_dir: Path,
        kv_enabled: bool,
        instance_id: str = "e2e0",
        ram_max_mb: int = 2,
        class_weights: str = "64KB:100,256KB:0,2MB:0",
        max_sessions: int = 256,
        relative_arena_root: bool = False,
    ) -> None:
        self.work_dir = work_dir
        self.port = _free_tcp_port()
        self.shm_dir = work_dir / "shm"
        self.sock_dir = work_dir / "sock"
        self.shm_dir.mkdir(parents=True, exist_ok=True)
        self.sock_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.sock_dir, 0o700)
        self.sock_path = self.sock_dir / "kv.sock"

        cmd = [
            str(_server_bin()),
            "--bind",
            f"127.0.0.1:{self.port}",
            "--workers",
            "1",
            "--pool-mb",
            "4",
            "--no-snapshot",
            "--no-shm",
            "--instance-id",
            instance_id,
            "--kv-shm-dir",
            "shm" if relative_arena_root else str(self.shm_dir),
            "--kv-unix-socket",
            str(self.sock_path),
            "--kv-ram-max-mb",
            str(ram_max_mb),
            "--kv-ram-class-weights",
            class_weights,
            "--kv-max-sessions",
            str(max_sessions),
        ]
        if kv_enabled:
            cmd.extend(["--kv-cache-enabled", "yes"])
        else:
            cmd.append("--no-kv-cache")

        self.proc = subprocess.Popen(
            cmd,
            cwd=work_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_tcp(self.port)
            if kv_enabled:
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
def short_work_dir() -> Path:
    # Keep Unix socket path well under macOS 104-byte sun_path limit.
    root = "/dev/shm" if sys.platform == "linux" else "/tmp"
    d = Path(tempfile.mkdtemp(prefix=f"kdb_e2e_{os.getpid()}_", dir=root))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _sample_exec_digest() -> bytes:
    return ExecConfigInput(
        rope_type="llama3",
        rope_base=500_000.0,
        rope_factors=[1],
        sliding_window=0,
        softcap=0.0,
        attn_variant=1,
        pos_emb_scheme=1,
        kv_scale_mode=0,
        static_scales=[],
    ).digest()


def test_disabled_default_creates_zero_shm_files_and_forbids_tcp_kv(
    short_work_dir: Path,
) -> None:
    srv = _RunningServer(work_dir=short_work_dir, kv_enabled=False, instance_id="dis0")
    try:
        assert list(srv.shm_dir.iterdir()) == []
        assert not srv.sock_path.exists()

        with KacheClient(host="127.0.0.1", port=srv.port) as tcp:
            info_str = tcp._execute("INFO", "server")
            assert isinstance(info_str, bytes)
            assert b"kachedb_version:" in info_str

            assert tcp.set("legacy:key", "ok") is True
            assert tcp.get("legacy:key") == b"ok"

            with pytest.raises(ResponseError, match="kv_tcp_forbidden"):
                tcp._execute("KVHELLO", "1", "wkr1", "default")
            with pytest.raises(ResponseError, match="kv_tcp_forbidden"):
                tcp._execute("KVALLOC", "wkr1", "1", "default", "0", "1")
    finally:
        srv.stop()


def test_full_walking_skeleton_v1_v2_and_cross_process_handoff(
    short_work_dir: Path,
) -> None:
    srv = _RunningServer(work_dir=short_work_dir, kv_enabled=True, instance_id="walk0")
    reg = ArenaRegistry()
    sched = KvControlClient(srv.sock_path, namespace="default", session_id="sched-1")
    try:
        hello = sched.hello()
        assert hello.kv_mode == "ram_only"
        assert hello.boot_epoch_id > 0
        assert len(hello.arenas) == 1

        epoch = reg.sync_epoch(hello.boot_epoch_id, hello.arenas)
        assert epoch.rollover_state == RolloverState.ACTIVE

        # 1. Publish a 2-block v1 token chain (root pos=0 + child pos=2)
        ec_digest = _sample_exec_digest()
        k0 = LogicalBlockKey(
            namespace="default",
            engine_scheme=EngineScheme.VLLM_FIXED_BLOCK,
            model_id="llama-test",
            weights_revision="r1",
            adapter_id="",
            adapter_revision="",
            exec_config_digest=ec_digest,
            multimodal_hash=b"\x00" * 32,
            dtype=KvTensorDType.FP16,
            kv_layout=KvLayout.VLLM_V1,
            num_layers=2,
            num_heads=1,
            head_dim=2,
            block_size=2,
            tp_rank=0,
            tp_world_size=1,
            pp_rank=0,
            pp_world_size=1,
            position_start=0,
            parent_logical_digest=b"\x00" * 32,
            tokens=[101, 102],
        )
        m0 = k0.encode_canonical()
        d0 = k0.digest()

        k1 = LogicalBlockKey(
            namespace="default",
            engine_scheme=EngineScheme.VLLM_FIXED_BLOCK,
            model_id="llama-test",
            weights_revision="r1",
            adapter_id="",
            adapter_revision="",
            exec_config_digest=ec_digest,
            multimodal_hash=b"\x00" * 32,
            dtype=KvTensorDType.FP16,
            kv_layout=KvLayout.VLLM_V1,
            num_layers=2,
            num_heads=1,
            head_dim=2,
            block_size=2,
            tp_rank=0,
            tp_world_size=1,
            pp_rank=0,
            pp_world_size=1,
            position_start=2,
            parent_logical_digest=d0,
            tokens=[103, 104],
        )
        m1 = k1.encode_canonical()
        d1 = k1.digest()

        handles = sched.alloc("default", size_class=0, count=2)
        assert len(handles) == 2

        payload0 = bytes(range(32))
        payload1 = bytes(range(32, 64))
        for handle, digest, meta_bytes, pay in (
            (handles[0], d0, m0, payload0),
            (handles[1], d1, m1, payload1),
        ):
            gk = GroupBlockKey.derive(digest, layer_group_id=0, expected_groups=1, num_layers=2)
            hdr = Kvb1Header.build(
                key_digest=gk.group_key_digest,
                dtype=KvTensorDType.FP16,
                kv_layout=KvLayout.VLLM_V1,
                layer_group_id=0,
                expected_groups=1,
                layer_start=0,
                num_layers_in_group=2,
                block_size=2,
                num_heads=1,
                head_dim=2,
                boot_epoch_id=handle.boot_epoch_id,
                generation=handle.generation,
                payload=pay,
            )
            with reg.acquire_slot_view(handle.boot_epoch_id, handle.arena_id, handle.slot_idx) as v:
                v.write_kvb1(hdr, pay)
            mgen = sched.commit(
                "default",
                1,
                digest,
                1,
                meta_bytes,
                [
                    CommitGroupInput(
                        write_lease_id=handle.lease_id,
                        layer_group_id=0,
                        payload_bytes=hdr.payload_bytes,
                        crc32=hdr.crc32,
                    )
                ],
            )
            assert mgen >= 1

        # 2. Prefix KVLEASE from scheduler
        lease_res = sched.lease("default", 1, b"\x00" * 32, 0, [d0, d1])
        assert lease_res.contiguous_ready_blocks == 2
        read_ids = [
            lease_res.blocks[0].groups[0].read_lease_id,
            lease_res.blocks[1].groups[0].read_lease_id,
        ]

        # 3. Separate OS subprocess worker performs KVHANDOFF -> zero-copy CRC read -> KVRELEASE!
        worker_script = f"""
from kachedb.kv import ArenaRegistry, KvControlClient
c = KvControlClient({str(srv.sock_path)!r}, namespace="default", session_id="dma-wkr-1")
reg = ArenaRegistry()
h = c.hello()
assert h.kv_mode == "ram_only"
reg.sync_epoch(h.boot_epoch_id, h.arenas)
handed = c.handoff("default", "sched-1", {read_ids!r})
assert len(handed) == 2
out = []
for item in handed:
    with reg.acquire_slot_view(h.boot_epoch_id, item.arena_id, item.slot_idx) as v:
        hdr, pay = v.read_and_verify_kvb1(item.generation)
        assert hdr.crc32 == item.crc32
        out.append(pay.hex())
assert out[0] == {payload0.hex()!r}
assert out[1] == {payload1.hex()!r}
assert c.release(
    "default", [x.read_lease_id for x in handed], boot_epoch_id=handed[0].boot_epoch_id
) == 2
reg.close()
c.close()
"""
        proc = subprocess.run(
            [sys.executable, "-c", worker_script],
            check=False,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        assert proc.returncode == 0, f"worker failed: {proc.stderr}"

        # 4. Also publish and lease a v2 SGLang opaque page block
        s2 = SglangOpaqueKey(
            namespace="default",
            model_id="llama-test",
            weights_revision="r1",
            adapter_id="",
            adapter_revision="",
            exec_config_digest=ec_digest,
            dtype=KvTensorDType.FP16,
            kv_layout=KvLayout.SGLANG_HICACHE,
            num_layers=1,
            num_heads=1,
            head_dim=2,
            page_size=2,
            tp_rank=0,
            tp_world_size=1,
            pp_rank=0,
            pp_world_size=1,
            sglang_page_hash="sg-page-1",
        )
        ms2 = s2.encode_canonical()
        ds2 = s2.digest()
        h2 = sched.alloc("default", size_class=0, count=1)[0]
        gk2 = GroupBlockKey.derive(ds2, layer_group_id=0, expected_groups=1, num_layers=1)
        p2 = bytes(range(16))
        hdr2 = Kvb1Header.build(
            key_digest=gk2.group_key_digest,
            dtype=KvTensorDType.FP16,
            kv_layout=KvLayout.SGLANG_HICACHE,
            layer_group_id=0,
            expected_groups=1,
            layer_start=0,
            num_layers_in_group=1,
            block_size=2,
            num_heads=1,
            head_dim=2,
            boot_epoch_id=h2.boot_epoch_id,
            generation=h2.generation,
            payload=p2,
        )
        with reg.acquire_slot_view(h2.boot_epoch_id, h2.arena_id, h2.slot_idx) as v:
            v.write_kvb1(hdr2, p2)
        sched.commit(
            "default",
            2,
            ds2,
            1,
            ms2,
            [
                CommitGroupInput(
                    write_lease_id=h2.lease_id,
                    layer_group_id=0,
                    payload_bytes=hdr2.payload_bytes,
                    crc32=hdr2.crc32,
                )
            ],
        )
        v2_lease = sched.lease("default", 2, b"\x00" * 32, 0, [ds2])
        assert v2_lease.contiguous_ready_blocks == 1
        group = v2_lease.blocks[0].groups[0]
        assert (
            sched.release("default", [group.read_lease_id], boot_epoch_id=group.boot_epoch_id) == 1
        )
    finally:
        reg.close()
        sched.close()
        srv.stop()


def test_reconnect_kvrecover_and_kvrelease_op_convergence(short_work_dir: Path) -> None:
    srv = _RunningServer(work_dir=short_work_dir, kv_enabled=True, instance_id="rec0")
    client = KvControlClient(srv.sock_path, namespace="default", session_id="rec-wkr")
    try:
        assert client.hello().kv_mode == "ram_only"
        handles = client.alloc("default", size_class=0, count=2, client_op_id=55)
        assert len(handles) == 2

        # Simulate socket disconnect & reconnect
        client.reset_connections()
        assert client.hello().kv_mode == "ram_only"

        rec = client.recover(55)
        assert rec.state == "active"
        assert rec.active_handles is not None
        assert [h.lease_id for h in rec.active_handles] == [h.lease_id for h in handles]

        assert client.release_op(55, quiesced=True) == 2
        assert client.recover(55).state == "expired"
    finally:
        client.close()
        srv.stop()


def test_sigkill_worker_reclaims_held_slots_via_os_liveness(short_work_dir: Path) -> None:
    # 1 MiB for Kv64KB => 15 slots total
    srv = _RunningServer(
        work_dir=short_work_dir,
        kv_enabled=True,
        instance_id="kill0",
        ram_max_mb=1,
    )
    parent = KvControlClient(srv.sock_path, namespace="default", session_id="parent-wkr")
    try:
        hello = parent.hello()
        slot_count = hello.arenas[0].slot_count
        assert slot_count >= 4

        # Spawn a child process that allocates ALL `slot_count` slots and sleeps forever.
        child_sid = f"kill-child-{uuid.uuid4().hex[:6]}"
        child_code = f"""
import sys, time
from kachedb.kv import KvControlClient
c = KvControlClient({str(srv.sock_path)!r}, namespace="default", session_id={child_sid!r})
h = c.hello()
assert h.kv_mode == "ram_only"
c.alloc("default", size_class=0, count={slot_count})
print("ALLOCATED", flush=True)
time.sleep(60)
"""
        child = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert child.stdout is not None
        ready_line = child.stdout.readline().strip()
        if ready_line != "ALLOCATED":
            stderr_out = child.stderr.read() if child.stderr else ""
            pytest.fail(f"child failed before ALLOCATED: {stderr_out}")

        # While child is alive, parent sees RAM exhausted!
        with pytest.raises(ResponseError, match="kv_ram_exhausted"):
            parent.alloc("default", size_class=0, count=1)

        # SIGKILL child -> server OS liveness monitor (pidfd on Linux / flock on macOS) reclaims!
        child.kill()
        child.wait(timeout=3.0)

        deadline = time.monotonic() + 5.0
        reclaimed = False
        while time.monotonic() < deadline:
            try:
                got = parent.alloc("default", size_class=0, count=slot_count)
                assert len(got) == slot_count
                parent.abort(
                    "default",
                    [g.lease_id for g in got],
                    quiesced=True,
                    boot_epoch_id=got[0].boot_epoch_id,
                )
                reclaimed = True
                break
            except ResponseError as exc:
                if "kv_ram_exhausted" not in str(exc):
                    raise
                time.sleep(0.1)
        assert reclaimed, "server did not reclaim SIGKILLed worker's slots within 5s"
    finally:
        parent.close()
        srv.stop()


def test_server_restart_boot_epoch_rollover_without_sigbus(short_work_dir: Path) -> None:
    srv1 = _RunningServer(work_dir=short_work_dir, kv_enabled=True, instance_id="roll0")
    reg = ArenaRegistry()
    client = KvControlClient(srv1.sock_path, namespace="default", session_id="roll-wkr")
    srv2: _RunningServer | None = None
    try:
        h1 = client.hello()
        ep1 = reg.sync_epoch(h1.boot_epoch_id, h1.arenas)
        slot1 = client.alloc("default", size_class=0, count=1)[0]

        # Write recognizable data and hold an active SlotViewGuard across server restart!
        with reg.acquire_slot_view(h1.boot_epoch_id, slot1.arena_id, slot1.slot_idx) as guard:
            guard.payload_view[0:16] = b"EPOCH1_ALIVE_OK!"

            # Stop server 1 and boot server 2 on the same shm_dir -> new boot_epoch_id & inode!
            # Do NOT call client.reset_connections(): hello() must automatically recover from
            # stale idle sockets without falsely degrading to kv_mode="disabled".
            srv1.stop()
            srv2 = _RunningServer(work_dir=short_work_dir, kv_enabled=True, instance_id="roll0")

            with pytest.raises(KacheConnectionError, match="epoch changed"):
                client.alloc("default", size_class=0, count=1, client_op_id=42)
            assert 42 in client.pending_ops

            h2 = client.hello()
            assert h2.kv_mode == "ram_only"
            assert h2.boot_epoch_id != h1.boot_epoch_id
            assert 42 not in client.pending_ops
            assert client.recover(42).state == "expired"
            slot2 = client.alloc("default", size_class=0, count=1, client_op_id=43)[0]
            assert slot2.lease_id == slot1.lease_id
            assert (
                client.abort(
                    "default", [slot1.lease_id], quiesced=True, boot_epoch_id=slot1.boot_epoch_id
                )
                == 0
            )
            assert client.recover(43).state == "active"
            assert (
                client.abort(
                    "default", [slot2.lease_id], quiesced=True, boot_epoch_id=slot2.boot_epoch_id
                )
                == 1
            )
            ep2 = reg.sync_epoch(h2)
            assert ep2.rollover_state == RolloverState.ACTIVE
            assert ep1.rollover_state == RolloverState.DRAINING

            # Reading from old-epoch SlotViewGuard MUST succeed with zero SIGBUS!
            assert bytes(guard.payload_view[0:16]) == b"EPOCH1_ALIVE_OK!"

        # Exiting guard cleanly unmaps epoch 1 while epoch 2 stays Active
        assert ep1.rollover_state == RolloverState.UNMAPPED
        assert ep2.rollover_state == RolloverState.ACTIVE
    finally:
        reg.close()
        client.close()
        srv1.stop()
        if srv2 is not None:
            srv2.stop()


def test_close_retires_only_idle_sessions_and_accepts_relative_arena_root(
    short_work_dir: Path,
) -> None:
    srv = _RunningServer(
        work_dir=short_work_dir,
        kv_enabled=True,
        max_sessions=1,
        relative_arena_root=True,
    )
    try:
        for _ in range(3):
            with KvControlClient(srv.sock_path) as client:
                hello = client.hello()
                assert all(Path(arena.shm_path).is_absolute() for arena in hello.arenas)
                registry = ArenaRegistry()
                try:
                    registry.sync_epoch(hello)
                finally:
                    registry.close()
        if sys.platform == "darwin":
            assert not list(srv.sock_dir.glob("wkr_*.lock"))

        with KvControlClient(srv.sock_path, session_id="resume-held") as client:
            client.hello()
            slot = client.alloc("default", size_class=0, count=1, client_op_id=1)[0]

        with (
            KvControlClient(srv.sock_path) as other,
            pytest.raises(ResponseError, match="kv_session_limit_exceeded"),
        ):
            other.hello()
        if sys.platform == "darwin":
            assert not list(srv.sock_dir.glob(f"wkr_*_{other.session_id}.lock"))

        with KvControlClient(srv.sock_path, session_id="resume-held") as resumed:
            resumed.hello()
            assert resumed.recover(1).state == "active"
            assert (
                resumed.abort(
                    "default", [slot.lease_id], quiesced=True, boot_epoch_id=slot.boot_epoch_id
                )
                == 1
            )
        with KvControlClient(srv.sock_path) as other:
            assert other.hello().kv_mode == "ram_only"
    finally:
        srv.stop()


def test_scheduler_sigkill_after_handoff_preserves_worker_lease(short_work_dir: Path) -> None:
    """Scheduler SIGKILL after KVHANDOFF keeps the worker's leased slot intact until KVRELEASE."""
    srv = _RunningServer(work_dir=short_work_dir, kv_enabled=True, instance_id="hkill0")
    try:
        ec_digest = _sample_exec_digest()
        k0 = LogicalBlockKey(
            namespace="default",
            engine_scheme=EngineScheme.VLLM_FIXED_BLOCK,
            model_id="llama-test",
            weights_revision="r1",
            adapter_id="",
            adapter_revision="",
            exec_config_digest=ec_digest,
            multimodal_hash=b"\x00" * 32,
            dtype=KvTensorDType.FP16,
            kv_layout=KvLayout.VLLM_V1,
            num_layers=2,
            num_heads=1,
            head_dim=2,
            block_size=2,
            tp_rank=0,
            tp_world_size=1,
            pp_rank=0,
            pp_world_size=1,
            position_start=0,
            parent_logical_digest=b"\x00" * 32,
            tokens=[201, 202],
        )
        m0 = k0.encode_canonical()
        d0 = k0.digest()
        payload0 = bytes(range(10, 42))

        sched_sid = f"sched-kill-{uuid.uuid4().hex[:6]}"
        sched_code = f"""
import sys, time
from kachedb.descriptor import Kvb1Header, KvLayout, KvTensorDType
from kachedb.kv import ArenaRegistry, CommitGroupInput, GroupBlockKey, KvControlClient

c = KvControlClient({str(srv.sock_path)!r}, namespace="default", session_id={sched_sid!r})
reg = ArenaRegistry()
h = c.hello()
assert h.kv_mode == "ram_only"
reg.sync_epoch(h)

slot = c.alloc("default", size_class=0, count=1)[0]
d0 = bytes.fromhex({d0.hex()!r})
m0 = bytes.fromhex({m0.hex()!r})
pay = bytes.fromhex({payload0.hex()!r})
gk = GroupBlockKey.derive(d0, layer_group_id=0, expected_groups=1, num_layers=2)
hdr = Kvb1Header.build(
    key_digest=gk.group_key_digest,
    dtype=KvTensorDType.FP16,
    kv_layout=KvLayout.VLLM_V1,
    layer_group_id=0,
    expected_groups=1,
    layer_start=0,
    num_layers_in_group=2,
    block_size=2,
    num_heads=1,
    head_dim=2,
    boot_epoch_id=slot.boot_epoch_id,
    generation=slot.generation,
    payload=pay,
)
with reg.acquire_slot_view(slot.boot_epoch_id, slot.arena_id, slot.slot_idx) as v:
    v.write_kvb1(hdr, pay)
c.commit(
    "default",
    1,
    d0,
    1,
    m0,
    [CommitGroupInput(slot.lease_id, 0, hdr.payload_bytes, hdr.crc32)],
)
lr = c.lease("default", 1, b"\\x00" * 32, 0, [d0])
assert lr.contiguous_ready_blocks == 1
print(lr.blocks[0].groups[0].read_lease_id, flush=True)
time.sleep(60)
"""
        sched_proc = subprocess.Popen(
            [sys.executable, "-c", sched_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert sched_proc.stdout is not None
            line = sched_proc.stdout.readline().strip()
            if not line.isdigit():
                err = sched_proc.stderr.read() if sched_proc.stderr else ""
                pytest.fail(f"scheduler subprocess failed: {err}")
            read_lease_id = int(line)

            # Separate worker claims KVHANDOFF before scheduler dies
            worker = KvControlClient(srv.sock_path, namespace="default", session_id="dma-survive-1")
            reg = ArenaRegistry()
            try:
                hw = worker.hello()
                reg.sync_epoch(hw)
                handed = worker.handoff("default", sched_sid, [read_lease_id])
                assert len(handed) == 1
                item = handed[0]

                # SIGKILL scheduler and wait past server's liveness sweep window
                sched_proc.kill()
                sched_proc.wait(timeout=3.0)
                time.sleep(0.5)

                # Worker's handed-off slot MUST remain readable & CRC-valid after scheduler death
                with reg.acquire_slot_view(hw.boot_epoch_id, item.arena_id, item.slot_idx) as v:
                    hdr, pay = v.read_and_verify_kvb1(item.generation)
                    assert hdr.crc32 == item.crc32
                    assert pay == payload0

                # Worker cleanly releases the handed-off lease
                assert (
                    worker.release(
                        "default", [item.read_lease_id], boot_epoch_id=item.boot_epoch_id
                    )
                    == 1
                )
                assert (
                    worker.release(
                        "default", [item.read_lease_id], boot_epoch_id=item.boot_epoch_id
                    )
                    == 0
                )
            finally:
                reg.close()
                worker.close()
        finally:
            if sched_proc.poll() is None:
                sched_proc.kill()
                sched_proc.wait(timeout=2.0)
    finally:
        srv.stop()


def test_overlapping_read_leases_in_one_worker_stay_held_until_both_released(
    short_work_dir: Path,
) -> None:
    """Two overlapping read leases in one worker must stay held until BOTH are released."""
    srv = _RunningServer(work_dir=short_work_dir, kv_enabled=True, instance_id="ovl0")
    reg = ArenaRegistry()
    client = KvControlClient(srv.sock_path, namespace="default", session_id="ovl-wkr")
    try:
        h = client.hello()
        reg.sync_epoch(h)

        ec_digest = _sample_exec_digest()
        k0 = LogicalBlockKey(
            namespace="default",
            engine_scheme=EngineScheme.VLLM_FIXED_BLOCK,
            model_id="llama-test",
            weights_revision="r1",
            adapter_id="",
            adapter_revision="",
            exec_config_digest=ec_digest,
            multimodal_hash=b"\x00" * 32,
            dtype=KvTensorDType.FP16,
            kv_layout=KvLayout.VLLM_V1,
            num_layers=2,
            num_heads=1,
            head_dim=2,
            block_size=2,
            tp_rank=0,
            tp_world_size=1,
            pp_rank=0,
            pp_world_size=1,
            position_start=0,
            parent_logical_digest=b"\x00" * 32,
            tokens=[301, 302],
        )
        m0 = k0.encode_canonical()
        d0 = k0.digest()
        payload = bytes(range(64, 96))

        slot = client.alloc("default", size_class=0, count=1)[0]
        gk = GroupBlockKey.derive(d0, layer_group_id=0, expected_groups=1, num_layers=2)
        hdr = Kvb1Header.build(
            key_digest=gk.group_key_digest,
            dtype=KvTensorDType.FP16,
            kv_layout=KvLayout.VLLM_V1,
            layer_group_id=0,
            expected_groups=1,
            layer_start=0,
            num_layers_in_group=2,
            block_size=2,
            num_heads=1,
            head_dim=2,
            boot_epoch_id=slot.boot_epoch_id,
            generation=slot.generation,
            payload=payload,
        )
        with reg.acquire_slot_view(slot.boot_epoch_id, slot.arena_id, slot.slot_idx) as v:
            v.write_kvb1(hdr, payload)
        client.commit(
            "default",
            1,
            d0,
            1,
            m0,
            [CommitGroupInput(slot.lease_id, 0, hdr.payload_bytes, hdr.crc32)],
        )

        # Acquire two overlapping read leases in the same worker session
        lease1 = client.lease("default", 1, b"\x00" * 32, 0, [d0])
        lease2 = client.lease("default", 1, b"\x00" * 32, 0, [d0])
        assert lease1.contiguous_ready_blocks == 1
        assert lease2.contiguous_ready_blocks == 1
        g1 = lease1.blocks[0].groups[0]
        g2 = lease2.blocks[0].groups[0]
        assert g1.read_lease_id != g2.read_lease_id
        assert g1.slot_idx == g2.slot_idx

        # Release the first lease -> second lease MUST still be held & readable!
        assert client.release("default", [g1.read_lease_id], boot_epoch_id=g1.boot_epoch_id) == 1
        assert client.release("default", [g1.read_lease_id], boot_epoch_id=g1.boot_epoch_id) == 0
        with reg.acquire_slot_view(h.boot_epoch_id, g2.arena_id, g2.slot_idx) as v:
            got_hdr, got_pay = v.read_and_verify_kvb1(g2.generation)
            assert got_hdr.crc32 == g2.crc32
            assert got_pay == payload

        # Now release the second lease -> count == 1, and re-release == 0
        assert client.release("default", [g2.read_lease_id], boot_epoch_id=g2.boot_epoch_id) == 1
        assert client.release("default", [g2.read_lease_id], boot_epoch_id=g2.boot_epoch_id) == 0
    finally:
        reg.close()
        client.close()
        srv.stop()


def test_kvcommit_validation_failure_retains_write_leases_for_abort_quarantine_and_free(
    short_work_dir: Path,
) -> None:
    """KVCOMMIT validation failure retains write leases so worker can KVABORT(0) or KVABORT(1)."""
    srv = _RunningServer(
        work_dir=short_work_dir,
        kv_enabled=True,
        instance_id="cmtfail0",
        ram_max_mb=1,
    )
    reg = ArenaRegistry()
    client = KvControlClient(srv.sock_path, namespace="default", session_id="cmt-fail-wkr")
    try:
        h = client.hello()
        reg.sync_epoch(h)
        slot_count = h.arenas[0].slot_count
        assert slot_count >= 4

        # Exhaust every available RAM slot
        handles = client.alloc("default", size_class=0, count=slot_count)
        assert len(handles) == slot_count
        with pytest.raises(ResponseError, match="kv_ram_exhausted"):
            client.alloc("default", size_class=0, count=1)

        ec_digest = _sample_exec_digest()
        k0 = LogicalBlockKey(
            namespace="default",
            engine_scheme=EngineScheme.VLLM_FIXED_BLOCK,
            model_id="llama-test",
            weights_revision="r1",
            adapter_id="",
            adapter_revision="",
            exec_config_digest=ec_digest,
            multimodal_hash=b"\x00" * 32,
            dtype=KvTensorDType.FP16,
            kv_layout=KvLayout.VLLM_V1,
            num_layers=2,
            num_heads=1,
            head_dim=2,
            block_size=2,
            tp_rank=0,
            tp_world_size=1,
            pp_rank=0,
            pp_world_size=1,
            position_start=0,
            parent_logical_digest=b"\x00" * 32,
            tokens=[401, 402],
        )
        m0 = k0.encode_canonical()
        d0 = k0.digest()
        payload = bytes(range(32))
        gk = GroupBlockKey.derive(d0, layer_group_id=0, expected_groups=1, num_layers=2)

        # Write valid KVB1 header/payload to handles[0], submit BAD CRC32 -> KVCOMMIT fails
        slot_q = handles[0]
        hdr_q = Kvb1Header.build(
            key_digest=gk.group_key_digest,
            dtype=KvTensorDType.FP16,
            kv_layout=KvLayout.VLLM_V1,
            layer_group_id=0,
            expected_groups=1,
            layer_start=0,
            num_layers_in_group=2,
            block_size=2,
            num_heads=1,
            head_dim=2,
            boot_epoch_id=slot_q.boot_epoch_id,
            generation=slot_q.generation,
            payload=payload,
        )
        with reg.acquire_slot_view(slot_q.boot_epoch_id, slot_q.arena_id, slot_q.slot_idx) as v:
            v.write_kvb1(hdr_q, payload)

        with pytest.raises(ResponseError):
            client.commit(
                "default",
                1,
                d0,
                1,
                m0,
                [CommitGroupInput(slot_q.lease_id, 0, hdr_q.payload_bytes, hdr_q.crc32 ^ 1)],
            )

        # Write lease is still retained after failed KVCOMMIT!
        # Aborting with quiesced=False quarantines it (remains unallocatable immediately).
        assert (
            client.abort(
                "default", [slot_q.lease_id], quiesced=False, boot_epoch_id=slot_q.boot_epoch_id
            )
            == 1
        )
        with pytest.raises(ResponseError, match="kv_ram_exhausted"):
            client.alloc("default", size_class=0, count=1)

        # Second slot: failed KVCOMMIT followed by KVABORT(quiesced=True) immediately frees it!
        slot_f = handles[1]
        hdr_f = Kvb1Header.build(
            key_digest=gk.group_key_digest,
            dtype=KvTensorDType.FP16,
            kv_layout=KvLayout.VLLM_V1,
            layer_group_id=0,
            expected_groups=1,
            layer_start=0,
            num_layers_in_group=2,
            block_size=2,
            num_heads=1,
            head_dim=2,
            boot_epoch_id=slot_f.boot_epoch_id,
            generation=slot_f.generation,
            payload=payload,
        )
        with reg.acquire_slot_view(slot_f.boot_epoch_id, slot_f.arena_id, slot_f.slot_idx) as v:
            v.write_kvb1(hdr_f, payload)

        with pytest.raises(ResponseError):
            client.commit(
                "default",
                1,
                d0,
                1,
                m0,
                [CommitGroupInput(slot_f.lease_id, 0, hdr_f.payload_bytes, hdr_f.crc32 ^ 1)],
            )

        assert (
            client.abort(
                "default", [slot_f.lease_id], quiesced=True, boot_epoch_id=slot_f.boot_epoch_id
            )
            == 1
        )
        realloc = client.alloc("default", size_class=0, count=1)
        assert len(realloc) == 1

        # Cleanly free remaining leases
        remaining_ids = [x.lease_id for x in handles[2:]] + [realloc[0].lease_id]
        assert client.abort(
            "default", remaining_ids, quiesced=True, boot_epoch_id=realloc[0].boot_epoch_id
        ) == len(remaining_ids)
    finally:
        reg.close()
        client.close()
        srv.stop()


@pytest.mark.skipif(
    sys.platform != "linux",
    reason=(
        "Linux pidfd_open POLLIN liveness test "
        "(macOS runs flock liveness in test_sigkill_worker_reclaims_held_slots_via_os_liveness)"
    ),
)
def test_linux_pidfd_pollin_reclamation(short_work_dir: Path) -> None:
    test_sigkill_worker_reclaims_held_slots_via_os_liveness(short_work_dir)
