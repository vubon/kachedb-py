"""Cross-process Milestone 2 (`U3`) E2E tests against live `kachedb-server` (SHM + NVMe)."""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING

import pytest

from kachedb import KacheClient
from kachedb.descriptor import Kvb1Header, KvLayout, KvTensorDType
from kachedb.exceptions import ResponseError
from kachedb.kv import (
    ArenaRegistry,
    CommitGroupInput,
    EngineScheme,
    GroupBlockKey,
    KvControlClient,
    LogicalBlockKey,
    PrefetchCounts,
    SglangOpaqueKey,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
DEFAULT_SERVER_BIN = REPO_ROOT / "kachedb" / "target" / "debug" / "kachedb-server"


def _server_bin() -> Path:
    from pathlib import Path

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


class _TieredServer:
    def __init__(
        self,
        *,
        work_dir: Path,
        instance_id: str,
        nvme_enabled: bool = True,
        nvme_dir: Path | None = None,
        ram_max_mb: int = 1,
        nvme_max_mb: int = 8,
        high_watermark: int = 50,
        low_watermark: int = 25,
    ) -> None:
        self.work_dir = work_dir
        self.port = _free_tcp_port()
        self.shm_dir = work_dir / "shm"
        self.sock_dir = work_dir / "sock"
        self.nvme_dir = nvme_dir if nvme_dir is not None else (work_dir / "nvme")
        self.shm_dir.mkdir(parents=True, exist_ok=True)
        self.sock_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.sock_dir, 0o700)
        self.sock_path = self.sock_dir / "kv.sock"

        conf_path = work_dir / "kachedb_u3.conf"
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
            _wait_tcp(self.port)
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
    from pathlib import Path

    root = "/dev/shm" if sys.platform == "linux" else "/tmp"
    d = Path(tempfile.mkdtemp(prefix=f"kdb_u3_{os.getpid()}_", dir=root))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _commit_v2_block(
    client: KvControlClient,
    reg: ArenaRegistry,
    boot_epoch_id: int,
    page_hash: str,
    payload: bytes,
) -> bytes:
    key = SglangOpaqueKey(
        namespace="default",
        model_id="llama-3.1-8b",
        weights_revision="r1",
        adapter_id="",
        adapter_revision="",
        exec_config_digest=b"\x33" * 32,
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
        sglang_page_hash=page_hash,
    )
    digest = key.digest()
    meta_bytes = key.encode_canonical()
    handle = client.alloc("default", size_class=0, count=1)[0]
    gk = GroupBlockKey.derive(digest, layer_group_id=0, expected_groups=1, num_layers=1)
    hdr = Kvb1Header.build(
        key_digest=gk.group_key_digest,
        dtype=KvTensorDType.FP16,
        kv_layout=KvLayout.SGLANG_HICACHE,
        layer_group_id=0,
        expected_groups=1,
        layer_start=0,
        num_layers_in_group=1,
        block_size=2,
        num_heads=1,
        head_dim=2,
        boot_epoch_id=boot_epoch_id,
        generation=handle.generation,
        payload=payload,
    )
    with reg.acquire_slot_view(boot_epoch_id, handle.arena_id, handle.slot_idx) as v:
        v.write_kvb1(hdr, payload)
    client.commit(
        "default",
        2,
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
    return digest


def test_e2e_watermark_spill_status_prefetch_promote_and_tcp_kvstats(
    short_work_dir: Path,
) -> None:
    srv = _TieredServer(
        work_dir=short_work_dir,
        instance_id="u3e2e",
        nvme_enabled=True,
        # 15 slots; high_watermark=50% (~8) -> spills down to low_watermark=25% (~3)
        ram_max_mb=1,
        high_watermark=50,
        low_watermark=25,
    )
    reg = ArenaRegistry()
    client = KvControlClient(srv.sock_path, namespace="default", session_id="py-u3-1")
    try:
        hello = client.hello()
        assert hello.kv_mode == "nvme"
        reg.sync_epoch(hello.boot_epoch_id, hello.arenas)

        # Commit 10 blocks so background watermark spiller spills cold blocks to Tier 3 NVMe!
        digests: list[bytes] = []
        payloads: dict[bytes, bytes] = {}
        for i in range(10):
            pay = bytes([(i * 17 + j) & 0xFF for j in range(16)])
            d = _commit_v2_block(client, reg, hello.boot_epoch_id, f"pg-{i}", pay)
            digests.append(d)
            payloads[d] = pay

        # Wait for watermark spiller to spill >= 1 block to NVMe.
        spilled_digest: bytes | None = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            statuses = client.status("default", digests)
            for d, st in zip(digests, statuses, strict=True):
                if st == "NVME":
                    spilled_digest = d
                    break
            if spilled_digest is not None:
                break
            time.sleep(0.05)

        assert spilled_digest is not None, f"Expected >=1 NVMe spilled block, got {statuses!r}"
        assert client.status("default", [b"\xff" * 32]) == ["MISS"]

        # Prefetch the spilled block + 1 missing digest -> promotes back to Tier 2 RAM!
        pf = client.prefetch("default", [spilled_digest, b"\xee" * 32])
        assert isinstance(pf, PrefetchCounts)
        assert pf.queued == 1
        assert pf.missing == 1

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if client.status("default", [spilled_digest]) == ["RAM"]:
                break
            time.sleep(0.02)
        assert client.status("default", [spilled_digest]) == ["RAM"]

        # Lease promoted block and verify bit-exact SHM payload + CRC32!
        leased = client.lease("default", 2, b"\x00" * 32, 0, [spilled_digest])
        assert leased.contiguous_ready_blocks == 1
        grp = leased.blocks[0].groups[0]
        with reg.acquire_slot_view(hello.boot_epoch_id, grp.arena_id, grp.slot_idx) as v:
            hdr, pay_back = v.read_and_verify_kvb1(grp.generation)
            assert hdr.crc32 == grp.crc32
            assert pay_back == payloads[spilled_digest]
        assert client.release("default", [grp.read_lease_id], boot_epoch_id=grp.boot_epoch_id) == 1

        # Verify `stats()` over AF_UNIX and `KVSTATS` / `INFO kvcache` / `INFO server` over TCP!
        unix_stats = client.stats()
        assert unix_stats["kv_mode"] == "nvme"
        assert int(unix_stats["kv_spills_total"]) >= 1
        assert int(unix_stats["kv_promotions_total"]) >= 1
        assert int(unix_stats["kv_promotions_leased_total"]) >= 1

        with KacheClient(host="127.0.0.1", port=srv.port) as tcp:
            info_srv = tcp._execute("INFO", "server")
            assert isinstance(info_srv, bytes)
            assert b"kachedb_version:" in info_srv
            assert b"# KVCache" not in info_srv

            info_kv = tcp._execute("INFO", "kvcache")
            assert isinstance(info_kv, bytes)
            assert b"# KVCache\r\n" in info_kv
            assert b"kv_mode:nvme\r\n" in info_kv

            kvstats_tcp = tcp._execute("KVSTATS")
            assert isinstance(kvstats_tcp, bytes)
            assert b"kv_promotions_leased_total:" in kvstats_tcp

            # Unix-only Tier 3 verbs remain strictly forbidden on TCP!
            for bad_args in (
                ("KVPREFETCH", "py-u3-1", "default", spilled_digest),
                ("KVSTATUS", "default", spilled_digest),
                ("KVADMIN", "NVME", "REOPEN"),
            ):
                with pytest.raises(ResponseError, match="kv_tcp_forbidden"):
                    tcp._execute(*bad_args)
    finally:
        client.close()
        reg.close()
        srv.stop()


def test_e2e_v1_radix_prefix_spill_halts_lease_and_resumes_after_prefetch(
    short_work_dir: Path,
) -> None:
    srv = _TieredServer(
        work_dir=short_work_dir,
        instance_id="u3v1",
        nvme_enabled=True,
        ram_max_mb=2,  # 30 slots; high=60% (18), low=30% (9) -> 4-block prefetch stays < high
        high_watermark=60,
        low_watermark=30,
    )
    reg = ArenaRegistry()
    client = KvControlClient(srv.sock_path, namespace="default", session_id="py-u3-v1")
    try:
        hello = client.hello()
        assert hello.kv_mode == "nvme"
        reg.sync_epoch(hello.boot_epoch_id, hello.arenas)

        # Commit a 20-block v1 radix chain (root -> d1 -> ... -> d19) to trigger spilling to low.
        parent = b"\x00" * 32
        chain_digests: list[bytes] = []
        for idx in range(20):
            key = LogicalBlockKey(
                namespace="default",
                engine_scheme=EngineScheme.VLLM_FIXED_BLOCK,
                model_id="llama-3.1-8b",
                weights_revision="r1",
                adapter_id="",
                adapter_revision="",
                exec_config_digest=b"\x44" * 32,
                multimodal_hash=b"\x00" * 32,
                dtype=KvTensorDType.FP16,
                kv_layout=KvLayout.VLLM_V1,
                num_layers=1,
                num_heads=1,
                head_dim=2,
                block_size=2,
                tp_rank=0,
                tp_world_size=1,
                pp_rank=0,
                pp_world_size=1,
                position_start=idx * 2,
                parent_logical_digest=parent,
                tokens=[1000 + idx * 2, 1001 + idx * 2],
            )
            digest = key.digest()
            meta_bytes = key.encode_canonical()
            handle = client.alloc("default", size_class=0, count=1)[0]
            pay = bytes([(idx * 23 + k) & 0xFF for k in range(16)])
            gk = GroupBlockKey.derive(digest, layer_group_id=0, expected_groups=1, num_layers=1)
            hdr = Kvb1Header.build(
                key_digest=gk.group_key_digest,
                dtype=KvTensorDType.FP16,
                kv_layout=KvLayout.VLLM_V1,
                layer_group_id=0,
                expected_groups=1,
                layer_start=0,
                num_layers_in_group=1,
                block_size=2,
                num_heads=1,
                head_dim=2,
                boot_epoch_id=hello.boot_epoch_id,
                generation=handle.generation,
                payload=pay,
            )
            with reg.acquire_slot_view(hello.boot_epoch_id, handle.arena_id, handle.slot_idx) as v:
                v.write_kvb1(hdr, pay)
            client.commit(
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
            chain_digests.append(digest)
            parent = digest

        # Wait until spilling settles (`inflight_spill_ops == 0`) and `chain_digests[:4]` has NVMe.
        statuses = client.status("default", chain_digests)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st_stats = client.stats()
            statuses = client.status("default", chain_digests)
            if "NVME" in statuses[:4] and int(st_stats["kv_inflight_spill_ops"]) == 0:
                break
            time.sleep(0.05)
        assert "NVME" in statuses[:4], f"Expected NVMe spill in prefix[:4], got {statuses!r}"

        prefix_slice = chain_digests[:4]
        partial = client.lease("default", 1, b"\x00" * 32, 0, prefix_slice)
        assert partial.contiguous_ready_blocks < len(prefix_slice)
        if partial.blocks:
            rel_ids = [b.groups[0].read_lease_id for b in partial.blocks]
            client.release("default", rel_ids, boot_epoch_id=hello.boot_epoch_id)

        # Prefetch the prefix slice and verify full contiguous prefix lease resumes!
        pf = client.prefetch("default", prefix_slice)
        assert pf.queued + pf.already_ram == len(prefix_slice)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if all(s == "RAM" for s in client.status("default", prefix_slice)):
                break
            time.sleep(0.02)
        assert all(s == "RAM" for s in client.status("default", prefix_slice))

        resumed = client.lease("default", 1, b"\x00" * 32, 0, prefix_slice)
        assert resumed.contiguous_ready_blocks == len(prefix_slice)
        rel_ids = [b.groups[0].read_lease_id for b in resumed.blocks]
        assert client.release("default", rel_ids, boot_epoch_id=hello.boot_epoch_id) == len(rel_ids)
    finally:
        client.close()
        reg.close()
        srv.stop()


def test_e2e_disabled_degraded_startup_and_admin_nvme_reopen(
    short_work_dir: Path,
) -> None:
    # Create a symlink at `nvme_dir` so startup safely enters `disabled_degraded` without crashing!
    real_nvme = short_work_dir / "real_nvme"
    real_nvme.mkdir(parents=True, exist_ok=True)
    sym_nvme = short_work_dir / "nvme_symlink"
    sym_nvme.symlink_to(real_nvme)

    srv = _TieredServer(
        work_dir=short_work_dir,
        instance_id="u3reopen",
        nvme_enabled=True,
        nvme_dir=sym_nvme,
    )
    client = KvControlClient(srv.sock_path, namespace="default", session_id="py-admin-1")
    try:
        hello_deg = client.hello()
        assert hello_deg.kv_mode == "disabled_degraded"
        assert client.stats()["kv_nvme_active_backend"] == "disabled_degraded"

        # Replace symlink with a real secure 0700 directory and issue `KVADMIN NVME REOPEN`!
        sym_nvme.unlink()
        sym_nvme.mkdir(mode=0o700)
        os.chmod(sym_nvme, 0o700)

        assert client.admin_nvme_reopen(timeout_ms=15_000) is True
        assert client.state.negotiated_kv_mode == "nvme"
        assert client.hello().kv_mode == "nvme"
        assert int(client.stats()["kv_nvme_backend_gen"]) >= 1

        # Sessionless client (no `hello()`) can query `stats()`/`status()`; >256 batch fails fast.
        obs_client = KvControlClient(srv.sock_path, namespace="default", session_id="py-obs-only")
        try:
            assert obs_client.stats()["kv_mode"] == "nvme"
            assert obs_client.status("default", [b"\xaa" * 32]) == ["MISS"]
            with pytest.raises(ValueError, match="256"):
                obs_client.status("default", [b"\xaa" * 32] * 257)
            with pytest.raises(ValueError, match="256"):
                client.prefetch("default", [b"\xaa" * 32] * 257)
        finally:
            obs_client.close()

        # Reopening while already active must fail with `kv_nvme_already_active`!
        with pytest.raises(ResponseError, match="kv_nvme_already_active"):
            client.admin_nvme_reopen()

        # >8 (12) concurrent Unix socket calls on one multi-connection client must succeed
        # without hitting spurious `-ERR kv_op_in_progress` rejections!
        concurrent_client = KvControlClient(
            srv.sock_path,
            namespace="default",
            session_id="py-conc-12",
            max_connections=16,
        )
        try:
            h_conc = concurrent_client.hello()
            reg = ArenaRegistry()
            try:
                reg.sync_epoch(h_conc.boot_epoch_id, h_conc.arenas)
                d0 = _commit_v2_block(
                    concurrent_client,
                    reg,
                    h_conc.boot_epoch_id,
                    "conc-pg",
                    bytes(range(16)),
                )
                bar = threading.Barrier(12)
                errs: list[BaseException] = []

                def worker_fn() -> None:
                    try:
                        bar.wait(timeout=5.0)
                        for _ in range(4):
                            res = concurrent_client.lease("default", 2, b"\x00" * 32, 0, [d0])
                            assert res.contiguous_ready_blocks == 1
                            lid = res.blocks[0].groups[0].read_lease_id
                            assert (
                                concurrent_client.release(
                                    "default",
                                    [lid],
                                    boot_epoch_id=h_conc.boot_epoch_id,
                                )
                                == 1
                            )
                            pf = concurrent_client.prefetch("default", [d0])
                            assert pf.already_ram == 1
                    except BaseException as exc:
                        errs.append(exc)

                threads = [threading.Thread(target=worker_fn) for _ in range(12)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)
                assert not errs, f"Concurrent Unix RPC errors: {errs!r}"
            finally:
                reg.close()
        finally:
            concurrent_client.close()
    finally:
        client.close()
        srv.stop()
