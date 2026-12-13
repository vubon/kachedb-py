"""Namespace cutoff across the real Unix socket and through the operator CLI."""

from __future__ import annotations

import os
import re
import subprocess
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from kachedb import KacheClient, ResponseError
from kachedb.exceptions import ProtocolError
from kachedb.kv import (
    ArenaRegistry,
    KvAdminClient,
    KvControlClient,
    KvNamespaceConflictError,
    KvNamespaceOutcomeUnknownError,
    UnsupportedByServer,
)
from kachedb.kv.transport import _UnixConn
from kachedb.resp import encode_command
from tests.test_kv_tiered import _commit_v2_block, _server_bin, _TieredServer
from tests.test_kv_tiered import short_work_dir as short_work_dir

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture()
def server(short_work_dir: Path) -> Iterator[_TieredServer]:
    srv = _TieredServer(work_dir=short_work_dir, instance_id="namespace-tests", nvme_enabled=False)
    try:
        yield srv
    finally:
        srv.stop()


def test_namespace_cutoff_preserves_held_bytes_and_rewarm(server: _TieredServer) -> None:
    original = bytes(range(16))
    with (
        KvAdminClient(server.sock_path) as admin,
        KvControlClient(server.sock_path) as data,
        closing(ArenaRegistry()) as arenas,
    ):
        with pytest.raises(ResponseError, match="kv_namespace_not_found"):
            admin.namespace_info("unknown")
        hello = data.hello()
        arenas.sync_epoch(hello)
        digest = _commit_v2_block(data, arenas, hello.boot_epoch_id, "page", original)
        op = data.reserve_op_id()
        lease = data.lease("default", 2, bytes(32), 0, [digest], client_op_id=op)
        group = lease.blocks[0].groups[0]
        before = admin.namespace_info("default")
        assert before.boot_epoch_id == hello.boot_epoch_id
        assert (before.generation, before.manifest_count, before.logical_payload_bytes) == (
            1,
            1,
            16,
        )

        receipt = admin.invalidate_namespace(
            "default",
            expected_boot_token=before.boot_token,
            expected_generation=1,
            request_id="warm-page-cutoff",
        )
        assert (receipt.previous_generation, receipt.new_generation, receipt.request_id) == (
            1,
            2,
            "warm-page-cutoff",
        )
        assert data.status("default", [digest]) == ["MISS"]
        assert data.lease("default", 2, bytes(32), 0, [digest]).contiguous_ready_blocks == 0
        replayed = data.lease("default", 2, bytes(32), 0, [digest], client_op_id=op)
        assert replayed.blocks[0].groups == lease.blocks[0].groups
        assert admin.namespace_info("default").manifest_count == 0

        replacement = bytes(reversed(original))
        assert _commit_v2_block(data, arenas, hello.boot_epoch_id, "page", replacement) == digest
        with arenas.acquire_slot_view(hello.boot_epoch_id, group.arena_id, group.slot_idx) as view:
            assert view.read_and_verify_kvb1(group.generation)[1] == original
        assert (
            data.release("default", [group.read_lease_id], boot_epoch_id=hello.boot_epoch_id) == 1
        )
        assert data.status("default", [digest]) == ["RAM"]
        assert admin.namespace_info("default").logical_payload_bytes == len(replacement)


def test_uncertain_reply_then_same_precondition_conflicts(
    server: _TieredServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _UnixConn.request
    sent = []
    with KvControlClient(server.sock_path) as data, KvAdminClient(server.sock_path) as admin:
        data.hello()
        before = admin.namespace_info("default")
        mutation = encode_command(
            ["KVADMIN", "NAMESPACE", "INVALIDATE", "default", before.boot_token, "1", "lost"]
        )

        def lose_reply(conn: _UnixConn, payload: bytes) -> Any:
            if payload == mutation:
                sent.append(payload)
                reply = request(conn, payload)
                if len(sent) == 1:
                    raise TimeoutError("lost success reply")
                return reply
            return request(conn, payload)

        monkeypatch.setattr(_UnixConn, "request", lose_reply)
        with pytest.raises(KvNamespaceOutcomeUnknownError) as unknown:
            admin.invalidate_namespace(
                "default",
                expected_boot_token=before.boot_token,
                expected_generation=1,
                request_id="lost",
            )
        assert unknown.value.request_id == "lost"
        assert sent == [mutation]
        with pytest.raises(KvNamespaceConflictError) as conflict:
            admin.invalidate_namespace(
                "default",
                expected_boot_token=before.boot_token,
                expected_generation=1,
                request_id="lost",
            )
        assert conflict.value.current is not None
        assert conflict.value.current.generation == 2
        assert admin.namespace_info("default").generation == 2
        assert sent == [mutation, mutation]


def test_malformed_invalidation_reply_preserves_generated_request_id(
    server: _TieredServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _UnixConn.request
    recv = _UnixConn.recv
    mutations: list[bytes] = []
    damaged: _UnixConn | None = None

    def capture(conn: _UnixConn, wire: bytes) -> Any:
        nonlocal damaged
        if b"\r\nINVALIDATE\r\n" in wire:
            mutations.append(wire)
            if len(mutations) == 1:
                damaged = conn
        return request(conn, wire)

    def corrupt(conn: _UnixConn, size: int) -> bytes:
        reply = recv(conn, size)
        return b"*4\r\n$invalid\r\n" if conn is damaged and reply else reply

    monkeypatch.setattr(_UnixConn, "request", capture)
    monkeypatch.setattr(_UnixConn, "recv", corrupt)
    with KvControlClient(server.sock_path) as data, KvAdminClient(server.sock_path) as admin:
        data.hello()
        before = admin.namespace_info("default")
        with pytest.raises(KvNamespaceOutcomeUnknownError) as unknown:
            admin.invalidate_namespace(
                "default", expected_boot_token=before.boot_token, expected_generation=1
            )
        assert isinstance(unknown.value.__cause__, ProtocolError)
        request_id = unknown.value.request_id
        assert len(request_id) == 32
        assert mutations[0] == encode_command(
            ["KVADMIN", "NAMESPACE", "INVALIDATE", "default", before.boot_token, "1", request_id]
        )
        with pytest.raises(KvNamespaceConflictError) as conflict:
            admin.invalidate_namespace(
                "default",
                expected_boot_token=before.boot_token,
                expected_generation=1,
                request_id=request_id,
            )
        assert conflict.value.current is not None
        assert conflict.value.current.generation == 2
        assert mutations == [mutations[0], mutations[0]]


@pytest.mark.parametrize("has_stats", [True, False])
def test_admin_unsupported_uses_only_stats(
    monkeypatch: pytest.MonkeyPatch, has_stats: bool
) -> None:
    with KvAdminClient("/unused.sock") as admin:

        def old_server(args: list[str], *, fresh: bool, prepare: Any) -> None:
            class Conn:
                def request(self, payload: bytes) -> bytes:
                    assert payload == encode_command(["KVSTATS"])
                    if not has_stats:
                        raise ResponseError("ERR unknown command 'KVSTATS'")
                    return b"# KVCache\r\nkv_proto_version:1\r\n"

            assert fresh
            prepare(Conn())
            pytest.fail(f"Old server received {args}")

        monkeypatch.setattr(admin._pool, "execute", old_server)
        with pytest.raises(UnsupportedByServer):
            admin.namespace_info("default")


def test_old_boot_token_rejected_after_restart(short_work_dir: Path) -> None:
    prior = None
    for _ in range(3):
        server = _TieredServer(
            work_dir=short_work_dir, instance_id="namespace-restart", nvme_enabled=False
        )
        try:
            with (
                KvControlClient(server.sock_path) as data,
                KvAdminClient(server.sock_path) as admin,
            ):
                hello = data.hello()
                info = admin.namespace_info("default")
                assert info.boot_epoch_id == hello.boot_epoch_id
                if prior is not None:
                    assert info.boot_token != prior.boot_token
                    with pytest.raises(KvNamespaceConflictError):
                        admin.invalidate_namespace(
                            "default", expected_boot_token=prior.boot_token, expected_generation=1
                        )
                assert info.generation == 1
                prior = info
        finally:
            server.stop()


def test_namespace_commands_tcp_forbidden(server: _TieredServer) -> None:
    with KacheClient(port=server.port) as client:
        for args in [
            ["INFO", "default"],
            ["INVALIDATE", "default", "1." + "0" * 32, "1", "tcp-request"],
        ]:
            with pytest.raises(ResponseError, match="kv_tcp_forbidden"):
                client._execute("KVADMIN", "NAMESPACE", *args)


def test_cli_confirmation_explicit_version_and_conflict(server: _TieredServer) -> None:
    import pty

    cli = Path(os.environ.get("KACHEDB_CLI_BIN", _server_bin().with_name("kachedb-cli")))
    if not cli.is_file():
        if "KACHEDB_CLI_BIN" in os.environ:
            pytest.fail(f"kachedb-cli binary not found at {cli}")
        pytest.skip(f"kachedb-cli binary not found at {cli}")
    command = [str(cli), "kv", "namespace"]
    target = ["--unix-socket", str(server.sock_path), "default"]
    with KvControlClient(server.sock_path) as data, KvAdminClient(server.sock_path) as admin:
        data.hello()
        before = admin.namespace_info("default")
        info = subprocess.run(
            [*command, "info", *target], capture_output=True, check=True, timeout=10, text=True
        )
        assert before.boot_token in info.stdout
        assert "manifest_count=0" in info.stdout
        with KvControlClient(server.sock_path, namespace="--option-like") as worker:
            worker.hello()
            inspection = subprocess.run(
                [*command, "info", "--unix-socket", str(server.sock_path), "--", "--option-like"],
                capture_output=True,
                check=True,
                timeout=10,
                text=True,
            )
            assert 'namespace="--option-like"' in inspection.stdout
        rejected = subprocess.run(
            [*command, "invalidate", *target],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=10,
            text=True,
        )
        assert rejected.returncode == 1
        assert "--yes" in rejected.stderr
        master, slave = pty.openpty()
        try:
            with subprocess.Popen(
                [*command, "invalidate", *target],
                stdin=slave,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc:
                os.write(master, b"n\n")
                stdout, stderr = proc.communicate(timeout=10)
                assert proc.returncode == 0, stderr
                assert "Invalidation cancelled." in stdout
        finally:
            os.close(master)
            os.close(slave)
        assert admin.namespace_info("default") == before

        invalidate = [
            *command,
            "invalidate",
            *target,
            "--yes",
            "--expected-boot-token",
            before.boot_token,
            "--expected-generation",
            "1",
            "--request-id",
            "cli-cutoff",
        ]
        success = subprocess.run(invalidate, capture_output=True, check=True, timeout=10, text=True)
        assert "new_generation=2 request_id=cli-cutoff" in success.stdout
        assert data.stats()["kv_namespace_conflicts_total"] == 0
        with subprocess.Popen(
            invalidate, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as retry:
            stdout, stderr = retry.communicate(timeout=10)
            assert retry.returncode == 2, stderr
            assert "Current namespace version" in stdout
            assert "generation=2" in stdout
        assert data.stats()["kv_namespace_conflicts_total"] == 1
        assert admin.namespace_info("default").generation == 2

    server.stop()
    logs = b"\n".join(server.proc.communicate(timeout=5)).decode()
    events = [
        line.partition("event=kv_namespace_invalidate")[2]
        for line in logs.splitlines()
        if "event=kv_namespace_invalidate" in line and 'request_id="cli-cutoff"' in line
    ]
    applied, rejected_event = events
    assert re.fullmatch(
        rf' outcome=applied namespace="default" peer_uid={os.geteuid()} peer_pid=[1-9][0-9]* '
        r'old_generation=1 new_generation=2 request_id="cli-cutoff" error=none',
        applied,
    )
    assert rejected_event == (
        f' outcome=rejected namespace="default" peer_uid={os.geteuid()} peer_pid={retry.pid} '
        'old_generation=2 new_generation=none request_id="cli-cutoff" error=kv_namespace_conflict'
    )


def test_engines_do_not_import_namespace_admin() -> None:
    source = Path(__file__).resolve().parents[1] / "src" / "kachedb"
    for engine in ("vllm", "sglang"):
        for module in (source / engine).glob("*.py"):
            assert "KvAdminClient" not in module.read_text(encoding="utf-8"), module
