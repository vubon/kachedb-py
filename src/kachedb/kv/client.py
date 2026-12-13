"""
``KvControlClient`` for the OS-authenticated ``AF_UNIX`` KV-cache control plane
(`C-03`, `C-05`, `BR3.2`, `BR3.3`, `BR3.4`).
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from kachedb.exceptions import ConnectionError as KacheConnectionError
from kachedb.exceptions import (
    KvNamespaceChangedError,
    PoolExhaustedError,
    ProtocolError,
    ResponseError,
)
from kachedb.exceptions import TimeoutError as KacheTimeoutError
from kachedb.kv.arena import ArenaInfo
from kachedb.kv.transport import (
    DEFAULT_CONNECT_TIMEOUT_MS,
    DEFAULT_MAX_CONNECTIONS,
    DEFAULT_RPC_TIMEOUT_MS,
    UnixConnectionPool,
    _UnixConnectError,
    forget_retired_macos_worker_lock,
    macos_worker_registration,
    validate_session_id,
)
from kachedb.resp import encode_command

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path
    from types import TracebackType

    from kachedb.kv.transport import _UnixConn
    from kachedb.resp import RespValue

KvMode = Literal["disabled", "ram_only", "nvme", "disabled_degraded", "runtime_degraded"]
KvTierStatus = Literal["RAM", "NVME", "PROMOTING", "MISS"]

_OP_RETRY_BACKOFF_MS: tuple[int, ...] = (5, 10, 20, 50)
_OP_RETRY_CEILING_MS: int = 5000
_MAX_KV_BATCH_ITEMS: int = 256
_DEFAULT_ADMIN_REOPEN_TIMEOUT_MS: int = 30_000
_U64_MAX: int = (1 << 64) - 1
_Reply = TypeVar("_Reply")


class _EpochChangedError(KacheConnectionError):
    pass


def _validate_client_op_id(client_op_id: int) -> None:
    if isinstance(client_op_id, bool) or not (1 <= client_op_id <= _U64_MAX):
        raise ValueError(f"client_op_id must be in 1..={_U64_MAX}, got {client_op_id!r}")


class PendingOpStatus(str, Enum):
    """Lifecycle status of an unresolved client operation (`entities.md`)."""

    IN_FLIGHT = "InFlight"
    NEEDS_RECOVERY = "NeedsRecovery"
    NEEDS_RELEASE_OP = "NeedsReleaseOp"
    TERMINAL = "Terminal"


@dataclass(slots=True)
class PendingClientOp:
    """Unresolved mutating client op retained across socket drops (`BR3.3`)."""

    client_op_id: int
    command_name: str
    cmd_fingerprint: bytes
    op_status: PendingOpStatus = PendingOpStatus.IN_FLIGHT
    retry_count: int = 0
    boot_epoch_id: int | None = None


@dataclass(slots=True)
class ClientSessionState:
    """Negotiated session capability and op-sequence state (`entities.md`)."""

    client_session_id: str
    negotiated_kv_mode: KvMode = "disabled"
    negotiated_boot_epoch_id: int = 0
    next_client_op_id: int = 1
    connect_timeout_ms: int = DEFAULT_CONNECT_TIMEOUT_MS
    rpc_timeout_ms: int = DEFAULT_RPC_TIMEOUT_MS


@dataclass(frozen=True, slots=True)
class HelloInfo:
    """Decoded reply from ``KVHELLO`` (`C-03`)."""

    proto_ver: int
    boot_epoch_id: int
    kv_mode: KvMode
    lease_ttl_ms: int
    arenas: list[ArenaInfo]


@dataclass(frozen=True, slots=True)
class WriteLeaseHandle:
    """Single slot write/recover handle returned by ``KVALLOC`` or ``KVRECOVER('active')``."""

    boot_epoch_id: int
    arena_id: int
    slot_idx: int
    generation: int
    lease_id: int
    lease_ttl_ms: int


@dataclass(frozen=True, slots=True)
class CommitGroupInput:
    """Per-group tuple submitted to ``KVCOMMIT``."""

    write_lease_id: int
    layer_group_id: int
    payload_bytes: int
    crc32: int


@dataclass(frozen=True, slots=True)
class ReadGroupHandle:
    """Per-group read lease returned inside :class:`LeasedBlock`."""

    read_lease_id: int
    arena_id: int
    slot_idx: int
    generation: int
    layer_group_id: int
    payload_bytes: int
    crc32: int
    boot_epoch_id: int


@dataclass(frozen=True, slots=True)
class LeasedBlock:
    """One contiguous RAM-resident logical block returned by ``KVLEASE``."""

    logical_idx: int
    manifest_gen: int
    lease_ttl_ms: int
    groups: list[ReadGroupHandle]


@dataclass(frozen=True, slots=True)
class LeaseBatchResult:
    """Top-level reply from ``KVLEASE``."""

    contiguous_ready_blocks: int
    blocks: list[LeasedBlock]


@dataclass(frozen=True, slots=True)
class HandoffResult:
    """Per-lease 8-tuple reply from ``KVHANDOFF`` (`functional-spec.md`)."""

    read_lease_id: int
    arena_id: int
    slot_idx: int
    generation: int
    layer_group_id: int
    payload_bytes: int
    crc32: int
    remaining_ttl_ms: int
    boot_epoch_id: int


@dataclass(frozen=True, slots=True)
class RecoverResult:
    """Canonical 5-state reply from ``KVRECOVER`` (`C-03`)."""

    state: Literal["active", "committed", "in_progress", "handed_off", "expired"]
    active_handles: list[WriteLeaseHandle] | None = None
    manifest_gen: int | None = None


@dataclass(frozen=True, slots=True)
class PrefetchCounts:
    """5-tuple batch outcome returned by ``KVPREFETCH`` (`C-03`, `C-05`)."""

    queued: int
    already_ram: int
    deduped: int
    missing: int
    rejected: int


class KvControlClient:
    """Local ``AF_UNIX`` RESP2/RESP3 client for KacheDB Milestone 0 KV-cache offload (`C-05`)."""

    def __init__(
        self,
        socket_path: str | Path,
        *,
        namespace: str = "default",
        session_id: str | None = None,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        connect_timeout_ms: int = DEFAULT_CONNECT_TIMEOUT_MS,
        rpc_timeout_ms: int = DEFAULT_RPC_TIMEOUT_MS,
        pool: UnixConnectionPool | None = None,
    ) -> None:
        self._namespace = namespace
        if session_id is None:
            sid = f"pywkr-{uuid.uuid4().hex[:12]}"
        else:
            validate_session_id(session_id)
            sid = session_id
        self._lock = threading.RLock()
        self._owner_pid = os.getpid()
        self._closed = False
        self._active_rpcs = 0
        self._op_id_exhausted = False
        self._state = ClientSessionState(
            client_session_id=sid,
            negotiated_kv_mode="disabled",
            negotiated_boot_epoch_id=0,
            next_client_op_id=1,
            connect_timeout_ms=connect_timeout_ms,
            rpc_timeout_ms=rpc_timeout_ms,
        )
        self._pool = pool or UnixConnectionPool(
            socket_path,
            max_connections=max_connections,
            connect_timeout_ms=connect_timeout_ms,
            rpc_timeout_ms=rpc_timeout_ms,
        )
        self._pending_ops: dict[int, PendingClientOp] = {}
        self._hello_args: list[str | bytes] | None = None

    @property
    def session_id(self) -> str:
        return self._state.client_session_id

    @property
    def state(self) -> ClientSessionState:
        return self._state

    @property
    def pending_ops(self) -> dict[int, PendingClientOp]:
        """Return a snapshot of the pending-operation table."""
        self._check_process()
        with self._lock:
            return self._pending_ops.copy()

    def reserve_op_id(self) -> int:
        """Reserve an operation ID for a caller that owns its recovery."""
        return self._alloc_op_id(None)

    def op_needs_recovery(self, client_op_id: int, boot_epoch_id: int) -> bool:
        """Check whether this operation may still own holds in the issuing epoch."""
        self._check_process()
        with self._lock:
            op = self._pending_ops.get(client_op_id)
            return (
                op is not None
                and op.boot_epoch_id == boot_epoch_id
                and op.op_status is PendingOpStatus.NEEDS_RECOVERY
            )

    def _alloc_op_id(self, explicit: int | None) -> int:
        self._check_process()
        with self._lock:
            if explicit is not None:
                _validate_client_op_id(explicit)
                if explicit >= self._state.next_client_op_id:
                    if explicit == _U64_MAX:
                        self._state.next_client_op_id = _U64_MAX
                        self._op_id_exhausted = True
                    else:
                        self._state.next_client_op_id = min(_U64_MAX, explicit + 1)
                return explicit
            op_id = self._state.next_client_op_id
            if self._op_id_exhausted or not (1 <= op_id <= _U64_MAX):
                raise ValueError("client_op_id sequence exhausted (exceeded u64::MAX)")
            if op_id == _U64_MAX:
                self._state.next_client_op_id = _U64_MAX
                self._op_id_exhausted = True
            else:
                self._state.next_client_op_id = min(_U64_MAX, op_id + 1)
            return op_id

    def _track_pending(
        self,
        client_op_id: int,
        command_name: str,
        args: Sequence[str | bytes],
        required_epoch: int | None,
    ) -> tuple[PendingClientOp, bool]:
        h = hashlib.sha256()
        for a in args:
            raw = a.encode("utf-8") if isinstance(a, str) else a
            h.update(len(raw).to_bytes(4, "little"))
            h.update(raw)
        op = PendingClientOp(
            client_op_id=client_op_id,
            command_name=command_name,
            cmd_fingerprint=h.digest(),
            op_status=PendingOpStatus.IN_FLIGHT,
            boot_epoch_id=required_epoch,
        )
        with self._lock:
            existing = self._pending_ops.get(client_op_id)
            if existing is not None:
                if not existing.cmd_fingerprint:
                    raise ResponseError("ERR kv_op_in_progress")
                if existing.cmd_fingerprint != op.cmd_fingerprint:
                    raise ResponseError("ERR kv_op_conflict")
                return existing, False
            self._pending_ops[client_op_id] = op
        return op, True

    def _mark_terminal(self, client_op_id: int, *, expected: PendingClientOp | None = None) -> None:
        with self._lock:
            op = self._pending_ops.get(client_op_id)
            if op is not None and (expected is None or op is expected):
                self._pending_ops.pop(client_op_id)
                op.op_status = PendingOpStatus.TERMINAL

    def _execute_tracked(
        self,
        client_op_id: int,
        command_name: str,
        args: Sequence[str | bytes],
        decode: Callable[[RespValue], _Reply],
        *,
        required_epoch: int | None = None,
    ) -> _Reply:
        op, created = self._track_pending(client_op_id, command_name, args, required_epoch)
        try:
            reply = decode(self._execute(args, required_epoch=required_epoch))
            self._mark_terminal(client_op_id, expected=op)
            return reply
        except ResponseError as exc:
            # An expired replay record can still have live holds in the server's lease index.
            if any(
                code in str(exc)
                for code in ("kv_op_in_progress", "kv_auth_required", "kv_op_expired")
            ):
                with self._lock:
                    if self._pending_ops.get(client_op_id) is op:
                        op.op_status = PendingOpStatus.NEEDS_RECOVERY
            elif created:
                self._mark_terminal(client_op_id, expected=op)
            if command_name == "KVCOMMIT" and str(exc) == "ERR kv_namespace_changed":
                self._mark_terminal(client_op_id, expected=op)
                raise KvNamespaceChangedError(str(exc)) from exc
            raise
        except (_EpochChangedError, PoolExhaustedError):
            if created:
                self._mark_terminal(client_op_id, expected=op)
            raise
        except (KacheConnectionError, KacheTimeoutError, ProtocolError):
            with self._lock:
                if self._pending_ops.get(client_op_id) is op:
                    op.op_status = PendingOpStatus.NEEDS_RECOVERY
            raise

    # ─── Milestone 0 Control Commands (C-05) ──────────────────────────────────

    def _check_process(self) -> None:
        if os.getpid() != self._owner_pid:
            raise KacheConnectionError(
                "KV client belongs to another process. Create a new client and session after fork."
            )

    def _begin_rpc(self) -> None:
        self._check_process()
        with self._lock:
            if self._closed:
                raise KacheConnectionError("KV client is closed")
            self._active_rpcs += 1

    def _end_rpc(self) -> None:
        with self._lock:
            self._active_rpcs -= 1

    def _current_epoch(self) -> int:
        self._check_process()
        with self._lock:
            epoch = self._state.negotiated_boot_epoch_id
        if not epoch:
            raise KacheConnectionError("Call hello() before requesting KV read leases")
        return epoch

    def _execute(
        self,
        args: Sequence[str | bytes],
        *,
        required_epoch: int | None = None,
        deadline: float | None = None,
    ) -> RespValue:
        self._begin_rpc()
        try:
            return self._request(args, required_epoch=required_epoch, deadline=deadline)
        finally:
            self._end_rpc()

    def _execute_sessionless(
        self,
        args: Sequence[str | bytes],
        *,
        timeout_ms: int | None = None,
        deadline: float | None = None,
    ) -> RespValue:
        self._begin_rpc()
        try:
            if isinstance(self._pool, UnixConnectionPool):
                return self._pool.execute(
                    args,
                    prepare=lambda _conn: None,
                    timeout_ms=timeout_ms,
                    deadline=deadline,
                )
            return self._pool.execute(args)
        finally:
            self._end_rpc()

    def _request(
        self,
        args: Sequence[str | bytes],
        *,
        required_epoch: int | None = None,
        deadline: float | None = None,
    ) -> RespValue:
        with self._lock:
            hello_args = self._hello_args
            expected_epoch = self._state.negotiated_boot_epoch_id
            if required_epoch is not None and (
                not required_epoch or required_epoch != expected_epoch
            ):
                raise _EpochChangedError("KV lease belongs to an earlier server epoch")
        if not isinstance(self._pool, UnixConnectionPool):
            return self._pool.execute(args)
        if hello_args is None:
            return self._pool.execute(args, deadline=deadline)

        session_epoch = (self.session_id, expected_epoch)

        def prepare(conn: _UnixConn) -> None:
            if conn.session_epoch == session_epoch:
                return
            try:
                with macos_worker_registration(self._pool.socket_path, self.session_id) as attempt:
                    info = _decode_hello_reply(conn.request(encode_command(hello_args)))
                    attempt.may_have_registered = info.boot_epoch_id != 0
            except ResponseError as exc:
                raise KacheConnectionError("KV session negotiation failed on reconnect") from exc
            if info.boot_epoch_id != expected_epoch:
                raise KacheConnectionError(
                    "KV server epoch changed. "
                    "Call hello() and remap arenas before issuing KV commands."
                )
            with self._lock:
                self._state.negotiated_kv_mode = info.kv_mode
            conn.session_epoch = session_epoch

        return self._pool.execute(args, prepare=prepare, deadline=deadline)

    def hello(
        self, proto_ver: int = 1, namespace: str | None = None, *, deadline: float | None = None
    ) -> HelloInfo:
        """Probe server capabilities via ``KVHELLO``.

        Silently degrades to ``kv_mode='disabled'`` on genuine connect failure
        (socket ``ENOENT``, connection refused, connect-time ``KacheConnectionError``),
        ``-ERR unknown command``, or ``-ERR kv_disabled`` (`BR3.4`). Does NOT swallow
        ``PoolExhaustedError``, ``ProtocolError``, or closed-pool errors.
        """
        self._begin_rpc()
        try:
            return self._hello(proto_ver, namespace, deadline)
        finally:
            self._end_rpc()

    def _hello(self, proto_ver: int, namespace: str | None, deadline: float | None) -> HelloInfo:
        ns = namespace or self._namespace
        cmd: list[str | bytes] = ["KVHELLO", str(proto_ver), self.session_id, ns]
        try:
            with macos_worker_registration(self._pool.socket_path, self.session_id) as attempt:
                if isinstance(self._pool, UnixConnectionPool):
                    raw = self._pool.execute(cmd, fresh=True, deadline=deadline)
                else:
                    raw = self._pool.execute(cmd)
                info = _decode_hello_reply(raw)
                attempt.may_have_registered = info.boot_epoch_id != 0
        except (_UnixConnectError, FileNotFoundError, ConnectionRefusedError):
            with self._lock:
                self._state.negotiated_kv_mode = "disabled"
            return HelloInfo(
                proto_ver=proto_ver,
                boot_epoch_id=0,
                kv_mode="disabled",
                lease_ttl_ms=0,
                arenas=[],
            )
        except ResponseError as exc:
            msg = str(exc).lower()
            if "unknown command" in msg or "kv_disabled" in msg:
                with self._lock:
                    self._state.negotiated_kv_mode = "disabled"
                return HelloInfo(
                    proto_ver=proto_ver,
                    boot_epoch_id=0,
                    kv_mode="disabled",
                    lease_ttl_ms=0,
                    arenas=[],
                )
            raise

        with self._lock:
            prev_epoch = self._state.negotiated_boot_epoch_id
            self._state.negotiated_kv_mode = info.kv_mode
            self._state.negotiated_boot_epoch_id = info.boot_epoch_id
            self._hello_args = cmd
            if prev_epoch != 0 and info.boot_epoch_id != prev_epoch:
                for op in self._pending_ops.values():
                    op.op_status = PendingOpStatus.TERMINAL
                self._pending_ops.clear()
        if prev_epoch != 0 and info.boot_epoch_id != prev_epoch:
            self._pool.reset_idle()
        return info

    def alloc(
        self,
        namespace: str,
        size_class: int,
        count: int,
        client_op_id: int | None = None,
        *,
        boot_epoch_id: int | None = None,
    ) -> list[WriteLeaseHandle]:
        op_id = self._alloc_op_id(client_op_id)
        args: list[str | bytes] = [
            "KVALLOC",
            self.session_id,
            str(op_id),
            namespace,
            str(size_class),
            str(count),
        ]
        return self._execute_tracked(
            op_id,
            "KVALLOC",
            args,
            lambda raw: _decode_write_handles(raw, expected_count=count),
            required_epoch=boot_epoch_id,
        )

    def commit(
        self,
        namespace: str,
        key_version: int,
        logical_key_digest: bytes,
        expected_groups: int,
        manifest_meta_bytes: bytes,
        group_commits: Sequence[CommitGroupInput],
        client_op_id: int | None = None,
        *,
        boot_epoch_id: int | None = None,
    ) -> int:
        op_id = self._alloc_op_id(client_op_id)
        args: list[str | bytes] = [
            "KVCOMMIT",
            self.session_id,
            str(op_id),
            namespace,
            str(key_version),
            logical_key_digest,
            str(expected_groups),
            manifest_meta_bytes,
            str(len(group_commits)),
        ]
        for gc in group_commits:
            args.extend(
                [
                    str(gc.write_lease_id),
                    str(gc.layer_group_id),
                    str(gc.payload_bytes),
                    str(gc.crc32),
                ]
            )
        return self._execute_tracked(
            op_id, "KVCOMMIT", args, _decode_commit_reply, required_epoch=boot_epoch_id
        )

    def abort(
        self,
        namespace: str,
        write_lease_ids: Sequence[int],
        *,
        quiesced: bool,
        boot_epoch_id: int,
    ) -> int:
        """Abort write lease IDs using the epoch from the corresponding handles."""
        if not write_lease_ids:
            return 0
        args: list[str | bytes] = [
            "KVABORT",
            self.session_id,
            namespace,
            "1" if quiesced else "0",
            *(str(lid) for lid in write_lease_ids),
        ]
        try:
            raw = self._execute(args, required_epoch=boot_epoch_id)
        except _EpochChangedError:
            return 0
        return _as_nonneg_int(raw, "aborted_count")

    def lease(
        self,
        namespace: str,
        key_version: int,
        expected_prev_digest: bytes,
        expected_start_pos: int,
        logical_key_digests: Sequence[bytes],
        client_op_id: int | None = None,
        *,
        boot_epoch_id: int | None = None,
    ) -> LeaseBatchResult:
        if not logical_key_digests:
            raise ValueError("logical_key_digests must be non-empty")
        op_id = self._alloc_op_id(client_op_id)
        args: list[str | bytes] = [
            "KVLEASE",
            self.session_id,
            str(op_id),
            namespace,
            str(key_version),
            expected_prev_digest,
            str(expected_start_pos),
            *logical_key_digests,
        ]
        epoch = self._current_epoch() if boot_epoch_id is None else boot_epoch_id
        return self._execute_tracked(
            op_id,
            "KVLEASE",
            args,
            lambda raw: _decode_lease_batch(raw, epoch),
            required_epoch=epoch,
        )

    def handoff(
        self,
        namespace: str,
        from_session_id: str,
        read_lease_ids: Sequence[int],
        client_op_id: int | None = None,
        *,
        boot_epoch_id: int | None = None,
    ) -> list[HandoffResult]:
        if not read_lease_ids:
            raise ValueError("read_lease_ids must be non-empty")
        op_id = self._alloc_op_id(client_op_id)
        args: list[str | bytes] = [
            "KVHANDOFF",
            self.session_id,
            str(op_id),
            namespace,
            from_session_id,
            *(str(lid) for lid in read_lease_ids),
        ]
        epoch = self._current_epoch() if boot_epoch_id is None else boot_epoch_id
        return self._execute_tracked(
            op_id,
            "KVHANDOFF",
            args,
            lambda raw: _decode_handoff_reply(raw, epoch),
            required_epoch=epoch,
        )

    def release(
        self,
        namespace: str,
        read_lease_ids: Sequence[int],
        *,
        boot_epoch_id: int,
    ) -> int:
        """Release read lease IDs using the epoch from the corresponding handles."""
        if not read_lease_ids:
            return 0
        args: list[str | bytes] = [
            "KVRELEASE",
            self.session_id,
            namespace,
            *(str(lid) for lid in read_lease_ids),
        ]
        try:
            raw = self._execute(args, required_epoch=boot_epoch_id)
        except _EpochChangedError:
            return 0
        return _as_nonneg_int(raw, "released_count")

    def recover(
        self,
        client_op_id: int,
        *,
        max_wait_ms: int = _OP_RETRY_CEILING_MS,
    ) -> RecoverResult:
        """Query server outcome for ``client_op_id`` with bounded backoff on ``in_progress``.

        Retries ``state == 'in_progress'`` and ``-ERR kv_op_in_progress`` using
        ``5 ms -> 10 ms -> 20 ms -> 50 ms`` backoff up to ``max_wait_ms``
        (default ``5,000 ms``), transitioning matching :class:`PendingClientOp` to
        ``TERMINAL`` once a terminal reply is observed (`BR3.3`).
        """
        _validate_client_op_id(client_op_id)
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be >= 0")

        deadline = time.monotonic() + (max_wait_ms / 1000.0)
        attempt = 0
        while True:
            in_progress = False
            try:
                raw = self._execute(["KVRECOVER", self.session_id, str(client_op_id)])
                res = _decode_recover_reply(raw)
                if res.state != "in_progress":
                    self._mark_terminal(client_op_id)
                    return res
                in_progress = True
            except ResponseError as exc:
                if "kv_op_in_progress" not in str(exc):
                    raise
                in_progress = True

            if in_progress:
                with self._lock:
                    pending = self._pending_ops.get(client_op_id)
                    if pending is not None:
                        pending.op_status = PendingOpStatus.NEEDS_RECOVERY
                        pending.retry_count += 1
                now = time.monotonic()
                if now >= deadline:
                    return RecoverResult(state="in_progress")
                step_ms = _OP_RETRY_BACKOFF_MS[min(attempt, len(_OP_RETRY_BACKOFF_MS) - 1)]
                attempt += 1
                sleep_s = min(step_ms / 1000.0, max(0.0, deadline - now))
                if sleep_s > 0:
                    time.sleep(sleep_s)

    def release_op(
        self,
        client_op_id: int,
        *,
        quiesced: bool,
        max_wait_ms: int = _OP_RETRY_CEILING_MS,
        boot_epoch_id: int | None = None,
    ) -> int:
        """Cancel or release all holds for ``client_op_id`` with bounded backoff retry (`BR3.3`).

        Retries ``-ERR kv_op_in_progress`` with ``5 ms -> 10 ms -> 20 ms -> 50 ms``
        steps up to ``max_wait_ms`` (default ``5,000 ms``), keeping the ``PendingClientOp``
        registered until a terminal server reply arrives.
        Pass the issuing epoch to skip cancellation if the server has restarted.
        """
        self._check_process()
        _validate_client_op_id(client_op_id)
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be >= 0")

        with self._lock:
            if boot_epoch_id is not None and (
                not boot_epoch_id or boot_epoch_id != self._state.negotiated_boot_epoch_id
            ):
                return 0
            existing = self._pending_ops.get(client_op_id)
            if existing is None:
                created_new = True
                prev_status = PendingOpStatus.NEEDS_RELEASE_OP
                pending = PendingClientOp(
                    client_op_id=client_op_id,
                    command_name="KVRELEASE_OP",
                    cmd_fingerprint=b"",
                    op_status=PendingOpStatus.NEEDS_RELEASE_OP,
                    boot_epoch_id=boot_epoch_id,
                )
                self._pending_ops[client_op_id] = pending
            else:
                created_new = False
                prev_status = existing.op_status
                pending = existing
                pending.op_status = PendingOpStatus.NEEDS_RELEASE_OP

        deadline = time.monotonic() + (max_wait_ms / 1000.0)
        attempt = 0
        while True:
            try:
                raw = self._execute(
                    [
                        "KVRELEASE_OP",
                        self.session_id,
                        str(client_op_id),
                        "1" if quiesced else "0",
                    ],
                    required_epoch=boot_epoch_id,
                )
                count = _as_nonneg_int(raw, "released_count")
                self._mark_terminal(client_op_id, expected=pending)
                return count
            except _EpochChangedError:
                self._mark_terminal(client_op_id, expected=pending)
                return 0
            except ResponseError as exc:
                if "kv_op_in_progress" not in str(exc):
                    with self._lock:
                        if created_new:
                            if self._pending_ops.get(client_op_id) is pending:
                                self._pending_ops.pop(client_op_id, None)
                        elif self._pending_ops.get(client_op_id) is pending:
                            pending.op_status = prev_status
                    raise
                with self._lock:
                    pending.retry_count += 1
                now = time.monotonic()
                if now >= deadline:
                    raise
                step_ms = _OP_RETRY_BACKOFF_MS[min(attempt, len(_OP_RETRY_BACKOFF_MS) - 1)]
                attempt += 1
                sleep_s = min(step_ms / 1000.0, max(0.0, deadline - now))
                if sleep_s > 0:
                    time.sleep(sleep_s)

    def reset_connections(self) -> None:
        """Drop idle sockets (e.g. after disconnect or server restart)."""
        self._check_process()
        self._pool.reset_idle()

    def prefetch(
        self,
        namespace: str,
        logical_key_digests: Sequence[bytes],
        *,
        deadline: float | None = None,
    ) -> PrefetchCounts:
        """Issue fire-and-forget async promotion hint ``KVPREFETCH`` (`C-03`, `C-05`)."""
        self._check_process()
        if len(logical_key_digests) > _MAX_KV_BATCH_ITEMS:
            raise ValueError(f"logical_key_digests exceeds max batch size of {_MAX_KV_BATCH_ITEMS}")
        if not logical_key_digests:
            return PrefetchCounts(queued=0, already_ram=0, deduped=0, missing=0, rejected=0)
        for d in logical_key_digests:
            if not isinstance(d, bytes) or len(d) != 32:
                raise ValueError(f"logical_key_digest must be 32-byte bytes, got {d!r}")
        if isinstance(self._pool, UnixConnectionPool):
            self._current_epoch()
        args: list[str | bytes] = [
            "KVPREFETCH",
            self.session_id,
            namespace,
            *logical_key_digests,
        ]
        raw = self._execute(args, deadline=deadline)
        return _decode_prefetch_reply(raw)

    def status(
        self,
        namespace: str,
        logical_key_digests: Sequence[bytes],
        *,
        deadline: float | None = None,
    ) -> list[KvTierStatus]:
        """Query advisory per-block tier residency ``KVSTATUS`` (`C-03`, `C-05`)."""
        self._check_process()
        if len(logical_key_digests) > _MAX_KV_BATCH_ITEMS:
            raise ValueError(f"logical_key_digests exceeds max batch size of {_MAX_KV_BATCH_ITEMS}")
        if not logical_key_digests:
            return []
        for d in logical_key_digests:
            if not isinstance(d, bytes) or len(d) != 32:
                raise ValueError(f"logical_key_digest must be 32-byte bytes, got {d!r}")
        args: list[str | bytes] = [
            "KVSTATUS",
            namespace,
            *logical_key_digests,
        ]
        raw = self._execute_sessionless(args, deadline=deadline)
        return _decode_status_reply(raw, len(logical_key_digests))

    def stats(self) -> dict[str, str | int | float]:
        """Fetch and parse ``KVSTATS`` (`# KVCache` section, `C-03`, `C-05`, `C-08`)."""
        raw = self._execute_sessionless(["KVSTATS"])
        text = _as_str(raw, "kvstats")
        return _parse_info_kvcache(text)

    def admin_nvme_reopen(self, *, timeout_ms: int = _DEFAULT_ADMIN_REOPEN_TIMEOUT_MS) -> bool:
        """Execute serialized ``KVADMIN NVME REOPEN`` (`C-03`, `C-04`, `C-05`)."""
        if isinstance(timeout_ms, bool) or timeout_ms <= 0:
            raise ValueError("timeout_ms must be > 0")
        raw = self._execute_sessionless(["KVADMIN", "NVME", "REOPEN"], timeout_ms=timeout_ms)
        reply_str = _as_str(raw, "kvadmin_nvme_reopen")
        if reply_str != "OK":
            raise ProtocolError(f"Unexpected KVADMIN NVME REOPEN reply: {raw!r}")
        with self._lock:
            if self._state.negotiated_boot_epoch_id != 0:
                self._state.negotiated_kv_mode = "nvme"
        return True

    def close(self) -> None:
        """Retire a quiescent session and close its sockets."""
        self._check_process()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            retire = (
                self._state.negotiated_boot_epoch_id != 0
                and not self._active_rpcs
                and not self._pending_ops
            )
            epoch = self._state.negotiated_boot_epoch_id
        try:
            if retire:
                reply = self._request(["KVGOODBYE", self.session_id], required_epoch=epoch)
                if reply == 1:
                    forget_retired_macos_worker_lock(self._pool.socket_path, self.session_id)
        except (
            KacheConnectionError,
            KacheTimeoutError,
            PoolExhaustedError,
            ProtocolError,
            ResponseError,
        ):
            # Retiring is best effort. Keep process-lifetime liveness and disconnect recovery.
            pass
        finally:
            self._pool.close()

    def __enter__(self) -> KvControlClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


# ─── RESP Decoding Helpers ────────────────────────────────────────────────────


def _as_str(val: Any, field_name: str) -> str:
    if isinstance(val, bytes):
        try:
            return val.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError(f"Invalid UTF-8 for {field_name}: {val!r}") from exc
    if isinstance(val, str):
        return val
    raise ProtocolError(f"Expected string for {field_name}, got {val!r}")


def _as_int(val: Any, field_name: str) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    raise ProtocolError(f"Expected integer for {field_name}, got {val!r}")


def _as_nonneg_int(val: Any, field_name: str) -> int:
    n = _as_int(val, field_name)
    if n < 0:
        raise ProtocolError(f"Expected non-negative integer for {field_name}, got {n}")
    return n


def _as_uint(val: Any, field_name: str) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        if not (0 <= val <= _U64_MAX):
            raise ProtocolError(f"Unsigned integer out of range for {field_name}: {val}")
        return val
    if isinstance(val, (bytes, str)):
        try:
            s = val.decode("ascii") if isinstance(val, bytes) else val
        except UnicodeDecodeError as exc:
            raise ProtocolError(f"Non-ASCII uint for {field_name}: {val!r}") from exc
        if not s or not (s.isascii() and s.isdigit()):
            raise ProtocolError(f"Invalid base-10 uint for {field_name}: {val!r}")
        parsed = int(s, 10)
        if parsed > _U64_MAX:
            raise ProtocolError(f"Base-10 uint exceeds u64::MAX for {field_name}: {val!r}")
        return parsed
    raise ProtocolError(f"Expected base-10 uint for {field_name}, got {val!r}")


def _decode_hello_reply(raw: RespValue) -> HelloInfo:
    if not isinstance(raw, list) or len(raw) != 5:
        raise ProtocolError(f"Invalid KVHELLO reply: {raw!r}")
    proto_ver = _as_nonneg_int(raw[0], "proto_ver")
    if proto_ver != 1:
        raise ProtocolError(f"Unsupported KVHELLO proto_ver: {proto_ver} (expected 1)")
    boot_epoch_id = _as_uint(raw[1], "boot_epoch_id")
    kv_mode_str = _as_str(raw[2], "kv_mode")
    valid_modes: set[str] = {
        "disabled",
        "ram_only",
        "nvme",
        "disabled_degraded",
        "runtime_degraded",
    }
    if kv_mode_str not in valid_modes:
        raise ProtocolError(f"Unknown kv_mode '{kv_mode_str}'")
    lease_ttl_ms = _as_nonneg_int(raw[3], "lease_ttl_ms")
    arenas_raw = raw[4]
    if not isinstance(arenas_raw, list):
        raise ProtocolError(f"Invalid KVHELLO arenas field: {arenas_raw!r}")
    arenas: list[ArenaInfo] = []
    for item in arenas_raw:
        if not isinstance(item, list) or len(item) != 9:
            raise ProtocolError(f"Invalid KVHELLO arena tuple: {item!r}")
        info = ArenaInfo(
            arena_id=_as_nonneg_int(item[0], "arena_id"),
            size_class=_as_nonneg_int(item[1], "size_class"),
            shm_path=_as_str(item[2], "shm_path"),
            total_bytes=_as_nonneg_int(item[3], "total_bytes"),
            slots_base_offset=_as_nonneg_int(item[4], "slots_base_offset"),
            slot_stride=_as_nonneg_int(item[5], "slot_stride"),
            slot_count=_as_nonneg_int(item[6], "slot_count"),
            header_bytes=_as_nonneg_int(item[7], "header_bytes"),
            payload_offset=_as_nonneg_int(item[8], "payload_offset"),
        )
        info.validate_geometry()
        arenas.append(info)
    return HelloInfo(
        proto_ver=proto_ver,
        boot_epoch_id=boot_epoch_id,
        kv_mode=kv_mode_str,  # type: ignore[arg-type]
        lease_ttl_ms=lease_ttl_ms,
        arenas=arenas,
    )


def _decode_write_handles(
    raw: RespValue, *, expected_count: int | None = None
) -> list[WriteLeaseHandle]:
    if not isinstance(raw, list):
        raise ProtocolError(f"Invalid KVALLOC/KVRECOVER handles list: {raw!r}")
    if expected_count is not None and len(raw) != expected_count:
        raise ProtocolError(f"KVALLOC returned {len(raw)} handles, expected {expected_count}")
    handles: list[WriteLeaseHandle] = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 6:
            raise ProtocolError(f"Invalid slot handle tuple: {item!r}")
        handles.append(
            WriteLeaseHandle(
                boot_epoch_id=_as_uint(item[0], "boot_epoch_id"),
                arena_id=_as_nonneg_int(item[1], "arena_id"),
                slot_idx=_as_nonneg_int(item[2], "slot_idx"),
                generation=_as_uint(item[3], "generation"),
                lease_id=_as_uint(item[4], "lease_id"),
                lease_ttl_ms=_as_nonneg_int(item[5], "lease_ttl_ms"),
            )
        )
    return handles


def _decode_lease_batch(raw: RespValue, boot_epoch_id: int) -> LeaseBatchResult:
    if not isinstance(raw, list) or len(raw) != 2:
        raise ProtocolError(f"Invalid KVLEASE reply: {raw!r}")
    ready = _as_nonneg_int(raw[0], "contiguous_ready_blocks")
    blocks_raw = raw[1]
    if not isinstance(blocks_raw, list) or len(blocks_raw) != ready:
        raise ProtocolError(f"Invalid KVLEASE blocks (expected {ready}): {blocks_raw!r}")
    blocks: list[LeasedBlock] = []
    for blk in blocks_raw:
        if not isinstance(blk, list) or len(blk) != 4:
            raise ProtocolError(f"Invalid KVLEASE block tuple: {blk!r}")
        groups_raw = blk[3]
        if not isinstance(groups_raw, list):
            raise ProtocolError(f"Invalid KVLEASE groups list: {groups_raw!r}")
        groups: list[ReadGroupHandle] = []
        for g in groups_raw:
            if not isinstance(g, list) or len(g) != 7:
                raise ProtocolError(f"Invalid KVLEASE group tuple: {g!r}")
            groups.append(
                ReadGroupHandle(
                    read_lease_id=_as_uint(g[0], "read_lease_id"),
                    arena_id=_as_nonneg_int(g[1], "arena_id"),
                    slot_idx=_as_nonneg_int(g[2], "slot_idx"),
                    generation=_as_uint(g[3], "generation"),
                    layer_group_id=_as_nonneg_int(g[4], "layer_group_id"),
                    payload_bytes=_as_nonneg_int(g[5], "payload_bytes"),
                    crc32=_as_nonneg_int(g[6], "crc32"),
                    boot_epoch_id=boot_epoch_id,
                )
            )
        blocks.append(
            LeasedBlock(
                logical_idx=_as_nonneg_int(blk[0], "logical_idx"),
                manifest_gen=_as_uint(blk[1], "manifest_gen"),
                lease_ttl_ms=_as_nonneg_int(blk[2], "lease_ttl_ms"),
                groups=groups,
            )
        )
    return LeaseBatchResult(contiguous_ready_blocks=ready, blocks=blocks)


def _decode_commit_reply(raw: RespValue) -> int:
    if not isinstance(raw, list) or len(raw) != 1:
        raise ProtocolError(f"Unexpected KVCOMMIT reply: {raw!r}")
    return _as_uint(raw[0], "manifest_gen")


def _decode_handoff_reply(raw: RespValue, boot_epoch_id: int) -> list[HandoffResult]:
    if not isinstance(raw, list):
        raise ProtocolError(f"Invalid KVHANDOFF reply: {raw!r}")
    items: list[HandoffResult] = []
    for it in raw:
        if not isinstance(it, list) or len(it) != 8:
            raise ProtocolError(f"Invalid KVHANDOFF item: {it!r}")
        items.append(
            HandoffResult(
                read_lease_id=_as_uint(it[0], "read_lease_id"),
                arena_id=_as_nonneg_int(it[1], "arena_id"),
                slot_idx=_as_nonneg_int(it[2], "slot_idx"),
                generation=_as_uint(it[3], "generation"),
                layer_group_id=_as_nonneg_int(it[4], "layer_group_id"),
                payload_bytes=_as_nonneg_int(it[5], "payload_bytes"),
                crc32=_as_nonneg_int(it[6], "crc32"),
                remaining_ttl_ms=_as_nonneg_int(it[7], "remaining_ttl_ms"),
                boot_epoch_id=boot_epoch_id,
            )
        )
    return items


def _decode_recover_reply(raw: RespValue) -> RecoverResult:
    if not isinstance(raw, list) or len(raw) != 2:
        raise ProtocolError(f"Invalid KVRECOVER reply: {raw!r}")
    state = _as_str(raw[0], "state")
    payload = raw[1]
    if state == "active":
        return RecoverResult(state="active", active_handles=_decode_write_handles(payload))
    if state == "committed":
        if not isinstance(payload, list) or len(payload) != 1:
            raise ProtocolError(f"Invalid KVRECOVER committed payload: {payload!r}")
        return RecoverResult(
            state="committed",
            manifest_gen=_as_uint(payload[0], "manifest_gen"),
        )
    if state == "in_progress":
        return RecoverResult(state="in_progress")
    if state == "handed_off":
        return RecoverResult(state="handed_off")
    if state == "expired":
        return RecoverResult(state="expired")
    raise ProtocolError(f"Unknown KVRECOVER state: {state!r}")


def _decode_prefetch_reply(raw: RespValue) -> PrefetchCounts:
    if not isinstance(raw, list) or len(raw) != 5:
        raise ProtocolError(f"Invalid KVPREFETCH reply: {raw!r}")
    return PrefetchCounts(
        queued=_as_nonneg_int(raw[0], "queued"),
        already_ram=_as_nonneg_int(raw[1], "already_ram"),
        deduped=_as_nonneg_int(raw[2], "deduped"),
        missing=_as_nonneg_int(raw[3], "missing"),
        rejected=_as_nonneg_int(raw[4], "rejected"),
    )


_VALID_TIER_STATUSES: frozenset[str] = frozenset({"RAM", "NVME", "PROMOTING", "MISS"})


def _decode_status_reply(raw: RespValue, expected_len: int) -> list[KvTierStatus]:
    if not isinstance(raw, list) or len(raw) != expected_len:
        raise ProtocolError(f"Invalid KVSTATUS reply (expected {expected_len} items): {raw!r}")
    out: list[KvTierStatus] = []
    for idx, item in enumerate(raw):
        st = _as_str(item, f"status[{idx}]")
        if st not in _VALID_TIER_STATUSES:
            raise ProtocolError(f"Unknown KVSTATUS tier state: {st!r}")
        out.append(cast("KvTierStatus", st))
    return out


def _parse_info_kvcache(text: str) -> dict[str, str | int | float]:
    out: dict[str, str | int | float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if val.isascii() and (val.isdigit() or (val.startswith("-") and val[1:].isdigit())):
            out[key] = int(val, 10)
        else:
            try:
                parsed_f = float(val)
            except ValueError:
                out[key] = val
            else:
                out[key] = parsed_f if math.isfinite(parsed_f) else val
    return out
