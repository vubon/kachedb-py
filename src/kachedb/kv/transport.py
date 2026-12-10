"""
Bounded ``AF_UNIX`` RESP2/RESP3 transport pool and macOS worker liveness lockfile
management for ``kachedb.kv`` (`C-03`, `C-05`, `BR1.3`).
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import re
import socket
import stat
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from kachedb.exceptions import ConnectionError as KacheConnectionError
from kachedb.exceptions import PoolExhaustedError, ProtocolError, ResponseError
from kachedb.exceptions import TimeoutError as KacheTimeoutError
from kachedb.resp import RespReader, RespValue, encode_command

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

DEFAULT_CONNECT_TIMEOUT_MS: int = 1000
DEFAULT_RPC_TIMEOUT_MS: int = 2000
DEFAULT_MAX_CONNECTIONS: int = 8

_SESSION_ID_RE = re.compile(r"\A[A-Za-z0-9_.-]{1,128}\Z")

# Process-lifetime FD map retaining macOS worker liveness lockfiles keyed by
# (pid, sock_dir, session_id). Kernel automatically releases flock when this
# process exits or receives SIGKILL.
_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_WORKER_LOCKS: dict[tuple[int, Path, str], _WorkerLock] = {}
_RETIRED_WORKER_LOCKS: list[int] = []


@dataclass(slots=True)
class _WorkerLock:
    fd: int
    path: str
    registrations: int = 0
    retained: bool = False


@dataclass(slots=True)
class _Registration:
    may_have_registered: bool = True


class _UnixConnectError(KacheConnectionError):
    """Internal subclass distinguishing initial ``AF_UNIX`` ``connect()`` failures."""


def validate_session_id(session_id: str) -> None:
    """Validate that ``session_id`` is path-safe (`^[A-Za-z0-9_.-]{1,128}$`, not `.`/`..`)."""
    if (
        not isinstance(session_id, str)
        or session_id in (".", "..")
        or _SESSION_ID_RE.fullmatch(session_id) is None
    ):
        raise ValueError(
            f"Invalid session_id {session_id!r}: must match ^[A-Za-z0-9_.-]{{1,128}}$ "
            "and must not be '.' or '..'"
        )


def _clear_worker_locks_after_fork() -> None:
    """Close inherited macOS worker lock FDs in forked children so BSD flock does not leak."""
    global _PROCESS_LOCKS_GUARD
    _PROCESS_LOCKS_GUARD = threading.Lock()
    inherited = [entry.fd for entry in _PROCESS_WORKER_LOCKS.values()] + _RETIRED_WORKER_LOCKS
    _PROCESS_WORKER_LOCKS.clear()
    _RETIRED_WORKER_LOCKS.clear()
    for fd in inherited:
        with contextlib.suppress(OSError):
            os.close(fd)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_clear_worker_locks_after_fork)


def _open_worker_lock(socket_path: Path, session_id: str) -> _WorkerLock | None:
    """Look up or open a lock while holding the process lock registry mutex."""
    key = (os.getpid(), socket_path.parent, session_id)
    existing = _PROCESS_WORKER_LOCKS.get(key)
    if existing is not None:
        if _is_current_worker_lock(existing):
            return existing
        _PROCESS_WORKER_LOCKS.pop(key)
        # A previous server may still monitor this inode and have live slot holds.
        _RETIRED_WORKER_LOCKS.append(existing.fd)

    if not socket_path.exists():
        return None

    euid = os.geteuid()
    lock_path = str(socket_path.parent / f"wkr_{euid}_{key[0]}_{session_id}.lock")
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | os.O_CLOEXEC
    fd = os.open(lock_path, flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"Worker lockfile '{lock_path}' is not a regular file")
        if st.st_uid != euid:
            raise PermissionError(
                f"Worker lockfile '{lock_path}' UID {st.st_uid} != client EUID {euid}"
            )
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    entry = _WorkerLock(fd, lock_path)
    _PROCESS_WORKER_LOCKS[key] = entry
    return entry


def _is_current_worker_lock(entry: _WorkerLock) -> bool:
    with contextlib.suppress(OSError):
        return os.path.samestat(os.lstat(entry.path), os.fstat(entry.fd))
    return False


def _unlink_worker_lock(entry: _WorkerLock) -> None:
    with contextlib.suppress(OSError):
        if _is_current_worker_lock(entry):
            os.unlink(entry.path)
    with contextlib.suppress(OSError):
        os.close(entry.fd)


def ensure_macos_worker_lock(socket_path: str | Path, session_id: str) -> str | None:
    """Acquire or refresh the process-lifetime liveness lock for an established session."""
    validate_session_id(session_id)
    if sys.platform != "darwin":
        return None
    with _PROCESS_LOCKS_GUARD:
        entry = _open_worker_lock(Path(socket_path).absolute(), session_id)
        if entry is None:
            return None
        entry.retained = True
        return entry.path


@contextlib.contextmanager
def macos_worker_registration(socket_path: str | Path, session_id: str) -> Iterator[_Registration]:
    """Discard provisional locks after a definite registration failure."""
    validate_session_id(session_id)
    registration = _Registration()
    if sys.platform != "darwin":
        yield registration
        return

    path = Path(socket_path).absolute()
    key = (os.getpid(), path.parent, session_id)
    with _PROCESS_LOCKS_GUARD:
        entry = _open_worker_lock(path, session_id)
        if entry is not None:
            entry.registrations += 1

    try:
        yield registration
    except (
        ResponseError,
        _UnixConnectError,
        PoolExhaustedError,
        FileNotFoundError,
        ConnectionRefusedError,
    ):
        registration.may_have_registered = False
        raise
    finally:
        if entry is not None:
            with _PROCESS_LOCKS_GUARD:
                entry.registrations -= 1
                entry.retained |= registration.may_have_registered
                if (
                    _PROCESS_WORKER_LOCKS.get(key) is entry
                    and not entry.registrations
                    and not entry.retained
                ):
                    _PROCESS_WORKER_LOCKS.pop(key)
                    _unlink_worker_lock(entry)


def release_macos_worker_lock(socket_path: str | Path, session_id: str) -> None:
    """Release the worker lock after all access to that session's slots has quiesced."""
    if sys.platform != "darwin":
        return
    key = (os.getpid(), Path(socket_path).absolute().parent, session_id)
    with _PROCESS_LOCKS_GUARD:
        entry = _PROCESS_WORKER_LOCKS.get(key)
        if entry is not None and not entry.registrations:
            _PROCESS_WORKER_LOCKS.pop(key)
            _unlink_worker_lock(entry)


def forget_retired_macos_worker_lock(socket_path: str | Path, session_id: str) -> None:
    """Close the lock FD the server unlinked after confirming session retirement."""
    if sys.platform != "darwin":
        return
    key = (os.getpid(), Path(socket_path).absolute().parent, session_id)
    with _PROCESS_LOCKS_GUARD:
        entry = _PROCESS_WORKER_LOCKS.get(key)
        # A new session that opened a replacement lock keeps its FD.
        if entry is not None and not entry.registrations and os.fstat(entry.fd).st_nlink == 0:
            _PROCESS_WORKER_LOCKS.pop(key)
            os.close(entry.fd)


def _is_stale_idle_error(exc: BaseException) -> bool:
    if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
        return True
    if isinstance(exc, OSError) and exc.errno in (errno.EPIPE, errno.ECONNRESET):
        return True
    return isinstance(exc, ProtocolError) and "Connection closed while reading RESP" in str(exc)


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("KV Unix RPC deadline expired")
    return remaining


class _UnixConn:
    __slots__ = ("deadline", "reader", "session_epoch", "sock")

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.reader = RespReader(self)
        self.session_epoch: tuple[str, int] | None = None
        self.deadline: float | None = None

    def request(self, payload: bytes) -> RespValue:
        if self.deadline is not None:
            self.sock.settimeout(_remaining(self.deadline))
        self.sock.sendall(payload)
        return self.reader.read_response()

    def recv(self, size: int, /) -> bytes:
        if self.deadline is not None:
            self.sock.settimeout(_remaining(self.deadline))
        return self.sock.recv(size)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.close()


class UnixConnectionPool:
    """Thread-safe bounded pool of ``AF_UNIX`` RESP connections (`max_connections = 8`)."""

    def __init__(
        self,
        socket_path: str | Path,
        *,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        connect_timeout_ms: int = DEFAULT_CONNECT_TIMEOUT_MS,
        rpc_timeout_ms: int = DEFAULT_RPC_TIMEOUT_MS,
    ) -> None:
        if max_connections < 1:
            raise ValueError("max_connections must be >= 1")
        self._socket_path = str(socket_path)
        self._owner_pid = os.getpid()
        self._max_connections = max_connections
        self._connect_timeout_s = max(connect_timeout_ms, 10) / 1000.0
        self._rpc_timeout_s = max(rpc_timeout_ms, 10) / 1000.0
        self._lock = threading.Lock()
        self._idle: list[_UnixConn] = []
        self._in_use = 0
        self._closed = False

    @property
    def socket_path(self) -> str:
        return self._socket_path

    def _open_conn(self, deadline: float | None = None) -> _UnixConn:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            timeout = self._connect_timeout_s
            if deadline is not None:
                timeout = min(timeout, _remaining(deadline))
            sock.settimeout(timeout)
            sock.connect(self._socket_path)
            sock.settimeout(self._rpc_timeout_s)
            return _UnixConn(sock)
        except TimeoutError as exc:
            sock.close()
            raise KacheTimeoutError(
                f"Timed out connecting to KV Unix socket {self._socket_path}"
            ) from exc
        except OSError as exc:
            sock.close()
            raise _UnixConnectError(
                f"Failed to connect to KV Unix socket {self._socket_path}: {exc}"
            ) from exc

    def _acquire(
        self, *, fresh: bool = False, deadline: float | None = None
    ) -> tuple[_UnixConn, bool]:
        self.check_process()
        with self._lock:
            if self._closed:
                raise KacheConnectionError("UnixConnectionPool is closed")
            if not fresh and self._idle:
                conn = self._idle.pop()
                self._in_use += 1
                return conn, True
            if self._in_use >= self._max_connections:
                raise PoolExhaustedError(
                    f"UnixConnectionPool exhausted (max_connections={self._max_connections})"
                )
            if self._in_use + len(self._idle) >= self._max_connections:
                self._idle.pop().close()
            self._in_use += 1

        try:
            conn = self._open_conn() if deadline is None else self._open_conn(deadline)
            return conn, False
        except Exception:
            with self._lock:
                self._in_use = max(0, self._in_use - 1)
            raise

    def _release(self, conn: _UnixConn, *, healthy: bool) -> None:
        with self._lock:
            if healthy and not self._closed:
                self._idle.append(conn)
            else:
                conn.close()
            self._in_use -= 1

    def execute(
        self,
        args: Sequence[str | bytes],
        *,
        fresh: bool = False,
        prepare: Callable[[_UnixConn], None] | None = None,
        timeout_ms: int | float | None = None,
        deadline: float | None = None,
    ) -> RespValue:
        """Send one RESP command over a pooled ``AF_UNIX`` socket and decode the reply.

        A stale idle socket is retried only when the caller supplies a connection
        preparation step that can verify the session before sending the command.
        """
        payload = encode_command(list(args))
        use_fresh = fresh
        retried = False
        eff_timeout_s = (
            self._rpc_timeout_s if timeout_ms is None else max(0.001, float(timeout_ms) / 1000.0)
        )
        while True:
            conn, from_idle = self._acquire(fresh=use_fresh, deadline=deadline)
            healthy = False
            prepared = prepare is None
            try:
                conn.sock.settimeout(eff_timeout_s)
                if deadline is not None:
                    conn.deadline = min(deadline, time.monotonic() + eff_timeout_s)
                if prepare is not None:
                    prepare(conn)
                    prepared = True
                reply = conn.request(payload)
                healthy = True
                return reply
            except ResponseError:
                # Protocol-level server error leaves the RESP stream completely aligned & reusable.
                healthy = prepared
                raise
            except TimeoutError as exc:
                raise KacheTimeoutError(
                    f"KV Unix RPC timed out after {eff_timeout_s:.3f}s"
                ) from exc
            except ProtocolError as exc:
                if "Connection closed while reading RESP" in str(exc):
                    if prepare is not None and from_idle and not retried:
                        use_fresh = True
                        retried = True
                        continue
                    raise KacheConnectionError(
                        f"KV Unix socket closed while reading reply: {exc}"
                    ) from exc
                raise
            except OSError as exc:
                if prepare is not None and from_idle and not retried and _is_stale_idle_error(exc):
                    use_fresh = True
                    retried = True
                    continue
                raise KacheConnectionError(f"KV Unix socket I/O error: {exc}") from exc
            finally:
                conn.deadline = None
                self._release(conn, healthy=healthy)

    def check_process(self) -> None:
        if os.getpid() != self._owner_pid:
            raise KacheConnectionError(
                "KV connection pool belongs to another process. Create a new client after fork."
            )

    def reset_idle(self) -> None:
        """Close all idle sockets (used on reconnect/epoch rollover)."""
        self.check_process()
        with self._lock:
            for conn in self._idle:
                conn.close()
            self._idle.clear()

    def close(self) -> None:
        """Close the pool and all idle connections."""
        self.check_process()
        with self._lock:
            self._closed = True
            for conn in self._idle:
                conn.close()
            self._idle.clear()
