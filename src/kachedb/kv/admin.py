"""Local operator commands for the KV-cache namespace control plane."""

from __future__ import annotations

import re
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kachedb.exceptions import ConnectionError as KacheConnectionError
from kachedb.exceptions import (
    KacheDBError,
    KvNamespaceConflictError,
    KvNamespaceOutcomeUnknownError,
    ProtocolError,
    ResponseError,
    UnsupportedByServer,
)
from kachedb.exceptions import TimeoutError as KacheTimeoutError
from kachedb.kv.keys import validate_namespace
from kachedb.kv.transport import (
    DEFAULT_CONNECT_TIMEOUT_MS,
    DEFAULT_RPC_TIMEOUT_MS,
    UnixConnectionPool,
    validate_session_id,
)
from kachedb.resp import encode_command

if TYPE_CHECKING:
    from pathlib import Path
    from types import TracebackType

    from kachedb.kv.transport import _UnixConn
    from kachedb.resp import RespValue

_BOOT_TOKEN = re.compile(r"([0-9]{1,20})\.[0-9a-f]{32}")
_U64_MAX = (1 << 64) - 1


@dataclass(frozen=True, slots=True)
class KvNamespaceInfo:
    boot_epoch_id: int
    boot_token: str
    generation: int
    manifest_count: int
    logical_payload_bytes: int


@dataclass(frozen=True, slots=True)
class KvNamespaceInvalidation:
    boot_epoch_id: int
    previous_generation: int
    new_generation: int
    request_id: str


def _boot_epoch(token: str) -> int | None:
    match = _BOOT_TOKEN.fullmatch(token)
    if match is None:
        return None
    epoch = int(match[1])
    return epoch if epoch <= _U64_MAX else None


def _require_capability(conn: _UnixConn) -> None:
    try:
        raw = conn.request(encode_command(["KVSTATS"]))
    except ResponseError as exc:
        if str(exc).startswith("ERR unknown command "):
            raise UnsupportedByServer(
                "Server does not advertise KV namespace invalidation"
            ) from exc
        raise
    if not isinstance(raw, bytes):
        raise ProtocolError("Expected KVSTATS bulk string")
    if b"kv_namespace_invalidation:1" not in raw.splitlines():
        raise UnsupportedByServer("Server does not advertise KV namespace invalidation")


def _bulk_fields(raw: RespValue, length: int) -> list[bytes]:
    if not isinstance(raw, list) or len(raw) != length:
        raise ProtocolError(f"Expected {length} fields in the KV namespace reply")
    fields = []
    for value in raw:
        if not isinstance(value, bytes):
            raise ProtocolError("Expected a bulk string in the KV namespace reply")
        fields.append(value)
    return fields


def _unsigned(field: bytes) -> int:
    if len(field) <= 20 and field.isdigit() and (value := int(field)) <= _U64_MAX:
        return value
    raise ProtocolError("Invalid unsigned integer in the KV namespace reply")


class KvAdminClient:
    """Administer the local daemon over an explicit Unix socket path."""

    def __init__(
        self,
        socket_path: str | Path,
        *,
        connect_timeout_ms: int = DEFAULT_CONNECT_TIMEOUT_MS,
        rpc_timeout_ms: int = DEFAULT_RPC_TIMEOUT_MS,
    ) -> None:
        self._pool = UnixConnectionPool(
            socket_path,
            max_connections=1,
            connect_timeout_ms=connect_timeout_ms,
            rpc_timeout_ms=rpc_timeout_ms,
        )

    def __enter__(self) -> KvAdminClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._pool.close()

    def namespace_info(self, namespace: str) -> KvNamespaceInfo:
        validate_namespace(namespace)
        raw = self._pool.execute(
            ["KVADMIN", "NAMESPACE", "INFO", namespace],
            fresh=True,
            prepare=_require_capability,
        )
        epoch, token, generation, count, size = _bulk_fields(raw, 5)
        boot_epoch_id = _unsigned(epoch)
        boot_token = token.decode("ascii", errors="replace")
        current_generation = _unsigned(generation)
        if _boot_epoch(boot_token) != boot_epoch_id or current_generation == 0:
            raise ProtocolError("Malformed namespace boot token or generation")
        return KvNamespaceInfo(
            boot_epoch_id, boot_token, current_generation, _unsigned(count), _unsigned(size)
        )

    def invalidate_namespace(
        self,
        namespace: str,
        *,
        expected_boot_token: str,
        expected_generation: int,
        request_id: str | None = None,
    ) -> KvNamespaceInvalidation:
        """Invalidate exactly the inspected pair. Reuse the pair and ID after an uncertain reply."""
        validate_namespace(namespace)
        expected_epoch = _boot_epoch(expected_boot_token)
        if expected_epoch is None:
            raise ValueError("Invalid expected boot token")
        if type(expected_generation) is not int or not 1 <= expected_generation <= _U64_MAX:
            raise ValueError("Expected generation must be a positive unsigned 64-bit integer")
        if request_id is None:
            request_id = uuid.uuid4().hex
        validate_session_id(request_id)

        prepared = False

        def prepare(conn: _UnixConn) -> None:
            nonlocal prepared
            _require_capability(conn)
            prepared = True

        try:
            raw = self._pool.execute(
                [
                    "KVADMIN",
                    "NAMESPACE",
                    "INVALIDATE",
                    namespace,
                    expected_boot_token,
                    str(expected_generation),
                    request_id,
                ],
                fresh=True,
                prepare=prepare,
            )
            epoch, previous, new, echoed_id = _bulk_fields(raw, 4)
            reply = KvNamespaceInvalidation(
                _unsigned(epoch), _unsigned(previous), _unsigned(new), request_id
            )
            if (
                echoed_id != request_id.encode("ascii")
                or reply.boot_epoch_id != expected_epoch
                or reply.previous_generation != expected_generation
                or reply.new_generation != expected_generation + 1
            ):
                raise ProtocolError("Invalid namespace invalidation receipt")
            return reply
        except ResponseError as exc:
            if str(exc) == "ERR kv_namespace_conflict":
                current = None
                with suppress(KacheDBError):
                    current = self.namespace_info(namespace)
                raise KvNamespaceConflictError(str(exc), current=current) from exc
            raise
        except (KacheConnectionError, KacheTimeoutError, ProtocolError) as exc:
            if prepared:
                raise KvNamespaceOutcomeUnknownError(request_id) from exc
            raise
