"""KacheDB-specific exception hierarchy."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kachedb.kv.admin import KvNamespaceInfo


class KacheDBError(Exception):
    """Base exception for all KacheDB client errors."""


class ConnectionError(KacheDBError):
    """Raised when the client cannot connect or loses connection to the server."""


class TimeoutError(KacheDBError):
    """Raised when a socket operation times out."""


class ResponseError(KacheDBError):
    """Raised when the server returns a RESP error response (`-ERR ...`)."""


class ProtocolError(KacheDBError):
    """Raised when the RESP wire protocol stream is malformed or unexpected."""


class PoolExhaustedError(KacheDBError):
    """Raised when all connections in the pool are in use and none can be acquired."""


class UnsupportedByServer(KacheDBError):  # noqa: N818
    """The target daemon does not advertise the requested capability."""


class KvNamespaceConflictError(ResponseError):
    """The inspected boot token or namespace generation has changed."""

    def __init__(self, message: str, *, current: KvNamespaceInfo | None = None) -> None:
        super().__init__(message)
        self.current = current


class KvNamespaceChangedError(ResponseError):
    """The write leases belong to a retired namespace generation."""


class KvNamespaceOutcomeUnknownError(ConnectionError):
    """The daemon may have applied invalidation before the reply was lost."""

    def __init__(self, request_id: str) -> None:
        super().__init__(
            f"Namespace invalidation outcome is unknown for request {request_id}. "
            "Retry only with the same inspected boot token, generation, and request ID."
        )
        self.request_id = request_id
