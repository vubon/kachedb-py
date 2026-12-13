"""
Pipeline batching for KacheDB commands.

Accumulates multiple commands and sends them in a single ``sendall()`` call,
then reads all responses in sequence.  This amortizes the TCP round-trip
overhead and matches the server's native pipelined RESP frame processing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .exceptions import ResponseError
from .pool import ConnectionPool
from .resp import RespValue, encode_commands

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Mapping

    from .connection import Connection
    from .resp import AsyncRespReader


class Pipeline:
    """Synchronous command pipeline.

    Usage::

        pipe = client.pipeline()
        pipe.set("a", "1")
        pipe.set("b", "2")
        pipe.get("a")
        results = pipe.execute()
        # results == [True, True, b"1"]

    Parameters
    ----------
    connection : Connection | ConnectionPool
        A borrowed TCP connection or a pool for per-execution checkout.
    """

    def __init__(self, connection: Connection | ConnectionPool) -> None:
        self._connection = connection
        self._commands: list[list[str | bytes]] = []

    def _queue(self, *args: str | bytes) -> Pipeline:
        """Queue a command for later execution."""
        self._commands.append(list(args))
        return self

    # ── Redis-compatible command methods ───────────────────────────────────

    def ping(self) -> Pipeline:
        """Queue a PING command."""
        return self._queue("PING")

    def get(self, key: str | bytes) -> Pipeline:
        """Queue a GET command."""
        return self._queue("GET", key)

    def set(
        self,
        key: str | bytes,
        value: str | bytes,
        *,
        ex: int | None = None,
        px: int | None = None,
    ) -> Pipeline:
        """Queue a SET command with optional TTL."""
        args: list[str | bytes] = ["SET", key, value]
        if ex is not None:
            args.extend(["EX", str(ex)])
        elif px is not None:
            args.extend(["PX", str(px)])
        self._commands.append(args)
        return self

    def mget(self, *keys: str | bytes) -> Pipeline:
        """Queue an MGET command."""
        return self._queue("MGET", *keys)

    def delete(self, *keys: str | bytes) -> Pipeline:
        """Queue a DEL command."""
        return self._queue("DEL", *keys)

    def exists(self, *keys: str | bytes) -> Pipeline:
        """Queue an EXISTS command."""
        return self._queue("EXISTS", *keys)

    def mset(self, mapping: dict[str | bytes, str | bytes]) -> Pipeline:
        """Queue an MSET command."""
        args: list[str | bytes] = ["MSET"]
        for k, v in mapping.items():
            args.extend([k, v])
        return self._queue(*args)

    def incr(self, key: str | bytes, amount: int = 1) -> Pipeline:
        """Queue an INCR / INCRBY command."""
        if amount == 1:
            return self._queue("INCR", key)
        return self._queue("INCRBY", key, str(amount))

    def incrby(self, key: str | bytes, amount: int) -> Pipeline:
        """Queue an INCRBY command."""
        return self.incr(key, amount)

    def decr(self, key: str | bytes, amount: int = 1) -> Pipeline:
        """Queue a DECR / DECRBY command."""
        if amount == 1:
            return self._queue("DECR", key)
        return self._queue("DECRBY", key, str(amount))

    def decrby(self, key: str | bytes, amount: int) -> Pipeline:
        """Queue a DECRBY command."""
        return self.decr(key, amount)

    def append(self, key: str | bytes, value: str | bytes) -> Pipeline:
        """Queue an APPEND command."""
        return self._queue("APPEND", key, value)

    def strlen(self, key: str | bytes) -> Pipeline:
        """Queue a STRLEN command."""
        return self._queue("STRLEN", key)

    def expire(self, key: str | bytes, seconds: int) -> Pipeline:
        """Queue an EXPIRE command."""
        return self._queue("EXPIRE", key, str(seconds))

    def pexpire(self, key: str | bytes, milliseconds: int) -> Pipeline:
        """Queue a PEXPIRE command."""
        return self._queue("PEXPIRE", key, str(milliseconds))

    def expireat(self, key: str | bytes, timestamp: int) -> Pipeline:
        """Queue an EXPIREAT command."""
        return self._queue("EXPIREAT", key, str(timestamp))

    def pexpireat(self, key: str | bytes, timestamp_ms: int) -> Pipeline:
        """Queue a PEXPIREAT command."""
        return self._queue("PEXPIREAT", key, str(timestamp_ms))

    def ttl(self, key: str | bytes) -> Pipeline:
        """Queue a TTL command."""
        return self._queue("TTL", key)

    def pttl(self, key: str | bytes) -> Pipeline:
        """Queue a PTTL command."""
        return self._queue("PTTL", key)

    def persist(self, key: str | bytes) -> Pipeline:
        """Queue a PERSIST command."""
        return self._queue("PERSIST", key)

    def dbsize(self) -> Pipeline:
        """Queue a DBSIZE command."""
        return self._queue("DBSIZE")

    def type(self, key: str | bytes) -> Pipeline:
        """Queue a TYPE command."""
        return self._queue("TYPE", key)

    def flushdb(self) -> Pipeline:
        """Queue a FLUSHDB command."""
        return self._queue("FLUSHDB")

    def flushall(self) -> Pipeline:
        """Queue a FLUSHALL command."""
        return self._queue("FLUSHALL")

    # ── Redis Hash Commands ───────────────────────────────────────────────

    def hset(
        self,
        key: str | bytes,
        field: str | bytes | None = None,
        value: str | bytes | None = None,
        *,
        mapping: Mapping[str | bytes, str | bytes] | None = None,
    ) -> Pipeline:
        """Queue an HSET command."""
        args: list[str | bytes] = ["HSET", key]
        if mapping is not None:
            for f, v in mapping.items():
                args.extend([f, v])
        elif field is not None and value is not None:
            args.extend([field, value])
        else:
            raise ValueError("hset() requires either field and value, or mapping")
        return self._queue(*args)

    def hget(self, key: str | bytes, field: str | bytes) -> Pipeline:
        """Queue an HGET command."""
        return self._queue("HGET", key, field)

    def hdel(self, key: str | bytes, *fields: str | bytes) -> Pipeline:
        """Queue an HDEL command."""
        if not fields:
            raise ValueError("hdel() requires at least one field")
        return self._queue("HDEL", key, *fields)

    def hexists(self, key: str | bytes, field: str | bytes) -> Pipeline:
        """Queue an HEXISTS command."""
        return self._queue("HEXISTS", key, field)

    def hlen(self, key: str | bytes) -> Pipeline:
        """Queue an HLEN command."""
        return self._queue("HLEN", key)

    def hgetall(self, key: str | bytes) -> Pipeline:
        """Queue an HGETALL command."""
        return self._queue("HGETALL", key)

    # ── Execution ─────────────────────────────────────────────────────────

    def execute(self) -> list[RespValue]:
        """Send all queued commands and collect responses.

        Returns a list of responses in the same order as the queued commands.
        After execution, the pipeline is reset.
        """
        if not self._commands:
            return []

        packed = encode_commands(self._commands)
        count = len(self._commands)
        source = self._connection
        pool = source if isinstance(source, ConnectionPool) else None
        conn = source.get_connection() if isinstance(source, ConnectionPool) else source
        self._commands.clear()
        first_error = None
        results: list[RespValue] = []
        complete = False
        try:
            conn.send_packed(packed)
            for _ in range(count):
                try:
                    results.append(conn.read_response())
                except ResponseError as exc:
                    if first_error is None:
                        first_error = exc
            complete = True
        finally:
            if not complete:
                conn.disconnect()
            if pool is not None:
                pool.release_connection(conn)
        if first_error is not None:
            raise first_error
        return results

    def __len__(self) -> int:
        return len(self._commands)

    def __enter__(self) -> Pipeline:
        return self

    def __exit__(self, *args: Any) -> None:
        self._commands.clear()


class AsyncPipeline:
    """Async command pipeline.

    Usage::

        async with client.pipeline() as pipe:
            pipe.set("a", "1")
            pipe.set("b", "2")
            pipe.get("a")
            results = await pipe.execute()

    Parameters
    ----------
    writer : asyncio.StreamWriter
        The async stream writer.
    resp_reader : AsyncRespReader
        The async RESP response reader.
    """

    def __init__(
        self,
        writer: asyncio.StreamWriter,
        resp_reader: AsyncRespReader,
    ) -> None:
        self._writer = writer
        self._resp_reader = resp_reader
        self._commands: list[list[str | bytes]] = []

    def _queue(self, *args: str | bytes) -> AsyncPipeline:
        self._commands.append(list(args))
        return self

    def ping(self) -> AsyncPipeline:
        """Queue a PING command."""
        return self._queue("PING")

    def get(self, key: str | bytes) -> AsyncPipeline:
        """Queue a GET command."""
        return self._queue("GET", key)

    def set(
        self,
        key: str | bytes,
        value: str | bytes,
        *,
        ex: int | None = None,
        px: int | None = None,
    ) -> AsyncPipeline:
        """Queue a SET command with optional TTL."""
        args: list[str | bytes] = ["SET", key, value]
        if ex is not None:
            args.extend(["EX", str(ex)])
        elif px is not None:
            args.extend(["PX", str(px)])
        self._commands.append(args)
        return self

    def mget(self, *keys: str | bytes) -> AsyncPipeline:
        """Queue an MGET command."""
        return self._queue("MGET", *keys)

    def delete(self, *keys: str | bytes) -> AsyncPipeline:
        """Queue a DEL command."""
        return self._queue("DEL", *keys)

    def exists(self, *keys: str | bytes) -> AsyncPipeline:
        """Queue an EXISTS command."""
        return self._queue("EXISTS", *keys)

    def mset(self, mapping: dict[str | bytes, str | bytes]) -> AsyncPipeline:
        """Queue an MSET command."""
        args: list[str | bytes] = ["MSET"]
        for k, v in mapping.items():
            args.extend([k, v])
        return self._queue(*args)

    def incr(self, key: str | bytes, amount: int = 1) -> AsyncPipeline:
        """Queue an INCR / INCRBY command."""
        if amount == 1:
            return self._queue("INCR", key)
        return self._queue("INCRBY", key, str(amount))

    def incrby(self, key: str | bytes, amount: int) -> AsyncPipeline:
        """Queue an INCRBY command."""
        return self.incr(key, amount)

    def decr(self, key: str | bytes, amount: int = 1) -> AsyncPipeline:
        """Queue a DECR / DECRBY command."""
        if amount == 1:
            return self._queue("DECR", key)
        return self._queue("DECRBY", key, str(amount))

    def decrby(self, key: str | bytes, amount: int) -> AsyncPipeline:
        """Queue a DECRBY command."""
        return self.decr(key, amount)

    def append(self, key: str | bytes, value: str | bytes) -> AsyncPipeline:
        """Queue an APPEND command."""
        return self._queue("APPEND", key, value)

    def strlen(self, key: str | bytes) -> AsyncPipeline:
        """Queue a STRLEN command."""
        return self._queue("STRLEN", key)

    def expire(self, key: str | bytes, seconds: int) -> AsyncPipeline:
        """Queue an EXPIRE command."""
        return self._queue("EXPIRE", key, str(seconds))

    def pexpire(self, key: str | bytes, milliseconds: int) -> AsyncPipeline:
        """Queue a PEXPIRE command."""
        return self._queue("PEXPIRE", key, str(milliseconds))

    def expireat(self, key: str | bytes, timestamp: int) -> AsyncPipeline:
        """Queue an EXPIREAT command."""
        return self._queue("EXPIREAT", key, str(timestamp))

    def pexpireat(self, key: str | bytes, timestamp_ms: int) -> AsyncPipeline:
        """Queue a PEXPIREAT command."""
        return self._queue("PEXPIREAT", key, str(timestamp_ms))

    def ttl(self, key: str | bytes) -> AsyncPipeline:
        """Queue a TTL command."""
        return self._queue("TTL", key)

    def pttl(self, key: str | bytes) -> AsyncPipeline:
        """Queue a PTTL command."""
        return self._queue("PTTL", key)

    def persist(self, key: str | bytes) -> AsyncPipeline:
        """Queue a PERSIST command."""
        return self._queue("PERSIST", key)

    def dbsize(self) -> AsyncPipeline:
        """Queue a DBSIZE command."""
        return self._queue("DBSIZE")

    def type(self, key: str | bytes) -> AsyncPipeline:
        """Queue a TYPE command."""
        return self._queue("TYPE", key)

    def flushdb(self) -> AsyncPipeline:
        """Queue a FLUSHDB command."""
        return self._queue("FLUSHDB")

    def flushall(self) -> AsyncPipeline:
        """Queue a FLUSHALL command."""
        return self._queue("FLUSHALL")

    # ── Redis Hash Commands ───────────────────────────────────────────────

    def hset(
        self,
        key: str | bytes,
        field: str | bytes | None = None,
        value: str | bytes | None = None,
        *,
        mapping: Mapping[str | bytes, str | bytes] | None = None,
    ) -> AsyncPipeline:
        """Queue an HSET command."""
        args: list[str | bytes] = ["HSET", key]
        if mapping is not None:
            for f, v in mapping.items():
                args.extend([f, v])
        elif field is not None and value is not None:
            args.extend([field, value])
        else:
            raise ValueError("hset() requires either field and value, or mapping")
        return self._queue(*args)

    def hget(self, key: str | bytes, field: str | bytes) -> AsyncPipeline:
        """Queue an HGET command."""
        return self._queue("HGET", key, field)

    def hdel(self, key: str | bytes, *fields: str | bytes) -> AsyncPipeline:
        """Queue an HDEL command."""
        if not fields:
            raise ValueError("hdel() requires at least one field")
        return self._queue("HDEL", key, *fields)

    def hexists(self, key: str | bytes, field: str | bytes) -> AsyncPipeline:
        """Queue an HEXISTS command."""
        return self._queue("HEXISTS", key, field)

    def hlen(self, key: str | bytes) -> AsyncPipeline:
        """Queue an HLEN command."""
        return self._queue("HLEN", key)

    def hgetall(self, key: str | bytes) -> AsyncPipeline:
        """Queue an HGETALL command."""
        return self._queue("HGETALL", key)

    async def execute(self) -> list[RespValue]:
        """Send all queued commands and collect responses."""
        if not self._commands:
            return []

        packed = encode_commands(self._commands)
        count = len(self._commands)
        self._commands.clear()

        first_error = None
        results: list[RespValue] = []
        complete = False
        try:
            self._writer.write(packed)
            await self._writer.drain()
            for _ in range(count):
                try:
                    results.append(await self._resp_reader.read_response())
                except ResponseError as exc:
                    if first_error is None:
                        first_error = exc
            complete = True
        finally:
            if not complete:
                self._writer.close()
        if first_error is not None:
            raise first_error
        return results

    def __len__(self) -> int:
        return len(self._commands)

    async def __aenter__(self) -> AsyncPipeline:
        return self

    async def __aexit__(self, *args: Any) -> None:
        self._commands.clear()
