"""
Async KacheDB client using ``asyncio``.

Provides the same high-level API as :class:`~kachedb.client.KacheClient`
but uses non-blocking ``asyncio`` streams for use in async ML inference
pipelines (vLLM, SGLang, etc.).

Usage::

    import asyncio
    from kachedb import AsyncKacheClient

    async def main():
        async with AsyncKacheClient() as client:
            await client.set("user:1", "alice", ex=3600)
            print(await client.get("user:1"))

    asyncio.run(main())
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from .client import VectorMatch
from .exceptions import ConnectionError
from .pipeline import AsyncPipeline
from .pool import AsyncConnectionPool
from .resp import AsyncRespReader, RespValue, encode_command
from .tags import tags_to_bitmask

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Iterable, Mapping


class AsyncKacheClient:
    """High-level async KacheDB client.

    Parameters
    ----------
    host : str
        Server hostname or IP address.
    port : int
        Server TCP port.
    decode_responses : bool
        If ``True``, decode byte responses to UTF-8 strings.
    max_connections : int
        Maximum async connection pool size.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 6379,
        *,
        decode_responses: bool = False,
        max_connections: int = 10,
        password: str | None = None,
        ssl: bool = False,
        ssl_keyfile: str | None = None,
        ssl_certfile: str | None = None,
        ssl_ca_certs: str | None = None,
        ssl_check_hostname: bool = True,
    ) -> None:
        self.host = host
        self.port = port
        self.decode_responses = decode_responses
        self.password = password
        self.ssl = ssl
        self._pool = AsyncConnectionPool(
            host=host,
            port=port,
            max_connections=max_connections,
            decode_responses=decode_responses,
            password=password,
            ssl=ssl,
            ssl_keyfile=ssl_keyfile,
            ssl_certfile=ssl_certfile,
            ssl_ca_certs=ssl_ca_certs,
            ssl_check_hostname=ssl_check_hostname,
        )
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._resp_reader: AsyncRespReader | None = None

    async def connect(self) -> AsyncKacheClient:
        """Establish a dedicated async connection."""
        self._reader, self._writer, self._resp_reader = await self._pool.get_connection()
        return self

    async def close(self) -> None:
        """Release the connection back to the pool."""
        if self._writer is not None and self._reader is not None and self._resp_reader is not None:
            await self._pool.release_connection(self._reader, self._writer, self._resp_reader)
            self._reader = None
            self._writer = None
            self._resp_reader = None

    async def disconnect_all(self) -> None:
        """Close all pooled connections."""
        await self._pool.disconnect_all()

    async def __aenter__(self) -> AsyncKacheClient:
        return await self.connect()

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    # ── Internal Helpers ──────────────────────────────────────────────────

    async def _execute(self, *args: str | bytes) -> RespValue:
        """Execute a single command and return the response."""
        if self._writer is None or self._writer.is_closing() or self._resp_reader is None:
            raise ConnectionError("Not connected to KacheDB")

        data = encode_command(list(args))
        self._writer.write(data)
        await self._writer.drain()

        response = await self._resp_reader.read_response()

        if self.decode_responses and isinstance(response, bytes):
            return response.decode("utf-8")

        return response

    # ── Redis-Compatible Commands ─────────────────────────────────────────

    async def ping(self, message: str | None = None) -> str:
        """Send ``PING`` and return ``PONG`` or the echoed message."""
        args: list[str | bytes] = ["PING"]
        if message is not None:
            args.append(message)
        result = await self._execute(*args)
        return str(result) if result is not None else "PONG"

    async def get(self, key: str | bytes) -> bytes | str | None:
        """Retrieve the value for *key*."""
        return await self._execute("GET", key)  # type: ignore[return-value]

    async def set(
        self,
        key: str | bytes,
        value: str | bytes,
        *,
        ex: int | None = None,
        px: int | None = None,
    ) -> bool:
        """Store *value* under *key* with an optional TTL."""
        args: list[str | bytes] = ["SET", key, value]
        if ex is not None:
            args.extend(["EX", str(ex)])
        elif px is not None:
            args.extend(["PX", str(px)])
        result = await self._execute(*args)
        return result == "OK"

    async def mget(self, *keys: str | bytes) -> list[bytes | str | None]:
        """Batch-retrieve values for multiple keys."""
        if not keys:
            return []
        result = await self._execute("MGET", *keys)
        return result if isinstance(result, list) else []  # type: ignore[return-value]

    async def delete(self, *keys: str | bytes) -> int:
        """Delete one or more keys."""
        if not keys:
            return 0
        result = await self._execute("DEL", *keys)
        return int(result) if isinstance(result, int) else 0

    async def exists(self, *keys: str | bytes) -> int:
        """Check existence of one or more keys."""
        if not keys:
            return 0
        result = await self._execute("EXISTS", *keys)
        return int(result) if isinstance(result, int) else 0

    async def mset(self, mapping: dict[str | bytes, str | bytes]) -> bool:
        """Set multiple keys to their respective values atomically."""
        if not mapping:
            return True
        args: list[str | bytes] = ["MSET"]
        for k, v in mapping.items():
            args.extend([k, v])
        result = await self._execute(*args)
        return result == "OK"

    async def incr(self, key: str | bytes, amount: int = 1) -> int:
        """Increment the integer value of *key* by *amount* (default 1)."""
        if amount == 1:
            result = await self._execute("INCR", key)
        else:
            result = await self._execute("INCRBY", key, str(amount))
        return int(result) if isinstance(result, int) else 0

    async def incrby(self, key: str | bytes, amount: int) -> int:
        """Increment the integer value of *key* by *amount*."""
        return await self.incr(key, amount)

    async def decr(self, key: str | bytes, amount: int = 1) -> int:
        """Decrement the integer value of *key* by *amount* (default 1)."""
        if amount == 1:
            result = await self._execute("DECR", key)
        else:
            result = await self._execute("DECRBY", key, str(amount))
        return int(result) if isinstance(result, int) else 0

    async def decrby(self, key: str | bytes, amount: int) -> int:
        """Decrement the integer value of *key* by *amount*."""
        return await self.decr(key, amount)

    async def append(self, key: str | bytes, value: str | bytes) -> int:
        """Append *value* to *key*. Returns the new byte length of the value."""
        result = await self._execute("APPEND", key, value)
        return int(result) if isinstance(result, int) else 0

    async def strlen(self, key: str | bytes) -> int:
        """Return the byte length of the value stored at *key*."""
        result = await self._execute("STRLEN", key)
        return int(result) if isinstance(result, int) else 0

    async def expire(self, key: str | bytes, seconds: int) -> bool:
        """Set a timeout on *key* in seconds."""
        result = await self._execute("EXPIRE", key, str(seconds))
        return result == 1

    async def pexpire(self, key: str | bytes, milliseconds: int) -> bool:
        """Set a timeout on *key* in milliseconds."""
        result = await self._execute("PEXPIRE", key, str(milliseconds))
        return result == 1

    async def expireat(self, key: str | bytes, timestamp: int) -> bool:
        """Set an expiration deadline on *key* as a Unix timestamp (seconds)."""
        result = await self._execute("EXPIREAT", key, str(timestamp))
        return result == 1

    async def pexpireat(self, key: str | bytes, timestamp_ms: int) -> bool:
        """Set an expiration deadline on *key* as a Unix timestamp (milliseconds)."""
        result = await self._execute("PEXPIREAT", key, str(timestamp_ms))
        return result == 1

    async def ttl(self, key: str | bytes) -> int:
        """Return remaining time-to-live in seconds (-1 if no TTL, -2 if missing)."""
        result = await self._execute("TTL", key)
        return int(result) if isinstance(result, int) else -2

    async def pttl(self, key: str | bytes) -> int:
        """Return remaining time-to-live in milliseconds (-1 if no TTL, -2 if missing)."""
        result = await self._execute("PTTL", key)
        return int(result) if isinstance(result, int) else -2

    async def persist(self, key: str | bytes) -> bool:
        """Remove the existing timeout on *key*, persisting it indefinitely."""
        result = await self._execute("PERSIST", key)
        return result == 1

    async def info(self, section: str | None = None) -> str:
        """Return server information and runtime statistics."""
        args: list[str | bytes] = ["INFO"]
        if section is not None:
            args.append(section)
        result = await self._execute(*args)
        if isinstance(result, bytes):
            return result.decode("utf-8", errors="replace")
        return str(result) if result is not None else ""

    async def dbsize(self) -> int:
        """Return the total number of keys stored in the database."""
        result = await self._execute("DBSIZE")
        return int(result) if isinstance(result, int) else 0

    async def type(self, key: str | bytes) -> str:
        """Return the string representation of the type of the value stored at *key*."""
        result = await self._execute("TYPE", key)
        if isinstance(result, bytes):
            return result.decode("utf-8", errors="replace")
        return str(result) if result is not None else "none"

    async def flushdb(self) -> bool:
        """Delete all keys in the current database."""
        result = await self._execute("FLUSHDB")
        return result in ("OK", b"OK", True)

    async def flushall(self) -> bool:
        """Delete all keys in all databases."""
        result = await self._execute("FLUSHALL")
        return result in ("OK", b"OK", True)

    # ── Redis Hash Commands ───────────────────────────────────────────────

    async def hset(
        self,
        key: str | bytes,
        field: str | bytes | None = None,
        value: str | bytes | None = None,
        *,
        mapping: Mapping[str | bytes, str | bytes] | None = None,
    ) -> int:
        """Set field(s) in a hash stored at *key*.

        Supports single field-value pairs or a bulk dictionary mapping.

        Parameters
        ----------
        key : str | bytes
            The hash key.
        field : str | bytes | None
            Field name (when setting a single field).
        value : str | bytes | None
            Field value (when setting a single field).
        mapping : Mapping[str | bytes, str | bytes] | None
            A mapping of field -> value to set multiple fields.

        Returns
        -------
        int
            Number of newly added fields (excluding existing fields whose values were updated).
        """
        args: list[str | bytes] = ["HSET", key]
        if mapping is not None:
            for f, v in mapping.items():
                args.extend([f, v])
        elif field is not None and value is not None:
            args.extend([field, value])
        else:
            raise ValueError("hset() requires either field and value, or mapping")
        result = await self._execute(*args)
        return int(result) if isinstance(result, int) else 0

    async def hget(self, key: str | bytes, field: str | bytes) -> bytes | str | None:
        """Get the value of a hash *field* stored at *key*.

        Returns ``None`` if the key or field does not exist.
        """
        return await self._execute("HGET", key, field)  # type: ignore[return-value]

    async def hdel(self, key: str | bytes, *fields: str | bytes) -> int:
        """Delete one or more *fields* from the hash stored at *key*.

        Returns the number of fields that were removed.
        """
        if not fields:
            raise ValueError("hdel() requires at least one field")
        result = await self._execute("HDEL", key, *fields)
        return int(result) if isinstance(result, int) else 0

    async def hexists(self, key: str | bytes, field: str | bytes) -> bool:
        """Determine if a hash *field* exists at *key*."""
        result = await self._execute("HEXISTS", key, field)
        return result == 1

    async def hlen(self, key: str | bytes) -> int:
        """Return the number of fields contained in the hash stored at *key*."""
        result = await self._execute("HLEN", key)
        return int(result) if isinstance(result, int) else 0

    async def hgetall(self, key: str | bytes) -> dict[bytes | str, bytes | str]:
        """Get all fields and values of the hash stored at *key*.

        Returns a dictionary of field -> value mappings.
        """
        raw = await self._execute("HGETALL", key)
        if not isinstance(raw, list):
            return {}
        decode = getattr(self, "decode_responses", False)
        result: dict[bytes | str, bytes | str] = {}
        for i in range(0, len(raw) - 1, 2):
            f = raw[i]
            v = raw[i + 1]
            if decode:
                if isinstance(f, bytes):
                    f = f.decode("utf-8", errors="replace")
                if isinstance(v, bytes):
                    v = v.decode("utf-8", errors="replace")
            if isinstance(f, (str, bytes)) and isinstance(v, (str, bytes)):
                result[f] = v
        return result

    # ── Pipeline ──────────────────────────────────────────────────────────

    def pipeline(self) -> AsyncPipeline:
        """Create an async pipeline for batching commands."""
        if self._writer is None or self._writer.is_closing() or self._resp_reader is None:
            raise ConnectionError("Not connected to KacheDB")
        return AsyncPipeline(self._writer, self._resp_reader)

    # ── Vector Search & Semantic Cache Commands ───────────────────────────

    async def vadd(
        self,
        index: str | bytes,
        item_id: str | bytes,
        vector: bytes | list[float] | tuple[float, ...],
        *,
        payload: str | bytes | None = None,
        ex: int | None = None,
        tag_mask: int = 0,
        tags: Iterable[str] | None = None,
        parent_key: str | bytes | None = None,
    ) -> bool:
        """Store a vector embedding in a named vector index asynchronously.

        Parameters
        ----------
        index : str | bytes
            Target vector index name.
        item_id : str | bytes
            Unique identifier for the vector record.
        vector : bytes | list[float] | tuple[float, ...]
            Raw float32 little-endian bytes or sequence of floats.
        payload : str | bytes | None
            Optional associated text or metadata.
        ex : int | None
            TTL expiration in seconds.
        tag_mask : int
            64-bit integer bitmask for pre-filtering. Default: 0 (untagged).
        tags : Iterable[str] | None
            Optional collection of tag strings to deterministically hash into the bitmask.
        parent_key : str | bytes | None
            Optional key pointing to a full parent document stored in the KV store.
        """
        import struct

        if isinstance(vector, (list, tuple)):
            dim = len(vector)
            vector_bytes = struct.pack(f"<{dim}f", *vector)
        elif isinstance(vector, (bytes, bytearray)):
            vector_bytes = bytes(vector)
            dim = len(vector_bytes) // 4
        else:
            raise TypeError(f"Unsupported vector type: {type(vector)}")

        computed_tag_mask = tags_to_bitmask(tags, base_mask=tag_mask)

        args: list[str | bytes] = ["VADD", index, item_id, str(dim), vector_bytes]
        if payload is not None:
            args.extend(["PAYLOAD", payload])
        if ex is not None:
            args.extend(["EX", str(ex)])
        if computed_tag_mask > 0:
            args.extend(["TAGS", str(computed_tag_mask)])
        if parent_key is not None:
            args.extend(["PARENT", parent_key])

        result = await self._execute(*args)
        return result == 1 or result == "OK"

    async def vsearch(
        self,
        index: str | bytes,
        query_vector: bytes | list[float] | tuple[float, ...],
        *,
        top_k: int = 1,
        threshold: float = 0.0,
        filter_mask: int = 0,
        filter_tags: Iterable[str] | None = None,
    ) -> list[VectorMatch]:
        """Search for nearest semantic vectors in a named index asynchronously.

        Returns a list of VectorMatch objects (tuple-compatible with (id, score, payload)).
        """
        import struct

        if isinstance(query_vector, (list, tuple)):
            query_bytes = struct.pack(f"<{len(query_vector)}f", *query_vector)
        elif isinstance(query_vector, (bytes, bytearray)):
            query_bytes = bytes(query_vector)
        else:
            raise TypeError(f"Unsupported vector type: {type(query_vector)}")

        computed_filter_mask = tags_to_bitmask(filter_tags, base_mask=filter_mask)

        args: list[str | bytes] = [
            "VSEARCH",
            index,
            query_bytes,
            "TOPK",
            str(top_k),
            "THRESHOLD",
            str(threshold),
        ]
        if computed_filter_mask > 0:
            args.extend(["FILTER", str(computed_filter_mask)])

        raw_results = await self._execute(*args)
        if not isinstance(raw_results, list):
            return []

        results: list[VectorMatch] = []
        for item in raw_results:
            if isinstance(item, list) and len(item) >= 2:
                raw_id = item[0]
                item_id: str | bytes = raw_id if isinstance(raw_id, (str, bytes)) else str(raw_id)
                raw_score = item[1]
                try:
                    if isinstance(raw_score, bytes):
                        score = float(raw_score.decode())
                    elif isinstance(raw_score, (int, float, str)):
                        score = float(raw_score)
                    else:
                        score = 0.0
                except Exception:
                    score = 0.0
                raw_payload = item[2] if len(item) > 2 else None
                payload: str | bytes | None = (
                    raw_payload
                    if isinstance(raw_payload, (str, bytes)) or raw_payload is None
                    else str(raw_payload)
                )
                raw_parent = item[3] if len(item) > 3 else None
                parent_key: str | bytes | None = (
                    raw_parent
                    if isinstance(raw_parent, (str, bytes)) or raw_parent is None
                    else str(raw_parent)
                )
                results.append(VectorMatch(item_id, score, payload, parent_key=parent_key))
        return results

    async def vdel(self, index: str | bytes, item_id: str | bytes) -> bool:
        """Delete a vector from a named index asynchronously."""
        result = await self._execute("VDEL", index, item_id)
        return result == 1

    async def vadd_batch(
        self,
        index: str | bytes,
        items: list[
            tuple[str | bytes, bytes | list[float] | tuple[float, ...], str | bytes | None]
        ],
        *,
        ex: int | None = None,
    ) -> int:
        """Add multiple vector items in a single batch command asynchronously."""
        if not items:
            return 0

        import struct

        args: list[str | bytes] = ["VADD_BATCH", index]
        for item_id, vector, payload in items:
            if isinstance(vector, (list, tuple)):
                dim = len(vector)
                vector_bytes = struct.pack(f"<{dim}f", *vector)
            elif isinstance(vector, (bytes, bytearray)):
                vector_bytes = bytes(vector)
            else:
                raise TypeError(f"Unsupported vector type: {type(vector)}")

            p_val = payload if payload is not None else "-"
            args.extend([item_id, vector_bytes, p_val])
            if ex is not None:
                args.extend(["EX", str(ex)])

        result = await self._execute(*args)
        return int(result) if isinstance(result, int) else 0

    async def vsearch_batch(
        self,
        index: str | bytes,
        query_vectors: list[bytes | list[float] | tuple[float, ...]],
        *,
        top_k: int = 1,
        threshold: float = 0.0,
    ) -> list[list[tuple[str | bytes, float, str | bytes | None]]]:
        """Search multiple query vectors in a single batch command asynchronously."""
        if not query_vectors:
            return []

        import struct

        args: list[str | bytes] = ["VSEARCH_BATCH", index]
        for q in query_vectors:
            if isinstance(q, (list, tuple)):
                q_bytes = struct.pack(f"<{len(q)}f", *q)
            elif isinstance(q, (bytes, bytearray)):
                q_bytes = bytes(q)
            else:
                raise TypeError(f"Unsupported vector type: {type(q)}")
            args.append(q_bytes)

        args.extend(["TOPK", str(top_k), "THRESHOLD", str(threshold)])
        raw_batch = await self._execute(*args)
        if not isinstance(raw_batch, list):
            return []

        all_results: list[list[tuple[str | bytes, float, str | bytes | None]]] = []
        for raw_results in raw_batch:
            if not isinstance(raw_results, list):
                all_results.append([])
                continue
            query_res: list[tuple[str | bytes, float, str | bytes | None]] = []
            for item in raw_results:
                if isinstance(item, list) and len(item) >= 2:
                    raw_id = item[0]
                    item_id = raw_id if isinstance(raw_id, (str, bytes)) else str(raw_id)
                    raw_score = item[1]
                    try:
                        score = float(
                            raw_score.decode()
                            if isinstance(raw_score, bytes)
                            else float(str(raw_score))
                        )
                    except Exception:
                        score = 0.0
                    raw_payload = item[2] if len(item) > 2 else None
                    payload = (
                        raw_payload
                        if isinstance(raw_payload, (str, bytes)) or raw_payload is None
                        else str(raw_payload)
                    )
                    query_res.append((item_id, score, payload))
            all_results.append(query_res)
        return all_results

    async def vstats(self, index: str | bytes) -> dict[str, Any] | None:
        """Get statistics for a named vector index asynchronously."""
        raw = await self._execute("VSTATS", index)
        if not isinstance(raw, list):
            return None
        stats: dict[str, Any] = {}
        for i in range(0, len(raw) - 1, 2):
            raw_k = raw[i]
            k = raw_k.decode() if isinstance(raw_k, bytes) else str(raw_k)
            v = raw[i + 1]
            stats[k] = v
        return stats

    async def auth(self, password: str, username: str | None = None) -> bool:
        """Authenticate with the KacheDB server asynchronously.

        Parameters
        ----------
        password : str
            The authentication password.
        username : str | None
            Optional ACL username.
        """
        args: list[str | bytes] = ["AUTH"]
        if username is not None:
            args.append(username)
        args.append(password)
        result = await self._execute(*args)
        return result == b"OK" or result == "OK"

    async def bgrewriteaof(self) -> str:
        """Rewrite the append-only file in the background asynchronously."""
        result = await self._execute("BGREWRITEAOF")
        if isinstance(result, bytes):
            return result.decode("utf-8", errors="replace")
        return str(result)

    async def vindex_create(
        self,
        name: str | bytes,
        dim: int,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        metric: str = "COSINE",
        quantization: str = "SQ8",
    ) -> bool:
        """Create a new HNSW vector index asynchronously.

        Parameters
        ----------
        name : str | bytes
            Index name.
        dim : int
            Vector dimension.
        m : int
            Max bidirectional links per node (default: 16).
        ef_construction : int
            Size of dynamic candidate list during build (default: 200).
        ef_search : int
            Size of dynamic candidate list during search (default: 50).
        metric : str
            Distance metric ("COSINE", "L2", "IP").
        quantization : str
            Quantization type ("SQ8" or "NONE").
        """
        args: list[str | bytes] = [
            "VINDEX",
            "CREATE",
            name,
            "DIM",
            str(dim),
            "M",
            str(m),
            "EF_CONSTRUCTION",
            str(ef_construction),
            "EF_SEARCH",
            str(ef_search),
            "METRIC",
            metric,
            "QUANTIZATION",
            quantization,
        ]
        result = await self._execute(*args)
        return result == b"OK" or result == "OK"

    async def vindex_drop(self, name: str | bytes) -> bool:
        """Drop a vector index asynchronously.

        Returns ``True`` if the index was found and deleted, ``False`` otherwise.
        """
        result = await self._execute("VINDEX", "DROP", name)
        return bool(result == 1)

    async def vindex_info(self, name: str | bytes) -> dict[str, Any] | None:
        """Get detailed metadata and statistics for a vector index asynchronously."""
        raw = await self._execute("VINDEX", "INFO", name)
        if not isinstance(raw, list):
            return None
        info: dict[str, Any] = {}
        for i in range(0, len(raw) - 1, 2):
            raw_k = raw[i]
            k = raw_k.decode() if isinstance(raw_k, bytes) else str(raw_k)
            v = raw[i + 1]
            if isinstance(v, bytes):
                with contextlib.suppress(UnicodeDecodeError):
                    v = v.decode("utf-8")
            info[k] = v
        return info
