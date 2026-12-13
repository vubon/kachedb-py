"""
KacheDB shared-memory KV-cache offload client package (``kachedb.kv``).

Optional runtime dependencies (``blake3``, ``torch``) are imported lazily
inside entry points so importing core ``kachedb`` and ``KacheClient``
remains strictly ``numpy``-only (`C-05`, `BR10.1`).
"""

from __future__ import annotations

from kachedb.exceptions import (
    KvNamespaceChangedError,
    KvNamespaceConflictError,
    KvNamespaceOutcomeUnknownError,
    UnsupportedByServer,
)
from kachedb.kv.admin import KvAdminClient, KvNamespaceInfo, KvNamespaceInvalidation
from kachedb.kv.arena import (
    ArenaEpochLifecycleHook,
    ArenaInfo,
    ArenaRegistry,
    MappedArena,
    MappedArenaEpoch,
    RolloverState,
    SlotViewGuard,
)
from kachedb.kv.client import (
    ClientSessionState,
    CommitGroupInput,
    HandoffResult,
    HelloInfo,
    KvControlClient,
    KvMode,
    KvTierStatus,
    LeaseBatchResult,
    LeasedBlock,
    PendingClientOp,
    PendingOpStatus,
    PrefetchCounts,
    ReadGroupHandle,
    RecoverResult,
    WriteLeaseHandle,
)
from kachedb.kv.keys import (
    EngineScheme,
    ExecConfigInput,
    GroupBlockKey,
    LogicalBlockKey,
    SglangOpaqueKey,
    compute_layer_group_range,
)
from kachedb.kv.transport import UnixConnectionPool

__all__ = [
    "ArenaEpochLifecycleHook",
    "ArenaInfo",
    "ArenaRegistry",
    "ClientSessionState",
    "CommitGroupInput",
    "EngineScheme",
    "ExecConfigInput",
    "GroupBlockKey",
    "HandoffResult",
    "HelloInfo",
    "KvAdminClient",
    "KvControlClient",
    "KvMode",
    "KvNamespaceChangedError",
    "KvNamespaceConflictError",
    "KvNamespaceInfo",
    "KvNamespaceInvalidation",
    "KvNamespaceOutcomeUnknownError",
    "KvTierStatus",
    "LeaseBatchResult",
    "LeasedBlock",
    "LogicalBlockKey",
    "MappedArena",
    "MappedArenaEpoch",
    "PendingClientOp",
    "PendingOpStatus",
    "PrefetchCounts",
    "ReadGroupHandle",
    "RecoverResult",
    "RolloverState",
    "SglangOpaqueKey",
    "SlotViewGuard",
    "UnixConnectionPool",
    "UnsupportedByServer",
    "WriteLeaseHandle",
    "compute_layer_group_range",
]
