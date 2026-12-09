"""Scheduler admission hook for stock and wake-up-patched vLLM 0.11.1."""

from __future__ import annotations

from typing import Any

from vllm.v1.core.sched.scheduler import Scheduler

from .v1 import VllmKvConnector


class KacheDBScheduler(Scheduler):  # type: ignore[misc]
    """Enqueue background lookups before the pure vLLM readiness callback."""

    def add_request(self, request: Any) -> None:
        super().add_request(request)
        if isinstance(self.connector, VllmKvConnector):
            self.connector.prepare_request(request)

    def has_finished_requests(self) -> bool:
        return bool(
            super().has_finished_requests()
            or (
                isinstance(self.connector, VllmKvConnector) and self.connector.has_cancelled_loads()
            )
            or getattr(self, "_kachedb_save_wakeup", False)
        )

    def schedule(self) -> Any:
        self._kachedb_save_wakeup = False
        return super().schedule()

    def _free_blocks(self, request: Any) -> None:
        super()._free_blocks(request)
        if isinstance(self.connector, VllmKvConnector):
            # A rank can report invalid blocks before another rank sees the cancellation.
            self.failed_recving_kv_req_ids.discard(request.request_id)
