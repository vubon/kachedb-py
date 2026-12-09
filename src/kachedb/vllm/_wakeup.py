"""Private engine control socket installed by the vLLM 0.11.1 patch."""

from __future__ import annotations

import logging
import os
import socket
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


class SaveWakeup:
    """Coalesce ready-save notifications into an edge on the engine input queue."""

    def __init__(self, notify: Callable[[], None]) -> None:
        self._notify = notify
        self._directory = tempfile.TemporaryDirectory(prefix="kdb-vllm-")
        self.path = str(Path(self._directory.name) / "ready.sock")
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self._socket.bind(self.path)
            os.chmod(self.path, 0o600)
            self._socket.settimeout(0.2)
        except BaseException:
            self._socket.close()
            self._directory.cleanup()
            raise
        self._lock = threading.Lock()
        self._pending = False
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._receive, name="kachedb-save-wakeup", daemon=True
        )
        self._thread.start()

    def _receive(self) -> None:
        while not self._stopping.is_set():
            try:
                data = self._socket.recv(2)
            except TimeoutError:
                continue
            except OSError:
                if self._stopping.is_set():
                    break
                logger.debug("Transient error reading KacheDB save wake-up socket", exc_info=True)
                continue
            if data != b"\x01":
                continue
            with self._lock:
                if not self._pending:
                    self._pending = True
                    self._notify()

    def acknowledge(self) -> None:
        with self._lock:
            self._pending = False

    def close(self) -> None:
        self._stopping.set()
        if self._thread is not None:
            self._thread.join()
        self._socket.close()
        self._directory.cleanup()
