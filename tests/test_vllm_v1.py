"""Unit 4 vLLM v1 state machine and live KVB1 control-plane tests with mocked CUDA."""

from __future__ import annotations

import importlib
import os
import socket
import stat
import sys
import threading
import time
import types
import weakref
from concurrent.futures import Future
from enum import Enum
from queue import Queue
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest

from kachedb.exceptions import TimeoutError as KacheTimeoutError
from kachedb.kv import KvControlClient
from kachedb.kv.arena import ArenaInfo, ArenaRegistry, RolloverState
from kachedb.kv.dma import (
    CudaDma,
    DmaError,
    PinnedBuffer,
    StagingExhaustedError,
    Submission,
    TorchCudaBackend,
)
from kachedb.vllm._tiered import (
    LeaseCleanup,
    LoadRequest,
    PrefixLookup,
    PrefixReader,
    SaveRequest,
    WorkerTransfers,
    block_keys,
)
from kachedb.vllm._wakeup import SaveWakeup
from tests.test_kv_tiered import _TieredServer
from tests.test_kv_tiered import short_work_dir as short_work_dir

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path


def test_cancel_pending_handles_removals_during_recovery(tmp_path: Path) -> None:
    pool = MagicMock()
    client = KvControlClient(tmp_path / "recovery.sock", pool=pool)
    closed = threading.Event()
    pool.close.side_effect = closed.set

    def execute(args: list[str | bytes]) -> Any:
        if args[0] == "KVHELLO":
            return [1, b"9", b"ram_only", 1000, []]
        if args[0] == "KVALLOC":
            raise KacheTimeoutError("lost allocation reply")
        return 1

    pool.execute.side_effect = execute
    epoch = client.hello().boot_epoch_id
    cleanup = LeaseCleanup((client,), "default")
    try:
        for op_id in (1, 2):
            with pytest.raises(KacheTimeoutError):
                client.alloc("default", 0, 1, client_op_id=op_id, boot_epoch_id=epoch)
        assert set(client.pending_ops) == {1, 2}
        cleanup.cancel_pending(client)
    finally:
        cleanup.close()
    assert closed.wait(5)
    assert not client.pending_ops
    release_calls = [
        call.args[0] for call in pool.execute.call_args_list if call.args[0][0] == "KVRELEASE_OP"
    ]
    assert {args[2] for args in release_calls} == {"1", "2"}


class MockCuda:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.fail_copy = False
        self.fail_fence = False
        self.fail_record = False
        self.fail_unregister = False
        self.direct = False
        self.transfer_stream = object()

    def register(self, address: int, size: int) -> bool:
        self.calls.append("register")
        return self.direct

    def unregister(self, address: int) -> bool:
        self.calls.append("unregister")
        return not self.fail_unregister

    def pin(self, size: int) -> PinnedBuffer:
        self.calls.append("pin")
        owner = bytearray(size)
        return PinnedBuffer(owner, memoryview(owner))

    def stream(self) -> Any:
        return self.transfer_stream

    def event(self) -> Any:
        return object()

    def producer_event(self) -> Any:
        self.calls.append("producer")
        return object()

    def wait(self, stream: Any, event: Any) -> None:
        assert stream is self.transfer_stream
        self.calls.append("wait")

    def record(self, stream: Any, event: Any) -> None:
        assert stream is self.transfer_stream
        self.calls.append("record")
        if self.fail_record:
            raise RuntimeError("could not record event")

    def finish(self, event: Any) -> None:
        self.calls.append("finish")

    def fence(self, stream: Any) -> None:
        assert stream is self.transfer_stream
        self.calls.append("fence")
        if self.fail_fence:
            raise RuntimeError("stream did not quiesce")

    def copy(self, stream: Any, host: memoryview, tensors: Sequence[Any], *, load: bool) -> None:
        assert stream is self.transfer_stream
        self.calls.append("copy")
        if self.fail_copy:
            raise RuntimeError("copy raised with ambiguous submission")
        offset = 0
        for tensor in tensors:
            view = (
                tensor if isinstance(tensor, memoryview) else memoryview(tensor.numpy()).cast("B")
            )
            size = len(view)
            if load:
                view[:] = host[offset : offset + size]
            else:
                host[offset : offset + size] = view
            offset += size


class ByteTensor:
    def __init__(self, data: bytearray) -> None:
        self.data = data

    def numel(self) -> int:
        return len(self.data)

    def element_size(self) -> int:
        return 1

    def numpy(self) -> bytearray:
        return self.data


def test_dma_staging_h2d_releases_host_lease_before_submit() -> None:
    cuda = MockCuda()
    dma = CudaDma(cuda, staging_max_bytes=4)
    slot: Any = types.SimpleNamespace(
        arena_id=0, boot_epoch_id=7, payload_view=memoryview(bytearray(b"abcd"))
    )
    target = ByteTensor(bytearray(4))
    dma.transfer(slot, 4, [target], load=True, on_staged_load=lambda: cuda.calls.append("release"))
    assert target.data == b"abcd"
    assert cuda.calls == ["pin", "release", "copy", "record", "finish"]
    with pytest.raises(StagingExhaustedError):
        CudaDma(cuda, staging_max_bytes=3).transfer(slot, 4, [target], load=True)


def test_dma_d2h_waits_for_producer_and_notifies_when_copy_is_safe() -> None:
    cuda = MockCuda()
    dma = CudaDma(cuda, staging_max_bytes=4)
    slot: Any = types.SimpleNamespace(
        arena_id=0, boot_epoch_id=7, payload_view=memoryview(bytearray(4))
    )

    def staged_done() -> None:
        assert slot.payload_view.tobytes() == bytes(4)
        cuda.calls.append("safe")

    dma.transfer(
        slot,
        4,
        [ByteTensor(bytearray(b"abcd"))],
        load=False,
        producer_event=object(),
        on_staged_save=staged_done,
    )
    assert slot.payload_view.tobytes() == b"abcd"
    assert cuda.calls == ["pin", "wait", "copy", "record", "finish", "safe"]


@pytest.mark.parametrize("fail_copy", [False, True])
@pytest.mark.parametrize("fail_fence", [False, True])
def test_dma_fences_exact_stream_after_postsubmit_failure(
    fail_copy: bool, fail_fence: bool
) -> None:
    cuda = MockCuda()
    cuda.fail_copy = fail_copy
    cuda.fail_record = not fail_copy
    cuda.fail_fence = fail_fence
    dma = CudaDma(cuda, staging_max_bytes=4)
    slot: Any = types.SimpleNamespace(
        arena_id=0, boot_epoch_id=7, payload_view=memoryview(bytearray(4))
    )
    with pytest.raises(DmaError) as error:
        dma.transfer(slot, 4, [ByteTensor(bytearray(4))], load=False)
    assert error.value.quiesced is not fail_fence
    assert error.value.submission is (Submission.UNKNOWN if fail_copy else Submission.SUBMITTED)
    assert cuda.calls[-1] == "fence"


def test_direct_registration_is_retained_until_unregister_succeeds() -> None:
    cuda = MockCuda()
    cuda.direct = True
    dma = CudaDma(cuda, staging_max_bytes=0)
    slot: Any = types.SimpleNamespace(
        arena_id=0, boot_epoch_id=7, payload_view=memoryview(bytearray(b"abcd"))
    )
    epoch: Any = types.SimpleNamespace(
        boot_epoch_id=7,
        mapped_arenas={
            0: types.SimpleNamespace(buf=bytearray(4), info=types.SimpleNamespace(total_bytes=4))
        },
    )
    dma.on_post_map(epoch)
    target = ByteTensor(bytearray(4))
    dma.transfer(slot, 4, [target], load=True)
    assert target.data == b"abcd"
    assert cuda.calls == ["register", "copy", "record", "finish"]
    cuda.fail_unregister = True
    assert not dma.on_pre_unmap(epoch)
    assert epoch.cuda_registered
    cuda.fail_unregister = False
    assert dma.on_pre_unmap(epoch)
    assert not epoch.cuda_registered


class Role(Enum):
    SCHEDULER = 0
    WORKER = 1


class StubConnector:
    def __init__(self, config: Any, role: Role, kv_cache_config: Any) -> None:
        self._metadata: Any = None

    def bind_connector_metadata(self, metadata: Any) -> None:
        self._metadata = metadata

    def _get_connector_metadata(self) -> Any:
        return self._metadata


@pytest.fixture()
def connector_module(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    name = "vllm.distributed.kv_transfer.kv_connector.v1.base"
    base: Any = types.ModuleType(name)
    base.KVConnectorBase_V1 = StubConnector
    base.KVConnectorMetadata = object
    base.KVConnectorRole = Role
    monkeypatch.setitem(sys.modules, name, base)
    module_name = "kachedb.vllm.v1"
    yield importlib.import_module(module_name)
    sys.modules.pop(module_name, None)


def _config(path: str) -> Any:
    return types.SimpleNamespace(
        kv_transfer_config=types.SimpleNamespace(
            kv_connector_extra_config={
                "socket_path": path,
                "exec_config_digest": "44" * 32,
                "prefetch_wait_ms": 500,
            }
        ),
        scheduler_config=types.SimpleNamespace(max_num_seqs=8),
        cache_config=types.SimpleNamespace(block_size=2, cache_dtype="auto"),
        parallel_config=types.SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=1),
        model_config=types.SimpleNamespace(
            revision="fixed-test-revision",
            model="test-model",
            dtype="torch.float16",
            get_num_layers=lambda _: 1,
            get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: 4,
        ),
    )


def _request() -> Any:
    return types.SimpleNamespace(
        request_id="req",
        all_token_ids=[1, 2, 3, 4, 5],
        num_computed_tokens=4,
        lora_request=None,
        mm_features=[],
        pooling_params=None,
    )


def test_readiness_pending_and_stock_save_skip(connector_module: Any) -> None:
    connector = connector_module.VllmKvConnector(_config("/unused"), Role.SCHEDULER, None)
    request = _request()
    lookup = connector_module.Lookup(time.monotonic() + 20)
    try:
        connector._lookups[request.request_id] = lookup
        assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
        lookup.complete(())
        assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
        assert connector._lookups[request.request_id] is lookup
        assert connector.request_finished(request, [3, 4]) == (False, None)
        assert connector.kv_offload_unsupported_mode_skips == 1

        request.cache_salt = "different-tenant"
        connector.prepare_request(request)
        assert request.request_id not in connector._lookups
        assert connector.request_finished(request, [3, 4]) == (False, None)
        assert connector.kv_offload_unsupported_mode_skips == 1
    finally:
        connector.shutdown()


def test_prefix_read_opt_out_blocks_admission_and_warm_hits(connector_module: Any) -> None:
    connector = connector_module.VllmKvConnector(_config("/unused"), Role.SCHEDULER, None)
    request = _request()
    request.skip_reading_prefix_cache = True
    connector._reader = types.SimpleNamespace(close=lambda: None, release=lambda _: None)
    try:
        connector.prepare_request(request)
        assert not connector._lookups
        lookup = connector_module.Lookup(time.monotonic() + 10)
        lookup.complete((types.SimpleNamespace(blocks=(object(),)),))
        connector._lookups[request.request_id] = lookup
        assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
        request.skip_reading_prefix_cache = False
        assert connector.get_num_new_matched_tokens(request, 0) == (2, True)
    finally:
        connector.shutdown()


def test_connector_rejects_decode_context_parallelism(connector_module: Any) -> None:
    cfg = _config("/unused")
    cfg.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="decode_context_parallel_size=1"):
        connector_module.VllmKvConnector(cfg, Role.SCHEDULER, None)


@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("quiesced", [None, False, True])
def test_failed_lease_cleanup_retries_while_idle_and_after_close(
    restarted: bool, quiesced: bool | None
) -> None:
    closed = threading.Event()
    calls: list[tuple[str, tuple[int, ...], int, bool | None]] = []
    probes: list[int] = []
    epoch = 101

    def cleanup(
        namespace: str, ids: Sequence[int], *, boot_epoch_id: int, quiesced: bool | None = None
    ) -> int:
        calls.append((namespace, tuple(ids), boot_epoch_id, quiesced))
        if len(calls) == 1:
            raise TimeoutError("cleanup did not reach the server")
        return len(ids)

    def hello() -> Any:
        # Temporary unavailability is not proof that the epoch went away.
        observed = (epoch + int(restarted)) if probes else 0
        probes.append(observed)
        return types.SimpleNamespace(boot_epoch_id=observed)

    # KvControlClient instances are keyed by identity in the retry queue.
    class Client:
        session_id = "original-holder"
        state = types.SimpleNamespace(negotiated_boot_epoch_id=epoch)

    client: Any = Client()
    client.release = cleanup
    client.abort = cleanup
    client.hello = hello
    client.close = closed.set
    releaser = LeaseCleanup((client,), "original-namespace")
    if quiesced is None:
        releaser.release(client, [11, 12], epoch)
    else:
        releaser.abort(client, [11, 12], epoch, quiesced=quiesced)
    releaser.close()
    assert closed.wait(5)
    assert probes == [0, epoch + int(restarted)]
    expected = ("original-namespace", (11, 12), epoch, quiesced)
    assert calls == ([expected] if restarted else [expected, expected])


@pytest.mark.parametrize("cold_head", [False, True])
def test_prefix_reader_leases_ready_prefix_while_tail_is_promoting(
    connector_module: Any, monkeypatch: pytest.MonkeyPatch, cold_head: bool
) -> None:
    from kachedb.vllm import _tiered

    class Clock:
        now = 0.0

        def wait(self, seconds: float) -> None:
            self.now += seconds

    clock = Clock()
    monkeypatch.setattr(
        _tiered, "time", types.SimpleNamespace(monotonic=lambda: clock.now, sleep=clock.wait)
    )
    connector = connector_module.VllmKvConnector(_config("/unused"), Role.SCHEDULER, None)
    client = MagicMock()
    client.pending_ops = {}
    client.hello.return_value = types.SimpleNamespace(boot_epoch_id=9, kv_mode="nvme")
    client.status.side_effect = lambda *_: [
        "NVME" if cold_head and not client.prefetch.called else "RAM",
        "PROMOTING",
    ]
    block = types.SimpleNamespace(groups=(types.SimpleNamespace(read_lease_id=8),))
    client.lease.return_value = types.SimpleNamespace(blocks=(block,))
    reader = PrefixReader((client,), "default")
    tokens = (1, 2, 3, 4)
    try:
        ranks = reader.lookup(connector._identities, tokens, deadline=0.025).ranks
        assert len(ranks) == 1 and ranks[0].blocks == (block,)
        first = block_keys(connector._identities[0], tokens)[0]
        assert ranks[0].keys == (first,)
        assert clock.now < 0.025
        client.lease.assert_called_once_with(
            "default", 1, bytes(32), 0, [first.digest], boot_epoch_id=9
        )
        if cold_head:
            client.prefetch.assert_called_once_with("default", [first.digest])
        else:
            client.prefetch.assert_not_called()
        reader.release(ranks)
        client.release.assert_called_once_with("default", [8], boot_epoch_id=9)
    finally:
        reader.close()
        connector.shutdown()


def test_lookup_publishes_ready_prefix_before_hinting_nvme_suffix(connector_module: Any) -> None:
    connector = connector_module.VllmKvConnector(_config("/unused"), Role.SCHEDULER, None)
    client = MagicMock()
    client.hello.return_value = types.SimpleNamespace(boot_epoch_id=9, kv_mode="nvme")
    hint_started = threading.Event()
    allow_promotion = threading.Event()
    promoted = threading.Event()

    def prefetch(*_args: Any) -> None:
        hint_started.set()
        assert allow_promotion.wait(5)
        promoted.set()

    client.prefetch.side_effect = prefetch
    client.status.side_effect = lambda *_: ["RAM", "RAM" if promoted.is_set() else "NVME"]
    block = types.SimpleNamespace(groups=())
    client.lease.side_effect = lambda *args, **_: types.SimpleNamespace(
        blocks=(block,) * len(args[-1])
    )
    connector._reader = PrefixReader((client,), "default")
    request = _request()
    request.num_computed_tokens = 0
    keys = block_keys(connector._identities[0], tuple(request.all_token_ids[:-1]))
    try:
        connector.prepare_request(request)
        assert hint_started.wait(5)
        assert connector.get_num_new_matched_tokens(request, 0) == (2, True)
        client.prefetch.assert_called_once_with("default", [keys[1].digest])
        allow_promotion.set()
        assert promoted.wait(5)

        later = _request()
        later.request_id = "later"
        connector.prepare_request(later)
        connector._lookups[later.request_id].leases.result(timeout=5)
        assert connector.get_num_new_matched_tokens(later, 0) == (4, True)
    finally:
        allow_promotion.set()
        connector.shutdown()


def test_vllm_stale_save_aborts_and_completes_once(
    connector_module: Any, short_work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kachedb.kv import KvAdminClient, KvNamespaceChangedError, UnsupportedByServer

    torch = pytest.importorskip("torch")
    server = _TieredServer(
        work_dir=short_work_dir, instance_id="vllm-namespace", nvme_enabled=False
    )
    connector = connector_module.VllmKvConnector(_config(str(server.sock_path)), Role.WORKER, None)
    client = KvControlClient(server.sock_path)
    connector._backend = MockCuda()
    connector._worker = WorkerTransfers(client, "default", connector._backend, 64)
    connector._caches = (torch.zeros((2, 1, 2, 1, 4), dtype=torch.float16),)
    commit = client.commit
    calls = []
    cancel_pending = MagicMock()
    monkeypatch.setattr(LeaseCleanup, "cancel_pending", cancel_pending)
    try:
        with KvAdminClient(server.sock_path) as admin:
            client.hello()
            try:
                before = admin.namespace_info("default")
            except UnsupportedByServer:
                pytest.skip("Test requires a server with namespace invalidation")

            def invalidate_before_commit(*args: Any, **kwargs: Any) -> int:
                calls.append(args[2])
                admin.invalidate_namespace(
                    "default", expected_boot_token=before.boot_token, expected_generation=1
                )
                with pytest.raises(KvNamespaceChangedError) as failure:
                    commit(*args, **kwargs)
                raise failure.value

            monkeypatch.setattr(client, "commit", invalidate_before_commit)
            save = SaveRequest("stale-save", (0,), connector._identities, (1, 2))
            connector._save(save, object())
            assert connector.get_finished(set()) == ({"stale-save"}, None)
            assert connector.get_finished(set()) == (None, None)
            assert len(calls) == 1
            cancel_pending.assert_not_called()
            assert client.stats()["kv_active_leases"] == 0
            assert client.status("default", calls) == ["MISS"]
    finally:
        connector.shutdown()
        server.stop()


def test_worker_retries_lost_write_abort_on_original_session(
    connector_module: Any, short_work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    server = _TieredServer(work_dir=short_work_dir, instance_id="u4-abort", nvme_enabled=False)
    connector = connector_module.VllmKvConnector(
        _config(str(server.sock_path)), Role.SCHEDULER, None
    )
    client = KvControlClient(server.sock_path)
    cuda = MockCuda()
    cuda.fail_copy = True
    worker = WorkerTransfers(client, "default", cuda, 64)
    abort = client.abort
    seen: list[tuple[str, int, bool]] = []
    retried = threading.Event()

    def lose_first_abort(
        namespace: str, ids: Sequence[int], *, quiesced: bool, boot_epoch_id: int
    ) -> int:
        seen.append((client.session_id, boot_epoch_id, quiesced))
        if len(seen) == 1:
            raise KacheTimeoutError("abort did not reach the server")
        released = abort(namespace, ids, quiesced=quiesced, boot_epoch_id=boot_epoch_id)
        assert released == 1
        retried.set()
        return released

    monkeypatch.setattr(client, "abort", lose_first_abort)
    try:
        cache = torch.zeros((2, 1, 2, 1, 4), dtype=torch.float16)
        save = SaveRequest("save", (0,), connector._identities, (1, 2))
        worker.save(save, 0, (cache,), object(), lambda: None)
        assert retried.wait(5)
        assert seen == [(client.session_id, client.state.negotiated_boot_epoch_id, True)] * 2
        assert client.stats()["kv_active_leases"] == 0
    finally:
        worker.close()
        connector.shutdown()
        server.stop()


def test_worker_retries_lost_allocation_cancellation_after_close(
    connector_module: Any, short_work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    server = _TieredServer(work_dir=short_work_dir, instance_id="u4-cancel", nvme_enabled=False)
    connector = connector_module.VllmKvConnector(
        _config(str(server.sock_path)), Role.SCHEDULER, None
    )
    client = KvControlClient(server.sock_path)
    control = KvControlClient(server.sock_path)
    worker = WorkerTransfers(client, "default", MockCuda(), 64)
    execute = client._execute
    close = client.close
    failed_cancel = threading.Event()
    allow_retry = threading.Event()
    closed = threading.Event()
    cancelled: list[int] = []

    def lose_replies(args: Any, *, required_epoch: int | None = None) -> Any:
        if args[0] == "KVALLOC":
            execute(args, required_epoch=required_epoch)
            raise KacheTimeoutError("successful allocation reply was lost")
        if args[0] == "KVRELEASE_OP":
            if not failed_cancel.is_set():
                failed_cancel.set()
                raise KacheTimeoutError("first cancellation did not reach the server")
            assert allow_retry.wait(5)
            assert required_epoch == client.state.negotiated_boot_epoch_id
            cancelled.append(execute(args, required_epoch=required_epoch))
            return cancelled[-1]
        return execute(args, required_epoch=required_epoch)

    def track_close() -> None:
        close()
        closed.set()

    monkeypatch.setattr(client, "_execute", lose_replies)
    monkeypatch.setattr(client, "close", track_close)
    try:
        cache = torch.zeros((2, 1, 2, 1, 4), dtype=torch.float16)
        save = SaveRequest("save", (0,), connector._identities, (1, 2))
        worker.save(save, 0, (cache,), object(), lambda: None)
        assert failed_cancel.wait(5)
        assert control.stats()["kv_active_leases"] == 1
        worker.close()
        assert not closed.is_set()
        allow_retry.set()
        assert closed.wait(5)
        assert cancelled == [1]
        assert not client.pending_ops
        assert control.stats()["kv_active_leases"] == 0
    finally:
        allow_retry.set()
        worker.close()
        control.close()
        connector.shutdown()
        server.stop()


@pytest.mark.parametrize("fail", [False, True])
def test_vllm_load_handoff_and_recompute(
    connector_module: Any,
    short_work_dir: Path,
    fail: bool,
) -> None:
    torch = pytest.importorskip("torch")
    server = _TieredServer(work_dir=short_work_dir, instance_id="u4-vllm", nvme_enabled=False)
    cfg = _config(str(server.sock_path))
    scheduler = connector_module.VllmKvConnector(cfg, Role.SCHEDULER, None)
    worker = connector_module.VllmKvConnector(cfg, Role.WORKER, None)
    writer = WorkerTransfers(KvControlClient(server.sock_path), "default", MockCuda(), 128)
    req = _request()
    src = torch.arange(32, dtype=torch.float16).reshape(2, 2, 2, 1, 4)
    dst = torch.zeros_like(src)
    cuda = MockCuda()
    cuda.fail_copy = fail
    worker._backend = cuda
    worker._caches = (dst,)
    try:
        save = SaveRequest("warm", (0, 1), scheduler._identities, (1, 2, 3, 4))
        writer.save(save, 0, (src,), object(), lambda: None)
        scheduler.prepare_request(req)
        assert scheduler._lookups[req.request_id].leases.result(timeout=5)
        assert scheduler.get_num_new_matched_tokens(req, 2) == (2, True)
        assert scheduler.get_num_new_matched_tokens(req, 4) == (0, False)
        scheduler.update_state_after_alloc(
            req,
            types.SimpleNamespace(get_block_ids=lambda: ([0, 1],)),
            2,
        )
        worker.bind_connector_metadata(scheduler.build_connector_meta(None))
        worker.start_load_kv(None)
        worker._worker_loads[req.request_id].result(timeout=5)
        assert worker.get_finished(set()) == (None, {req.request_id})
        assert worker.get_block_ids_with_load_errors() == ({1} if fail else set())
        assert torch.equal(dst[:, 0], torch.zeros_like(dst[:, 0]))
        if not fail:
            assert torch.equal(dst[:, 1], src[:, 1])
        output = types.SimpleNamespace(finished_recving={req.request_id}, finished_sending=None)
        scheduler.update_connector_output(output)
    finally:
        writer.close()
        worker.shutdown()
        scheduler.shutdown()
        server.stop()


def test_ready_save_wakeups_coalesce() -> None:
    queue: Queue[int] = Queue()
    wakeup = SaveWakeup(lambda: queue.put_nowait(1))
    wakeup.start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
            client.sendto(b"\x01", wakeup.path)
            client.sendto(b"\x01", wakeup.path)
            assert queue.get(timeout=2) == 1
            threading.Event().wait(0.05)
            assert queue.empty()
            wakeup.acknowledge()
            client.sendto(b"\x01", wakeup.path)
            assert queue.get(timeout=2) == 1
    finally:
        wakeup.close()


def test_multi_group_save_and_load(connector_module: Any, short_work_dir: Path) -> None:
    torch = pytest.importorskip("torch")
    server = _TieredServer(work_dir=short_work_dir, instance_id="u4-groups", nvme_enabled=False)
    cfg = _config(str(server.sock_path))
    cfg.model_config.get_num_layers = lambda _: 2
    cfg.model_config.get_num_kv_heads = lambda _: 64
    cfg.model_config.get_head_size = lambda: 128
    connector = connector_module.VllmKvConnector(cfg, Role.SCHEDULER, None)
    with KvControlClient(server.sock_path) as read_client:
        reader = PrefixReader((read_client,), "default")
        writer = WorkerTransfers(KvControlClient(server.sock_path), "default", MockCuda(), 65536)
        worker = WorkerTransfers(KvControlClient(server.sock_path), "default", MockCuda(), 65536)
        try:
            src = tuple(torch.full((2, 1, 2, 64, 128), v, dtype=torch.float16) for v in (3, 5))
            dst = tuple(torch.zeros_like(layer) for layer in src)
            tokens = (1, 2)
            writer.save(
                SaveRequest("save", (0,), connector._identities, tokens),
                0,
                src,
                object(),
                lambda: None,
            )
            ranks = reader.lookup(connector._identities, tokens, time.monotonic() + 1).ranks
            assert len(ranks[0].blocks[0].groups) == 2
            assert not worker.load(LoadRequest("load", (0,), ranks), 0, dst)
            assert all(torch.equal(a, b) for a, b in zip(src, dst, strict=True))
        finally:
            worker.close()
            writer.close()
            connector.shutdown()
            server.stop()


def test_scheduler_trims_prefix_to_the_slowest_rank(
    connector_module: Any, short_work_dir: Path
) -> None:
    torch = pytest.importorskip("torch")
    server = _TieredServer(work_dir=short_work_dir, instance_id="u4-ranks", nvme_enabled=False)
    cfg = _config(str(server.sock_path))
    cfg.parallel_config.tensor_parallel_size = 2
    connector = connector_module.VllmKvConnector(cfg, Role.SCHEDULER, None)
    src = torch.zeros((2, 2, 2, 1, 4), dtype=torch.float16)
    writer = WorkerTransfers(KvControlClient(server.sock_path), "default", MockCuda(), 64)
    req = _request()
    try:
        writer.save(
            SaveRequest("warm", (0, 1), connector._identities, (1, 2, 3, 4)),
            0,
            (src,),
            object(),
            lambda: None,
        )
        writer.save(
            SaveRequest("warm", (0,), connector._identities, (1, 2)),
            1,
            (src,),
            object(),
            lambda: None,
        )
        connector.prepare_request(req)
        ready = connector._lookups[req.request_id].leases.result(timeout=5)
        assert [len(rank.blocks) for rank in ready] == [1, 1]
        assert connector.get_num_new_matched_tokens(req, 0) == (2, True)
        assert connector.client_metrics()["kv_rank_trim_releases"] == 1
        assert writer.client.stats()["kv_active_leases"] == 2
    finally:
        connector.shutdown()
        writer.close()
        server.stop()


def test_worker_announces_save_only_after_it_is_ready(connector_module: Any) -> None:
    queue: Queue[bool] = Queue()
    wakeup = SaveWakeup(lambda: queue.put_nowait(True))
    wakeup.start()
    cfg = _config("/unused")
    cfg.kv_transfer_config.kv_connector_extra_config["_kachedb_wakeup_path"] = wakeup.path
    connector = connector_module.VllmKvConnector(cfg, Role.WORKER, None)
    started = threading.Event()
    finish = threading.Event()

    def save(task: Any, rank: int, caches: Any, producer: Any, ready: Any) -> None:
        started.set()
        assert finish.wait(3)
        ready()

    connector._worker = types.SimpleNamespace(save=save, close=lambda: None)
    connector._backend = MockCuda()
    task = SaveRequest("save", (0,), connector._identities, (1, 2))
    connector.bind_connector_metadata(connector_module.TieredConnectorMetadata((), (task,), ()))
    try:
        connector.start_load_kv(None)
        assert started.wait(3)
        assert queue.empty()
        assert connector.get_finished({"save"}) == (None, None)
        finish.set()
        assert queue.get(timeout=3)
        assert connector.get_finished(set()) == ({"save"}, None)
        assert connector.get_finished(set()) == (None, None)
    finally:
        finish.set()
        connector.shutdown()
        wakeup.close()


@pytest.mark.parametrize("lose_release", [False, True])
def test_complete_local_hit_is_pure_and_releases_redundant_holds_async(
    connector_module: Any,
    short_work_dir: Path,
    lose_release: bool,
) -> None:
    torch = pytest.importorskip("torch")
    server = _TieredServer(work_dir=short_work_dir, instance_id="u4-local", nvme_enabled=False)
    cfg = _config(str(server.sock_path))
    scheduler = connector_module.VllmKvConnector(cfg, Role.SCHEDULER, None)
    writer = WorkerTransfers(KvControlClient(server.sock_path), "default", MockCuda(), 128)
    req = _request()
    src = torch.arange(32, dtype=torch.float16).reshape(2, 2, 2, 1, 4)
    try:
        writer.save(
            SaveRequest("warm", (0, 1), scheduler._identities, (1, 2, 3, 4)),
            0,
            (src,),
            object(),
            lambda: None,
        )
        scheduler.prepare_request(req)
        assert scheduler._lookups[req.request_id].leases.result(timeout=5)
        assert writer.client.stats()["kv_active_leases"] == 2

        client = scheduler._reader.clients[0]
        orig_release = client.release
        release_calls: list[list[int]] = []
        released = threading.Event()

        def tracked_release(namespace: str, lease_ids: Sequence[int], *, boot_epoch_id: int) -> int:
            release_calls.append(list(lease_ids))
            if lose_release and len(release_calls) == 1:
                raise TimeoutError("first release request was lost")
            count = orig_release(namespace, lease_ids, boot_epoch_id=boot_epoch_id)
            released.set()
            return count

        client.release = tracked_release
        # Repeated pure readiness probes on a complete local hit must do ZERO socket releases.
        for _ in range(3):
            assert scheduler.get_num_new_matched_tokens(req, 4) == (0, False)
        assert release_calls == []
        assert writer.client.stats()["kv_active_leases"] == 2

        scheduler.update_state_after_alloc(
            req, types.SimpleNamespace(get_block_ids=lambda: ([0, 1],)), 0
        )
        assert released.wait(5)
        assert len(release_calls) == 1 + int(lose_release)
        assert len(release_calls[0]) == 2
        assert release_calls[-1] == release_calls[0]
        assert writer.client.stats()["kv_active_leases"] == 0
        metrics = scheduler.client_metrics()
        assert metrics["kv_client_local_hit_redundant_releases"] == 2
        assert metrics["kv_client_prefetch_timeouts"] == 0
    finally:
        writer.close()
        scheduler.shutdown()
        server.stop()


def test_prefetch_timeout_tracks_timeout_and_late_release(connector_module: Any) -> None:
    connector = connector_module.VllmKvConnector(_config("/unused"), Role.SCHEDULER, None)
    request = _request()
    connector._prefetch_s = 0
    started = threading.Event()
    finish = threading.Event()
    released: list[tuple[Any, ...]] = []
    fake_rank = types.SimpleNamespace(blocks=(object(), object()))

    def lookup(*_args: Any) -> PrefixLookup:
        started.set()
        assert finish.wait(5)
        return PrefixLookup((fake_rank,))

    connector._reader = types.SimpleNamespace(
        lookup=lookup,
        close=lambda: None,
        rank_trim_releases=0,
        release=lambda ranks, **_kwargs: released.append(tuple(ranks)),
    )
    try:
        connector.prepare_request(request)
        assert started.wait(5)
        assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
        assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
        assert connector.client_metrics()["kv_client_prefetch_timeouts"] == 0

        # vLLM could not allocate on its first poll. A late result stays a miss
        # and its leases clear even though update_state_after_alloc never ran.
        finish.set()
        connector._executor.submit(lambda: None).result(timeout=5)
        assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
        assert connector.client_metrics()["kv_client_prefetch_timeouts"] == 1
        assert released == [(fake_rank,)]
        assert connector.client_metrics()["kv_client_late_lease_releases"] == 2
        connector.update_state_after_alloc(
            request, types.SimpleNamespace(get_block_ids=lambda: ([0, 1],)), 0
        )
        connector._executor.submit(lambda: None).result(timeout=5)
        assert len(released) == 1
        assert connector.client_metrics()["kv_client_late_lease_releases"] == 2
    finally:
        finish.set()
        connector.shutdown()


def test_cuda_dma_boot_epoch_rollover_and_path_b_cuda_registered_flag(tmp_path: Path) -> None:
    def _arena(name: str, slot_count: int = 2) -> ArenaInfo:
        path = tmp_path / name
        total = 4096 + slot_count * 69632
        path.write_bytes(b"\x00" * total)
        path.chmod(0o600)
        return ArenaInfo(
            arena_id=0,
            size_class=0,
            shm_path=str(path),
            total_bytes=total,
            slots_base_offset=4096,
            slot_stride=69632,
            slot_count=slot_count,
            header_bytes=128,
            payload_offset=4096,
        )

    # Path B fallback: register() returns False -> epoch.cuda_registered MUST remain False.
    cuda_b = MockCuda()
    cuda_b.direct = False
    dma_b = CudaDma(cuda_b, staging_max_bytes=1024)
    reg_b = ArenaRegistry(dma_b)
    try:
        ep_b = reg_b.sync_epoch(10, [_arena("b1.arena")])
        assert ep_b.cuda_registered is False
        assert dma_b.dma_path == "pinned_staging"
    finally:
        reg_b.close()

    # Path A rollover: old epoch stays DRAINING & registered while slot view is held,
    # then unregisters and unmaps cleanly once the active slot view releases.
    cuda_a = MockCuda()
    cuda_a.direct = True
    dma_a = CudaDma(cuda_a, staging_max_bytes=0)
    reg_a = ArenaRegistry(dma_a)
    try:
        ep1 = reg_a.sync_epoch(1, [_arena("a1.arena")])
        assert ep1.cuda_registered is True
        assert dma_a.dma_path == "direct_shm"
        with reg_a.acquire_slot_view(1, 0, 0) as view:
            assert dma_a.is_direct(view)
            ep2 = reg_a.sync_epoch(2, [_arena("a2.arena")])
            assert ep2.cuda_registered is True
            assert ep1.rollover_state == RolloverState.DRAINING
            assert "unregister" not in cuda_a.calls
        assert ep1.rollover_state == RolloverState.UNMAPPED
        assert ep1.cuda_registered is False
        assert cuda_a.calls.count("unregister") == 1
    finally:
        reg_a.close()


def test_partial_cuda_registration_preserves_the_registered_address() -> None:
    registered: list[int] = []
    unregistered: list[int] = []

    class PartialCuda(MockCuda):
        def register(self, address: int, size: int) -> bool:
            if registered:
                raise RuntimeError("could not register second arena")
            registered.append(address)
            return True

        def unregister(self, address: int) -> bool:
            unregistered.append(address)
            return True

    epoch: Any = types.SimpleNamespace(
        boot_epoch_id=7,
        mapped_arenas={
            i: types.SimpleNamespace(buf=bytearray(4), info=types.SimpleNamespace(total_bytes=4))
            for i in range(2)
        },
    )
    dma = CudaDma(PartialCuda())
    dma.on_post_map(epoch)
    assert epoch.cuda_registered
    assert dma.is_direct(types.SimpleNamespace(boot_epoch_id=7, arena_id=0))
    assert not dma.is_direct(types.SimpleNamespace(boot_epoch_id=7, arena_id=1))
    assert dma.on_pre_unmap(epoch)
    assert unregistered == registered
    assert not epoch.cuda_registered


def test_unquiesced_d2h_failure_quarantines_shm_slot_and_suppresses_finished_sending(
    connector_module: Any, short_work_dir: Path
) -> None:
    torch = pytest.importorskip("torch")
    server = _TieredServer(work_dir=short_work_dir, instance_id="u4-quar", nvme_enabled=False)
    queue: Queue[bool] = Queue()
    wakeup = SaveWakeup(lambda: queue.put_nowait(True))
    wakeup.start()
    cfg = _config(str(server.sock_path))
    cfg.kv_transfer_config.kv_connector_extra_config["_kachedb_wakeup_path"] = wakeup.path
    worker = connector_module.VllmKvConnector(cfg, Role.WORKER, None)
    cuda = MockCuda()
    cuda.fail_copy = True
    cuda.fail_fence = True
    worker._backend = cuda
    src = torch.arange(16, dtype=torch.float16).reshape(2, 1, 2, 1, 4)
    worker._caches = (src,)
    task = SaveRequest("save-q", (0,), worker._identities, (1, 2))
    worker.bind_connector_metadata(connector_module.TieredConnectorMetadata((), (task,), ()))
    with KvControlClient(server.sock_path) as observer:
        try:
            # Zero-token step skips start_load_kv; get_finished must still launch the queued save.
            assert worker.get_finished(set()) == (None, None)
            assert queue.get(timeout=5)
            # D2H source GPU pages must NOT be marked finished_sending; get_finished raises.
            assert worker._ready_saves.empty()
            with pytest.raises(DmaError) as err:
                worker.get_finished(set())
            assert not err.value.quiesced
            assert worker.client_metrics()["kv_dma_postsubmit_quarantines"] == 1
            assert observer.stats()["kv_tier2_quarantined_bytes"] > 0
        finally:
            worker.shutdown()
            wakeup.close()
            server.stop()


def test_cancelled_load_and_zero_token_forget_loads_do_not_emit_spurious_sending(
    connector_module: Any, short_work_dir: Path
) -> None:
    torch = pytest.importorskip("torch")
    server = _TieredServer(work_dir=short_work_dir, instance_id="u4-cancel", nvme_enabled=False)
    cfg = _config(str(server.sock_path))
    scheduler = connector_module.VllmKvConnector(cfg, Role.SCHEDULER, None)
    worker = connector_module.VllmKvConnector(cfg, Role.WORKER, None)
    writer = WorkerTransfers(KvControlClient(server.sock_path), "default", MockCuda(), 128)
    src = torch.arange(32, dtype=torch.float16).reshape(2, 2, 2, 1, 4)
    dst = torch.zeros_like(src)
    worker._backend = MockCuda()
    worker._caches = (dst,)
    try:
        writer.save(
            SaveRequest("warm", (0, 1), scheduler._identities, (1, 2, 3, 4)),
            0,
            (src,),
            object(),
            lambda: None,
        )

        # Case A: Normal load completes, then a zero-token abort arrives with forget_loads.
        req_a = _request()
        req_a.request_id = "req-a"
        scheduler.prepare_request(req_a)
        assert scheduler._lookups[req_a.request_id].leases.result(timeout=5)
        assert scheduler.get_num_new_matched_tokens(req_a, 0) == (4, True)
        scheduler.update_state_after_alloc(
            req_a, types.SimpleNamespace(get_block_ids=lambda: ([0, 1],)), 4
        )
        worker.bind_connector_metadata(scheduler.build_connector_meta(None))
        worker.start_load_kv(None)
        worker._worker_loads[req_a.request_id].result(timeout=5)
        assert worker.get_finished(set()) == (None, {req_a.request_id})
        scheduler.update_connector_output(
            types.SimpleNamespace(finished_recving={req_a.request_id}, finished_sending=None)
        )
        assert scheduler.request_finished(req_a, [0, 1]) == (False, None)
        forget_meta = scheduler.build_connector_meta(None)
        assert forget_meta.forget_loads == (req_a.request_id,)
        worker.bind_connector_metadata(forget_meta)
        # Zero-token step: skip start_load_kv, call get_finished with finished_req_ids={req_a}.
        assert worker.get_finished({req_a.request_id}) == (None, None)

        # Case B: Request is cancelled mid-load while still in _scheduler_loads.
        req_b = _request()
        req_b.request_id = "req-b"
        scheduler.prepare_request(req_b)
        assert scheduler._lookups[req_b.request_id].leases.result(timeout=5)
        assert scheduler.get_num_new_matched_tokens(req_b, 0) == (4, True)
        scheduler.update_state_after_alloc(
            req_b, types.SimpleNamespace(get_block_ids=lambda: ([0, 1],)), 4
        )
        worker.bind_connector_metadata(scheduler.build_connector_meta(None))
        worker.start_load_kv(None)
        assert scheduler.request_finished(req_b, [0, 1]) == (True, None)
        assert scheduler.has_cancelled_loads()
        worker._worker_loads[req_b.request_id].result(timeout=5)
        assert worker.get_finished({req_b.request_id}) == ({req_b.request_id}, {req_b.request_id})
        scheduler.update_connector_output(
            types.SimpleNamespace(
                finished_recving={req_b.request_id}, finished_sending={req_b.request_id}
            )
        )
        assert not scheduler.has_cancelled_loads()
        scheduler._executor.submit(lambda: None).result(timeout=5)
        assert writer.client.stats()["kv_active_leases"] == 0
    finally:
        writer.close()
        worker.shutdown()
        scheduler.shutdown()
        server.stop()


def test_tp_cancellation_completes_both_aggregation_directions(connector_module: Any) -> None:
    config = _config("/unused")
    config.parallel_config.tensor_parallel_size = 2
    fast = connector_module.VllmKvConnector(config, Role.WORKER, None)
    slow = connector_module.VllmKvConnector(config, Role.WORKER, None)
    scheduler = connector_module.VllmKvConnector(config, Role.SCHEDULER, None)
    try:
        fast_result: Future[set[int]] = Future()
        slow_result: Future[set[int]] = Future()
        fast._worker_loads["req"] = fast_result
        slow._worker_loads["req"] = slow_result
        fast_result.set_result(set())
        assert fast.get_finished(set()) == (None, {"req"})

        scheduler._cancelled_loads.add("req")
        assert fast.get_finished({"req"}) == ({"req"}, None)
        assert slow.get_finished({"req"}) == (None, None)
        slow_result.set_result({12})
        assert slow.get_finished(set()) == ({"req"}, {"req"})
        assert not slow.get_block_ids_with_load_errors()

        aggregated = types.SimpleNamespace(finished_recving={"req"}, finished_sending={"req"})
        scheduler.update_connector_output(aggregated)
        assert aggregated.finished_recving is None
        assert aggregated.finished_sending == {"req"}
        assert not scheduler.has_cancelled_loads()
        assert slow.get_finished(set()) == (None, None)
    finally:
        fast.shutdown()
        slow.shutdown()
        scheduler.shutdown()


def test_scheduler_reclaims_failed_receive_marker_at_final_block_free(
    connector_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class UpstreamScheduler:
        def _free_blocks(self, request: Any) -> None:
            del self.requests[request.request_id]

    upstream_module = types.ModuleType("vllm.v1.core.sched.scheduler")
    monkeypatch.setattr(upstream_module, "Scheduler", UpstreamScheduler, raising=False)
    monkeypatch.setitem(sys.modules, upstream_module.__name__, upstream_module)
    module_name = "kachedb.vllm.scheduler"
    scheduler_module = importlib.import_module(module_name)
    connector = connector_module.VllmKvConnector(_config("/unused"), Role.SCHEDULER, None)
    scheduler = scheduler_module.KacheDBScheduler()
    scheduler.connector = connector
    request = _request()
    scheduler.requests = {request.request_id: request}
    scheduler.failed_recving_kv_req_ids = {request.request_id, "other-load"}
    try:
        # A fast rank reported a failure, followed by cancellation while a slow rank ran.
        connector._cancelled_loads.add(request.request_id)
        finished = types.SimpleNamespace(
            finished_recving={request.request_id}, finished_sending={request.request_id}
        )
        connector.update_connector_output(finished)
        assert finished.finished_recving is None
        for request_id in finished.finished_sending:
            scheduler._free_blocks(scheduler.requests[request_id])
        assert not scheduler.requests
        assert scheduler.failed_recving_kv_req_ids == {"other-load"}
    finally:
        connector.shutdown()
        sys.modules.pop(module_name, None)


def test_dma_staging_pool_reuses_and_evicts_within_budget() -> None:
    class Owner(bytearray):
        pass

    class TrackingCuda(MockCuda):
        def __init__(self) -> None:
            super().__init__()
            self.owners: list[weakref.ReferenceType[Owner]] = []

        def pin(self, size: int) -> PinnedBuffer:
            live_bytes = sum(len(owner) for ref in self.owners if (owner := ref()) is not None)
            assert live_bytes + size <= 8
            self.calls.append("pin")
            owner = Owner(size)
            self.owners.append(weakref.ref(owner))
            return PinnedBuffer(owner, memoryview(owner))

    cuda = TrackingCuda()
    dma = CudaDma(cuda, staging_max_bytes=8)
    slot4: Any = types.SimpleNamespace(
        arena_id=0, boot_epoch_id=7, payload_view=memoryview(bytearray(b"abcd"))
    )
    slot6: Any = types.SimpleNamespace(
        arena_id=0, boot_epoch_id=7, payload_view=memoryview(bytearray(b"123456"))
    )
    t4 = ByteTensor(bytearray(4))
    t6 = ByteTensor(bytearray(6))
    try:
        # First 4B transfer pins once; second 4B transfer reuses the pooled pinned buffer.
        dma.transfer(slot4, 4, [t4], load=True)
        dma.transfer(slot4, 4, [t4], load=True)
        assert cuda.calls.count("pin") == 1
        assert t4.data == b"abcd"

        # A 6B transfer exceeds remaining pooled room (4 + 6 > 8), so the idle 4B buffer is evicted.
        dma.transfer(slot6, 6, [t6], load=True)
        assert cuda.calls.count("pin") == 2
        assert t6.data == b"123456"
        assert dma._pooled_bytes == 6
    finally:
        dma.close()
        assert dma._pooled_bytes == 0


def test_torch_cuda_backend_falls_back_to_process_cudart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    import ctypes

    calls: list[str | None] = []

    class _Fn:
        argtypes: Any = None
        restype: Any = None

    def fake_cdll(name: str | None) -> Any:
        calls.append(name)
        if name == "libcudart.so.12":
            raise OSError("libcudart.so.12 not in LD_LIBRARY_PATH")
        return types.SimpleNamespace(cudaHostRegister=_Fn(), cudaHostUnregister=_Fn())

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    backend = TorchCudaBackend("cpu")
    assert calls == ["libcudart.so.12", None]
    assert backend._runtime is not None


def test_save_wakeup_permissions_and_transient_oserror_resilience() -> None:
    queue: Queue[int] = Queue()
    wakeup = SaveWakeup(lambda: queue.put_nowait(1))
    assert stat.S_IMODE(os.stat(wakeup.path).st_mode) == 0o600
    orig_recv = wakeup._socket.recv
    errored = False

    class FlakySock:
        def recv(self, bufsize: int) -> bytes:
            nonlocal errored
            if not errored:
                errored = True
                raise OSError("transient EINTR")
            return orig_recv(bufsize)

        def close(self) -> None:
            wakeup_sock.close()

    wakeup_sock = wakeup._socket
    wakeup._socket = FlakySock()  # type: ignore[assignment]
    wakeup.start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
            client.sendto(b"\x01", wakeup.path)
            assert queue.get(timeout=2) == 1
    finally:
        wakeup.close()


def test_update_state_after_alloc_bounds_and_idempotent_shutdown(
    connector_module: Any,
) -> None:
    connector = connector_module.VllmKvConnector(_config("/unused"), Role.SCHEDULER, None)
    released: list[int] = []
    connector._reader = types.SimpleNamespace(
        close=lambda: None,
        rank_trim_releases=0,
        release=lambda ranks, **_kwargs: released.append(len(ranks)),
    )
    try:
        for bad_tokens in (1, 6):
            req = _request()
            lookup = connector_module.Lookup(time.monotonic() + 10)
            lookup.complete((types.SimpleNamespace(blocks=(object(), object())),))
            connector._lookups[req.request_id] = lookup
            with pytest.raises(RuntimeError):
                connector.update_state_after_alloc(
                    req, types.SimpleNamespace(get_block_ids=lambda: ([0, 1],)), bad_tokens
                )
        connector._executor.submit(lambda: None).result(timeout=5)
        assert len(released) == 2
        connector.shutdown()
        # Second shutdown call must be a clean no-op.
        connector.shutdown()
    finally:
        connector.shutdown()


@pytest.mark.parametrize("direct", [True, False], ids=["direct-shm", "pinned-staging"])
def test_live_cuda_round_trip(
    short_work_dir: Path,
    direct: bool,
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a Linux NVIDIA CUDA host")
    import vllm
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    assert vllm.__version__ == "0.11.1"
    assert torch.__version__.split("+", 1)[0] == "2.9.0"
    server = _TieredServer(work_dir=short_work_dir, instance_id="u4-live", nvme_enabled=False)
    cfg = _config(str(server.sock_path))
    cfg.kv_transfer_config.kv_connector = "VllmKvConnector"
    cfg.kv_transfer_config.kv_connector_module_path = "kachedb.vllm.v1"
    cls = KVConnectorFactory.get_connector_class(cfg.kv_transfer_config)
    connector = cls(cfg, KVConnectorRole.SCHEDULER, None)
    device = torch.device("cuda:0")

    class PinnedOnly(TorchCudaBackend):
        def register(self, address: int, size: int) -> bool:
            return False

    backend_type = TorchCudaBackend if direct else PinnedOnly
    staging = 0 if direct else 1024
    write_backend = backend_type(device)
    writer = WorkerTransfers(KvControlClient(server.sock_path), "default", write_backend, staging)
    worker = WorkerTransfers(
        KvControlClient(server.sock_path), "default", backend_type(device), staging
    )
    with KvControlClient(server.sock_path) as control:
        try:
            src = torch.arange(16, device=device, dtype=torch.float16).reshape(2, 1, 2, 1, 4)
            dst = torch.zeros_like(src)
            tokens = (1, 2)
            writer.save(
                SaveRequest("save", (0,), connector._identities, tokens),
                0,
                (src,),
                write_backend.producer_event(),
                lambda: None,
            )
            ranks = (
                PrefixReader((control,), "default")
                .lookup(
                    connector._identities,
                    tokens,
                    time.monotonic() + 1,
                )
                .ranks
            )
            assert ranks and ranks[0].blocks
            assert not worker.load(LoadRequest("load", (0,), ranks), 0, (dst,))
            assert torch.equal(src, dst)
        finally:
            worker.close()
            writer.close()
            connector.shutdown()
            server.stop()
