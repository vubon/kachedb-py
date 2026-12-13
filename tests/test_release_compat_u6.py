"""Unit 6 (`u6-benchmark-and-release-gate`) verification suite (`C-08`, Milestone 4).

Validates:
- Superblock-inclusive capacity math for vLLM (`32833 MiB` -> `16,384` slots = `32.00 GiB`)
  and SGLang (`8.00 GiB` L2 + `24625 MiB` -> `12,288` slots = `32.00 GiB`).
- Executable Suite A (16K), Suite B (32K-64K), and Suite C (131,072-token 128K) budgets.
- `HdrHistogram` percentile accuracy, deterministic Poisson multi-turn traces, and
  Gate 1 / Gate 2 three-way release-gate verifiers.
- Out-of-process HTTP SSE benchmark runner + CLI (`validate`, `render-configs`, `run`,
  `evaluate`) against a mock OpenAI server and live `kachedb-server` `KVSTATS`.
- Backward-compatibility (`C-08`): `pyproject.toml` packaging isolation, zero-dep core
  import check, untouched deprecated `kachedb/bindings/python`, and live `KacheClient`
  compatibility against a default `kv-cache-enabled no` `kachedb-server`.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from benchmarks.kv_offload import (
    LLAMA_3_1_8B_SPEC,
    SUITE_A,
    SUITE_B,
    SUITE_C,
    BaselineMode,
    BenchmarkConfigError,
    BenchmarkManifest,
    EngineKind,
    HdrHistogram,
    HistogramSummary,
    KvStatsDelta,
    RunMetrics,
    TurnCohort,
    aggregate_runs,
    check_output_equivalence,
    compute_class_slots,
    evaluate_gate1,
    evaluate_gate2,
    format_scorecard_markdown,
    generate_workload_trace,
    render_container_launch_cmd,
    render_kachedb_conf,
    sglang_budget,
    validate_benchmark_config,
    vllm_budget,
)
from benchmarks.kv_offload.runner import main as bench_main
from benchmarks.kv_offload.runner import run_protocol

from kachedb import KacheClient, __version__
from kachedb.kv import KvControlClient

if TYPE_CHECKING:
    from collections.abc import Iterator

SDK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SDK_ROOT.parent
DEFAULT_SERVER_BIN = REPO_ROOT / "kachedb" / "target" / "debug" / "kachedb-server"
PINNED_SHA = "0e9e39f249a16976918f6564b8830bc894c89659"
DUMMY_EXEC_DIGEST = "ab" * 32


# ─── 1. Superblock-Inclusive Budgets & Suite A/B/C Validation ─────────────────


def test_pinned_llama_geometry_and_superblock_inclusive_budgets() -> None:
    """Verify exact Milestone 4 byte math (`C-08`, §4 Milestone 4)."""
    assert LLAMA_3_1_8B_SPEC.bytes_per_token == 128 * 1024
    assert LLAMA_3_1_8B_SPEC.bytes_per_block == 2 * 1024 * 1024

    vb = vllm_budget(nvme_enabled=True)
    assert vb.kv_ram_max_mb == 32_833
    assert vb.slot_math.slot_count == 16_384
    assert vb.slot_math.total_arena_bytes == 34_426_851_328
    assert vb.slot_math.effective_payload_gib == pytest.approx(32.0, abs=1e-9)
    assert vb.total_effective_host_ram_gib == pytest.approx(32.0, abs=1e-9)
    assert vb.slot_math.reserve_slots == 1_638

    sb = sglang_budget(nvme_enabled=True)
    assert sb.engine_l2_host_gib == pytest.approx(8.0, abs=1e-9)
    assert sb.kv_ram_max_mb == 24_625
    assert sb.slot_math.slot_count == 12_288
    assert sb.slot_math.total_arena_bytes == 25_820_139_520
    assert sb.slot_math.effective_payload_gib == pytest.approx(24.0, abs=1e-9)
    assert sb.total_effective_host_ram_gib == pytest.approx(32.0, abs=1e-9)


def test_suites_a_b_c_capacity_and_startup_validation() -> None:
    """Verify Suite A/B/C footprints and reject invalid benchmark configurations."""
    gib = 1024**3
    assert SUITE_A.cached_effective_payload_bytes() / gib == pytest.approx(96.50, abs=1e-6)
    assert SUITE_A.cached_on_disk_bytes() / gib == pytest.approx(96.688476, abs=1e-4)
    assert SUITE_A.nvme_cap_gib == 128

    assert SUITE_B.cached_effective_payload_bytes(use_max=False) / gib == pytest.approx(
        56.50, abs=1e-6
    )
    assert SUITE_B.cached_effective_payload_bytes(use_max=True) / gib == pytest.approx(
        120.50, abs=1e-6
    )
    assert SUITE_B.nvme_cap_gib == 160

    assert SUITE_C.max_total_tokens_per_seq == 131_072
    assert SUITE_C.max_num_seqs == 1
    assert SUITE_C.peak_active_gpu_kv_gib == pytest.approx(16.0, abs=1e-9)
    assert SUITE_C.cached_effective_payload_bytes() / gib == pytest.approx(123.50, abs=1e-6)
    assert SUITE_C.cached_on_disk_bytes() / gib == pytest.approx(123.741210, abs=1e-4)

    for suite in (SUITE_A, SUITE_B, SUITE_C):
        for engine, budget in (
            (EngineKind.VLLM, vllm_budget()),
            (EngineKind.SGLANG, sglang_budget()),
        ):
            manifest = BenchmarkManifest(
                suite=suite,
                engine=engine,
                baseline=BaselineMode.KACHEDB_RAM_NVME,
                model_revision_sha=PINNED_SHA,
                gpu_model="NVIDIA-A100-SXM4-80GB",
                nvme_model="Samsung-PM9A3",
                engine_image_digest="sha256:deadbeef",
                budget=budget,
            )
            notes = validate_benchmark_config(
                manifest,
                server_stats={"kv_proto_version": 1, "kv_mode": "nvme"},
            )
            assert len(notes) == 2

    # Unpinned revision must be rejected.
    bad_rev = BenchmarkManifest(
        suite=SUITE_A,
        engine=EngineKind.VLLM,
        baseline=BaselineMode.KACHEDB_RAM_NVME,
        model_revision_sha="main",
        gpu_model="A100",
        nvme_model="NVMe",
        engine_image_digest="img",
        budget=vllm_budget(),
    )
    with pytest.raises(BenchmarkConfigError, match="40-character"):
        validate_benchmark_config(bad_rev)

    # Misconfigured live kv_mode must fail fast.
    good_manifest = BenchmarkManifest(
        suite=SUITE_C,
        engine=EngineKind.SGLANG,
        baseline=BaselineMode.KACHEDB_RAM_NVME,
        model_revision_sha=PINNED_SHA,
        gpu_model="A100",
        nvme_model="NVMe",
        engine_image_digest="img",
        budget=sglang_budget(),
    )
    with pytest.raises(BenchmarkConfigError, match="kv_mode='nvme'"):
        validate_benchmark_config(
            good_manifest, server_stats={"kv_proto_version": 1, "kv_mode": "ram_only"}
        )

    # Tiny class budget rejected.
    with pytest.raises(BenchmarkConfigError, match="slot_count"):
        compute_class_slots(4, nvme_enabled=True)


def test_render_configs_and_out_of_process_isolation() -> None:
    """Verify rendered `kachedb.conf` and container commands stay out-of-process."""
    for engine, budget in (
        (EngineKind.VLLM, vllm_budget()),
        (EngineKind.SGLANG, sglang_budget()),
    ):
        manifest = BenchmarkManifest(
            suite=SUITE_A,
            engine=engine,
            baseline=BaselineMode.KACHEDB_RAM_NVME,
            model_revision_sha=PINNED_SHA,
            gpu_model="A100",
            nvme_model="NVMe",
            engine_image_digest="kachedb-test:pinned",
            budget=budget,
        )
        conf = render_kachedb_conf(manifest)
        assert f"kv-ram-max-mb {budget.kv_ram_max_mb}" in conf
        assert "kv-ram-class-weights 64KB:0,256KB:0,2MB:100" in conf
        assert "kv-nvme-enabled yes" in conf
        assert "kv-nvme-max-gb 128" in conf

        cmd = render_container_launch_cmd(manifest, exec_config_digest_hex=DUMMY_EXEC_DIGEST)
        assert cmd[0] == "docker"
        joined = " ".join(cmd)
        if engine is EngineKind.VLLM:
            assert "VllmKvConnector" in joined
            assert "SglangHiCacheConnector" not in joined
        else:
            assert "SglangHiCacheConnector" in joined
            assert "VllmKvConnector" not in joined


# ─── 2. HDR Histograms, Traces & Gate 1 / Gate 2 Verifiers ────────────────────


def test_hdr_histogram_accuracy_and_merge() -> None:
    h1 = HdrHistogram()
    h2 = HdrHistogram()
    for i in range(1, 501):
        h1.record(float(i))
    for i in range(501, 1001):
        h2.record(float(i))
    h1.merge(h2)
    summary = h1.summary()
    assert summary.count == 1000
    assert summary.min_val == 1.0
    assert summary.max_val == 1000.0
    assert summary.p50 == pytest.approx(500.0, rel=0.01)
    assert summary.p95 == pytest.approx(950.0, rel=0.01)
    assert summary.p99 == pytest.approx(990.0, rel=0.01)


def test_deterministic_workload_traces_and_cohorts() -> None:
    t1 = generate_workload_trace(SUITE_C, seed=7, duration_seconds=600.0, max_requests=24)
    t2 = generate_workload_trace(SUITE_C, seed=7, duration_seconds=600.0, max_requests=24)
    assert t1 == t2
    assert len(t1) == 24
    assert all(turn.prompt_tokens + turn.max_output_tokens <= 131_072 for turn in t1)
    cohorts = {turn.cohort for turn in t1}
    assert TurnCohort.COLD in cohorts
    assert TurnCohort.TIER3_WARM in cohorts


def _make_report(
    *,
    baseline: str,
    tier3_p95: float,
    tpot_p99: float,
    spills: int = 0,
    digest_suffix: str = "ok",
) -> Any:
    runs = [
        RunMetrics(
            run_index=i + 1,
            duration_seconds=600.0,
            completed_requests=100,
            total_output_tokens=25_600,
            overall_ttft_ms=HistogramSummary(
                100, 10.0, 50.0, tier3_p95 * 1.1, 300.0, 400.0, 500.0, 80.0
            ),
            tier3_cohort_ttft_ms=HistogramSummary(
                60,
                10.0,
                tier3_p95 * 0.7,
                tier3_p95,
                tier3_p95 * 1.2,
                tier3_p95 * 1.3,
                500.0,
                tier3_p95 * 0.75,
            ),
            decode_tpot_ms=HistogramSummary(
                25_600, 8.0, 12.0, 14.0, tpot_p99, tpot_p99 * 1.05, 25.0, 12.5
            ),
            kv_stats_delta=KvStatsDelta(
                kv_mode="nvme" if spills > 0 else "ram_only",
                active_spills_delta=spills,
                promotions_delta=spills,
                promotions_leased_delta=spills,
                evictions_ram_delta=0,
                evictions_nvme_delta=0,
                nvme_io_errors_delta=0,
                end_active_leases=0,
                nvme_device_read_us_p50=200.0,
                nvme_device_read_us_p95=320.0,
                nvme_device_read_us_p99=390.0,
                promote_e2e_us_p50=450.0,
                promote_e2e_us_p95=700.0,
                promote_e2e_us_p99=900.0,
            ),
            output_digests={"req-1": f"sha-{digest_suffix}", "req-2": f"sha2-{digest_suffix}"},
        )
        for i in range(3)
    ]
    return aggregate_runs(
        suite_name="suite_a",
        engine="vllm",
        baseline=baseline,
        model_revision_sha=PINNED_SHA,
        effective_host_ram_gib=32.0,
        gpu_kv_gib=24.0,
        runs=runs,
    )


def test_gate1_and_gate2_pass_and_fail_conditions() -> None:
    vram = _make_report(baseline="vram_only", tier3_p95=1000.0, tpot_p99=15.0)
    k_ram = _make_report(baseline="kachedb_ram_only", tier3_p95=800.0, tpot_p99=15.0)
    n_ram = _make_report(baseline="native_ram_only", tier3_p95=750.0, tpot_p99=15.1)
    k_nvme = _make_report(baseline="kachedb_ram_nvme", tier3_p95=300.0, tpot_p99=15.2, spills=50)

    g1 = evaluate_gate1(k_ram, k_nvme)
    assert g1.passed is True
    assert g1.tpot_p99_delta_pct < 2.0
    assert g1.active_spills_total == 150

    equiv = check_output_equivalence(vram.runs[0].output_digests, k_nvme.runs[0].output_digests)
    assert equiv.passed is True

    g2 = evaluate_gate2(
        ram_nvme=k_nvme,
        vram_only=vram,
        kachedb_ram_only=k_ram,
        native_ram_only=n_ram,
        output_equivalence=equiv,
    )
    assert g2.passed is True
    assert all(c.reduction_pct >= 40.0 for c in g2.comparisons)

    md = format_scorecard_markdown(reports=(vram, k_ram, n_ram, k_nvme), gate1=g1, gate2=g2)
    assert "Gate 1" in md and "PASS" in md and "vs `native_ram_only`" in md

    # Gate 1 must fail if TPOT regression >= 2% or active_spills == 0.
    bad_tpot = _make_report(baseline="kachedb_ram_nvme", tier3_p95=300.0, tpot_p99=15.5, spills=50)
    assert evaluate_gate1(k_ram, bad_tpot).passed is False
    no_spills = _make_report(baseline="kachedb_ram_nvme", tier3_p95=300.0, tpot_p99=15.0, spills=0)
    assert evaluate_gate1(k_ram, no_spills).passed is False

    # Gate 2 must fail if ANY baseline reduction < 40% or output mismatches.
    weak_nvme = _make_report(baseline="kachedb_ram_nvme", tier3_p95=500.0, tpot_p99=15.1, spills=50)
    assert (
        evaluate_gate2(
            ram_nvme=weak_nvme,
            vram_only=vram,
            kachedb_ram_only=k_ram,
            native_ram_only=n_ram,
            output_equivalence=equiv,
        ).passed
        is False
    )
    bad_equiv = check_output_equivalence(
        vram.runs[0].output_digests,
        _make_report(
            baseline="kachedb_ram_nvme",
            tier3_p95=300.0,
            tpot_p99=15.1,
            spills=50,
            digest_suffix="drift",
        )
        .runs[0]
        .output_digests,
    )
    assert bad_equiv.passed is False
    assert (
        evaluate_gate2(
            ram_nvme=k_nvme,
            vram_only=vram,
            kachedb_ram_only=k_ram,
            native_ram_only=n_ram,
            output_equivalence=bad_equiv,
        ).passed
        is False
    )


# ─── 3. Mock SSE Runner + CLI End-to-End ──────────────────────────────────────


def test_http_sse_runner_and_cli_subcommands(tmp_path: Path) -> None:
    """Exercise streaming SSE TTFT/TPOT capture and CLI validate/render/evaluate."""

    class _MockSseHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("Hello", " world", "!"):
                chunk = json.dumps({"choices": [{"text": tok}]}).encode("utf-8")
                self.wfile.write(b"data: " + chunk + b"\n\n")
                self.wfile.flush()
                time.sleep(0.002)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSseHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        manifest = BenchmarkManifest(
            suite=SUITE_A,
            engine=EngineKind.VLLM,
            baseline=BaselineMode.VRAM_ONLY,
            model_revision_sha=PINNED_SHA,
            gpu_model="MockGPU",
            nvme_model="MockNVMe",
            engine_image_digest="mock:pinned",
            budget=vllm_budget(nvme_enabled=False),
            warmup_seconds=0,
            run_duration_seconds=5,
            num_runs=2,
            seed=11,
        )
        agg = run_protocol(
            manifest,
            base_url=f"http://127.0.0.1:{port}",
            max_requests_per_run=4,
            real_time_pacing=False,
            prompt_token_cap=32,
        )
        assert len(agg.runs) == 2
        assert all(r.completed_requests == 4 for r in agg.runs)
        assert all(r.total_output_tokens == 12 for r in agg.runs)
        assert agg.overall_ttft_p50_ms.mean > 0.0
        assert agg.decode_tpot_p50_ms.mean > 0.0

        # Exercise CLI `validate`, `render-configs`, and `evaluate`.
        assert (
            bench_main(
                [
                    "validate",
                    "--suite",
                    "suite_c",
                    "--engine",
                    "sglang",
                    "--baseline",
                    "kachedb_ram_nvme",
                    "--model-revision",
                    PINNED_SHA,
                ]
            )
            == 0
        )
        cfg_dir = tmp_path / "cfgs"
        assert (
            bench_main(
                [
                    "render-configs",
                    "--suite",
                    "suite_c",
                    "--engine",
                    "sglang",
                    "--baseline",
                    "kachedb_ram_nvme",
                    "--model-revision",
                    PINNED_SHA,
                    "--exec-config-digest",
                    DUMMY_EXEC_DIGEST,
                    "--out-dir",
                    str(cfg_dir),
                ]
            )
            == 0
        )
        assert (cfg_dir / "kachedb_suite_c_sglang.conf").is_file()
        assert (cfg_dir / "launch_suite_c_sglang.json").is_file()

        paths: dict[str, Path] = {}
        for name, rep in (
            ("vram", _make_report(baseline="vram_only", tier3_p95=1000.0, tpot_p99=15.0)),
            ("kram", _make_report(baseline="kachedb_ram_only", tier3_p95=800.0, tpot_p99=15.0)),
            ("nram", _make_report(baseline="native_ram_only", tier3_p95=750.0, tpot_p99=15.0)),
            (
                "knvme",
                _make_report(
                    baseline="kachedb_ram_nvme", tier3_p95=280.0, tpot_p99=15.1, spills=40
                ),
            ),
        ):
            p = tmp_path / f"{name}.json"
            p.write_text(json.dumps(rep.to_dict()), encoding="utf-8")
            paths[name] = p

        scorecard = tmp_path / "scorecard.md"
        rc = bench_main(
            [
                "evaluate",
                "--vram-only",
                str(paths["vram"]),
                "--kachedb-ram-only",
                str(paths["kram"]),
                "--native-ram-only",
                str(paths["nram"]),
                "--kachedb-ram-nvme",
                str(paths["knvme"]),
                "--scorecard-md",
                str(scorecard),
            ]
        )
        assert rc == 0
        assert "PASS" in scorecard.read_text(encoding="utf-8")
    finally:
        srv.shutdown()
        srv.server_close()


# ─── 4. C-08 Packaging Isolation & Deprecated Bindings Gate ───────────────────


def _load_pyproject(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        return tomllib.loads(text)
    try:
        import tomli  # type: ignore[import-not-found]

        loaded: dict[str, Any] = tomli.loads(text)
        return loaded
    except ImportError:
        # Minimal stdlib fallback for Python 3.10 without tomli installed.
        import ast

        section = ""
        data: dict[str, Any] = {"project": {"dependencies": [], "optional-dependencies": {}}}
        buf: list[str] = []
        active_key: str | None = None
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if active_key is not None:
                buf.append(line)
                if line.endswith("]"):
                    val = ast.literal_eval(" ".join(buf))
                    if section == "project":
                        data["project"][active_key] = val
                    elif section == "project.optional-dependencies":
                        data["project"]["optional-dependencies"][active_key] = val
                    active_key = None
                    buf.clear()
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip()
                continue
            if section in ("project", "project.optional-dependencies") and "=" in line:
                k, v = [p.strip() for p in line.split("=", 1)]
                if v.startswith("[") and not v.endswith("]"):
                    active_key = k
                    buf = [v]
                elif v.startswith("["):
                    val = ast.literal_eval(v)
                    if section == "project":
                        data["project"][k] = val
                    else:
                        data["project"]["optional-dependencies"][k] = val
        return data


def test_c08_packaging_isolation_and_version_parity() -> None:
    """Verify decoupled `[vllm]` / `[sglang]` extras, numpy-only core, and version parity."""
    pyproject = _load_pyproject(SDK_ROOT / "pyproject.toml")
    assert pyproject["project"]["dependencies"] == ["numpy>=1.24"]
    extras = pyproject["project"]["optional-dependencies"]
    assert extras["kv"] == ["blake3>=1.0.0"]
    assert extras["vllm"] == ["blake3>=1.0.0"]
    assert extras["sglang"] == ["blake3>=1.0.0"]
    all_extra_specs = [spec for specs in extras.values() for spec in specs]
    assert not any(
        spec.startswith(("vllm==", "sglang==", "torch==")) for spec in all_extra_specs
    ), f"Host runtimes must not be hard-pinned in pyproject.toml: {all_extra_specs}"
    assert __version__ == "0.6.0"

    # Core `kachedb` must import cleanly with torch/vllm/sglang/blake3 blocked.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "for m in ('torch', 'vllm', 'sglang', 'blake3'):\n"
            "    sys.modules[m] = None\n"
            "import kachedb\n"
            "assert hasattr(kachedb, 'KacheClient')\n"
            "assert hasattr(kachedb, 'AsyncKacheClient')\n",
        ],
        check=True,
        timeout=5,
    )

    # Deprecated `kachedb/bindings/python` must have zero feature changes since v0.5.0.
    kachedb_repo = REPO_ROOT / "kachedb"
    if (kachedb_repo / ".git").exists():
        diff = subprocess.run(
            [
                "git",
                "-C",
                str(kachedb_repo),
                "diff",
                "--name-only",
                "v0.5.0..HEAD",
                "--",
                "bindings/python",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if diff.returncode == 0:
            assert diff.stdout.strip() == "", (
                f"Deprecated kachedb/bindings/python must remain untouched, got: {diff.stdout}"
            )


# ─── 5. Live Server C-08 Backward-Compatibility Gate ──────────────────────────


def _server_bin() -> Path:
    env_bin = os.environ.get("KACHEDB_SERVER_BIN")
    path = Path(env_bin) if env_bin else DEFAULT_SERVER_BIN
    if not path.is_file() or not os.access(path, os.X_OK):
        if env_bin:
            pytest.fail(f"KACHEDB_SERVER_BIN is not executable at {path}")
        pytest.skip(f"kachedb-server binary not found at {path}")
    return path.resolve()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_tcp(port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"TCP port {port} did not open within {timeout}s")


@pytest.fixture()
def compat_dir() -> Iterator[Path]:
    d = Path(tempfile.mkdtemp(prefix=f"kdb_u6_{os.getpid()}_"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_live_c08_kachedb_mcp_and_proxy_compat_with_default_kv_disabled(
    compat_dir: Path,
) -> None:
    """Boot default `kv-cache-enabled no` + `--no-shm` server; verify KacheClient & 0 SHM files."""
    port = _free_port()
    shm_dir = compat_dir / "empty_shm"
    shm_dir.mkdir(parents=True, exist_ok=True)
    conf = compat_dir / "default.conf"
    conf.write_text(
        f"bind 127.0.0.1\nport {port}\nworkers 1\npool-mb 8\n"
        f"shm no\nsnapshot no\nappendonly no\nkv-shm-dir {shm_dir}\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [str(_server_bin()), "--config", str(conf), "--no-shm"],
        cwd=compat_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_tcp(port)
        assert list(shm_dir.iterdir()) == []

        with KacheClient(host="127.0.0.1", port=port) as client:
            assert client.ping() in ("PONG", b"PONG")
            info_srv = client._execute("INFO", "server")
            assert isinstance(info_srv, bytes)
            assert re.search(rb"kachedb_version:0\.7\.\d+", info_srv) is not None
            assert b"# KVCache" not in info_srv

            info_kv = client._execute("INFO", "kvcache")
            assert isinstance(info_kv, bytes)
            assert b"# KVCache\r\n" in info_kv
            assert b"kv_mode:disabled\r\n" in info_kv

            # kachedb-mcp KV & atomic MSET path.
            assert client.set("u6:k", b"val") is True
            assert client.get("u6:k") == b"val"
            assert client.mset({"u6:m1": b"a", "u6:m2": b"b"}) is True
            assert client.mget("u6:m1", "u6:m2") == [b"a", b"b"]

            # kachedb-proxy vector TCP path.
            assert client.vindex_create("u6_idx", dim=4, metric="COSINE") is True
            vec_bytes = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).tobytes()
            assert client.vadd("u6_idx", "doc1", vec_bytes, payload=b"hello") is True
            hits = client.vsearch("u6_idx", vec_bytes, top_k=1)
            assert len(hits) == 1
            assert hits[0].id in ("doc1", b"doc1")

        # KvControlClient against disabled/missing Unix socket degrades silently.
        with KvControlClient(compat_dir / "missing.sock") as kv_cli:
            hello = kv_cli.hello()
            assert hello.kv_mode == "disabled"

        assert list(shm_dir.iterdir()) == []
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
