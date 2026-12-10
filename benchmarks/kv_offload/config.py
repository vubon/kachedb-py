"""Pinned Llama-3.1-8B-Instruct capacity math, Suite A/B/C specs, and config validation (`C-08`)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum

MIB: int = 1024 * 1024
GIB: int = 1024 * 1024 * 1024

#: Frozen 4 KiB arena superblock (`C-02`).
SUPERBLOCK_BYTES: int = 4096
#: Frozen `Kv2MB` payload capacity (2 MiB) and RAM slot stride (2,052 KiB).
MAX_PAYLOAD_2MB: int = 2 * MIB
RAM_SLOT_STRIDE_2MB: int = SUPERBLOCK_BYTES + MAX_PAYLOAD_2MB  # 2,101,248 B
#: Base 4 KiB-aligned NVMe slot stride for `Kv2MB`.
NVME_SLOT_STRIDE_2MB_4K: int = SUPERBLOCK_BYTES + MAX_PAYLOAD_2MB  # 2,101,248 B

#: Canonical Milestone 4 hardware budgets (identical across baselines).
DEFAULT_GPU_KV_GIB: float = 24.0
DEFAULT_TOTAL_HOST_RAM_GIB: float = 32.0
DEFAULT_SGLANG_L2_GIB: float = 8.0
DEFAULT_PROMOTION_RESERVE_PCT: int = 10

#: Canonical superblock-inclusive `kv-ram-max-mb` budgets (`C-08`, §4 Milestone 4).
VLLM_KV_RAM_MAX_MB: int = 32833  # 16,384 exact 2 MiB slots = 32.00 GiB effective payload
SGLANG_KV_RAM_MAX_MB: int = 24625  # 12,288 exact 2 MiB slots = 24.00 GiB + 8.00 GiB L2 = 32.00 GiB
CANONICAL_CLASS_WEIGHTS_2MB: str = "64KB:0,256KB:0,2MB:100"

#: Standard Milestone 4 measurement protocol timings.
DEFAULT_WARMUP_SECONDS: int = 300  # 5 min
DEFAULT_RUN_DURATION_SECONDS: int = 600  # 10 min
DEFAULT_NUM_RUNS: int = 3

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


class BenchmarkConfigError(ValueError):
    """Raised when benchmark working-set, superblock, or server budgets fail validation."""


class EngineKind(str, Enum):
    """Supported isolated inference engines (`C-06`, `C-07`, `C-08`)."""

    VLLM = "vllm"
    SGLANG = "sglang"


class BaselineMode(str, Enum):
    """Four required Milestone 4 comparison baselines (`C-08`, §4 Milestone 4)."""

    VRAM_ONLY = "vram_only"
    KACHEDB_RAM_ONLY = "kachedb_ram_only"
    NATIVE_RAM_ONLY = "native_ram_only"
    KACHEDB_RAM_NVME = "kachedb_ram_nvme"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Pinned model geometry and exact KV byte math."""

    model_id: str
    dtype: str
    elem_bytes: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    block_size: int
    max_seq_len: int
    tp_size: int = 1

    @property
    def bytes_per_token(self) -> int:
        """Exact K+V bytes per token per TP rank: ``2 * L * (H_kv / TP) * D * elem``."""
        if self.num_kv_heads % self.tp_size != 0:
            raise BenchmarkConfigError("num_kv_heads must be divisible by tp_size")
        heads_per_rank = self.num_kv_heads // self.tp_size
        return 2 * self.num_layers * heads_per_rank * self.head_dim * self.elem_bytes

    @property
    def bytes_per_block(self) -> int:
        return self.bytes_per_token * self.block_size


LLAMA_3_1_8B_SPEC = ModelSpec(
    model_id="meta-llama/Llama-3.1-8B-Instruct",
    dtype="bfloat16",
    elem_bytes=2,
    num_layers=32,
    num_kv_heads=8,
    head_dim=128,
    block_size=16,
    max_seq_len=131_072,
    tp_size=1,
)


@dataclass(frozen=True, slots=True)
class ClassSlotMath:
    """Exact superblock-inclusive slot allocation math for a single size class (`C-02`)."""

    kv_ram_max_mb: int
    slot_stride_bytes: int
    max_payload_bytes: int
    slot_count: int
    total_arena_bytes: int
    effective_payload_bytes: int
    reserve_slots: int
    working_slots: int

    @property
    def effective_payload_gib(self) -> float:
        return self.effective_payload_bytes / GIB

    @property
    def working_payload_gib(self) -> float:
        return (self.working_slots * self.max_payload_bytes) / GIB

    @property
    def reserve_payload_gib(self) -> float:
        return (self.reserve_slots * self.max_payload_bytes) / GIB


def compute_class_slots(
    kv_ram_max_mb: int,
    *,
    slot_stride_bytes: int = RAM_SLOT_STRIDE_2MB,
    max_payload_bytes: int = MAX_PAYLOAD_2MB,
    nvme_enabled: bool = True,
    promotion_reserve_pct: int = DEFAULT_PROMOTION_RESERVE_PCT,
) -> ClassSlotMath:
    """Compute exact superblock-inclusive slot count and effective payload (`C-02`, `C-08`)."""
    budget_bytes = kv_ram_max_mb * MIB
    if budget_bytes <= SUPERBLOCK_BYTES:
        raise BenchmarkConfigError(
            f"kv_ram_max_mb={kv_ram_max_mb} cannot even hold 4 KiB superblock"
        )
    slot_count = (budget_bytes - SUPERBLOCK_BYTES) // slot_stride_bytes
    total_arena_bytes = SUPERBLOCK_BYTES + slot_count * slot_stride_bytes
    effective_payload_bytes = slot_count * max_payload_bytes
    reserve_slots = max(2, (slot_count * promotion_reserve_pct) // 100) if nvme_enabled else 0
    if slot_count < 4 + reserve_slots:
        raise BenchmarkConfigError(
            f"slot_count={slot_count} violates minimum 4 + reserve_slots ({4 + reserve_slots})"
        )
    return ClassSlotMath(
        kv_ram_max_mb=kv_ram_max_mb,
        slot_stride_bytes=slot_stride_bytes,
        max_payload_bytes=max_payload_bytes,
        slot_count=slot_count,
        total_arena_bytes=total_arena_bytes,
        effective_payload_bytes=effective_payload_bytes,
        reserve_slots=reserve_slots,
        working_slots=slot_count - reserve_slots,
    )


@dataclass(frozen=True, slots=True)
class EngineBudget:
    """Per-engine host RAM + VRAM budget ensuring exact 32.00 GiB parity (`C-08`)."""

    engine: EngineKind
    gpu_kv_gib: float
    engine_l2_host_gib: float
    kv_ram_max_mb: int
    class_weights: str
    slot_math: ClassSlotMath

    @property
    def total_effective_host_ram_gib(self) -> float:
        return self.engine_l2_host_gib + self.slot_math.effective_payload_gib


def vllm_budget(*, nvme_enabled: bool = True) -> EngineBudget:
    """Canonical Milestone 4 vLLM budget: 32,833 MiB -> 16,384 slots = 32.00 GiB."""
    return EngineBudget(
        engine=EngineKind.VLLM,
        gpu_kv_gib=DEFAULT_GPU_KV_GIB,
        engine_l2_host_gib=0.0,
        kv_ram_max_mb=VLLM_KV_RAM_MAX_MB,
        class_weights=CANONICAL_CLASS_WEIGHTS_2MB,
        slot_math=compute_class_slots(VLLM_KV_RAM_MAX_MB, nvme_enabled=nvme_enabled),
    )


def sglang_budget(*, nvme_enabled: bool = True) -> EngineBudget:
    """Canonical Milestone 4 SGLang budget: 8.00 GiB L2 + 24,625 MiB (12,288 slots = 24.00 GiB)."""
    return EngineBudget(
        engine=EngineKind.SGLANG,
        gpu_kv_gib=DEFAULT_GPU_KV_GIB,
        engine_l2_host_gib=DEFAULT_SGLANG_L2_GIB,
        kv_ram_max_mb=SGLANG_KV_RAM_MAX_MB,
        class_weights=CANONICAL_CLASS_WEIGHTS_2MB,
        slot_math=compute_class_slots(SGLANG_KV_RAM_MAX_MB, nvme_enabled=nvme_enabled),
    )


@dataclass(frozen=True, slots=True)
class SuiteSpec:
    """Capacity-aware multi-turn benchmark suite specification (`C-08`, §4 Milestone 4)."""

    name: str
    description: str
    num_sessions: int
    max_num_seqs: int
    shared_prefix_tokens: int
    unique_tokens_min: int
    unique_tokens_max: int
    template_tokens: int
    output_tokens: int
    nvme_cap_gib: int
    target_arrival_rate_rps: float
    model: ModelSpec = LLAMA_3_1_8B_SPEC

    @property
    def max_total_tokens_per_seq(self) -> int:
        return (
            self.shared_prefix_tokens
            + self.unique_tokens_max
            + self.template_tokens
            + self.output_tokens
        )

    @property
    def peak_active_gpu_kv_bytes(self) -> int:
        return self.max_num_seqs * self.max_total_tokens_per_seq * self.model.bytes_per_token

    @property
    def peak_active_gpu_kv_gib(self) -> float:
        return self.peak_active_gpu_kv_bytes / GIB

    def cached_effective_payload_bytes(self, *, use_max: bool = True) -> int:
        unique = self.unique_tokens_max if use_max else self.unique_tokens_min
        total_cached_tokens = self.shared_prefix_tokens + self.num_sessions * unique
        return total_cached_tokens * self.model.bytes_per_token

    def cached_on_disk_bytes(
        self, *, use_max: bool = True, file_align: int = SUPERBLOCK_BYTES
    ) -> int:
        unique = self.unique_tokens_max if use_max else self.unique_tokens_min
        total_cached_tokens = self.shared_prefix_tokens + self.num_sessions * unique
        blocks = (total_cached_tokens + self.model.block_size - 1) // self.model.block_size
        stride = ((file_align + self.model.bytes_per_block + file_align - 1) // file_align) * (
            file_align
        )
        return blocks * stride


SUITE_A = SuiteSpec(
    name="suite_a",
    description="Primary Multi-Turn Agent (16K, 64 sessions)",
    num_sessions=64,
    max_num_seqs=16,
    shared_prefix_tokens=4_096,
    unique_tokens_min=12_288,
    unique_tokens_max=12_288,
    template_tokens=0,
    output_tokens=256,
    nvme_cap_gib=128,
    target_arrival_rate_rps=1.5,
)

SUITE_B = SuiteSpec(
    name="suite_b",
    description="Long-Context (32K-64K, 16 sessions)",
    num_sessions=16,
    max_num_seqs=4,
    shared_prefix_tokens=4_096,
    unique_tokens_min=28_672,
    unique_tokens_max=61_440,
    template_tokens=0,
    output_tokens=256,
    nvme_cap_gib=160,
    target_arrival_rate_rps=0.5,
)

SUITE_C = SuiteSpec(
    name="suite_c",
    description="Executable Full 128K Context (<= 131,072 total tokens, 8 sessions)",
    num_sessions=8,
    max_num_seqs=1,
    shared_prefix_tokens=4_096,
    unique_tokens_min=125_952,
    unique_tokens_max=125_952,
    template_tokens=512,
    output_tokens=512,
    nvme_cap_gib=160,
    target_arrival_rate_rps=0.2,
)

SUITES: dict[str, SuiteSpec] = {
    SUITE_A.name: SUITE_A,
    SUITE_B.name: SUITE_B,
    SUITE_C.name: SUITE_C,
}


@dataclass(frozen=True, slots=True)
class BenchmarkManifest:
    """Reproducible manifest pinned per Milestone 4 benchmark campaign (`C-08`)."""

    suite: SuiteSpec
    engine: EngineKind
    baseline: BaselineMode
    model_revision_sha: str
    gpu_model: str
    nvme_model: str
    engine_image_digest: str
    budget: EngineBudget
    warmup_seconds: int = DEFAULT_WARMUP_SECONDS
    run_duration_seconds: int = DEFAULT_RUN_DURATION_SECONDS
    num_runs: int = DEFAULT_NUM_RUNS
    seed: int = 42


def validate_benchmark_config(
    manifest: BenchmarkManifest,
    *,
    server_stats: dict[str, str | int | float] | None = None,
) -> list[str]:
    """Validate superblock-inclusive RAM, VRAM, NVMe, and pinned-model invariants (`C-08`).

    Returns a list of informational validation summaries; raises
    :class:`BenchmarkConfigError` on any contract violation.
    """
    notes: list[str] = []
    model = manifest.suite.model
    budget = manifest.budget

    if model.model_id != LLAMA_3_1_8B_SPEC.model_id:
        raise BenchmarkConfigError(
            f"Expected pinned model {LLAMA_3_1_8B_SPEC.model_id!r}, got {model.model_id!r}"
        )
    if not _HEX40_RE.match(manifest.model_revision_sha):
        raise BenchmarkConfigError(
            "model_revision_sha must be a pinned 40-character lowercase hex HuggingFace commit SHA"
        )
    if model.bytes_per_token != 128 * 1024 or model.bytes_per_block != 2 * MIB:
        raise BenchmarkConfigError(
            f"Expected 128 KiB/token and 2 MiB/block, got "
            f"{model.bytes_per_token} B/tok, {model.bytes_per_block} B/blk"
        )

    # Verify exact 32.00 GiB effective host RAM parity and 24 GiB VRAM cap.
    if abs(budget.gpu_kv_gib - DEFAULT_GPU_KV_GIB) > 1e-6:
        raise BenchmarkConfigError(
            f"GPU KV budget must be exactly {DEFAULT_GPU_KV_GIB:.2f} GiB across baselines, "
            f"got {budget.gpu_kv_gib:.2f} GiB"
        )
    if abs(budget.total_effective_host_ram_gib - DEFAULT_TOTAL_HOST_RAM_GIB) > 1e-6:
        raise BenchmarkConfigError(
            f"Total effective host RAM must be exactly {DEFAULT_TOTAL_HOST_RAM_GIB:.2f} GiB, "
            f"got {budget.total_effective_host_ram_gib:.4f} GiB"
        )
    if budget.class_weights != CANONICAL_CLASS_WEIGHTS_2MB:
        raise BenchmarkConfigError(
            f"Expected class weights {CANONICAL_CLASS_WEIGHTS_2MB!r}, got {budget.class_weights!r}"
        )

    if manifest.engine is EngineKind.VLLM:
        if budget.kv_ram_max_mb != VLLM_KV_RAM_MAX_MB or budget.slot_math.slot_count != 16_384:
            raise BenchmarkConfigError(
                f"vLLM superblock-inclusive budget requires kv-ram-max-mb={VLLM_KV_RAM_MAX_MB} "
                f"(16,384 slots); got {budget.kv_ram_max_mb} ({budget.slot_math.slot_count} slots)"
            )
    else:
        if (
            abs(budget.engine_l2_host_gib - DEFAULT_SGLANG_L2_GIB) > 1e-6
            or budget.kv_ram_max_mb != SGLANG_KV_RAM_MAX_MB
            or budget.slot_math.slot_count != 12_288
        ):
            raise BenchmarkConfigError(
                f"SGLang superblock-inclusive budget requires {DEFAULT_SGLANG_L2_GIB:.2f} GiB L2 "
                f"+ kv-ram-max-mb={SGLANG_KV_RAM_MAX_MB} (12,288 slots); got "
                f"{budget.engine_l2_host_gib:.2f} GiB + {budget.kv_ram_max_mb} MiB "
                f"({budget.slot_math.slot_count} slots)"
            )

    # Verify Suite token ceiling & working set vs. Tier 2 / Tier 3 capacities.
    if manifest.suite.max_total_tokens_per_seq > model.max_seq_len:
        raise BenchmarkConfigError(
            f"{manifest.suite.name} max_total_tokens_per_seq="
            f"{manifest.suite.max_total_tokens_per_seq} exceeds model max_seq_len="
            f"{model.max_seq_len}"
        )
    if (
        manifest.suite.name == "suite_c"
        and manifest.suite.peak_active_gpu_kv_gib > budget.gpu_kv_gib
    ):
        raise BenchmarkConfigError(
            f"Suite C peak active GPU KV ({manifest.suite.peak_active_gpu_kv_gib:.2f} GiB) "
            f"exceeds {budget.gpu_kv_gib:.2f} GiB VRAM cap"
        )

    max_payload_gib = manifest.suite.cached_effective_payload_bytes(use_max=True) / GIB
    max_disk_gib = manifest.suite.cached_on_disk_bytes(use_max=True) / GIB
    if max_payload_gib <= budget.total_effective_host_ram_gib:
        raise BenchmarkConfigError(
            f"{manifest.suite.name} working set ({max_payload_gib:.2f} GiB) does not exceed "
            f"Tier 2 host RAM ({budget.total_effective_host_ram_gib:.2f} GiB); cannot exercise NVMe"
        )
    if max_disk_gib > manifest.suite.nvme_cap_gib:
        raise BenchmarkConfigError(
            f"{manifest.suite.name} on-disk footprint ({max_disk_gib:.2f} GiB) exceeds "
            f"nvme_cap_gib={manifest.suite.nvme_cap_gib}"
        )

    if manifest.num_runs < 1 or manifest.run_duration_seconds <= 0 or manifest.warmup_seconds < 0:
        raise BenchmarkConfigError("Benchmark protocol durations and num_runs must be valid")

    notes.append(
        f"{manifest.suite.name} ({manifest.engine.value}/{manifest.baseline.value}): "
        f"effective_ram={budget.total_effective_host_ram_gib:.2f} GiB "
        f"(slots={budget.slot_math.slot_count}), working_set={max_payload_gib:.2f} GiB, "
        f"on_disk={max_disk_gib:.2f} GiB <= {manifest.suite.nvme_cap_gib} GiB NVMe"
    )

    if server_stats is not None:
        kv_mode = str(server_stats.get("kv_mode", ""))
        proto_ver = int(server_stats.get("kv_proto_version", 0))
        if manifest.baseline is BaselineMode.KACHEDB_RAM_NVME and (
            proto_ver != 1 or kv_mode != "nvme"
        ):
            raise BenchmarkConfigError(
                f"KacheDB RAM+NVMe baseline requires kv_proto_version=1 & kv_mode='nvme', "
                f"got proto={proto_ver}, kv_mode={kv_mode!r}"
            )
        if manifest.baseline is BaselineMode.KACHEDB_RAM_ONLY and (
            proto_ver != 1 or kv_mode != "ram_only"
        ):
            raise BenchmarkConfigError(
                f"KacheDB RAM-only baseline requires kv_proto_version=1 & kv_mode='ram_only', "
                f"got proto={proto_ver}, kv_mode={kv_mode!r}"
            )
        notes.append(f"Live server verified: kv_proto_version={proto_ver}, kv_mode={kv_mode}")

    return notes


def render_kachedb_conf(
    manifest: BenchmarkManifest,
    *,
    unix_socket: str = "/var/run/kachedb/kachedb-kv.sock",
    shm_dir: str = "/dev/shm",
    nvme_dir: str = "/var/lib/kachedb/kv-nvme",
    bind: str = "127.0.0.1",
    port: int = 6380,
) -> str:
    """Render reproducible ``kachedb.conf`` matching superblock-inclusive budgets (`C-08`)."""
    nvme_on = manifest.baseline is BaselineMode.KACHEDB_RAM_NVME
    return "\n".join(
        [
            f"# Generated by kachedb-py benchmarks/kv_offload ({manifest.suite.name})",
            f"bind {bind}",
            f"port {port}",
            "workers 4",
            "pool-mb 64",
            "shm no",
            "snapshot no",
            "appendonly no",
            "kv-cache-enabled yes",
            f"kv-unix-socket {unix_socket}",
            f"kv-shm-dir {shm_dir}",
            f"kv-ram-max-mb {manifest.budget.kv_ram_max_mb}",
            f"kv-ram-class-weights {manifest.budget.class_weights}",
            "kv-ram-high-watermark 80",
            "kv-ram-low-watermark 65",
            f"kv-ram-promotion-reserve-pct {DEFAULT_PROMOTION_RESERVE_PCT}",
            "kv-metadata-max-mb 256",
            f"kv-nvme-enabled {'yes' if nvme_on else 'no'}",
            f"kv-nvme-dir {nvme_dir}",
            f"kv-nvme-max-gb {manifest.suite.nvme_cap_gib}",
            "kv-nvme-io-threads 2",
            "kv-nvme-direct-io yes",
            "kv-lease-ttl-ms 30000",
            "",
        ]
    )


def render_container_launch_cmd(
    manifest: BenchmarkManifest,
    *,
    exec_config_digest_hex: str,
    unix_socket: str = "/var/run/kachedb/kachedb-kv.sock",
    shm_dir: str = "/dev/shm",
    port: int = 8000,
    namespace: str = "bench_m4",
) -> list[str]:
    """Build out-of-process isolated Docker command for vLLM 0.11.1 or SGLang 0.5.3.post1."""
    if manifest.engine is EngineKind.VLLM:
        cmd = [
            "docker",
            "run",
            "--rm",
            "--gpus",
            "all",
            "--ipc=host",
            "--network=host",
            "-v",
            f"{unix_socket}:{unix_socket}",
            "-v",
            f"{shm_dir}:{shm_dir}",
            manifest.engine_image_digest,
            "vllm",
            "serve",
            manifest.suite.model.model_id,
            "--revision",
            manifest.model_revision_sha,
            "--dtype",
            manifest.suite.model.dtype,
            "--block-size",
            str(manifest.suite.model.block_size),
            "--max-model-len",
            str(manifest.suite.model.max_seq_len),
            "--max-num-seqs",
            str(manifest.suite.max_num_seqs),
            "--port",
            str(port),
        ]
        if manifest.baseline in (BaselineMode.KACHEDB_RAM_ONLY, BaselineMode.KACHEDB_RAM_NVME):
            kv_cfg = {
                "kv_connector": "VllmKvConnector",
                "kv_connector_module_path": "kachedb.vllm.v1",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "socket_path": unix_socket,
                    "namespace": namespace,
                    "weights_revision": manifest.model_revision_sha,
                    "exec_config_digest": exec_config_digest_hex,
                    "prefetch_wait_ms": 25,
                },
            }
            cmd.extend(
                [
                    "--scheduler-cls",
                    "kachedb.vllm.scheduler.KacheDBScheduler",
                    "--disable-hybrid-kv-cache-manager",
                    "--kv-transfer-config",
                    json.dumps(kv_cfg, separators=(",", ":")),
                ]
            )
        elif manifest.baseline is BaselineMode.NATIVE_RAM_ONLY:
            cmd.extend(["--cpu-offload-gb", str(int(DEFAULT_TOTAL_HOST_RAM_GIB))])
        return cmd

    # Stock SGLang 0.5.3.post1 (zero patches).
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        "--network=host",
        "-v",
        f"{unix_socket}:{unix_socket}",
        "-v",
        f"{shm_dir}:{shm_dir}",
        manifest.engine_image_digest,
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        manifest.suite.model.model_id,
        "--revision",
        manifest.model_revision_sha,
        "--dtype",
        manifest.suite.model.dtype,
        "--page-size",
        str(manifest.suite.model.block_size),
        "--context-length",
        str(manifest.suite.model.max_seq_len),
        "--max-running-requests",
        str(manifest.suite.max_num_seqs),
        "--port",
        str(port),
    ]
    if manifest.baseline in (BaselineMode.KACHEDB_RAM_ONLY, BaselineMode.KACHEDB_RAM_NVME):
        extra_cfg = {
            "backend_name": "kachedb",
            "module_path": "kachedb.sglang.hicache",
            "class_name": "SglangHiCacheConnector",
            "socket_path": unix_socket,
            "namespace": namespace,
            "weights_revision": manifest.model_revision_sha,
            "exec_config_digest": exec_config_digest_hex,
            "prefetch_wait_ms": 25,
        }
        cmd.extend(
            [
                "--enable-hierarchical-cache",
                "--hicache-size",
                str(int(DEFAULT_SGLANG_L2_GIB)),
                "--hicache-storage-backend",
                "dynamic",
                "--hicache-storage-backend-extra-config",
                json.dumps(extra_cfg, separators=(",", ":")),
            ]
        )
    elif manifest.baseline is BaselineMode.NATIVE_RAM_ONLY:
        cmd.extend(
            [
                "--enable-hierarchical-cache",
                "--hicache-size",
                str(int(DEFAULT_TOTAL_HOST_RAM_GIB)),
            ]
        )
    return cmd
