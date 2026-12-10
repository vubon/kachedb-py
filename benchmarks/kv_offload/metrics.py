"""HDR latency histograms, multi-run ``(mean ± stddev)`` aggregation, and ``KVSTATS`` scraping."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from kachedb import KacheClient
from kachedb.kv import KvControlClient

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class HistogramSummary:
    """Exact percentile summary produced by :class:`HdrHistogram`."""

    count: int
    min_val: float
    p50: float
    p95: float
    p99: float
    p999: float
    max_val: float
    mean: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HistogramSummary:
        return cls(
            count=int(data["count"]),
            min_val=float(data["min_val"]),
            p50=float(data["p50"]),
            p95=float(data["p95"]),
            p99=float(data["p99"]),
            p999=float(data["p999"]),
            max_val=float(data["max_val"]),
            mean=float(data["mean"]),
        )


class HdrHistogram:
    """High-Dynamic-Range (log-linear) latency histogram with exact ``p50``/``p95``/``p99``.

    Stores non-negative values scaled to integer micro-units in logarithmic buckets
    with ``2 ** sub_bucket_bits`` linear sub-buckets per power of two, achieving
    ``< 0.1%`` relative error across 10+ orders of magnitude while remaining pure
    Python with zero external dependencies.
    """

    def __init__(self, *, scale: float = 1_000.0, sigfigs: int = 3) -> None:
        if scale <= 0:
            raise ValueError("scale must be > 0")
        if not (1 <= sigfigs <= 4):
            raise ValueError("sigfigs must be in 1..4")
        self._scale = scale
        self._sigfigs = sigfigs
        # 10**sigfigs sub-buckets per decade -> power-of-two sub-bucket width >= 2 * 10**sigfigs.
        sub_bucket_count = 1 << math.ceil(math.log2(2 * (10**sigfigs)))
        self._sub_bucket_half = sub_bucket_count // 2
        self._sub_bucket_bits = int(math.log2(sub_bucket_count))
        self._buckets: dict[int, int] = {}
        self._count: int = 0
        self._sum: float = 0.0
        self._min: float = math.inf
        self._max: float = 0.0

    def _encode_bucket(self, scaled_int: int) -> int:
        if scaled_int < (1 << self._sub_bucket_bits):
            return scaled_int
        shift = scaled_int.bit_length() - self._sub_bucket_bits
        # Quantize down to bucket representative for deterministic decoding.
        return ((shift + 1) << (self._sub_bucket_bits - 1)) | (
            (scaled_int >> shift) - self._sub_bucket_half
        )

    def _decode_bucket_midpoint(self, key: int) -> float:
        if key < (1 << self._sub_bucket_bits):
            return key / self._scale
        bucket_idx = (key >> (self._sub_bucket_bits - 1)) - 1
        sub_idx = (key & (self._sub_bucket_half - 1)) + self._sub_bucket_half
        low = sub_idx << bucket_idx
        width = 1 << bucket_idx
        return (low + width / 2.0) / self._scale

    def record(self, value: float, count: int = 1) -> None:
        """Record ``count`` observations of non-negative ``value``."""
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"HdrHistogram requires finite non-negative value, got {value!r}")
        if count <= 0:
            raise ValueError(f"count must be > 0, got {count!r}")
        scaled = round(value * self._scale)
        bucket_key = self._encode_bucket(scaled)
        self._buckets[bucket_key] = self._buckets.get(bucket_key, 0) + count
        self._count += count
        self._sum += value * count
        if value < self._min:
            self._min = value
        if value > self._max:
            self._max = value

    def merge(self, other: HdrHistogram) -> None:
        if other._scale != self._scale or other._sigfigs != self._sigfigs:
            raise ValueError("Cannot merge HdrHistograms with different scale/sigfigs")
        if other._count == 0:
            return
        for k, c in other._buckets.items():
            self._buckets[k] = self._buckets.get(k, 0) + c
        self._count += other._count
        self._sum += other._sum
        if other._min < self._min:
            self._min = other._min
        if other._max > self._max:
            self._max = other._max

    @property
    def count(self) -> int:
        return self._count

    def percentile(self, p: float) -> float:
        """Return value at percentile ``p`` (``0.0 <= p <= 100.0``)."""
        if not (0.0 <= p <= 100.0):
            raise ValueError(f"percentile must be in [0, 100], got {p}")
        if self._count == 0:
            return 0.0
        if p == 0.0:
            return self._min
        if p == 100.0:
            return self._max
        target = math.ceil((p / 100.0) * self._count)
        seen = 0
        for key in sorted(self._buckets):
            seen += self._buckets[key]
            if seen >= target:
                val = self._decode_bucket_midpoint(key)
                return min(max(val, self._min), self._max)
        return self._max

    def summary(self) -> HistogramSummary:
        if self._count == 0:
            return HistogramSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return HistogramSummary(
            count=self._count,
            min_val=self._min,
            p50=self.percentile(50.0),
            p95=self.percentile(95.0),
            p99=self.percentile(99.0),
            p999=self.percentile(99.9),
            max_val=self._max,
            mean=self._sum / self._count,
        )


@dataclass(frozen=True, slots=True)
class MeanStd:
    """``(mean ± stddev)`` summary across independent benchmark runs."""

    mean: float
    stddev: float
    values: tuple[float, ...]

    @classmethod
    def from_values(cls, values: Sequence[float]) -> MeanStd:
        vals = tuple(float(v) for v in values)
        if not vals:
            return cls(0.0, 0.0, ())
        mean = sum(vals) / len(vals)
        if len(vals) == 1:
            return cls(mean, 0.0, vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        return cls(mean, math.sqrt(var), vals)

    @property
    def relative_stddev_pct(self) -> float:
        if self.mean == 0.0:
            return 0.0
        return (self.stddev / abs(self.mean)) * 100.0

    def format(self, unit: str = "", precision: int = 2) -> str:
        suffix = f" {unit}" if unit else ""
        return f"{self.mean:.{precision}f} ± {self.stddev:.{precision}f}{suffix}"

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "stddev": self.stddev, "values": list(self.values)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeanStd:
        return cls(
            mean=float(data["mean"]),
            stddev=float(data["stddev"]),
            values=tuple(float(v) for v in data["values"]),
        )


@dataclass(frozen=True, slots=True)
class KvStatsSnapshot:
    """Relevant ``INFO kvcache`` / ``KVSTATS`` telemetry fields scraped from ``kachedb-server``."""

    kv_mode: str
    kv_active_leases: int
    kv_spills_total: int
    kv_promotions_total: int
    kv_promotions_leased_total: int
    kv_evictions_ram_total: int
    kv_evictions_nvme_total: int
    kv_nvme_runtime_io_errors: int
    kv_nvme_device_read_us_p50: float
    kv_nvme_device_read_us_p95: float
    kv_nvme_device_read_us_p99: float
    kv_promote_e2e_us_p50: float
    kv_promote_e2e_us_p95: float
    kv_promote_e2e_us_p99: float

    @classmethod
    def from_raw(cls, raw: dict[str, str | int | float]) -> KvStatsSnapshot:
        return cls(
            kv_mode=str(raw.get("kv_mode", "disabled")),
            kv_active_leases=int(raw.get("kv_active_leases", 0)),
            kv_spills_total=int(raw.get("kv_spills_total", 0)),
            kv_promotions_total=int(raw.get("kv_promotions_total", 0)),
            kv_promotions_leased_total=int(raw.get("kv_promotions_leased_total", 0)),
            kv_evictions_ram_total=int(raw.get("kv_evictions_ram_total", 0)),
            kv_evictions_nvme_total=int(raw.get("kv_evictions_nvme_total", 0)),
            kv_nvme_runtime_io_errors=int(raw.get("kv_nvme_runtime_io_errors", 0)),
            kv_nvme_device_read_us_p50=float(raw.get("kv_nvme_device_read_us_p50", 0.0)),
            kv_nvme_device_read_us_p95=float(raw.get("kv_nvme_device_read_us_p95", 0.0)),
            kv_nvme_device_read_us_p99=float(raw.get("kv_nvme_device_read_us_p99", 0.0)),
            kv_promote_e2e_us_p50=float(raw.get("kv_promote_e2e_us_p50", 0.0)),
            kv_promote_e2e_us_p95=float(raw.get("kv_promote_e2e_us_p95", 0.0)),
            kv_promote_e2e_us_p99=float(raw.get("kv_promote_e2e_us_p99", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class KvStatsDelta:
    """Delta of server counters and end-of-run sliding histograms across one run."""

    kv_mode: str
    active_spills_delta: int
    promotions_delta: int
    promotions_leased_delta: int
    evictions_ram_delta: int
    evictions_nvme_delta: int
    nvme_io_errors_delta: int
    end_active_leases: int
    nvme_device_read_us_p50: float
    nvme_device_read_us_p95: float
    nvme_device_read_us_p99: float
    promote_e2e_us_p50: float
    promote_e2e_us_p95: float
    promote_e2e_us_p99: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KvStatsDelta:
        return cls(**data)


def compute_kv_stats_delta(before: KvStatsSnapshot, after: KvStatsSnapshot) -> KvStatsDelta:
    """Compute counter deltas and capture end-of-run 60s NVMe/promotion histograms."""
    return KvStatsDelta(
        kv_mode=after.kv_mode,
        active_spills_delta=max(0, after.kv_spills_total - before.kv_spills_total),
        promotions_delta=max(0, after.kv_promotions_total - before.kv_promotions_total),
        promotions_leased_delta=max(
            0, after.kv_promotions_leased_total - before.kv_promotions_leased_total
        ),
        evictions_ram_delta=max(0, after.kv_evictions_ram_total - before.kv_evictions_ram_total),
        evictions_nvme_delta=max(0, after.kv_evictions_nvme_total - before.kv_evictions_nvme_total),
        nvme_io_errors_delta=max(
            0, after.kv_nvme_runtime_io_errors - before.kv_nvme_runtime_io_errors
        ),
        end_active_leases=after.kv_active_leases,
        nvme_device_read_us_p50=after.kv_nvme_device_read_us_p50,
        nvme_device_read_us_p95=after.kv_nvme_device_read_us_p95,
        nvme_device_read_us_p99=after.kv_nvme_device_read_us_p99,
        promote_e2e_us_p50=after.kv_promote_e2e_us_p50,
        promote_e2e_us_p95=after.kv_promote_e2e_us_p95,
        promote_e2e_us_p99=after.kv_promote_e2e_us_p99,
    )


def _parse_kv_stats_text(text: str) -> dict[str, str | int | float]:
    parsed: dict[str, str | int | float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        key, val = s.split(":", 1)
        val_s = val.strip()
        try:
            parsed[key.strip()] = int(val_s)
        except ValueError:
            try:
                parsed[key.strip()] = float(val_s)
            except ValueError:
                parsed[key.strip()] = val_s
    return parsed


def scrape_kv_stats(
    *,
    unix_socket: str | Path | None = None,
    tcp_host: str = "127.0.0.1",
    tcp_port: int | None = None,
) -> KvStatsSnapshot:
    """Scrape ``KVSTATS`` from ``kachedb-server`` over AF_UNIX or read-only TCP."""
    if unix_socket is not None:
        with KvControlClient(unix_socket, namespace="default") as client:
            return KvStatsSnapshot.from_raw(client.stats())
    if tcp_port is not None:
        with KacheClient(host=tcp_host, port=tcp_port) as client:
            raw = client._execute("KVSTATS")
            text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            return KvStatsSnapshot.from_raw(_parse_kv_stats_text(text))
    raise ValueError("Provide either unix_socket or tcp_port to scrape KVSTATS")


@dataclass(frozen=True, slots=True)
class RunMetrics:
    """Metrics captured for a single timed benchmark run."""

    run_index: int
    duration_seconds: float
    completed_requests: int
    total_output_tokens: int
    overall_ttft_ms: HistogramSummary
    tier3_cohort_ttft_ms: HistogramSummary
    decode_tpot_ms: HistogramSummary
    dma_path: str = "none"
    kv_stats_delta: KvStatsDelta | None = None
    output_digests: dict[str, str] = field(default_factory=dict)

    @property
    def throughput_tok_s(self) -> float:
        return (
            self.total_output_tokens / self.duration_seconds if self.duration_seconds > 0 else 0.0
        )

    @property
    def requests_per_s(self) -> float:
        return self.completed_requests / self.duration_seconds if self.duration_seconds > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_index": self.run_index,
            "duration_seconds": self.duration_seconds,
            "completed_requests": self.completed_requests,
            "total_output_tokens": self.total_output_tokens,
            "throughput_tok_s": self.throughput_tok_s,
            "requests_per_s": self.requests_per_s,
            "overall_ttft_ms": self.overall_ttft_ms.to_dict(),
            "tier3_cohort_ttft_ms": self.tier3_cohort_ttft_ms.to_dict(),
            "decode_tpot_ms": self.decode_tpot_ms.to_dict(),
            "dma_path": self.dma_path,
            "kv_stats_delta": (
                self.kv_stats_delta.to_dict() if self.kv_stats_delta is not None else None
            ),
            "output_digests": dict(self.output_digests),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunMetrics:
        kv_raw = data.get("kv_stats_delta")
        return cls(
            run_index=int(data["run_index"]),
            duration_seconds=float(data["duration_seconds"]),
            completed_requests=int(data["completed_requests"]),
            total_output_tokens=int(data["total_output_tokens"]),
            overall_ttft_ms=HistogramSummary.from_dict(data["overall_ttft_ms"]),
            tier3_cohort_ttft_ms=HistogramSummary.from_dict(data["tier3_cohort_ttft_ms"]),
            decode_tpot_ms=HistogramSummary.from_dict(data["decode_tpot_ms"]),
            dma_path=str(data.get("dma_path", "none")),
            kv_stats_delta=KvStatsDelta.from_dict(kv_raw) if kv_raw is not None else None,
            output_digests=dict(data.get("output_digests", {})),
        )


@dataclass(frozen=True, slots=True)
class SuiteAggregateReport:
    """Aggregated ``(mean ± stddev)`` benchmark report for one ``(suite, engine, baseline)``."""

    suite_name: str
    engine: str
    baseline: str
    model_revision_sha: str
    effective_host_ram_gib: float
    gpu_kv_gib: float
    runs: tuple[RunMetrics, ...]
    overall_ttft_p50_ms: MeanStd
    overall_ttft_p95_ms: MeanStd
    overall_ttft_p99_ms: MeanStd
    tier3_ttft_p50_ms: MeanStd
    tier3_ttft_p95_ms: MeanStd
    tier3_ttft_p99_ms: MeanStd
    decode_tpot_p50_ms: MeanStd
    decode_tpot_p95_ms: MeanStd
    decode_tpot_p99_ms: MeanStd
    throughput_tok_s: MeanStd
    active_spills_total: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "engine": self.engine,
            "baseline": self.baseline,
            "model_revision_sha": self.model_revision_sha,
            "effective_host_ram_gib": self.effective_host_ram_gib,
            "gpu_kv_gib": self.gpu_kv_gib,
            "runs": [r.to_dict() for r in self.runs],
            "overall_ttft_p50_ms": self.overall_ttft_p50_ms.to_dict(),
            "overall_ttft_p95_ms": self.overall_ttft_p95_ms.to_dict(),
            "overall_ttft_p99_ms": self.overall_ttft_p99_ms.to_dict(),
            "tier3_ttft_p50_ms": self.tier3_ttft_p50_ms.to_dict(),
            "tier3_ttft_p95_ms": self.tier3_ttft_p95_ms.to_dict(),
            "tier3_ttft_p99_ms": self.tier3_ttft_p99_ms.to_dict(),
            "decode_tpot_p50_ms": self.decode_tpot_p50_ms.to_dict(),
            "decode_tpot_p95_ms": self.decode_tpot_p95_ms.to_dict(),
            "decode_tpot_p99_ms": self.decode_tpot_p99_ms.to_dict(),
            "throughput_tok_s": self.throughput_tok_s.to_dict(),
            "active_spills_total": self.active_spills_total,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuiteAggregateReport:
        return cls(
            suite_name=str(data["suite_name"]),
            engine=str(data["engine"]),
            baseline=str(data["baseline"]),
            model_revision_sha=str(data["model_revision_sha"]),
            effective_host_ram_gib=float(data["effective_host_ram_gib"]),
            gpu_kv_gib=float(data["gpu_kv_gib"]),
            runs=tuple(RunMetrics.from_dict(r) for r in data["runs"]),
            overall_ttft_p50_ms=MeanStd.from_dict(data["overall_ttft_p50_ms"]),
            overall_ttft_p95_ms=MeanStd.from_dict(data["overall_ttft_p95_ms"]),
            overall_ttft_p99_ms=MeanStd.from_dict(data["overall_ttft_p99_ms"]),
            tier3_ttft_p50_ms=MeanStd.from_dict(data["tier3_ttft_p50_ms"]),
            tier3_ttft_p95_ms=MeanStd.from_dict(data["tier3_ttft_p95_ms"]),
            tier3_ttft_p99_ms=MeanStd.from_dict(data["tier3_ttft_p99_ms"]),
            decode_tpot_p50_ms=MeanStd.from_dict(data["decode_tpot_p50_ms"]),
            decode_tpot_p95_ms=MeanStd.from_dict(data["decode_tpot_p95_ms"]),
            decode_tpot_p99_ms=MeanStd.from_dict(data["decode_tpot_p99_ms"]),
            throughput_tok_s=MeanStd.from_dict(data["throughput_tok_s"]),
            active_spills_total=int(data["active_spills_total"]),
        )


def aggregate_runs(
    *,
    suite_name: str,
    engine: str,
    baseline: str,
    model_revision_sha: str,
    effective_host_ram_gib: float,
    gpu_kv_gib: float,
    runs: Sequence[RunMetrics],
) -> SuiteAggregateReport:
    """Aggregate multiple timed runs into ``(mean ± stddev)`` summary statistics."""
    if not runs:
        raise ValueError("aggregate_runs requires at least one RunMetrics entry")
    run_tuple = tuple(runs)
    spills = sum(
        r.kv_stats_delta.active_spills_delta for r in run_tuple if r.kv_stats_delta is not None
    )
    return SuiteAggregateReport(
        suite_name=suite_name,
        engine=engine,
        baseline=baseline,
        model_revision_sha=model_revision_sha,
        effective_host_ram_gib=effective_host_ram_gib,
        gpu_kv_gib=gpu_kv_gib,
        runs=run_tuple,
        overall_ttft_p50_ms=MeanStd.from_values([r.overall_ttft_ms.p50 for r in run_tuple]),
        overall_ttft_p95_ms=MeanStd.from_values([r.overall_ttft_ms.p95 for r in run_tuple]),
        overall_ttft_p99_ms=MeanStd.from_values([r.overall_ttft_ms.p99 for r in run_tuple]),
        tier3_ttft_p50_ms=MeanStd.from_values([r.tier3_cohort_ttft_ms.p50 for r in run_tuple]),
        tier3_ttft_p95_ms=MeanStd.from_values([r.tier3_cohort_ttft_ms.p95 for r in run_tuple]),
        tier3_ttft_p99_ms=MeanStd.from_values([r.tier3_cohort_ttft_ms.p99 for r in run_tuple]),
        decode_tpot_p50_ms=MeanStd.from_values([r.decode_tpot_ms.p50 for r in run_tuple]),
        decode_tpot_p95_ms=MeanStd.from_values([r.decode_tpot_ms.p95 for r in run_tuple]),
        decode_tpot_p99_ms=MeanStd.from_values([r.decode_tpot_ms.p99 for r in run_tuple]),
        throughput_tok_s=MeanStd.from_values([r.throughput_tok_s for r in run_tuple]),
        active_spills_total=spills,
    )
