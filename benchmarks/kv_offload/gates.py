"""Milestone 4 Release Gate 1 & Gate 2 verifiers and scorecard formatting (`C-08`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .metrics import SuiteAggregateReport

#: Gate 1 threshold: same-implementation RAM-only vs RAM+NVMe TPOT p99 delta < 2%.
GATE1_MAX_TPOT_P99_DELTA_PCT: float = 2.0
#: Gate 1 recommended run-to-run noise budget (< 0.5%).
GATE1_RECOMMENDED_NOISE_PCT: float = 0.5
#: Gate 2 threshold: >= 40% Tier-3-cohort TTFT p95 reduction vs all 3 baselines.
GATE2_MIN_TTFT_P95_REDUCTION_PCT: float = 40.0


@dataclass(frozen=True, slots=True)
class Gate1Result:
    """Gate 1 (Non-Stall Decode TPOT) verdict."""

    passed: bool
    tpot_p99_delta_pct: float
    ram_only_tpot_p99_ms: float
    ram_nvme_tpot_p99_ms: float
    ram_only_noise_pct: float
    ram_nvme_noise_pct: float
    active_spills_total: int
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OutputEquivalenceReport:
    """Bit-exact / greedy token equivalence comparison vs. VRAM-only recompute."""

    passed: bool
    compared_requests: int
    mismatched_requests: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Gate2BaselineComparison:
    """Single baseline comparison for Gate 2."""

    baseline_name: str
    baseline_tier3_ttft_p95_ms: float
    kachedb_nvme_tier3_ttft_p95_ms: float
    reduction_pct: float
    passed: bool


@dataclass(frozen=True, slots=True)
class Gate2Result:
    """Gate 2 (3-way Tier 3 TTFT Value & Output Equivalence) verdict."""

    passed: bool
    comparisons: tuple[Gate2BaselineComparison, ...]
    output_equivalence: OutputEquivalenceReport
    reasons: tuple[str, ...]


def check_output_equivalence(
    recompute_digests: dict[str, str],
    cached_digests: dict[str, str],
) -> OutputEquivalenceReport:
    """Compare greedy output digests between recompute baseline and KacheDB RAM+NVMe."""
    shared_ids = sorted(set(recompute_digests) & set(cached_digests))
    if not shared_ids:
        return OutputEquivalenceReport(
            passed=False,
            compared_requests=0,
            mismatched_requests=("<no shared requests compared>",),
        )
    mismatched = tuple(rid for rid in shared_ids if recompute_digests[rid] != cached_digests[rid])
    return OutputEquivalenceReport(
        passed=len(mismatched) == 0,
        compared_requests=len(shared_ids),
        mismatched_requests=mismatched,
    )


def evaluate_gate1(
    ram_only: SuiteAggregateReport,
    ram_nvme: SuiteAggregateReport,
) -> Gate1Result:
    """Evaluate Gate 1: same-impl RAM-only vs RAM+NVMe TPOT p99 delta < 2% (`C-08`)."""
    reasons: list[str] = []

    if ram_only.suite_name != ram_nvme.suite_name:
        reasons.append(f"Suite mismatch: {ram_only.suite_name} vs {ram_nvme.suite_name}")
    if ram_only.engine != ram_nvme.engine:
        reasons.append(f"Engine mismatch: {ram_only.engine} vs {ram_nvme.engine}")
    if ram_only.model_revision_sha != ram_nvme.model_revision_sha:
        reasons.append("model_revision_sha mismatch between RAM-only and RAM+NVMe")
    if abs(ram_only.effective_host_ram_gib - ram_nvme.effective_host_ram_gib) > 1e-6:
        reasons.append("Effective host RAM budget mismatch between RAM-only and RAM+NVMe")
    if abs(ram_only.gpu_kv_gib - ram_nvme.gpu_kv_gib) > 1e-6:
        reasons.append("GPU KV VRAM budget mismatch between RAM-only and RAM+NVMe")
    if ram_nvme.active_spills_total <= 0:
        reasons.append("Verified active_spills_total must be > 0 for KacheDB RAM+NVMe")

    base_p99 = ram_only.decode_tpot_p99_ms.mean
    nvme_p99 = ram_nvme.decode_tpot_p99_ms.mean
    if base_p99 <= 0.0:
        reasons.append("RAM-only decode TPOT p99 must be > 0")
        delta_pct = float("inf")
    else:
        delta_pct = ((nvme_p99 - base_p99) / base_p99) * 100.0
        if delta_pct >= GATE1_MAX_TPOT_P99_DELTA_PCT:
            reasons.append(
                f"TPOT p99 regression {delta_pct:.2f}% >= {GATE1_MAX_TPOT_P99_DELTA_PCT:.2f}%"
            )

    return Gate1Result(
        passed=len(reasons) == 0,
        tpot_p99_delta_pct=delta_pct,
        ram_only_tpot_p99_ms=base_p99,
        ram_nvme_tpot_p99_ms=nvme_p99,
        ram_only_noise_pct=ram_only.decode_tpot_p99_ms.relative_stddev_pct,
        ram_nvme_noise_pct=ram_nvme.decode_tpot_p99_ms.relative_stddev_pct,
        active_spills_total=ram_nvme.active_spills_total,
        reasons=tuple(reasons),
    )


def evaluate_gate2(
    *,
    ram_nvme: SuiteAggregateReport,
    vram_only: SuiteAggregateReport,
    kachedb_ram_only: SuiteAggregateReport,
    native_ram_only: SuiteAggregateReport,
    output_equivalence: OutputEquivalenceReport,
) -> Gate2Result:
    """Evaluate Gate 2: >= 40% Tier-3 TTFT p95 reduction vs all 3 baselines + output equiv."""
    reasons: list[str] = []
    comparisons: list[Gate2BaselineComparison] = []

    if ram_nvme.active_spills_total <= 0:
        reasons.append("Verified active_spills_total must be > 0 for KacheDB RAM+NVMe")

    nvme_ttft = ram_nvme.tier3_ttft_p95_ms.mean
    for label, baseline in (
        ("vram_only", vram_only),
        ("kachedb_ram_only", kachedb_ram_only),
        ("native_ram_only", native_ram_only),
    ):
        if baseline.suite_name != ram_nvme.suite_name or baseline.engine != ram_nvme.engine:
            reasons.append(f"Baseline {label} suite/engine mismatch")
        if baseline.model_revision_sha != ram_nvme.model_revision_sha:
            reasons.append(f"Baseline {label} model_revision_sha mismatch")
        if label != "vram_only" and (
            abs(baseline.effective_host_ram_gib - ram_nvme.effective_host_ram_gib) > 1e-6
        ):
            reasons.append(f"Baseline {label} effective host RAM differs from KacheDB RAM+NVMe")
        base_ttft = baseline.tier3_ttft_p95_ms.mean
        if base_ttft <= 0.0:
            reduction = 0.0
            ok = False
            reasons.append(f"Baseline {label} Tier-3 TTFT p95 must be > 0")
        else:
            reduction = ((base_ttft - nvme_ttft) / base_ttft) * 100.0
            ok = reduction >= GATE2_MIN_TTFT_P95_REDUCTION_PCT
            if not ok:
                reasons.append(
                    f"Tier-3 TTFT p95 reduction vs {label} is {reduction:.2f}% "
                    f"(< {GATE2_MIN_TTFT_P95_REDUCTION_PCT:.1f}%)"
                )
        comparisons.append(
            Gate2BaselineComparison(
                baseline_name=label,
                baseline_tier3_ttft_p95_ms=base_ttft,
                kachedb_nvme_tier3_ttft_p95_ms=nvme_ttft,
                reduction_pct=reduction,
                passed=ok,
            )
        )

    if not output_equivalence.passed:
        reasons.append(
            f"Output equivalence failed ({len(output_equivalence.mismatched_requests)} mismatches)"
        )

    return Gate2Result(
        passed=len(reasons) == 0,
        comparisons=tuple(comparisons),
        output_equivalence=output_equivalence,
        reasons=tuple(reasons),
    )


def format_scorecard_markdown(
    *,
    reports: tuple[SuiteAggregateReport, ...],
    gate1: Gate1Result,
    gate2: Gate2Result,
) -> str:
    """Format a Markdown release-gate scorecard with ``(mean ± stddev)`` tables."""
    lines = [
        f"# Milestone 4 Benchmark Scorecard — `{reports[0].suite_name}` (`{reports[0].engine}`)",
        "",
        f"- **Model Revision SHA:** `{reports[0].model_revision_sha}`",
        f"- **GPU KV Cap:** `{reports[0].gpu_kv_gib:.2f} GiB`",
        f"- **Effective Host RAM Cap:** `{reports[0].effective_host_ram_gib:.2f} GiB`",
        f"- **Gate 1 (Non-Stall Decode TPOT < 2%):** **{'PASS' if gate1.passed else 'FAIL'}** "
        f"(delta `{gate1.tpot_p99_delta_pct:+.2f}%`, spills `{gate1.active_spills_total}`)",
        f"- **Gate 2 (Tier-3 TTFT p95 >= 40% Reduction + Output Equiv):** "
        f"**{'PASS' if gate2.passed else 'FAIL'}** "
        f"(equiv `{gate2.output_equivalence.compared_requests}` reqs)",
        "",
        "## Baseline Summary (`mean ± stddev`)",
        "",
        "| Baseline | Overall TTFT p95 (ms) | Tier-3 TTFT p95 (ms) | Decode TPOT p99 (ms) "
        "| Throughput (tok/s) | Active Spills |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rep in reports:
        lines.append(
            f"| `{rep.baseline}` | {rep.overall_ttft_p95_ms.format()} "
            f"| {rep.tier3_ttft_p95_ms.format()} | {rep.decode_tpot_p99_ms.format()} "
            f"| {rep.throughput_tok_s.format()} | {rep.active_spills_total} |"
        )
    lines.extend(
        [
            "",
            "## Gate 2 Three-Way Tier-3 Cohort Reduction",
            "",
            "| Comparison | Baseline p95 (ms) | KacheDB RAM+NVMe p95 (ms) | Reduction | Verdict |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for cmp in gate2.comparisons:
        lines.append(
            f"| vs `{cmp.baseline_name}` | {cmp.baseline_tier3_ttft_p95_ms:.2f} "
            f"| {cmp.kachedb_nvme_tier3_ttft_p95_ms:.2f} | {cmp.reduction_pct:.2f}% "
            f"| {'PASS' if cmp.passed else 'FAIL'} |"
        )
    return "\n".join(lines) + "\n"
