"""Out-of-process OpenAI SSE benchmark runner and CLI for Milestone 4 (`U6`, `C-08`).

Drives an isolated vLLM 0.11.1 or stock SGLang 0.5.3.post1 HTTP endpoint without
ever importing ``vllm`` or ``sglang`` in the harness process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from .config import (
    SUITES,
    BaselineMode,
    BenchmarkManifest,
    EngineKind,
    render_container_launch_cmd,
    render_kachedb_conf,
    sglang_budget,
    validate_benchmark_config,
    vllm_budget,
)
from .gates import (
    check_output_equivalence,
    evaluate_gate1,
    evaluate_gate2,
    format_scorecard_markdown,
)
from .metrics import (
    HdrHistogram,
    KvStatsDelta,
    RunMetrics,
    SuiteAggregateReport,
    aggregate_runs,
    compute_kv_stats_delta,
    scrape_kv_stats,
)
from .workload import TurnCohort, WorkloadTurn, generate_workload_trace, synthesize_prompt_text

if TYPE_CHECKING:
    from collections.abc import Sequence


def _stream_completion(
    *,
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 120.0,
) -> tuple[float, list[float], str]:
    """Stream one greedy ``/v1/completions`` call returning ``(ttft_ms, tpot_ms_list, text)``."""
    url = f"{base_url.rstrip('/')}/v1/completions"
    payload = json.dumps(
        {
            "model": model_id,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t_start = time.monotonic()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    tpots_ms: list[float] = []
    chunks: list[str] = []

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            choices = event.get("choices") or []
            if not choices:
                continue
            delta_text = str(choices[0].get("text", ""))
            if not delta_text:
                continue
            now = time.monotonic()
            if first_tok_t is None:
                first_tok_t = now
            elif prev_tok_t is not None:
                tpots_ms.append((now - prev_tok_t) * 1000.0)
            prev_tok_t = now
            chunks.append(delta_text)

    if first_tok_t is None:
        first_tok_t = time.monotonic()
    ttft_ms = (first_tok_t - t_start) * 1000.0
    return ttft_ms, tpots_ms, "".join(chunks)


def run_single_pass(
    manifest: BenchmarkManifest,
    *,
    base_url: str,
    run_index: int,
    duration_seconds: float,
    seed: int,
    max_requests: int | None = None,
    unix_socket: str | Path | None = None,
    tcp_host: str = "127.0.0.1",
    tcp_port: int | None = None,
    dma_path: str = "none",
    real_time_pacing: bool = True,
    prompt_token_cap: int | None = None,
) -> RunMetrics:
    """Execute one timed replay pass against an out-of-process inference server."""
    turns = generate_workload_trace(
        manifest.suite,
        seed=seed,
        duration_seconds=duration_seconds,
        max_requests=max_requests,
    )
    kv_before = (
        scrape_kv_stats(unix_socket=unix_socket, tcp_host=tcp_host, tcp_port=tcp_port)
        if (unix_socket is not None or tcp_port is not None)
        else None
    )

    overall_ttft = HdrHistogram()
    tier3_ttft = HdrHistogram()
    decode_tpot = HdrHistogram()
    output_digests: dict[str, str] = {}
    total_output_tokens = 0
    completed = 0

    pass_start = time.monotonic()

    def _run_turn(turn: WorkloadTurn) -> tuple[WorkloadTurn, float, list[float], str]:
        if real_time_pacing:
            wait_s = (pass_start + turn.arrival_offset_s) - time.monotonic()
            if wait_s > 0.0:
                time.sleep(wait_s)
        shared_cap = manifest.suite.shared_prefix_tokens
        effective_turn = turn
        if prompt_token_cap is not None and turn.prompt_tokens > prompt_token_cap:
            shared_cap = min(shared_cap, prompt_token_cap // 2)
            effective_turn = WorkloadTurn(
                request_id=turn.request_id,
                session_id=turn.session_id,
                turn_index=turn.turn_index,
                arrival_offset_s=turn.arrival_offset_s,
                prompt_tokens=prompt_token_cap,
                max_output_tokens=turn.max_output_tokens,
                cohort=turn.cohort,
                prompt_seed=turn.prompt_seed,
            )
        prompt = synthesize_prompt_text(effective_turn, shared_cap)
        ttft_ms, tpots_ms, text = _stream_completion(
            base_url=base_url,
            model_id=manifest.suite.model.model_id,
            prompt=prompt,
            max_tokens=effective_turn.max_output_tokens,
        )
        return turn, ttft_ms, tpots_ms, text

    workers = max(1, manifest.suite.max_num_seqs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for turn, ttft_ms, tpots_ms, text in pool.map(_run_turn, turns):
            overall_ttft.record(ttft_ms)
            if turn.cohort is TurnCohort.TIER3_WARM:
                tier3_ttft.record(ttft_ms)
            for tpot in tpots_ms:
                decode_tpot.record(tpot)
            toks = 1 + len(tpots_ms) if text else 0
            total_output_tokens += toks
            completed += 1
            output_digests[turn.request_id] = hashlib.sha256(text.encode("utf-8")).hexdigest()

    elapsed = max(1e-6, time.monotonic() - pass_start)
    kv_delta: KvStatsDelta | None = None
    if kv_before is not None:
        kv_after = scrape_kv_stats(unix_socket=unix_socket, tcp_host=tcp_host, tcp_port=tcp_port)
        kv_delta = compute_kv_stats_delta(kv_before, kv_after)

    return RunMetrics(
        run_index=run_index,
        duration_seconds=elapsed,
        completed_requests=completed,
        total_output_tokens=total_output_tokens,
        overall_ttft_ms=overall_ttft.summary(),
        tier3_cohort_ttft_ms=tier3_ttft.summary(),
        decode_tpot_ms=decode_tpot.summary(),
        dma_path=dma_path,
        kv_stats_delta=kv_delta,
        output_digests=output_digests,
    )


def run_protocol(
    manifest: BenchmarkManifest,
    *,
    base_url: str,
    unix_socket: str | Path | None = None,
    tcp_host: str = "127.0.0.1",
    tcp_port: int | None = None,
    dma_path: str = "none",
    max_requests_per_run: int | None = None,
    real_time_pacing: bool = True,
    prompt_token_cap: int | None = None,
) -> SuiteAggregateReport:
    """Run startup validation, warmup pass, and ``manifest.num_runs`` timed passes."""
    server_stats: dict[str, str | int | float] | None = None
    if unix_socket is not None or tcp_port is not None:
        snap = scrape_kv_stats(unix_socket=unix_socket, tcp_host=tcp_host, tcp_port=tcp_port)
        server_stats = {"kv_mode": snap.kv_mode, "kv_proto_version": 1}
    validate_benchmark_config(manifest, server_stats=server_stats)

    if manifest.warmup_seconds > 0:
        run_single_pass(
            manifest,
            base_url=base_url,
            run_index=0,
            duration_seconds=float(manifest.warmup_seconds),
            seed=manifest.seed,
            max_requests=max_requests_per_run,
            unix_socket=None,
            tcp_port=None,
            dma_path=dma_path,
            real_time_pacing=real_time_pacing,
            prompt_token_cap=prompt_token_cap,
        )

    runs: list[RunMetrics] = []
    for run_idx in range(1, manifest.num_runs + 1):
        runs.append(
            run_single_pass(
                manifest,
                base_url=base_url,
                run_index=run_idx,
                duration_seconds=float(manifest.run_duration_seconds),
                seed=manifest.seed + run_idx,
                max_requests=max_requests_per_run,
                unix_socket=unix_socket,
                tcp_host=tcp_host,
                tcp_port=tcp_port,
                dma_path=dma_path,
                real_time_pacing=real_time_pacing,
                prompt_token_cap=prompt_token_cap,
            )
        )

    return aggregate_runs(
        suite_name=manifest.suite.name,
        engine=manifest.engine.value,
        baseline=manifest.baseline.value,
        model_revision_sha=manifest.model_revision_sha,
        effective_host_ram_gib=manifest.budget.total_effective_host_ram_gib,
        gpu_kv_gib=manifest.budget.gpu_kv_gib,
        runs=runs,
    )


def _build_manifest_from_args(args: argparse.Namespace) -> BenchmarkManifest:
    suite = SUITES[args.suite]
    engine = EngineKind(args.engine)
    baseline = BaselineMode(args.baseline)
    nvme_on = baseline is BaselineMode.KACHEDB_RAM_NVME
    budget = (
        vllm_budget(nvme_enabled=nvme_on)
        if engine is EngineKind.VLLM
        else sglang_budget(nvme_enabled=nvme_on)
    )
    return BenchmarkManifest(
        suite=suite,
        engine=engine,
        baseline=baseline,
        model_revision_sha=args.model_revision,
        gpu_model=args.gpu_model,
        nvme_model=args.nvme_model,
        engine_image_digest=args.engine_image,
        budget=budget,
        warmup_seconds=args.warmup_seconds,
        run_duration_seconds=args.run_duration_seconds,
        num_runs=args.num_runs,
        seed=args.seed,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.kv_offload",
        description="Milestone 4 capacity-aware KV-cache offload benchmark harness (C-08).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--suite", choices=sorted(SUITES), required=True)
        p.add_argument("--engine", choices=[e.value for e in EngineKind], required=True)
        p.add_argument("--baseline", choices=[b.value for b in BaselineMode], required=True)
        p.add_argument("--model-revision", required=True, help="Pinned 40-char HF commit SHA")
        p.add_argument("--gpu-model", default="NVIDIA-A100-SXM4-80GB")
        p.add_argument("--nvme-model", default="Gen4-NVMe-SSD")
        p.add_argument("--engine-image", default="kachedb-engine:pinned")
        p.add_argument("--warmup-seconds", type=int, default=300)
        p.add_argument("--run-duration-seconds", type=int, default=600)
        p.add_argument("--num-runs", type=int, default=3)
        p.add_argument("--seed", type=int, default=42)

    p_val = sub.add_parser("validate", help="Validate superblock & working-set budgets")
    _add_common(p_val)
    p_val.add_argument("--unix-socket", default=None)
    p_val.add_argument("--tcp-port", type=int, default=None)

    p_cfg = sub.add_parser("render-configs", help="Emit kachedb.conf and Docker launch command")
    _add_common(p_cfg)
    p_cfg.add_argument("--exec-config-digest", required=True)
    p_cfg.add_argument("--out-dir", type=Path, required=True)

    p_run = sub.add_parser("run", help="Run warmup + multi-run HTTP SSE benchmark")
    _add_common(p_run)
    p_run.add_argument("--base-url", required=True)
    p_run.add_argument("--unix-socket", default=None)
    p_run.add_argument("--tcp-port", type=int, default=None)
    p_run.add_argument("--dma-path", default="direct_shm")
    p_run.add_argument("--output-json", type=Path, required=True)

    p_eval = sub.add_parser("evaluate", help="Evaluate Gate 1 & Gate 2 from JSON reports")
    p_eval.add_argument("--vram-only", type=Path, required=True)
    p_eval.add_argument("--kachedb-ram-only", type=Path, required=True)
    p_eval.add_argument("--native-ram-only", type=Path, required=True)
    p_eval.add_argument("--kachedb-ram-nvme", type=Path, required=True)
    p_eval.add_argument("--scorecard-md", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.cmd == "validate":
        manifest = _build_manifest_from_args(args)
        server_stats: dict[str, str | int | float] | None = None
        if args.unix_socket is not None or args.tcp_port is not None:
            snap = scrape_kv_stats(unix_socket=args.unix_socket, tcp_port=args.tcp_port)
            server_stats = {"kv_mode": snap.kv_mode, "kv_proto_version": 1}
        for note in validate_benchmark_config(manifest, server_stats=server_stats):
            print(note)
        return 0

    if args.cmd == "render-configs":
        manifest = _build_manifest_from_args(args)
        validate_benchmark_config(manifest)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        conf_path = args.out_dir / f"kachedb_{manifest.suite.name}_{manifest.engine.value}.conf"
        conf_path.write_text(render_kachedb_conf(manifest), encoding="utf-8")
        cmd = render_container_launch_cmd(manifest, exec_config_digest_hex=args.exec_config_digest)
        cmd_path = args.out_dir / f"launch_{manifest.suite.name}_{manifest.engine.value}.json"
        cmd_path.write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {conf_path} and {cmd_path}")
        return 0

    if args.cmd == "run":
        manifest = _build_manifest_from_args(args)
        report = run_protocol(
            manifest,
            base_url=args.base_url,
            unix_socket=args.unix_socket,
            tcp_port=args.tcp_port,
            dma_path=args.dma_path,
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Saved report to {args.output_json}")
        return 0

    if args.cmd == "evaluate":
        vram = SuiteAggregateReport.from_dict(json.loads(args.vram_only.read_text("utf-8")))
        k_ram = SuiteAggregateReport.from_dict(json.loads(args.kachedb_ram_only.read_text("utf-8")))
        n_ram = SuiteAggregateReport.from_dict(json.loads(args.native_ram_only.read_text("utf-8")))
        k_nvme = SuiteAggregateReport.from_dict(
            json.loads(args.kachedb_ram_nvme.read_text("utf-8"))
        )
        recompute_digests = vram.runs[0].output_digests if vram.runs else {}
        nvme_digests = k_nvme.runs[0].output_digests if k_nvme.runs else {}
        equiv = check_output_equivalence(recompute_digests, nvme_digests)
        g1 = evaluate_gate1(k_ram, k_nvme)
        g2 = evaluate_gate2(
            ram_nvme=k_nvme,
            vram_only=vram,
            kachedb_ram_only=k_ram,
            native_ram_only=n_ram,
            output_equivalence=equiv,
        )
        md = format_scorecard_markdown(
            reports=(vram, k_ram, n_ram, k_nvme),
            gate1=g1,
            gate2=g2,
        )
        if args.scorecard_md is not None:
            args.scorecard_md.write_text(md, encoding="utf-8")
        print(md)
        return 0 if (g1.passed and g2.passed) else 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
