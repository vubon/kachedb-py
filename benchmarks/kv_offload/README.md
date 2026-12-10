# KacheDB Milestone 4 KV-Cache Offload Benchmark Harness (`U6`, `C-08`)

Reproducible capacity-aware benchmark runner and release-gate verifier for
`meta-llama/Llama-3.1-8B-Instruct` (`BF16`, `128 KiB/token`, `2 MiB/block`,
`2MB:100` superblock-inclusive budgets) across isolated `vllm==0.11.1` and stock
`sglang==0.5.3.post1` containers.

> **Out-of-process isolation (`R-06`):** This harness NEVER imports `vllm` or
> `sglang`. Each engine runs inside its own pinned CUDA 12.9.1 container
> (`docker/vllm-0.11.1/Dockerfile` or `docker/sglang-0.5.3.post1/Dockerfile`)
> and is driven over OpenAI-compatible HTTP SSE (`/v1/completions`), while
> `kachedb-server` telemetry is scraped via `KVSTATS` / `INFO kvcache`.

## Superblock-Inclusive Effective Payload Budgets (`32.00 GiB` Host RAM Parity)

| Engine | GPU VRAM KV | Engine L2 Host Pool | `kachedb.conf` `kv-ram-max-mb` (`2MB:100`) | Exact 2 MiB Slots | Effective Host Payload |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **vLLM `0.11.1`** | `24.00 GiB` | `0.00 GiB` | `32833` (`34,426,851,328 B` arena) | `16,384` | **`32.00 GiB`** (`28.80` work + `3.20` reserve) |
| **SGLang `0.5.3.post1`** | `24.00 GiB` | `8.00 GiB` | `24625` (`25,820,139,520 B` arena) | `12,288` | **`32.00 GiB`** (`8.00` L2 + `24.00` Tier 2) |

## Capacity-Aware Suites

| Suite | Context | Sessions | `max_num_seqs` | Effective Cached Payload | On-Disk (`4 KiB` align) | NVMe Cap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`suite_a`** | 16K Multi-Turn Agent (`4,096` shared + `12,288` unique) | `64` | `16` | `96.50 GiB` | `96.69 GiB` | `128 GiB` |
| **`suite_b`** | 32K–64K Long-Context (`4,096` shared + `28,672..61,440` unique) | `16` | `4` | `56.50–120.50 GiB` | `56.61–120.74 GiB` | `160 GiB` |
| **`suite_c`** | Executable Full 128K (`4,096 + 125,952 + 512 + 512 = 131,072` tok) | `8` | `1` | `123.50 GiB` | `123.74 GiB` | `160 GiB` |

## Usage

### 1. Validate Superblock & Working-Set Budgets

```bash
python3 -m benchmarks.kv_offload validate \
  --suite suite_a \
  --engine vllm \
  --baseline kachedb_ram_nvme \
  --model-revision <40-char-hf-sha>
```

### 2. Render Exact `kachedb.conf` and Isolated Container Launch Commands

```bash
python3 -m benchmarks.kv_offload render-configs \
  --suite suite_c \
  --engine sglang \
  --baseline kachedb_ram_nvme \
  --model-revision <40-char-hf-sha> \
  --exec-config-digest <64-hex-exec-digest> \
  --engine-image kachedb-sglang:0.5.3.post1 \
  --out-dir /tmp/m4_configs
```

### 3. Execute 5-Min Warmup + 3×10-Min Timed Runs

```bash
python3 -m benchmarks.kv_offload run \
  --suite suite_a \
  --engine vllm \
  --baseline kachedb_ram_nvme \
  --model-revision <40-char-hf-sha> \
  --base-url http://127.0.0.1:8000 \
  --unix-socket /var/run/kachedb/kachedb-kv.sock \
  --dma-path direct_shm \
  --output-json /tmp/m4_results/suite_a_vllm_kachedb_nvme.json
```

### 4. Evaluate Release Gates 1 & 2

```bash
python3 -m benchmarks.kv_offload evaluate \
  --vram-only /tmp/m4_results/suite_a_vllm_vram_only.json \
  --kachedb-ram-only /tmp/m4_results/suite_a_vllm_kachedb_ram.json \
  --native-ram-only /tmp/m4_results/suite_a_vllm_native_ram.json \
  --kachedb-ram-nvme /tmp/m4_results/suite_a_vllm_kachedb_nvme.json \
  --scorecard-md /tmp/m4_results/suite_a_vllm_scorecard.md
```

- **Gate 1:** Same-implementation `kachedb_ram_only` vs. `kachedb_ram_nvme` (verified `active_spills_total > 0`) → Decode TPOT `p99` delta `< 2.0%`.
- **Gate 2:** `kachedb_ram_nvme` vs. `(1) vram_only`, `(2) kachedb_ram_only`, and `(3) native_ram_only` → `>= 40.0%` Tier-3-cohort TTFT `p95` reduction against all three baselines + greedy output equivalence.
