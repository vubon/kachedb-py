# Release Checklist — `kachedb-py v0.5.0` (Coordinated with `kachedb v0.6.0`)

> **Human-in-the-loop gate:** Do **NOT** tag or upload to PyPI until every
> verification item and the dedicated Linux NVIDIA GPU host benchmark gates in
> `kachedb/docs/release-v0.6.0-checklist.md` pass.

## 1. Packaging & Dependency Isolation (`C-08`)

- [ ] `src/kachedb/_version.py` is `"0.5.0"` and `CHANGELOG.md` lists `[0.5.0]` highlights.
- [ ] Core `dependencies` in `pyproject.toml` remains strictly `["numpy>=1.24"]`.
- [ ] Optional extras stay isolated:
  - `[kv]`: `blake3>=1.0.0`
  - `[vllm]`: `blake3>=1.0.0`, `vllm==0.11.1`, `torch==2.9.0`
  - `[sglang]`: `blake3>=1.0.0`, `sglang==0.5.3.post1`, `torch==2.8.0`
- [ ] Clean sdist + wheel build (`python -m build`) installs cleanly into a fresh `numpy`-only venv and imports `KacheClient` / `AsyncKacheClient` without `torch`, `vllm`, `sglang`, or `blake3`.

## 2. Automated Quality & Compatibility Gates

- [ ] `ruff format --check src/ tests/ benchmarks/`
- [ ] `ruff check src/ tests/ benchmarks/`
- [ ] `mypy --strict src/kachedb/ benchmarks/`
- [ ] `pytest tests/ -v --ignore=tests/test_integration.py --ignore=tests/test_kv_skeleton.py -m "not integration" -rs -x`
- [ ] `pytest tests/test_kv_skeleton.py tests/test_kv_tiered.py tests/test_vllm_v1.py tests/test_sglang_hicache.py tests/test_release_compat_u6.py -v -rs -x`
- [ ] Verify `KACHEDB_SERVER_REF` in GitHub Actions points to the published `kachedb v0.6.0` commit SHA.

## 3. Linux NVIDIA CUDA 12.9.1 Host Validation

- [ ] `docker/vllm-0.11.1/Dockerfile` built & verified (`test_live_cuda_round_trip` both paths pass).
- [ ] `docker/sglang-0.5.3.post1/Dockerfile` built & verified (stock dynamic `StorageBackendFactory` round-trip passes).
- [ ] `benchmarks/kv_offload` Gate 1 (`< 2%` TPOT p99 delta, `active_spills_total > 0`) and Gate 2 (`>= 40%` 3-way Tier-3 TTFT p95 reduction + output equivalence) passed across Suites A, B, and C.
