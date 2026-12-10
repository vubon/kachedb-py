# KacheDB on Stock SGLang 0.5.3.post1

The `SglangHiCacheConnector` integrates stock `sglang==0.5.3.post1` with KacheDB's
OS-authenticated Unix socket control plane and `/dev/shm` shared arenas with **zero
SGLang source patches**.

Use Linux x86-64 with CUDA 12.9.1, SGLang `0.5.3.post1`, and PyTorch `2.8.0`. Run the
engine under the same UID as `kachedb-server`, and mount the Unix socket and arena
directory at the paths advertised by the server when containerized.

## Topology

```text
GPU VRAM (L1) <-> SGLang Host Pool (L2) <-> KacheDB Shared RAM (L3-hot) <-> KacheDB NVMe (L3-warm)
```

SGLang's `StorageBackendFactory` loads `SglangHiCacheConnector` dynamically via the
stock generic `HiCacheStorage` callbacks (`batch_exists`, `batch_get`, `batch_set`,
plus `get`, `set`, `exists`) keyed by `SglangOpaqueKeyV1` (`key_version = 2`).

## Launch Command (Stock SGLang)

Install `kachedb[sglang]` in an isolated SGLang environment (do not mix with
`kachedb[vllm]`). Launch SGLang with `--enable-hierarchical-cache` and
`--hicache-storage-backend dynamic`:

```bash
python3 -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --enable-hierarchical-cache \
  --hicache-storage-backend dynamic \
  --hicache-storage-backend-extra-config '{
    "backend_name": "kachedb",
    "module_path": "kachedb.sglang.hicache",
    "class_name": "SglangHiCacheConnector",
    "socket_path": "/var/run/kachedb/kachedb-kv.sock",
    "namespace": "default",
    "weights_revision": "MODEL_WEIGHTS_REVISION",
    "exec_config_digest": "CANONICAL_EXEC_CONFIG_DIGEST_HEX",
    "prefetch_wait_ms": 25
  }'
```

Use an immutable `weights_revision` and the 32-byte hex digest produced by
`kachedb.kv.ExecConfigInput.digest()` for the model's exact execution settings.
In v1, MHA/GQA models (`is_mla_model=False`) are supported across `layer_first`,
`page_first`, and `page_first_direct` host layouts and all 6 KVB1 dtypes
(`float32`, `float16`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `int8`).
For FP8, the cache key uses the logical dtype and transfers preserve the host
pool's raw bytes. The connector reads the pipeline rank and size from the
stock scheduler. Launch with LoRA disabled because the stock storage callbacks
receive page hashes without per-request adapter identity.

`prefetch_wait_ms` bounds the advisory lookup and promotion polling. A value of
`0` keeps a bounded RAM residency probe and skips waiting for promotion. Use
`client_metrics()` for connector counters.

KacheDB HiCache storage does not support clearing an entire namespace. The
connector registers a failing clear handler in the stock scheduler, and
`/clear_hicache_storage_backend` returns HTTP 400. The pinned HTTP handler uses
the same response text for both outcomes. Use the status code to check the
result. The scheduler logs that storage clear is unsupported.

## Isolated Container Build

From the root of `kachedb-py`:

```bash
docker build --platform linux/amd64 -f docker/sglang-0.5.3.post1/Dockerfile \
  --iidfile /tmp/kachedb-sglang-image-id -t kachedb-sglang:0.5.3.post1 .
```

The Dockerfile pins `lmsysorg/sglang:v0.5.3.post1-cu129-amd64`
(`sha256:8d8716b94a4547f4d743566f1afb830ec348171dbb7b0d7c4ad284eead0b84b0`), whose
amd64 image manifest resolves to
`sha256:e7dd1c4d5a115247622e86fe87662f9fa95534a41f00b60fd495cd5179b88610`.
No SGLang source files are patched.

## Verification

On CPU/macOS or Linux with the `kachedb-server` binary available:

```bash
KACHEDB_SERVER_BIN=/path/to/kachedb-server \
  pytest -v -rs tests/test_sglang_hicache.py
```

On the dedicated Linux NVIDIA GPU host, verify dynamic backend registration inside the
container image against a live `kachedb-server` and record the built image ID before
release.
