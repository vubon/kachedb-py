# KacheDB on vLLM 0.11.1

The v1 connector uses the Unix socket and shared arenas from the Unit 3 server.
Use Linux x86-64 with CUDA 12.9.1, vLLM 0.11.1 and PyTorch 2.9.0. Run the
engine with the same UID as the cache server. When containerized, mount the
socket and the arena directory at the paths advertised by the server.

## Stock vLLM

Install `kachedb[vllm]` in the isolated vLLM environment. Configure the scheduler
hook to enqueue cache lookups before vLLM polls its read-only readiness callback.

```bash
vllm serve MODEL --scheduler-cls kachedb.vllm.scheduler.KacheDBScheduler \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{
    "kv_connector": "VllmKvConnector",
    "kv_connector_module_path": "kachedb.vllm.v1",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "socket_path": "/var/run/kachedb/kachedb-kv.sock",
      "namespace": "default",
      "weights_revision": "MODEL_WEIGHTS_REVISION",
      "exec_config_digest": "CANONICAL_EXEC_CONFIG_DIGEST_HEX"
    }
  }'
```

Use an immutable weights revision and the 32-byte hex digest produced by
`kachedb.kv.ExecConfigInput.digest()` for the model's actual execution settings.
The adapter supports homogeneous full-attention NHD KV buffers with unquantized
FP16, BF16 or FP32 storage, a single pipeline stage, and
`decode_context_parallel_size=1`. Tensor-parallel ranks
lease separate keys and use their common ready prefix. Set
`VLLM_ATTENTION_BACKEND=FLASH_ATTN` for the supported `(2, blocks, N, H, D)`
tensor layout. Unpatched stock vLLM can restore existing cache blocks and
disables saves that would retain GPU blocks across forward passes.
Requests with LoRA adapters, multimodal inputs, pooling, prompt embeddings, or
per-request cache salts bypass the connector.
Requests that opt out of prefix-cache reads, including prompt-logprob requests,
compute their prompt without using an external prefix.

## Patched build

From the root of the SDK repository:

```bash
docker build --platform linux/amd64 -f docker/vllm-0.11.1/Dockerfile \
  --iidfile /tmp/kachedb-vllm-image-id -t kachedb-vllm:0.11.1 .
```

The Dockerfile pins the upstream image index. Its amd64 image resolves to
`sha256:e4896bdb93ffab61032f8992624928c198363b5085a0c9ac2af8a7f992de89a2`.
The build verifies the platform and package versions. The patch installs a
private wake-up socket before workers start.
The background copy worker signals it after queuing a finished save. The engine
can drain that result during a zero-token step and return to sleep. The same
connector configuration applies to the patched build.

## GPU verification

On the Linux NVIDIA host, use the pinned environment with the SDK dev extra
installed and point the tests at the Unit 3 server executable. The server binary
must match the container architecture when running inside the container.

```bash
KACHEDB_SERVER_BIN=/path/to/kachedb-server \
  pytest -v -rs tests/test_vllm_v1.py -k live_cuda_round_trip
```

The two CUDA cases require registered SHM and pinned staging respectively. Run
the engine with the patched build and check that an idle completed save reclaims
its GPU blocks. Record the built image ID and GPU result before release.
