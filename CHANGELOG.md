# Changelog

All notable changes to the `kachedb` Python SDK will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.1] — 2026-12-14

### Security & Packaging
- Decoupled `[vllm]` and `[sglang]` optional extras in `pyproject.toml` to `["blake3>=1.0.0"]` instead of hard-pinning host inference runtimes (`vllm==0.11.1`, `sglang==0.5.3.post1`, `torch==2.8.0`/`2.9.0`), resolving all 57 Dependabot security alerts and preventing `pip install "kachedb[vllm]"` / `"kachedb[sglang]"` from overwriting user-managed CUDA/PyTorch/engine environments.
- Updated `INFO server` compatibility tests to accept any `0.7.x` `kachedb-server` patch release (`kachedb v0.7.1`).

---

## [0.6.0] — 2026-12-13

### Added
- **Dedicated KV-Cache Namespace Admin SDK (`kachedb.kv.admin`):**
  - Added `KvAdminClient` over an explicit `AF_UNIX` socket path (isolated from worker `KvControlClient`, enforced by source-level connector tests) with `KVSTATS` capability verification (`kv_namespace_invalidation:1` → `UnsupportedByServer`), `namespace_info()`, and conditional `invalidate_namespace()`.
  - Added typed namespace exceptions: `UnsupportedByServer`, `KvNamespaceConflictError` (attaching fresh `current` info), `KvNamespaceChangedError`, and `KvNamespaceOutcomeUnknownError(request_id)`.
- **Non-Fatal Stale-Save Handling in Inference Connectors:**
  - `KvControlClient.commit()` maps `ERR kv_namespace_changed` to `KvNamespaceChangedError`.
  - `VllmKvConnector` (`WorkerTransfers.save()`) skips stale saves cleanly and completes without crashing or leaking leases.
  - `SglangHiCacheConnector` returns `False` from `batch_set()` on `KvNamespaceChangedError` and aborts affected write leases.

### Fixed
- Hardened TCP `Connection.connect()`, `ConnectionPool`, `AsyncConnectionPool`, `Pipeline`, `AsyncPipeline`, and `AsyncKacheClient` against socket/slot leaks and partial pipeline error drains.
- Normalized malformed RESP framing (`ValueError`/`RecursionError`, negative lengths, missing CRLF) to `ProtocolError` in both `RespReader` and `AsyncRespReader` so post-send invalidation framing errors preserve `request_id` in `KvNamespaceOutcomeUnknownError`.
- Coordinated release counterpart: `kachedb v0.7.0`.

---

## [0.5.0] — 2026-12-10

### Added
- **Cross-Process KV-Cache Control Plane & Arena SDK (`kachedb.kv`, `kachedb.descriptor`):**
  - Added `KvControlClient` over OS-authenticated `AF_UNIX` sockets implementing `KVHELLO` capability negotiation (silent cache-miss degradation against `v0.5.0` or `kv_mode="disabled"`), `KVALLOC`, `KVCOMMIT`, `KVABORT`, `KVLEASE`, `KVHANDOFF`, `KVRELEASE`, `KVRECOVER`, `KVRELEASE_OP`, `KVGOODBYE`, `KVPREFETCH`, `KVSTATUS`, `KVSTATS`, and `KVADMIN NVME REOPEN`.
  - Added monotonic deadline propagation across connect, send, and partial RESP reads, decode-before-terminal tracked mutation validation, and per-operation `reserve_op_id` / `op_needs_recovery` recovery isolation.
  - Added `ArenaRegistry` & ref-counted `SlotViewGuard` with `boot_epoch_id` rollover and `ArenaEpochLifecycleHook` (`on_post_map` / `on_pre_unmap`), plus frozen 128-byte `Kvb1Header` + `KvTensorDType` + canonical `LogicalBlockKey` / `SglangOpaqueKey` / `GroupBlockKey` codecs.
- **Dual-Path CUDA DMA & Pinned `vllm==0.11.1` Connector (`kachedb.kv.dma`, `kachedb.vllm.v1`, `docker/vllm-0.11.1/`):**
  - Implemented Path A (`cudaHostRegister` direct `/dev/shm`) and Path B (bounded pinned staging capped at `kv_staging_max_mb = 512 MiB`) CUDA DMA with tri-state submission error quiescence.
  - Implemented `VllmKvConnector` (`KVConnectorBase_V1`) & `KacheDBScheduler` with 100% pure read-only `get_num_new_matched_tokens`, async redundant-hold cleanup, scheduler-to-worker `KVHANDOFF`, multi-rank prefix trimming, failed-load `invalid_block_ids`, stock-safe delayed-save gating, and versioned wake-up patch + isolated `CUDA 12.9.1` Dockerfile.
- **Zero-Patch Stock `sglang==0.5.3.post1` HiCacheStorage Connector (`kachedb.sglang.hicache`, `docker/sglang-0.5.3.post1/`):**
  - Implemented dynamic `SglangHiCacheConnector` (`HiCacheStorage` subclass) using stock generic callbacks (`batch_exists`, `batch_get`, `batch_set`, `get`, `set`, `exists`) keyed by `SglangOpaqueKeyV1` (`key_version = 2`), supporting Mode A/B layer groups, all 3 host layouts (`layer_first`, `page_first`, `page_first_direct`), all 6 `KVB1` dtypes (including uint8-backed FP8), PP/LoRA runtime guards, failing clear handler, and isolated `CUDA 12.9.1` Dockerfile.
- **Milestone 4 Capacity-Aware Benchmark Harness (`benchmarks/kv_offload/`):**
  - Added reproducible out-of-process `meta-llama/Llama-3.1-8B-Instruct` benchmark runner for Suites A (16K), B (32K–64K), and C (executable 131,072-token 128K), superblock-inclusive budget validator (`32833 MiB` vLLM / `24625 MiB` + `8 GiB` L2 SGLang), pure-Python `HdrHistogram`, and Gate 1 / Gate 2 three-way scorecard verifier.
- **Isolated Packaging Extras (`pyproject.toml`):**
  - Kept core `kachedb` strictly `numpy`-only (lazy `blake3`, `torch`, `sglang`) while adding disjoint `[kv]`, `[vllm]` (`vllm==0.11.1`, `torch==2.9.0`), and `[sglang]` (`sglang==0.5.3.post1`, `torch==2.8.0`) extras.
  - Coordinated release counterpart: `kachedb v0.6.0`.

---

## [0.4.0] — 2026-11-15

### Added
- **Google EmbeddingGemma 2 Adapter (`EmbeddingGemmaAdapter`):**
  - High-performance, zero-PyTorch semantic embedding adapter powered by local ONNX Runtime CPU execution (`model.onnx` + `tokenizer.json`).
  - Matryoshka Representation Learning (MRL) dimension slicing: native 768-d sliced down to 384-d vector embeddings with strict unit $L_2$ normalization for compact, low-latency vector cache storage.
  - Native 8,192-token context window with strict boundary enforcement (`DEFAULT_MAX_TOKENS = 8192`) rejecting out-of-context sequences.
  - Asymmetric task prefixes (`format_task_prompt`, `EmbeddingTask`): `task: search query | text: ` for queries vs. `task: document indexing | text: ` for stored documents, with idempotent prefix detection.
  - Multi-stage model path resolution (`resolve_model_paths`, `ModelResolutionConfig`): auto-detects local directory, environment variables (`EMBEDDING_MODEL_PATH`, `KACHEDB_MODEL_PATH`), and FastEmbed fallback cache directory (`~/.fastembed_cache`).
  - Thread-safe ONNX CPU runtime engine with `threading.Semaphore(2)` concurrency throttling and CPU thread configuration (`intra_op_num_threads=4`).
  - Dynamic named tensor resolution: auto-detects `sentence_embedding` or `last_hidden_state` with mean pooling and attention mask gating.
- **Async Semantic Cache Non-Blocking Inference:**
  - Offloaded synchronous ONNX/embedding inference in `AsyncSemanticCache.get()` and `AsyncSemanticCache.set()` to worker threads via `asyncio.to_thread` to prevent event-loop blocking.
- **Auto-Selection Support:**
  - Added `embeddinggemma-2` provider detection in `_auto_select_embedder()`, respecting `KACHEDB_MODEL_PATH` and `KACHEDB_EMBEDDING_DIM`.
- **Packaging:**
  - Added optional dependency extra `pip install "kachedb[gemma]"` requiring `onnxruntime>=1.18.0` and `tokenizers>=0.19.0`.

---

## [0.3.0] — 2026-10-05

### Added
- **Redis Hash Primitives (`hset`, `hget`, `hdel`, `hexists`, `hlen`, `hgetall`):**
  - Added synchronous and asynchronous Hash commands across `KacheClient` and `AsyncKacheClient`.
  - Added pipeline batching support for all Hash commands in `Pipeline` and `AsyncPipeline`.
  - Native support for both single pair assignments (`hset(key, field, value)`) and multi-field dictionary mappings (`hset(key, mapping={...})`).
  - Automatic key/value decoding in `hgetall()` when `decode_responses=True`.
  - Full server parity with KacheDB Server `v0.3.0` / `v0.3.1` sub-25ns in-slot Megaslab Hash architecture.
- **Connection Resilience:**
  - Preserved socket connection lifecycle upon clean application-level `ResponseError` (e.g. `WRONGTYPE`).

---

## [0.2.0] — 2026-09-27

### Added
- **64-bit Bitmask Tag Pre-Filtering (`kachedb.tags`):**
  - Added `tags` module mapping string taxonomy tags to 64-bit integer bitmasks.
  - Added `tag_mask` and `tags` parameters to `vadd`, `vsearch`, `vadd_batch`, and `vsearch_batch` across `KacheClient` and `AsyncKacheClient`.
  - Enables sub-microsecond bitwise pre-filtering skipping non-matching vector candidates before computing SIMD dot products.
- **Hierarchical Document Chunking (`kachedb.chunker`):**
  - Added `chunk_document()` for splitting large context documents into hierarchical chunks with breadcrumb headers.
- **Parent Document Linkage (`parent_key`):**
  - Added `parent_key` parameter to vector operations allowing chunk vectors to link directly to their unabridged parent document in SwissTable.
- **Semantic Caching Enhancements (`kachedb.semantic`):**
  - Upgraded semantic caching pipeline to accept tag filters and automatically resolve parent documents upon nearest-neighbor cache hits.
- **Server Parity:**
  - Full compatibility with KacheDB Core `v0.2.0` Snapshot Encryption-at-Rest (`KDB\x03`) and Hybrid Context Engine.

---

## [0.1.1] — 2026-09-09

### Fixed
- **PyTorch Non-Writable Buffer Warning (`TensorCodec.from_buffer`):**
  - Resolved PyTorch 2.0+ `UserWarning: The given buffer is not writable` when reconstructing tensors from immutable `bytes` or read-only `memoryview`.
  - Converts immutable inputs safely to `bytearray` while maintaining zero-copy semantics for mutable shared memory buffers (`mmap.mmap`).

### Added & Improved
- **Code Coverage Expansion (97% Total Coverage):**
  - Added exhaustive tests in `tests/test_connection.py` covering low-level socket connections, handshake timeouts, and retry behavior.
  - Expanded pipeline execution and error handling tests in `tests/test_pipeline.py`.
  - Added full edge-case coverage for synchronous and asynchronous connection pools (`tests/test_pool.py`).
  - Added tests for `AsyncKacheClient` transaction rollbacks, binary value serialization, and cluster introspection commands.
  - Overall statement coverage increased to 97% with zero test warnings across 210 tests.

---

## [0.1.0] — 2026-09-09

### Added
- **Redis Admin & Keyspace Introspection Primitives (`KacheClient`, `AsyncKacheClient`, `Pipeline`, `AsyncPipeline`):**
  - Added `dbsize()`: returns the total number of keys stored in the database.
  - Added `type(key)`: returns the data type of the key (`"string"`, `"vector"`, or `"none"`).
  - Added `flushdb()` and `flushall()`: clears in-memory keyspace and returns `True`.
- **Server Parity & Compatibility:**
  - 100% feature parity with KacheDB Server `v0.1.0` production release.
  - Aligned documentation links with the official docs site at `https://vubon.github.io/kachedb/`.

---

## [0.1.0b3] — 2026-09-06

### Added
- **Phase 3 SQ8 Vector Quantization (`kachedb.vector` & `kachedb.semantic`):**
  - Added support for 8-bit Scalar Quantization (SQ8) compressing vector embeddings with 75% memory footprint reduction.
  - Client APIs and semantic caching pipelines seamlessly handle quantized vector queries.
- **HNSW Vector Indexing Commands:**
  - Added `vindex_create` support for Hierarchical Navigable Small World (`hnsw`) index type with configurable `m` and `ef_construction` parameters.
- **TLS 1.3 Transport Security & Mutual TLS (`kachedb.ConnectionPool`):**
  - Added native TLS 1.3 encryption across synchronous and asynchronous connection pools (`ssl=True`).
  - Added support for CA certificates (`ssl_ca_certs`), client certificate chains (`ssl_certfile`, `ssl_keyfile`), and hostname verification (`ssl_check_hostname`).
- **AOF & Administrative Commands:**
  - Added `bgrewriteaof()` command triggering online AOF journal compaction.

---

## [0.1.0b2] — 2026-09-03

### Added
- **Batch Vector Operations (`KacheClient` & `AsyncKacheClient`):**
  - Added `vadd_batch(index, items)` for bulk ingestion of vector embeddings and payloads in a single network round-trip.
  - Added `vsearch_batch(index, query_vectors, top_k, threshold)` for multi-query simultaneous vector nearest-neighbor search.
- **AI Ecosystem Integrations (`kachedb.integrations`):**
  - **LangChain:** `KacheDBCache` (exact-match prompt caching) and `KacheDBSemanticCache` (SIMD vector similarity matching).
  - **LlamaIndex:** `KacheDBKVStore` (key-value storage) and `KacheDBIndexStore` (index metadata storage).
- **Type Checking & Embedder Robustness:**
  - Dynamic type-safe fallback imports across `fastembed`, `sentence-transformers`, `openai`, and `vllm`.

---

## [0.1.0b1] — 2026-08-30

### Added
- **Complete Redis TTL Lifecycle (`kachedb.KacheClient` & `kachedb.AsyncKacheClient`):**
  - Added `expire`, `pexpire`, `expireat`, `pexpireat`, `ttl`, `pttl`, and `persist`.
- **Extended Redis Command Primitives:**
  - Added atomic operations: `mset`, `incr`, `decr`, `incrby`, `decrby`, `append`, `strlen`, and `info`.
- **Async Vector & Semantic Operations (`AsyncKacheClient`):**
  - Added asynchronous vector search and index operations: `vadd`, `vsearch`, `vdel`, and `vstats`.
- **Asynchronous Semantic Cache (`kachedb.semantic.AsyncSemanticCache`):**
  - Added high-level async intent matching and LLM response caching engine.
- **Full Pipeline Support (`Pipeline` & `AsyncPipeline`):**
  - Added support for all extended Redis primitives and TTL lifecycle commands in batch pipelines.

---

## [0.1.0a5] — 2026-08-28

### Added
- **In-Memory Semantic Cache Engine (`kachedb.semantic`):**
  - Added `SemanticCache` class for intent-based LLM query caching matching by cosine similarity ($< 50\ \mu\text{s}$ cache resolution) with automatic TTL eviction and threshold tuning.
  - Added `SearchResult` data class encapsulating matched key, similarity score, and cached response payload.
- **Pluggable Embedding Providers (`kachedb.semantic.embedders`):**
  - `TransformersEmbedder`: Native HuggingFace `AutoModel` with mean pooling over token embeddings.
  - `FastEmbedAdapter`: Lightweight ONNX Runtime embedding generator via `fastembed`.
  - `SentenceTransformersAdapter`: HuggingFace `SentenceTransformer` adapter.
  - `OpenAIAdapter`: Remote embedding integration with OpenAI (`text-embedding-3-small`).
  - `CallableAdapter`: Wrapper for any custom user embedding function (`Callable[[str], list[float]]`).
  - `MockEmbedder`: Deterministic, zero-dependency token and semantic-cluster pseudo-embedder for local tests and simulations.
- **Native Vector Client Operations (`kachedb.KacheClient`):**
  - `client.vadd(index, item_id, vector, payload, ex)`: Store vector embedding with optional metadata and TTL.
  - `client.vsearch(index, query_vector, top_k, threshold)`: Nearest-neighbor search returning `[(item_id, similarity, payload), ...]`.
  - `client.vdel(index, item_id)`: Remove vector from named index.
  - `client.vstats(index)`: Retrieve index dimension, active vector count, and RAM footprint.
- **Test Suite & Type Checking:** Added `tests/test_semantic_cache.py` and `tests/test_semantic_standalone.py` with full type annotations, mypy compliance, and ruff formatting (102/102 tests passing).

---

## [0.1.0a4] — 2026-08-26

### Added
- **SGLang (RadixAttention) KV-Cache Connector (`kachedb.sglang`):**
  - Added `KacheDBSGLangConnector` for microsecond-tier tree node offloading and prefix restoration via POSIX Shared Memory (`/dev/shm`).
  - Added `KacheDBRadixAdapter` with chained Blake2b hashing for variable-length token slices ($H_k = \text{Blake2b}(H_{\text{parent}} \,\|\, \text{len} \,\|\, \text{tokens})$).
  - Added `RadixNodeDescriptor` for tracking tree node IDs, layer offsets, parent hashes, and metadata.
- **Universal Multi-Precision DMA (`kachedb.dma` & `TensorCodec`):**
  - Added `TensorCodec` in `kachedb.descriptor` with dynamic registry mapping for `torch.bfloat16` (BF16), `torch.float16` (FP16), `torch.float32` (FP32), and `torch.int8` (INT8).
  - Refactored `KacheDBMemoryManager` into top-level `kachedb.dma`, universally shared across `kachedb.vllm` and `kachedb.sglang` with 100% backward compatibility.
- **Production Integration Guides:**
  - Added `docs/guides/vllm_integration_guide.md` with multi-GPU CLI flags, programmatic loops, and production `docker-compose.yml`.
  - Added `docs/guides/sglang_integration_guide.md` with RadixAttention tree-branching and multi-precision configurations.
- **Unit Test Suite:** Added `tests/test_sglang_connector.py` covering variable-length hashing, single/multi-node offloads, branching tree resolution, and multi-precision FP16/BF16/FP32/INT8 bit-exact roundtrips (85/85 tests passing).
- **Packaging:** Added `sglang = ["torch>=2.0", "sglang>=0.3.0"]` extra to `pyproject.toml`.

---

## [0.1.0a3] — 2026-08-25

### Added
- **vLLM Distributed KV-Transfer Connector (`kachedb.vllm`):**
  - Added `KacheDBConnector` subclassing vLLM's `KVConnectorBase` for zero-copy PagedAttention block offloading and restoration.
  - Added `KacheDBPrefixCache` for 64-bit deterministic chained token chunk hashing ($H_k = \text{hash}(H_{k-1} + \text{tokens})$).
  - Added `KacheDBMemoryManager` for microsecond-tier PagedAttention block swapping via POSIX Shared Memory (`/dev/shm`).
- **Unit Test Suite:** Added `tests/test_vllm_connector.py` covering block hash determinism, hash chaining, longest prefix search, and multi-layer PagedAttention tensor restoration (76/76 tests passing).
- **Packaging Dependencies:** Added `vllm = ["torch>=2.0", "vllm>=0.6.0"]` and `all = [...]` optional extras in `pyproject.toml`.
- **Documentation:** Added vLLM CLI launch guide (`vllm serve ... --kv-transfer-config`) and programmatic connector usage in `README.md`.

---

## [0.1.0a2] — 2026-08-25

### Added
- **TensorBlockDescriptor Serialization:**
  - Added `.to_bytes()` method to serialize 64-byte C-ABI descriptor headers to binary buffers.
- **LLM Precision Support:**
  - Expanded `TensorDType` enum to cover `FP32`, `FP16`, `BF16` (bfloat16), `FP8E4M3`, `FP8E5M2`, `INT8`, and `INT4` precisions.

---

## [0.1.0a1] — 2026-08-23

### Added
- **Initial Alpha Release of `kachedb` Python SDK:**
  - Synchronous `KacheClient` supporting `PING`, `GET`, `SET` (with `EX`/`PX` TTL), `MGET`, `DEL`, and `EXISTS`.
  - Asynchronous `AsyncKacheClient` with non-blocking `asyncio` networking.
  - Thread-safe `ConnectionPool` and `AsyncConnectionPool` with automatic health checks.
  - `Pipeline` and `AsyncPipeline` for batching multiple commands in a single TCP round-trip.
  - Zero-allocation RESP2/RESP3 streaming protocol reader (`RespReader` and `AsyncRespReader`).
  - Zero-copy tensor memory mapping utilities (`attach_shm`, `read_tensor`, `read_torch_tensor`) via Linux `/dev/shm`.
  - Full PEP 561 type safety annotations with `py.typed` marker.
