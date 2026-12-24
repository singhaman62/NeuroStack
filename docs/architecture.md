# NeuroStack engineering design: implemented v0.1.0

## Components and ownership

| Component | Source | Ownership |
|---|---|---|
| Native index | vectorcore/src/vectorcore.cpp | normalized vectors, graph, live IDs |
| C ABI | vectorcore/src/c_api.cpp | safe handle and error boundary |
| Collection/store | neurostack/store.py | WAL, checkpoints, metadata, collection synchronization |
| Scheduler | neurostack/scheduler.py | FIFO admission, deadlines, cancellation, local worker pool |
| Runtime | neurostack/runtime.py | demo/extractive, local llama, optional true batch, remote adapters |
| Worker server | neurostack/worker_app.py | one runtime per HTTP process |
| API | neurostack/api.py | input validation, route, request identity |
| Metrics | neurostack/metrics.py | counters, gauges, fixed histogram buckets, recent traces |

## VectorCore

For dimension d a nonzero vector is normalized once, rejecting nonfinite and invalid dimensions. Similarity for normalized vectors is clamped dot product. Exact search maintains a heap of at most k hits, then sorts score descending, ID ascending. Time O(Nd + N log k). HNSW uses a seeded geometric layer assignment and greedy descent from a top-layer entry point. Layer search uses a min-heap of unexpanded candidates and max-heap of best discovered candidates, bounded by ef. Insert defaults to nearest M candidates and prunes adjacency to M (2M at layer zero); an optional diversity-aware selection policy is available. Reciprocal pruning caches candidate distances before sorting. See [HNSW upgrade](hnsw_upgrade.md). Graph traversal may include tombstones; emitted results include only live versions. If candidate count is insufficient, exact search is used. Approximate recall is empirical, not guaranteed. C++ shared_mutex permits overlapping native readers and exclusive mutations; Python collection locking currently serializes persistence+search. A direct native concurrency test verifies read/write correctness.

Collection transactions are validated, serialized and appended to a checksummed per-collection WAL, flushed and fsynced before applying to record state and the native index. Checkpoint JSON stores the last sequence every 64 commits. Recovery reads v1/v2 snapshots and replays valid frames newer than the checkpoint; incomplete tails are truncated and corruption fails closed. Full WAL retention avoids premature rotation but consumes growing disk space. Native graph is rebuilt on restart. See [WAL upgrade design](wal_upgrade.md) for the exact guarantees and limitations.

## InferX

Incoming requests get a correlation ID, monotonic deadline, 128-event bounded output queue and cancellation event. Admission queue capacity 32; when full return 429. One worker thread owns one model runtime to avoid concurrent mutation of backend model state. Worker pops FIFO, marks running, records queue wait, runs model generation and writes chunks to bounded per-request buffer; blocked stream producers wait only until deadline/cancellation. Queue expiration/cancellation prevents execution. Errors retry once if no output has been produced; after first chunk, no automatic retry. Completion emits terminal status over SSE. Nonstream requests consume the same event buffer internally. Jobs retained in memory for cancellation and bounded by 2048. Real runtime blocking may delay cancellation.

Optional Transformers path collects up to 4 requests for 10 ms and invokes tensor-batched generation; outputs are complete strings. Optional remote HTTP workers execute per-request streams, and the adapter rotates target addresses after a failure. Worker processes have independent memory/models; no global registry, speculative decoding or GPU cache management.

## LLMLens

Metrics are bounded in cardinality (no prompt, user or request IDs as labels). Histograms use cumulative fixed buckets. The bounded recent trace buffer correlates HTTP and inference records by request ID. HTTP latency is response-header latency, while inference latency includes full job lifecycle. Prometheus text exposes actual metrics, Grafana provisioning reads those metrics. No persistent trace store or OpenTelemetry spans yet.

## Integration flow

1. Ingest chunks of 220 words with 40-word overlap (stride 180). Store title/text/source ID alongside vectors.
2. Embed query in same space, retrieve top-K via graph search, filter nonpositive similarities, build context.
3. Select a response policy: legacy schedules generation with retrieved sources; grounded checks evidence and requires a source quote or falls back/abstains; evidence-only presents a cited excerpt without scheduling a model job.
4. Expose retrieved source list, answer status, and source citation; grounded streaming buffers before validation.
5. Record telemetry from real calls.

## Security boundary and decisions

Local single-owner prototype. No credentials, no proprietary data, no external calls unless local worker URLs configured, no auto-download of model files. Default inputs are synthetic. Public access requires auth, TLS, bounded request streaming, rate limits, data retention, model safeguards, and independent validation. Treat document text as untrusted content; the runtime can be prompt-injected because it merely constructs prompts, but it has no execution tools or privileged actions. Do not connect it to sensitive data or actions.

## HLD-to-MVP changes

- Use C++ C ABI + ctypes instead of pybind11 because it is install-free.
- Runtime uses optional open-model adapters, not custom tensor kernels.
- Implement the WAL with atomic JSON checkpoints; defer log rotation and advanced storage optimizations.
- Dashboard uses plain HTML/CSS/JS; no frontend bundler.
- Correlated trace buffer and Prometheus instead of full OTel pipeline.
- GGUF and semantic retrieval have measured laptop results; actual Transformers batching remains unmeasured. Future work: further model evaluation, WAL rotation, larger HNSW experiments, thread-level API concurrency, distributed orchestration, robust production security and OTel.
