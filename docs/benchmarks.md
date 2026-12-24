# NeuroStack — measured engineering results

Reported local experiments from December 2026, personal Windows 11 laptop
(Intel Core i5-1235U, 7.68 GB RAM, Intel Iris Xe, Python 3.13.3, native MSYS2
UCRT64 GCC). The results below were transcribed from terminal outputs; retain
the matching JSON files for reproducibility. Metrics do not imply production
readiness, GPU acceleration, or performance against external engines.

## Native semantic vector search

2,000 Python standard-library docstrings, 100 disjoint held-out docstrings,
384D normalized all-MiniLM-L6-v2 embeddings, k=10, seed 42, M=16,
efConstruction=100. Both runs use the same corpus hash:
`7a5aa7d4f25d8c68559af45bcd249b3713fde48050a3746238d7801ad0963942`.
The second run reverses strategy order; same seed/corpus, not independent datasets.

| Run | Strategy | ef | Recall@10 | P95 ms | QPS | Build s |
|---|---|---:|---:|---:|---:|---:|
| Forward | Exact (nearest index) | — | 1.000 | 0.5162 | 2225.0 | — |
| Forward | Nearest HNSW | 32 | 0.995 | 0.1992 | 6367.0 | 0.653 |
| Forward | Diversity HNSW | 32 | 0.996 | 0.2186 | 5502.2 | 1.023 |
| Reverse | Exact (nearest index) | — | 1.000 | 0.4842 | 2248.5 | — |
| Reverse | Nearest HNSW | 32 | 0.995 | 0.1894 | 6518.4 | 0.591 |
| Reverse | Diversity HNSW | 32 | 0.996 | 0.2649 | 5106.1 | 1.126 |

Arithmetic means: nearest HNSW 6442.7 QPS vs exact 2236.75 QPS (2.88×);
P95 0.1943 ms vs 0.5002 ms (61.2% lower). At ef=128, nearest had 100%
exact-neighbor overlap on both runs. Query embedding itself took 2.518 s and
2.344 s for batches of 100 (not included in search latency). Native QPS is
sequential search throughput, includes ctypes, excludes embeddings, HTTP, WAL and
LLM. Recall compares IDs to exact vector search, not semantic relevance.

Expected raw files: `benchmarks/semantic_results.json`,
`benchmarks/semantic_results_reverse.json`.

## Synthetic Gaussian HNSW experiments

10,000 independent Gaussian vectors, 384D, 100 queries, k=10, seed 42.
Paired nearest/diversity comparison:

| Graph | Selection | ef | Recall@10 | P95 ms | Build s |
|---|---|---:|---:|---:|---:|
| M16/efc100 | nearest | 128 | 0.576 | 1.5208 | 9.010 |
| M16/efc100 | nearest | 256 | 0.790 | 2.7360 | 9.010 |
| M16/efc100 | diversity | 256 | 0.791 | 3.3915 | 14.903 |
| M32/efc200 | nearest | 128 | 0.850 | 2.7534 | 39.439 |
| M32/efc200 | nearest | 256 | 0.966 | 4.9428 | 39.439 |
| M32/efc200 | diversity | 256 | 0.961 | 3.7698 | 51.171 |
| M32/efc200 | nearest | 512 | 0.994 | 5.6994 | 39.439 |

Exact P95 for M32 nearest comparison: 3.1265 ms. Increasing graph degree and
search breadth improved recall but did not improve speed at >=95% recall on
this synthetic workload. Diversity was not consistently superior. The original
M16 build observation was 19.772 s vs 9.010 s after distance caching, but this
cross-run difference is not a controlled speedup claim. Retain nearest default.
Service HNSW requests still default to ef=64 (benchmark ef=32 is not a service-wide
default).

Raw files: `vector_10000_384.json`, `vector_tuning_m32_efc200.json`,
`hnsw_comparison_m16.json`, `hnsw_comparison_m32.json` in benchmarks/.

## Durable storage

1,000 records, dimension 384, single local run:

| Metric | Measured |
|---|---:|
| Valid records recovered | 1000/1000 |
| Last checkpoint sequence | 960 |
| Commit P50 | 3.800 ms |
| Commit P95 | 5.463 ms |
| Commit throughput | 161.3 records/s |
| Recovery including native index rebuild | 845.091 ms |
| WAL bytes | 7,654,888 |
| Checkpoint bytes | 7,325,974 |

Includes native insertion, WAL fsync and periodic checkpoint latency, not a
comparison against the old snapshot-only code. Native/unit tests cover torn tails,
checksum errors, replay checkpoints and an induced process stop after WAL sync
before in-memory apply. Not a claim of hardware power-loss durability.
Raw: `benchmarks/local_wal_results.json`.

## Local model inference

Qwen2.5-0.5B-Instruct Q4 GGUF, 1 worker, 12 requests, concurrency 4,
all completed with zero errors:

| Inference threads | Requests/s | P50 latency ms | P95 latency ms | P50 first chunk ms |
|---:|---:|---:|---:|---:|
| 2 | 0.61 | 6471.662 | 6789.086 | 4756.779 |
| 4 | 0.76 | 4983.924 | 5717.292 | 3626.122 |
| 6 | 0.57 | 6965.711 | 8713.112 | 4755.940 |

Four threads were best in these single runs; CPU/RAM/power/thermal differences
can change results. Chunks are not necessarily tokens; do not report token/s
from this benchmark. Raw files: baseline_1worker_4threads.json,
experiment_1worker_2threads.json, experiment_1worker_6threads.json.

## End-to-end document QA

12 authored fictional technical documents, 12 answerable questions, 4
unanswerable questions, top_k=3. MiniLM semantic embeddings; Qwen GGUF for
baseline/legacy/grounded generation. Evidence-only requests bypass generation.
The original dataset informed development; no generalization or independent
holdout claim.

| Metric | Legacy | Grounded | Evidence only |
|---|---:|---:|---:|
| Expected source Hit@3 | 1.000 | 1.000 | 1.000 |
| MRR@3 | 0.9583 | 0.9583 | 0.9583 |
| Expected token present | 4/12 | 4/12 | 12/12 |
| Expected-source citation | 11/12 | 4/12 | 12/12 |
| Unanswerable abstention heuristic | 0/4 | 4/4 | 4/4 |
| RAG median ms | 1602.0632 | 1187.3936 | 24.6463 |
| RAG P95 ms | 1978.2507 | 2460.4276 | 100.5571 |

Evidence-only median response latency was **65.0× lower in ratio** than legacy
(1602.0632 / 24.6463), but this is a change in response policy, not faster
model inference. Evidence-only used 12 cited excerpts and four abstentions.
Grounded gave four validated quotes, eight model abstentions and four
evidence abstentions. The closed-book model did not produce the expected tokens.
A matching token or citation does not establish semantic correctness or absence
of hallucinations. In-process ASGI latency, sequential, no network sockets;
cold initialization excluded. Do not describe evidence-only as 100% LLM accuracy.

Raw files: `benchmarks/local_rag_results.json`,
`benchmarks/local_grounded_rag_results.json`,
`benchmarks/local_evidence_results.json`. Additional authored transfer dataset
available via --dataset transfer; laptop transfer results not yet measured.

## Reproduction and next validation

See each benchmark CLI --help. Use the same model, dataset, k, seed, thread count
and strategy order. Save raw results alongside these summaries. Benchmark on
additional seeds and domains, test larger corpora, and separate full HTTP inference
latency from native search or in-process extractive QA. The Linux regression and
demo checks are functional tests, not evidence of production load handling.
