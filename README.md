# NeuroStack

**Self-hosted AI infrastructure on a laptop.** An original C++20 vector index, durable local storage, a bounded LLM request scheduler, semantic document retrieval and live observability in one system.

![License: MIT](https://img.shields.io/badge/license-MIT-blue)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB)

NeuroStack is a **portfolio-grade local prototype**, designed to make the systems underneath RAG and model serving observable, testable and explainable. It is not a managed vector database, a distributed consensus system, a new LLM, or a production-ready SaaS.

## Why this project?

A standard RAG application hides database indexing, durability, request scheduling and retrieval quality behind external APIs. NeuroStack implements these layers locally so you can investigate latency, recall, reliability and resource constraints rather than simply call a hosted model.

| Component | Responsibility |
|---|---|
| **VectorCore** | C++20 exact cosine search and HNSW; CRUD, configurable graph construction, Python C ABI |
| **Storage** | Checksummed write-ahead log, periodic checkpoints, crash replay |
| **InferX** | Bounded FIFO admission, streaming, cancellation, deadlines, pre-output retries, optional separate workers |
| **Document QA** | Local semantic embeddings, retrieval, three explicit answer policies and citations |
| **LLMLens** | Counters, histograms, request traces and dashboard; Prometheus/Grafana configuration |

## Benchmarks

Two repeated runs on a Windows 11 Intel Core i5-1235U laptop (7.68 GB RAM), using 2,000 real MiniLM text embeddings, 100 held-out queries, 384 dimensions and k=10:

| Metric | Exact | HNSW (M=16, efConstruction=100, efSearch=32) |
|---|---:|---:|
| Recall@10 | 100% | 99.5% |
| Mean measured P95 | 0.5002 ms | **0.1943 ms** |
| Mean measured QPS | 2,236.75 | **6,442.7** |

- **2.88×** native search throughput and **61.2%** lower measured P95 on that dataset.
- **1,000/1,000** stored vectors recovered in a separate WAL benchmark, with measured recovery including index rebuild of **845.091 ms**.
- Evidence-only document QA returned the expected identifier in **12/12** authored cases, abstained on **4/4** missing-answer questions and had **24.65 ms** median in-process request latency.

These are workload-specific, local results, not production capacity, general language understanding, or end-to-end inference QPS. The GGUF model was insufficient for many answerable questions; evidence-only output does not generate model tokens. Synthetic 10,000-vector experiments also showed the accuracy/latency trade-off. See the full [benchmark report](docs/benchmarks.md), including failures, baseline values, environment and limitations.

## Architecture

```mermaid
flowchart TD
    U["Browser dashboard / REST client"] --> G["FastAPI gateway"]
    G --> V["VectorCore C++20 / ctypes"]
    V --> W["WAL + checkpoint"]
    G --> E["MiniLM or demo embedder"]
    E --> V
    V --> Q["Evidence selection"]
    Q --> A["Evidence only / abstain"]
    Q --> S["InferX scheduler"]
    G --> S
    S --> M["Local GGUF / optional Transformers / HTTP workers"]
    M --> G
    A --> G
    G --> O["Metrics and correlated traces"]
    S --> O
    O --> P["Prometheus / dashboard"]
```

Read [architecture](docs/architecture.md), [WAL](docs/wal_upgrade.md), [HNSW selection](docs/hnsw_upgrade.md), and [grounded document QA](docs/grounded_rag.md).

## Quick start

Prerequisites: Python 3.12 or compatible Python 3.13, Git, a C++20 compiler (modern GCC/Clang; MSYS2 UCRT64 on native Windows). No paid API keys or model weights are necessary for the demo.

### Windows PowerShell (MSYS2 UCRT64)

From the repository root after installing MSYS2 UCRT64 GCC:

```powershell
$env:Path = "C:\msys64\ucrt64\bin;$env:Path"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_native.py --test
.\.venv\Scripts\python.exe -c "import os,runpy; dll=os.add_dll_directory(r'C:\msys64\ucrt64\bin'); runpy.run_module('unittest',run_name='__main__')" discover -s tests -v
.\.venv\Scripts\python.exe -c "import os,uvicorn; dll=os.add_dll_directory(r'C:\msys64\ucrt64\bin'); uvicorn.run('neurostack.api:app',host='127.0.0.1',port=8000)"
```

### Linux / WSL

```bash
bash setup.sh
source .venv/bin/activate
python -m neurostack
```

Open [localhost:8000](http://127.0.0.1:8000) and the [API docs](http://127.0.0.1:8000/docs). The default runtime is a deterministic extractive demo, **not an LLM**; default lexical feature hashes are not semantic embeddings.

### Use the console

1. **VectorCore:** insert vectors and compare exact/HNSW search.
2. **InferX:** stream a prompt and inspect scheduler metrics.
3. **Document QA:** ingest the sample document and compare grounded, evidence-only and legacy responses.
4. **LLMLens:** inspect requests, worker status, search and inference telemetry.

For a real CPU GGUF model (e.g. licensed Qwen2.5-0.5B-Instruct Q4) and MiniLM semantic embeddings, install compatible optional packages and configure existing local files. Never commit weights or confidential documents.

```powershell
$env:NEUROSTACK_MODEL = "C:\path\to\local-model.gguf"
$env:NEUROSTACK_EMBEDDING_MODEL = "C:\path\to\local-embedding-model"
$env:NEUROSTACK_WORKERS = "1"
$env:NEUROSTACK_THREADS = "4"
$env:NEUROSTACK_CONTEXT = "1024"
```

See [model configuration, separate workers and deployment](docs/setup.md). Use a new collection/data directory when changing embeddings; do not mix embedding spaces.

## API example

```bash
curl -X POST http://127.0.0.1:8000/v1/documents/ingest -H 'Content-Type: application/json' -d '{"title":"Example policy","text":"Annual leave requires manager approval."}'
curl -X POST http://127.0.0.1:8000/v1/rag/query -H 'Content-Type: application/json' -d '{"prompt":"What approval does annual leave require?","answer_mode":"evidence"}'
```

Three answer modes:
- `grounded`: model quote validation, evidence fallback, explicit abstention.
- `evidence`: selected cited excerpt; no generation job.
- `legacy`: original LLM context prompt.

Evidence selection is a lexical heuristic, not a proof of semantic entailment. Use the cited document to verify the answer.

## Testing and reproduction

```bash
python build_native.py --test
python -m unittest discover -s tests -v
python tests/smoke_workers.py
python -m benchmarks.hnsw_compare --n 10000 --dim 384 --queries 100 --m 16 --ef-construction 100 --ef 64 128 256
python -m benchmarks.semantic_benchmark --n 2000 --queries 100 --out benchmarks/semantic_results.json
python -m benchmarks.rag_evaluation --answer-mode evidence --out benchmarks/local_evidence_results.json
```

The real-model benchmarks require compatible local model files. Windows native commands need the DLL path as in Quick Start. CI uses the demo / test runtimes and does not download model weights.

## Limitations and roadmap

- Single-owner local storage. WAL is retained, no rotation or multi-writer replication. Graph rebuilt at restart; crash tests are not a power-loss certification.
- Custom HNSW implementation trades accuracy for speed; tuning depends on dataset. No claim of superiority to FAISS, Qdrant, Milvus or other optimized systems.
- Local model serving uses adapters; no custom GPU kernels, continuous batching, or true distributed orchestration. Optional Transformers batching contract is test-verified but real model batching and Docker/Compose are not fully validated here.
- Grounded/extractive QA can abstain incorrectly or choose a relevant-looking but incorrect passage.
- No public-deployment security, authentication, TLS, tenant isolation, or production-grade DoS/prompt-injection protections. Keep service on localhost and use public/synthetic data.
- Further work: multi-seed and larger real datasets, WAL compaction, load testing, public QA evaluation, stronger evidence verification and production security.

## Documentation

- [Benchmark report](docs/benchmarks.md)
- [Setup and model configuration](docs/setup.md)
- [System design](docs/architecture.md)
- [Validation record](docs/validation.md)
- [Release checklist](docs/release_checklist.md)

Licensed under the [MIT License](LICENSE). Third-party model licenses and dependencies remain separate. No model weights are included.
