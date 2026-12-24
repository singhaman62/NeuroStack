# Validation record

The record below describes the initial build. See later upgrades and the measured Windows results in [benchmarks.md](benchmarks.md).

Build environment: Linux x86_64, Python 3.12.16, g++ 14.2.0. No GPU/model weights, Docker Engine, CMake or functional Chromium binary available.

Verified:
- Direct native C++20 shared library build and C++ test executable: passed.
- Python unittest suite: 9 tests passed, including independent exact-search reference, HNSW/update/delete, snapshot recovery, simulated disk failure, deadline, overload/cancellation, pre-output retry, batch dispatch, and HTTP/document QA.
- Live remote-worker smoke: two independent Uvicorn worker processes plus gateway; terminated one worker; successful pre-output retry via surviving worker.
- Seeded vector benchmark: 5,000 vectors, 64 dimensions, 100 queries, top 10. Raw report: benchmarks/vector_results.json.
- Web JS syntax checked with Node; HTTP root and API smoke passed. Browser visual/interaction validation attempted but could not start Chromium (missing binary).
- Model adapters were not run with actual weights. No actual model inference or batch throughput claim.
- Docker Compose/Grafana configuration included but not executed here. Windows/WSL-specific local setup has not been run here.

## Current release candidate

- Release preparation on Linux: C++ native tests passed; all 26 Python regression tests passed; live HTTP worker termination and retry passed; evidence-only demo benchmark completed.
- Windows laptop: reported successful native compilation, 20-test WAL regression suite and subsequent real-model benchmark outputs. All 26 Windows regression tests passed in 1.068 seconds using the demo runtime.
- See [release checklist](release_checklist.md) for publish gates.
