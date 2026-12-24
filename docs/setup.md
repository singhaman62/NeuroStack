# Running NeuroStack locally

The base runtime requires only the packages in requirements.txt and a modern
C++20 compiler. See the root README for native Windows and Linux startup.

## Real models (optional)

Use the existing local GGUF and SentenceTransformer models you are licensed to
use. Install compatible optional dependencies separately with the same Python
environment. Consult requirements-model.txt and requirements-batch.txt. Model
dependency installation may require a wheel or build tooling compatible with
your Python/OS; no weights are bundled. Offline loading is supported after
the files are present.

Example Linux configuration:

```bash
export NEUROSTACK_MODEL="$HOME/models/model.gguf"
export NEUROSTACK_EMBEDDING_MODEL="$HOME/models/embedding-model"
export NEUROSTACK_WORKERS=1
export NEUROSTACK_CONTEXT=1024
export NEUROSTACK_THREADS=4
python -m neurostack
```

On Windows use the equivalent PowerShell variables and DLL-aware launch in the
README. The laptop measurements used a Qwen2.5-0.5B-Instruct Q4 GGUF, MiniLM-L6-v2,
one worker and four inference threads where explicitly stated. This configuration
is memory-conscious, not a universally optimal configuration.

Without NEUROSTACK_MODEL or TRANSFORMERS_MODEL, generation is a deterministic
demo. Without NEUROSTACK_EMBEDDING_MODEL, document vectors are lexical hashes.
Never mix different embedding spaces in one collection; set NEUROSTACK_DATA to
a separate directory and re-ingest public test documents.

## Optional tensor batching

Install compatible torch/transformers dependencies and configure a downloaded
compatible local Transformers model directory with TRANSFORMERS_MODEL.
Unset NEUROSTACK_MODEL. The scheduler groups up to four jobs for 10 ms and
calls batch generation; results are full strings, not incremental tokens.
The dispatch contract is unit tested; actual model batching performance is
not measured.

## Separate HTTP inference workers (optional)

Run the following on three terminals using the same environment. Example Linux
commands:

```bash
python -m uvicorn neurostack.worker_app:app --host 127.0.0.1 --port 8001
# separate terminal:
python -m uvicorn neurostack.worker_app:app --host 127.0.0.1 --port 8002
# third terminal:
export NEUROSTACK_WORKER_URLS=http://127.0.0.1:8001,http://127.0.0.1:8002
python -m neurostack
```

Each process needs its own model memory; on an 8 GB laptop prefer one real
worker. The gateway can retry against another worker only before output.
This is not cross-process tensor batching or a distributed cluster coordinator.

## Docker / Prometheus / Grafana

Dockerfile, compose.yaml and deploy/ configuration are included for
development. Docker/Compose execution was not verified in the build
environment. Compose's workers use demo mode by default; its services
must be restricted to a trusted local environment. Do not expose the
gateway or Grafana anonymous viewer on a public network.

## Benchmarks

Run from the project root, server stopped for native/RAG benchmarks.
Use the Windows DLL wrapper if required. Inference benchmark runs against
an already-started local HTTP server; the other benchmarks construct their
own local temporary instances as appropriate.

```powershell
.\.venv\Scripts\python.exe -c "import os,runpy; dll=os.add_dll_directory(r'C:\msys64\ucrt64\bin'); runpy.run_module('benchmarks.semantic_benchmark',run_name='__main__')" --n 2000 --queries 100 --out benchmarks/semantic_results.json
```

For additional reproduction commands and scope, see benchmarks.md.
