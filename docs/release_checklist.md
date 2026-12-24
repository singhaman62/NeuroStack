# NeuroStack release checklist (v0.1.0)

The release target is a local infrastructure prototype and reproducible portfolio
repository. This is a first public version, not a production-ready claim. Publish
only personal project source and deliberately reviewed public/synthetic benchmark
results. Do not include employer data, internal code, model weights or real
user documents.

## Before publishing

- [ ] Stop the server. Do not delete .venv, data, models or backup folders.
- [ ] Build native library and run C++ tests.
- [ ] Run all 26 Python regression tests with demo runtime (so CI is reproducible).
- [ ] Run the live HTTP worker failover smoke, or rely on Linux CI if Windows
      subprocess/DLL setup prevents it. Confirm the CI result.
- [ ] Keep the original benchmark JSONs and final evidence results; inspect
      answerable_details/unanswerable_details. Mark them as authored synthetic QA.
- [ ] Launch the dashboard with your usual model configuration; test all three
      QA modes manually. Dashboard browser interaction has not been visually
      verified on the build host.
- [ ] Review README and benchmark scope. Do not claim 100% LLM accuracy or
      equate native QPS with RAG requests.
- [ ] Inspect raw files, tracked paths, staged diff and Git history for private
      material. The preflight is only an additional heuristic.

Windows regression command (child-process environment cleanup avoids loading
models and does not modify the PowerShell session):

```powershell
$env:Path = "C:\msys64\ucrt64\bin;$env:Path"
.\.venv\Scripts\python.exe build_native.py --test
.\.venv\Scripts\python.exe -c "import os,runpy; dll=os.add_dll_directory(r'C:\msys64\ucrt64\bin'); [os.environ.pop(k,None) for k in ('NEUROSTACK_MODEL','NEUROSTACK_EMBEDDING_MODEL','TRANSFORMERS_MODEL','NEUROSTACK_WORKER_URLS')]; runpy.run_module('unittest',run_name='__main__')" discover -s tests -v
```

The Linux build environment has verified C++ tests, 26 Python tests,
a live remote-worker smoke including termination and pre-output recovery,
and a demo evidence-only benchmark. Current Windows full regression
and actual GitHub Actions execution are user-side validation gates.

## Stage carefully

Use the existing repo if present. From the project root:

```powershell
git status --short
git remote -v
```

If the directory is not a repository, initialize once with `git init`.
Review the output; then stage the project source:

```powershell
git add -- README.md LICENSE .gitignore .dockerignore .github .vscode CMakeLists.txt Dockerfile compose.yaml setup.sh build_native.py requirements.txt requirements-model.txt requirements-batch.txt neurostack vectorcore web deploy docs scripts tests examples
```

Stage benchmark code and reviewed outputs separately. This example stages only
Python benchmark scripts and the named reproducible reports; confirm every path
exists, or omit absent files:

```powershell
git add -- 'benchmarks/*.py'
git add -- benchmarks/semantic_results.json benchmarks/semantic_results_reverse.json benchmarks/local_wal_results.json benchmarks/hnsw_comparison_m16.json benchmarks/hnsw_comparison_m32.json benchmarks/local_rag_results.json benchmarks/local_grounded_rag_results.json benchmarks/local_evidence_results.json
```

Add other reviewed benchmark JSON files if you want to preserve all experiments.
Inspect the index:

```powershell
.\.venv\Scripts\python.exe scripts/release_check.py
git diff --cached --stat
git diff --cached
```

A passed check is **not** a secret audit. It only checks staged/tracked blobs for
certain paths, sizes and key patterns. If blocked, review the listed path and
unstage it or remove it from the index without deleting local files. If any secret
was previously committed, do not publish the history until resolved.

After you have reviewed the staged content:

```powershell
git commit -m "Prepare NeuroStack v0.1.0 portfolio release"
```

## Publish

Create a new **empty private** GitHub repository initially, without automatically
adding a README or license if your local repo already contains these. Copy its
HTTPS URL. Run the following only when there is no existing origin; otherwise
inspect and use the correct origin, without changing an unrelated repository.

```powershell
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/NeuroStack.git
git push -u origin main
```

Replace YOUR_USERNAME; do not include tokens in the remote URL. Git may prompt
for authentication. Check the repository contents, Actions run and README links.
Then switch repository visibility to public if you are comfortable sharing the
reviewed project and history. Create a v0.1.0 GitHub release only after these checks.

No remote is created or pushed by the release preflight or upgrade installer.

## Portfolio positioning

Describe the project as a self-hosted AI infrastructure prototype with custom
C++ HNSW/exact retrieval, durable storage, request scheduling, and evidence-backed
document QA. The core engineering story: measured trade-offs, evidence-driven
debugging, failure recovery, local resource constraints and reproducible tests.
A portfolio project can strengthen an application but cannot guarantee interviews.
