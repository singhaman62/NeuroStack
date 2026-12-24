# Diversity-aware graph neighbor selection

NeuroStack now supports two HNSW graph construction policies. The original
nearest-distance policy is still the default. The optional diversity policy
sorts candidates by distance to the query node and ID, prefers candidates that
are not closer to an already selected neighbor than to the query node, and
fills unused slots with rejected candidates. Both forward edges and reciprocal
edge pruning use the selected policy. Reciprocal pruning also computes
candidate distances once before sorting, in both strategies.

This is an experimental graph construction improvement, not a new ANN
algorithm or a claim of a particular production speedup. It changes index
construction, not the exact cosine-search definition or WAL data format.
The graph is rebuilt from the stored vectors on recovery; no document
re-embedding or WAL conversion is needed.

## Validation and paired testing

Stop the server before editing code / rebuilding the native DLL. Build and run
native tests, then run Python tests with demo runtimes to avoid loading models.
Run the paired benchmark from the project root:

```powershell
$env:Path = "C:\msys64\ucrt64\bin;$env:Path"
.\.venv\Scripts\python.exe build_native.py --test
.\.venv\Scripts\python.exe -c "import os,runpy; dll_dir=os.add_dll_directory(r'C:\msys64\ucrt64\bin'); runpy.run_module('benchmarks.hnsw_compare',run_name='__main__')" --n 10000 --dim 384 --queries 100 --m 16 --ef-construction 100 --ef 64 128 256 --out benchmarks/hnsw_comparison_m16.json
```

The benchmark uses the same seeded dataset, query sequence and graph
configuration for each policy, verifies that exact answers are identical, and
uses only one native index at a time. Report recall@10, p50/p95 latency, QPS,
and graph build time. These are local synthetic results. Repeat experiments,
try real embedding datasets, and account for Windows resource pressure
before setting performance targets.

To enable the experimental strategy in the service after verification,
set `$env:NEUROSTACK_HNSW_DIVERSITY = "1"` in the server's PowerShell
before restarting. Remove that variable to restore nearest-neighbor
construction. The paired benchmark explicitly controls its strategy regardless
of this setting. The change requires a rebuilt native library, not a new model.
