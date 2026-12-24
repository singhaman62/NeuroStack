"""Offline ANN benchmark using real Python standard-library text and a local encoder.

No server, downloads, persistence changes, or paid APIs. Query documents are
held out of the indexed corpus. ANN recall measures agreement with exact
vector search, not human relevance.
"""
import argparse
import ast
import gc
import hashlib
import json
import os
import platform
import random
import sys
import sysconfig
import time
import tokenize
from pathlib import Path

from benchmarks.hnsw_compare import timings
from neurostack.native import NativeIndex


def collect_docs(root):
    """Read standard-library docstrings, never import or execute source files."""
    root = Path(root).resolve()
    seen = set()
    records = []
    excluded = {"site-packages", "dist-packages", "__pycache__", "test", "tests",
                "idlelib", "tkinter", "ensurepip", "venv"}
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in excluded and not d.startswith("."))
        for filename in sorted(files):
            if not filename.endswith(".py"):
                continue
            path = Path(directory) / filename
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                continue
            try:
                with tokenize.open(path) as src:
                    tree = ast.parse(src.read())
            except (OSError, SyntaxError, UnicodeError, ValueError):
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                         ast.AsyncFunctionDef)):
                    continue
                doc = " ".join((ast.get_docstring(node) or "").split())[:1200]
                if len(doc) < 80 or doc in seen:
                    continue
                seen.add(doc)
                relative = path.relative_to(root).as_posix()
                name = getattr(node, "name", "<module>")
                records.append((f"{relative}:{getattr(node, 'lineno', 1)}:{name}", doc))
    return records


def select_docs(n, queries, seed):
    records = collect_docs(sysconfig.get_path("stdlib"))
    if len(records) < n + queries:
        raise ValueError(f"Only {len(records)} unique docstrings available; reduce --n or --queries.")
    random.Random(seed).shuffle(records)
    return records[:n], records[n:n + queries]


def encode(model_name, documents, queries, batch_size, threads):
    # All model access must be offline; never substitute the demo hash embedder.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(threads)
    t = time.perf_counter()
    model = SentenceTransformer(model_name, local_files_only=True, device="cpu")
    model_load_seconds = time.perf_counter() - t
    t = time.perf_counter()
    def embed(records):
        return model.encode([x[1] for x in records], batch_size=batch_size,
                            normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=True)
    vectors = embed(documents)
    doc_embedding_seconds = time.perf_counter() - t
    t = time.perf_counter()
    query_vectors = embed(queries)
    query_embedding_seconds = time.perf_counter() - t
    info = {"model_load_seconds": round(model_load_seconds, 3),
            "doc_embedding_seconds": round(doc_embedding_seconds, 3),
            "query_embedding_seconds": round(query_embedding_seconds, 3),
            "max_seq_length": int(model.max_seq_length),
            "batch_size": batch_size, "cpu_threads": threads,
            "model_requested": Path(model_name).name}
    del model
    gc.collect()
    return vectors, query_vectors, info


def compare(vectors, query_vectors, m, efc, efs, strategies, k=10):
    dim = len(vectors[0])
    ground_truth = None
    summaries = []
    for strategy in strategies:
        print(f"Building {strategy} index...", file=sys.stderr, flush=True)
        index = NativeIndex(dim, m=m, ef_construction=efc,
                            diversity=strategy == "diversity")
        try:
            t = time.perf_counter()
            for i, vector in enumerate(vectors):
                index.upsert(i, vector)
            build = time.perf_counter() - t

            def measure(approx, ef):
                for q in query_vectors[:min(10, len(query_vectors))]:
                    index.search(q, k, approx, ef)
                samples, hits = [], []
                for q in query_vectors:
                    t = time.perf_counter_ns()
                    result = index.search(q, k, approx, ef)
                    samples.append((time.perf_counter_ns() - t) / 1e6)
                    hits.append([h["id"] for h in result])
                return samples, hits

            times, truth = measure(False, 64)
            if any(len(set(row)) != k for row in truth):
                raise RuntimeError("Incomplete exact ground truth")
            if ground_truth is None:
                ground_truth = truth
            elif [set(row) for row in truth] != [set(row) for row in ground_truth]:
                raise RuntimeError("Exact results differ across strategies")
            rows = [{"algorithm": "exact", "ef": None, "recall_at_k": 1.0,
                     **timings(times)}]
            for ef in efs:
                times, hits = measure(True, ef)
                recall = sum(len(set(a) & set(b)) / k for a, b in zip(truth, hits))
                recall /= len(truth)
                rows.append({"algorithm": "hnsw", "ef": ef,
                             "recall_at_k": round(recall, 4), **timings(times)})
            summaries.append({"strategy": strategy, "m": m,
                              "ef_construction": efc,
                              "build_seconds": round(build, 3), "results": rows})
        finally:
            index.close()
    return summaries, ground_truth


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.environ.get("NEUROSTACK_EMBEDDING_MODEL")
                   or "sentence-transformers/all-MiniLM-L6-v2",
                   help="Existing local SentenceTransformer folder or cached model ID")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--queries", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--ef-construction", type=int, default=100)
    p.add_argument("--ef", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--strategy", choices=["both", "nearest", "diversity"], default="both")
    p.add_argument("--reverse", action="store_true", help="Reverse strategy order for repeat runs")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if (a.n < 10 or min(a.queries, a.batch_size, a.threads) < 1 or
            a.m < 2 or a.ef_construction < a.m or min(a.ef) < 10):
        p.error("Require n >= 10, positive sizes, m >= 2, efConstruction >= m and ef >= 10")
    # Fail before loading models if the native upgrade is missing.
    probe = NativeIndex(1, m=a.m, ef_construction=a.ef_construction, diversity=False)
    probe.close()
    documents, queries = select_docs(a.n, a.queries, a.seed)
    print(f"Selected {len(documents)} documents and {len(queries)} held-out queries.",
          file=sys.stderr, flush=True)
    try:
        vectors, qvectors, embedding = encode(a.model, documents, queries, a.batch_size, a.threads)
    except (OSError, ImportError, ValueError) as exc:
        raise SystemExit(f"Offline embedding model unavailable: {exc}\n"
                         "Use --model with your existing local SentenceTransformer model folder.") from exc
    strategies = ["nearest", "diversity"] if a.strategy == "both" else [a.strategy]
    if a.reverse:
        strategies.reverse()
    indexes, truth = compare(vectors, qvectors, a.m, a.ef_construction, a.ef, strategies)
    corpus_sha = hashlib.sha256(json.dumps([documents, queries], ensure_ascii=False).encode()).hexdigest()
    output = {
        "workload": {"source": "Installed Python standard-library docstrings",
                     "corpus_sha256": corpus_sha, "vectors": len(documents),
                     "dimensions": len(vectors[0]), "queries": len(queries),
                     "k": 10, "seed": a.seed, "query_type": "disjoint held-out docstrings"},
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "processor": platform.processor()},
        "embedding": embedding,
        "indexes": indexes,
        "exact_examples": [{"query": queries[i][0],
                            "top_3": [documents[j][0] for j in truth[i][:3]]}
                           for i in range(min(3, len(queries)))],
        "limitations": ("Actual text embeddings from the selected offline encoder, but "
                        "a small technical corpus with automatically held-out text, not a "
                        "human-labeled RAG evaluation. Recall@k means exact-neighbor overlap, "
                        "including possible tie effects. Native build excludes embedding generation; "
                        "query times exclude encoding and include ctypes. Single run, single "
                        "calling thread, no HTTP/WAL latency. Repeat with --reverse and additional "
                        "seeds before making performance claims.")
    }
    result = json.dumps(output, indent=2)
    print(result)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
