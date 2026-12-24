"""Paired, seeded nearest-neighbor vs diversity-aware HNSW experiment."""
import argparse
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path

from neurostack.native import NativeIndex


def timings(samples):
    ordered = sorted(samples)
    return {
        "p50_ms": round(statistics.median(samples), 4),
        "p95_ms": round(ordered[math.ceil(.95 * len(samples)) - 1], 4),
        "qps": round(len(samples) * 1000 / sum(samples), 1),
    }


def run(n=5000, dim=384, queries=100, seed=42, m=16,
        ef_construction=100, efs=(64, 128, 256)):
    k = min(10, n)
    # Generate the same vector and query sequence for both indexes. A second
    # random generator keeps query generation outside of the measured build.
    query_rng = random.Random(seed)
    for _ in range(n * dim):
        query_rng.gauss(0, 1)
    qs = [[query_rng.gauss(0, 1) for _ in range(dim)] for _ in range(queries)]
    indexes = []
    ground_truth = None
    for strategy, diversity in (("nearest", False), ("diversity", True)):
        rng = random.Random(seed)
        index = NativeIndex(dim, m=m, ef_construction=ef_construction,
                            diversity=diversity)
        try:
            start = time.perf_counter()
            for i in range(n):
                index.upsert(i, [rng.gauss(0, 1) for _ in range(dim)])
            build = time.perf_counter() - start

            def measure(approximate, ef):
                for q in qs[:min(10, queries)]:
                    index.search(q, k, approximate, ef)
                times, hits = [], []
                for q in qs:
                    t = time.perf_counter_ns()
                    results = index.search(q, k, approximate, ef)
                    times.append((time.perf_counter_ns() - t) / 1e6)
                    hits.append({h["id"] for h in results})
                return times, hits

            exact, truth = measure(False, 64)
            if any(len(h) != k for h in truth):
                raise RuntimeError("Incomplete exact baseline")
            if ground_truth is None:
                ground_truth = truth
            elif truth != ground_truth:
                raise RuntimeError("Exact answers differ between indexes")
            results = [{"algorithm": "exact", "ef": None, "recall_at_k": 1.0,
                        **timings(exact)}]
            for ef in efs:
                elapsed, hits = measure(True, ef)
                recall = sum(len(a & b) / k for a, b in zip(truth, hits)) / queries
                results.append({"algorithm": "hnsw", "ef": ef,
                                "recall_at_k": round(recall, 4),
                                **timings(elapsed)})
            indexes.append({"strategy": strategy, "m": m,
                            "ef_construction": ef_construction,
                            "build_seconds": round(build, 3), "results": results})
        finally:
            index.close()
    return {
        "workload": {"vectors": n, "dimensions": dim, "queries": queries,
                     "k": k, "seed": seed, "distribution": "independent Gaussian float32"},
        "environment": {"platform": platform.platform(),
                        "python": platform.python_version(),
                        "processor": platform.processor(), "machine": platform.machine()},
        "indexes": indexes,
        "limitations": (
            "Single run, single process, single calling thread; synthetic vectors. "
            "Build includes Python vector generation, ctypes, and native insertion. "
            "Search includes ctypes, excludes warm-up and HTTP/persistence overhead. "
            "Nearest runs first; timings may reflect cache, OS and thermal differences. "
            "Repeat runs before making comparative speed claims."
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--queries", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--ef-construction", type=int, default=100)
    p.add_argument("--ef", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if min(args.n, args.dim, args.queries, args.m, args.ef_construction, *args.ef) <= 0:
        p.error("All sizes and ef values must be positive.")
    if any(ef < min(10, args.n) for ef in args.ef):
        p.error("Each ef must be at least k.")
    result = run(args.n, args.dim, args.queries, args.seed, args.m,
                 args.ef_construction, args.ef)
    output = json.dumps(result, indent=2)
    print(output)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
