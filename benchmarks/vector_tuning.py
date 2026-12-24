"""Seeded exact/HNSW comparison. Native index only; no file-persistence or HTTP overhead."""
import argparse, json, platform, random, statistics,time
from pathlib import Path
from neurostack.native import NativeIndex

def run(n=5000,dim=64,queries=100,seed=42):
    rng=random.Random(seed)
    def vec():return [rng.gauss(0,1) for _ in range(dim)]
    x = NativeIndex(dim, m=32, ef_construction=200)
    a=time.perf_counter()
    for i in range(n):x.upsert(i,vec())
    build=time.perf_counter()-a
    qs=[vec() for _ in range(queries)]
    k=min(10,n)
    def measure(approx,ef):
        times=[];hits=[]
        for q in qs[:min(10,len(qs))]:x.search(q,k,approx,ef)
        for q in qs:
            t=time.perf_counter_ns();r=x.search(q,k,approx,ef);times.append((time.perf_counter_ns()-t)/1e6);hits.append({h["id"] for h in r})
        return times,hits
    exact,gt=measure(False,64)
    def summary(times):
        ordered=sorted(times)
        return {"p50_ms":round(statistics.median(times),4),"p95_ms":round(ordered[max(0,__import__("math").ceil(.95*len(times))-1)],4),"qps":round(len(times)*1000/sum(times),1)}
    results=[dict(algorithm="exact",ef=None,recall_at_k=1.0,**summary(exact))]
    for ef in (16, 64, 128, 256, 512, 1024):
        ts,hs=measure(True,ef)
        results.append(dict(algorithm="hnsw",ef=ef,recall_at_k=round(sum(len(a&b)/k for a,b in zip(gt,hs))/len(qs),4),**summary(ts)))
    x.close()
    return dict(workload={"vectors":n,"dimensions":dim,"queries":queries,"k":k,"seed":seed,"distribution":"independent Gaussian float32","build_seconds":round(build,3)},environment={"platform":platform.platform(),"python":platform.python_version(),"processor":platform.processor(),"machine":platform.machine()},results=results,limitations="Single process, single thread; synthetic vectors; ctypes overhead included. One run, no claim of production performance.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--n",type=int,default=5000);p.add_argument("--dim",type=int,default=64);p.add_argument("--queries",type=int,default=100);p.add_argument("--out",default="")
    a=p.parse_args()
    if min(a.n,a.dim,a.queries)<=0:p.error("n, dim, queries must be positive")
    r=run(a.n,a.dim,a.queries);s=json.dumps(r,indent=2);print(s)
    if a.out:Path(a.out).write_text(s+"\n")
