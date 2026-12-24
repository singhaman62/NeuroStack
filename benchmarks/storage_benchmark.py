"""Measure actual WAL commits and recovery; isolated temporary data only."""
import argparse,json,random,statistics,tempfile,time,math,os
from pathlib import Path
from neurostack.store import Store

def run(n,dim):
    rng=random.Random(42)
    with tempfile.TemporaryDirectory(prefix="neurostack-wal-bench-") as d:
        c=Store(d).create("bench",dim)
        timings=[]
        for i in range(n):
            vector=[rng.uniform(-1,1) for _ in range(dim)]
            start=time.perf_counter()
            c.upsert_many([(i,vector,{"i":i})])
            timings.append((time.perf_counter()-start)*1000)
        before_checkpoint=c.checkpoint_seq
        start=time.perf_counter();recovered=Store(d).get("bench");recovery_ms=(time.perf_counter()-start)*1000
        assert recovered.info()["count"]==n
        sorted_times=sorted(timings)
        result={"records":n,"dimension":dim,"checkpoint_seq":before_checkpoint,"valid_records_recovered":recovered.info()["count"],"commit_p50_ms":round(statistics.median(timings),3),"commit_p95_ms":round(sorted_times[math.ceil(.95*n)-1],3),"commit_throughput_per_second":round(n*1000/sum(timings),2),"recovery_ms_including_index_rebuild":round(recovery_ms,3),"wal_bytes":c.wal.path.stat().st_size,"checkpoint_bytes":c.path.stat().st_size,"note":"Single run on temporary data. Includes native HNSW insert, WAL sync and periodic checkpoint latency; not a comparison against the old snapshot-only implementation."}
        recovered.index.close();c.index.close()
        return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--records",type=int,default=256);p.add_argument("--dim",type=int,default=64);p.add_argument("--out",default="")
    a=p.parse_args()
    if not 1<=a.records<=100000 or not 1<=a.dim<=4096:p.error("records and dimension out of range")
    r=json.dumps(run(a.records,a.dim),indent=2);print(r)
    if a.out:Path(a.out).write_text(r+"\n")
