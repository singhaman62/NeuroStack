"""Concurrent SSE requests to a running NeuroStack endpoint; measures first chunk and end-to-end latency."""
import argparse,concurrent.futures,json,statistics,time,math
from pathlib import Path
import httpx

def run(url,requests,concurrency):
    with httpx.Client(base_url=url,trust_env=False,timeout=120) as client:
        health=client.get("/health").json()
        def call(i):
            start=time.perf_counter();first=None;chunks=0;status="failed"
            try:
                with client.stream("POST","/v1/generate",json={"prompt":"Explain what a priority queue does.","max_tokens":64,"stream":True}) as r:
                    if r.status_code!=200:return {"status":str(r.status_code),"latency_ms":(time.perf_counter()-start)*1000,"first_chunk_ms":None,"chunks":0}
                    for line in r.iter_lines():
                        if not line.startswith("data: "):continue
                        event=json.loads(line[6:])
                        if event["type"]=="token":
                            chunks+=1
                            if first is None:first=(time.perf_counter()-start)*1000
                        elif event["type"]=="done":status=event["status"]
            except httpx.HTTPError:pass
            return {"status":status,"latency_ms":(time.perf_counter()-start)*1000,"first_chunk_ms":first,"chunks":chunks}
        start=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:rows=list(pool.map(call,range(requests)))
        elapsed=time.perf_counter()-start
    def summarize(values):
        if not values:return {}
        a=sorted(values)
        return {"p50_ms":round(statistics.median(a),3),"p95_ms":round(a[max(0,math.ceil(.95*len(a))-1)],3)}
    good=[r for r in rows if r["status"]=="completed"]
    return {"runtime":health["workers"],"requests":requests,"concurrency":concurrency,"completed":len(good),"errors":len(rows)-len(good),"elapsed_seconds":round(elapsed,3),"completed_requests_per_second":round(len(good)/elapsed,2),"latency":summarize([r["latency_ms"] for r in good]),"first_chunk":summarize([r["first_chunk_ms"] for r in good if r["first_chunk_ms"] is not None]),"note":"Text chunks are not necessarily tokens; demo runtime is not an LLM. No model speed claim.","raw":rows}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--url",default="http://127.0.0.1:8000");p.add_argument("--requests",type=int,default=20);p.add_argument("--concurrency",type=int,default=4);p.add_argument("--out",default="")
    a=p.parse_args()
    if min(a.requests,a.concurrency)<1:p.error("positive requests and concurrency required")
    s=json.dumps(run(a.url,a.requests,a.concurrency),indent=2);print(s)
    if a.out:Path(a.out).write_text(s+"\n")
