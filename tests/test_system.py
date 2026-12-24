import tempfile,time,threading,unittest,math
from pathlib import Path
from fastapi.testclient import TestClient
from neurostack.api import create_app
from neurostack.native import NativeIndex
from neurostack.store import Store
from neurostack.metrics import Metrics
from neurostack.scheduler import Scheduler,Overloaded
from neurostack.runtime import DemoRuntime

class NativeTests(unittest.TestCase):
    def test_exact_hnsw_update_and_delete(self):
        x=NativeIndex(3)
        x.upsert(9,[1,0,0]);x.upsert(2,[1,0,0]);x.upsert(4,[0,1,0])
        for approx in [False,True]:self.assertEqual([r["id"] for r in x.search([1,0,0],3,approx)],[2,9,4])
        x.upsert(2,[-1,0,0]);self.assertEqual(x.search([1,0,0],1)[0]["id"],9)
        x.erase(9);self.assertEqual(x.search([1,0,0],1,True)[0]["id"],4)
        for q in [[0,0,0],[1,2],[math.nan,0,0]]:
            with self.assertRaises(ValueError):x.search(q,1)
        x.close()
    def test_exact_matches_independent_reference(self):
        import random
        r=random.Random(100);x=NativeIndex(12)
        vectors={i:[r.uniform(-1,1) for _ in range(12)] for i in range(100)}
        for i,v in vectors.items():x.upsert(i,v)
        q=[r.uniform(-1,1) for _ in range(12)]
        def similarity(v):
            return sum(a*b for a,b in zip(q,v))/(math.sqrt(sum(a*a for a in q))*math.sqrt(sum(b*b for b in v)))
        want=sorted(vectors,key=lambda id:(-similarity(vectors[id]),id))[:10]
        self.assertEqual([h["id"] for h in x.search(q,10)],want)
        x.close()
    def test_snapshot_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            c=Store(d).create("test",2);c.upsert_many([(1,[1,0],{"text":"alpha"}),(2,[0,1],{})])
            c=Store(d).get("test");self.assertEqual(c.search([1,0],1,"exact",64)[0]["metadata"],{"text":"alpha"})
            c.erase(1);self.assertEqual(Store(d).get("test").info()["count"],1)
    def test_failed_wal_write_requires_recovery(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            c=Store(d).create("x",2);c.upsert_many([(1,[1,0],{})])
            with patch.object(c.wal,"append",side_effect=OSError("disk full")):
                with self.assertRaises(OSError):c.upsert_many([(2,[0,1],{})])
            with self.assertRaises(RuntimeError):c.search([0,1],2,"exact",64)
            recovered=Store(d).get("x")
            self.assertEqual([r["id"] for r in recovered.search([0,1],2,"exact",64)],[1])

class SchedulerTests(unittest.TestCase):
    def test_overload_and_cancel(self):
        gate=threading.Event()
        class Slow:
            name="slow";supports_batch=False
            def stream(self,prompt,max_tokens,cancel,context):
                gate.wait(1);yield prompt,0
        s=Scheduler(Slow,Metrics(),1,1)
        try:
            a=s.submit("a",10,5)
            for _ in range(100):
                if a.status=="running":break
                time.sleep(.01)
            b=s.submit("b",10,5)
            with self.assertRaises(Overloaded):s.submit("c",10,5)
            b.cancel.set();gate.set();self.assertTrue(a.done.wait(2));self.assertTrue(b.done.wait(2))
            self.assertEqual(a.result,"a");self.assertEqual(b.status,"cancelled")
        finally:gate.set();s.close()
    def test_pre_output_retry(self):
        class Flaky:
            name="flaky";supports_batch=False
            def __init__(self):self.n=0
            def stream(self,*args):
                self.n+=1
                if self.n==1:raise RuntimeError()
                yield "ok",0
        m=Metrics();s=Scheduler(Flaky,m,1)
        try:
            j=s.submit("a",10,2);self.assertTrue(j.done.wait(2));self.assertEqual(j.result,"ok");self.assertEqual(m.counters["inference_retries_total"],1)
        finally:s.close()
    def test_true_batch_dispatch_contract(self):
        calls=[]
        class Batch:
            name="batch-test";supports_batch=True
            def generate_batch(self,jobs):
                calls.append(len(jobs));return [j.prompt.upper() for j in jobs]
        s=Scheduler(Batch,Metrics(),1)
        try:
            jobs=[s.submit(str(i),10,2) for i in range(4)]
            for j in jobs:self.assertTrue(j.done.wait(2));self.assertEqual(j.result,j.prompt.upper())
            self.assertEqual(sum(calls),4);self.assertGreater(max(calls),1)
        finally:s.close()
    def test_deadline(self):
        class Slow:
            name="slow";supports_batch=False
            def stream(self,*args):time.sleep(.06);yield "too late",0
        s=Scheduler(Slow,Metrics(),1)
        try:
            j=s.submit("a",10,.01);self.assertTrue(j.done.wait(1));self.assertEqual(j.status,"expired")
        finally:s.close()

class ApiTests(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            with TestClient(create_app(d,DemoRuntime,workers=2)) as c:
                self.assertEqual(c.get("/").status_code,200)
                self.assertEqual(c.get("/health").json()["status"],"ok")
                self.assertEqual(c.post("/v1/collections",json={"name":"test","dimension":2}).status_code,201)
                self.assertEqual(c.post("/v1/collections",json={"name":"test","dimension":2}).status_code,409)
                self.assertEqual(c.post("/v1/collections/test/vectors",json={"id":1,"vector":[1,0]}).status_code,200)
                self.assertEqual(c.post("/v1/collections/test/vectors",json={"id":2,"vector":[0,0]}).status_code,400)
                r=c.post("/v1/collections/test/search",json={"vector":[1,0],"top_k":1})
                self.assertEqual(r.json()["results"][0]["id"],1)
                r=c.post("/v1/documents/ingest",json={"title":"Policy","text":"Annual leave requires manager approval. Requests use the employee portal."})
                self.assertEqual(r.status_code,200,r.text)
                r=c.post("/v1/rag/query",json={"prompt":"How to apply annual leave?"})
                self.assertEqual(r.status_code,200,r.text);self.assertIn("manager approval",r.json()["text"]);self.assertTrue(r.json()["sources"])
                r=c.post("/v1/generate",json={"prompt":"hi","stream":True})
                self.assertIn("event: token",r.text);self.assertIn("event: done",r.text)
                self.assertIn("neurostack_vector_search_seconds",c.get("/metrics").text)
                self.assertTrue(c.get("/v1/telemetry").json()["traces"])
            with TestClient(create_app(d,DemoRuntime,workers=1)) as c:
                self.assertEqual(c.get("/v1/collections").json()[1]["count"],1)
