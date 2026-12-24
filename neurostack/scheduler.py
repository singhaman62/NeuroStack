"""Bounded FIFO scheduler, independent runtime workers, deadlines and SSE events."""
from dataclasses import dataclass,field
import queue,threading,time,uuid
class Overloaded(Exception):pass
@dataclass
class Job:
    prompt:str
    max_tokens:int
    deadline:float
    context:list|None=None
    id:str=field(default_factory=lambda:uuid.uuid4().hex)
    created:float=field(default_factory=time.monotonic)
    cancel:threading.Event=field(default_factory=threading.Event)
    output:queue.Queue=field(default_factory=lambda:queue.Queue(maxsize=128))
    status:str="queued"
    result:str=""
    error:str|None=None
    done:threading.Event=field(default_factory=threading.Event)
    first_chunk:float|None=None
    def emit(self,event):
        while not self.cancel.is_set() and time.monotonic()<self.deadline:
            try:self.output.put(event,timeout=.1);return True
            except queue.Full:continue
        return False

class Scheduler:
    def __init__(self,runtime_factory,metrics,workers=2,capacity=32):
        self.queue=queue.Queue(capacity);self.metrics=metrics;self.lock=threading.Lock();self.jobs={};self.closed=False
        self.workers=[dict(id=i,name="loading",state="idle") for i in range(workers)]
        self.runtimes=[runtime_factory() for _ in self.workers]
        self.threads=[]
        for w,r in zip(self.workers,self.runtimes):
            w["name"]=r.name
            t=threading.Thread(target=self.run,args=(w,r),daemon=True);t.start();self.threads.append(t)
        metrics.gauge("inference_workers",workers)
    def submit(self,prompt,max_tokens,timeout,context=None,request_id=None):
        job=Job(prompt,max_tokens,time.monotonic()+timeout,context)
        if request_id:job.id=request_id
        with self.lock:
            if self.closed:raise Overloaded("scheduler stopped")
            for id,j in list(self.jobs.items()):
                if j.done.is_set() and time.monotonic()-j.created>300:self.jobs.pop(id,None)
            if len(self.jobs)>=2048:
                for id,j in list(self.jobs.items()):
                    if j.done.is_set():self.jobs.pop(id,None);break
                else:raise Overloaded("too many active requests")
            try:self.queue.put_nowait(job)
            except queue.Full:
                self.metrics.inc("inference_rejected_total");raise Overloaded("inference queue full")
            self.jobs[job.id]=job
        self.metrics.inc("inference_submitted_total");self.metrics.gauge("inference_queue_depth",self.queue.qsize())
        return job
    def get(self,id):
        with self.lock:return self.jobs.get(id)
    def status(self):
        with self.lock:return [dict(w) for w in self.workers]
    def run(self,worker,runtime):
        while True:
            job=self.queue.get()
            if job is None:self.queue.task_done();return
            if getattr(runtime,"supports_batch",False):
                batch=[job];stop=False;until=time.monotonic()+.010
                while len(batch)<4:
                    try:other=self.queue.get(timeout=max(0,until-time.monotonic()))
                    except queue.Empty:break
                    if other is None:self.queue.task_done();stop=True;break
                    batch.append(other)
                self.run_batch(worker,runtime,batch)
                if stop:return
                continue
            self.metrics.gauge("inference_queue_depth",self.queue.qsize())
            start=time.monotonic()
            self.metrics.observe("inference_queue_wait_seconds",start-job.created)
            with self.lock:worker["state"]="busy"
            try:
                if job.cancel.is_set():job.status="cancelled";continue
                if start>=job.deadline:job.status="expired";job.error="deadline exceeded";continue
                job.status="running"
                # One retry before any visible chunk; do not repeat already streamed output.
                for attempt in range(2):
                    try:
                        for piece,_ in runtime.stream(job.prompt,job.max_tokens,job.cancel,job.context):
                            if job.cancel.is_set() or time.monotonic()>=job.deadline:break
                            if job.first_chunk is None:
                                job.first_chunk=time.monotonic();self.metrics.observe("inference_first_chunk_seconds",job.first_chunk-job.created)
                            if not job.emit({"type":"token","text":piece}):break
                            job.result+=piece
                        break
                    except Exception:
                        if attempt or job.first_chunk is not None or time.monotonic()>=job.deadline or job.cancel.is_set():raise
                        self.metrics.inc("inference_retries_total")
                        time.sleep(.025)
                if job.cancel.is_set():job.status="cancelled"
                elif time.monotonic()>=job.deadline:job.status="expired";job.error="deadline exceeded"
                else:
                    job.status="completed"
                    if hasattr(runtime,"count_tokens"):self.metrics.inc("inference_estimated_output_tokens_total",runtime.count_tokens(job.result))
            except Exception:
                job.status="failed";job.error="runtime generation failed"
            finally:
                elapsed=time.monotonic()-job.created
                self.metrics.inc(f"inference_{job.status}_total");self.metrics.observe("inference_duration_seconds",elapsed)
                self.metrics.trace(job.id,"inference",job.status,elapsed,worker=worker["id"],queue_ms=round((start-job.created)*1000,2))
                job.done.set()
                with self.lock:worker["state"]="idle"
                self.queue.task_done()
    def run_batch(self,worker,runtime,batch):
        start=time.monotonic();live=[]
        self.metrics.gauge("inference_queue_depth",self.queue.qsize())
        with self.lock:worker["state"]="busy"
        try:
            for j in batch:
                self.metrics.observe("inference_queue_wait_seconds",start-j.created)
                if j.cancel.is_set():j.status="cancelled"
                elif start>=j.deadline:j.status="expired";j.error="deadline exceeded"
                else:j.status="running";live.append(j)
            if live:
                self.metrics.inc("inference_batches_total")
                self.metrics.inc("inference_batched_requests_total",len(live))
                outputs=runtime.generate_batch(live)
                if len(outputs)!=len(live):raise RuntimeError("invalid batch result count")
                for j,text in zip(live,outputs):
                    if j.cancel.is_set():j.status="cancelled";continue
                    if time.monotonic()>=j.deadline:j.status="expired";j.error="deadline exceeded";continue
                    j.first_chunk=time.monotonic()
                    self.metrics.observe("inference_first_chunk_seconds",j.first_chunk-j.created)
                    if j.emit({"type":"token","text":text}):
                        j.result=text;j.status="completed"
                        if hasattr(runtime,"count_tokens"):self.metrics.inc("inference_estimated_output_tokens_total",runtime.count_tokens(text))
                    else:j.status="cancelled" if j.cancel.is_set() else "expired"
        except Exception:
            for j in live:
                if j.status=="running":j.status="failed";j.error="batch generation failed"
        finally:
            for j in batch:
                elapsed=time.monotonic()-j.created
                self.metrics.inc(f"inference_{j.status}_total");self.metrics.observe("inference_duration_seconds",elapsed)
                self.metrics.trace(j.id,"inference",j.status,elapsed,worker=worker["id"],queue_ms=round((start-j.created)*1000,2),batch_size=len(live))
                j.done.set();self.queue.task_done()
            with self.lock:worker["state"]="idle"
    def close(self):
        with self.lock:
            self.closed=True
            for j in self.jobs.values():
                if not j.done.is_set():j.cancel.set()
        for _ in self.threads:
            try:self.queue.put(None,timeout=1)
            except queue.Full:break
        for t in self.threads:t.join(timeout=3)
