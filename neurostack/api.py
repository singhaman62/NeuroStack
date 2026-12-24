"""FastAPI gateway. Local-only by default; one process owns the storage directory."""
import asyncio,json,os,time,uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,PlainTextResponse,StreamingResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from .store import Store
from .metrics import Metrics
from .runtime import make_runtime,make_embedder,RemoteRuntime
from .scheduler import Scheduler,Overloaded
from .grounding import select_evidence, validated_quote, fallback_quote, explicitly_abstains
ROOT=Path(__file__).resolve().parents[1]
class Create(BaseModel):
    name:str=Field(min_length=1,max_length=64)
    dimension:int=Field(ge=1,le=4096)
class Vector(BaseModel):
    id:int=Field(ge=0,lt=2**64)
    vector:list[float]=Field(min_length=1,max_length=4096)
    metadata:dict=Field(default_factory=dict)
class Search(BaseModel):
    vector:list[float]=Field(min_length=1,max_length=4096)
    top_k:int=Field(default=5,ge=1,le=1000)
    algorithm:Literal["exact","hnsw"]="hnsw"
    ef:int=Field(default=64,ge=1,le=10000)
class Generate(BaseModel):
    prompt:str=Field(min_length=1,max_length=12000)
    max_tokens:int=Field(default=128,ge=1,le=512)
    timeout_seconds:float=Field(default=90,ge=1,le=300)
    stream:bool=False
class Document(BaseModel):
    title:str=Field(min_length=1,max_length=200)
    text:str=Field(min_length=1,max_length=60000)
class RAG(Generate):
    collection:str="documents"
    top_k:int=Field(default=3,ge=1,le=10)
    query:str|None=Field(default=None,min_length=1,max_length=12000)
    answer_mode:Literal["grounded","legacy","evidence"]="grounded"
def create_app(data_path=None,runtime_factory=make_runtime,embedder_factory=make_embedder,workers=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.store=Store(data_path or os.getenv("NEUROSTACK_DATA",str(ROOT/"data")))
        app.state.metrics=Metrics();app.state.embedder=embedder_factory()
        count=workers or int(os.getenv("NEUROSTACK_WORKERS","1" if (os.getenv("NEUROSTACK_MODEL") or os.getenv("TRANSFORMERS_MODEL")) else "2"))
        urls=[x.strip() for x in os.getenv("NEUROSTACK_WORKER_URLS","").split(",") if x.strip()]
        if urls:
            count=len(urls);indices=iter(range(count))
            factory=lambda:RemoteRuntime(urls,next(indices))
        else:factory=runtime_factory
        app.state.scheduler=Scheduler(factory,app.state.metrics,workers=max(1,min(count,8)),capacity=32)
        try:yield
        finally:await asyncio.to_thread(app.state.scheduler.close)
    app=FastAPI(title="NeuroStack",version="0.1.0",lifespan=lifespan)
    app.mount("/assets",StaticFiles(directory=ROOT/"web"),name="assets")
    @app.middleware("http")
    async def trace(request:Request,call_next):
        request.state.id=uuid.uuid4().hex
        start=time.monotonic();status=500
        try:
            # Protect local development from accidental huge requests (including chunked bodies).
            if request.method in ("POST","PUT","PATCH"):
                try:
                    if int(request.headers.get("content-length","0"))>2_000_000:return JSONResponse({"detail":"request too large"},413)
                except ValueError:return JSONResponse({"detail":"invalid content-length"},400)
                body=await request.body()
                if len(body)>2_000_000:return JSONResponse({"detail":"request too large"},413)
            response=await call_next(request);status=response.status_code
            response.headers["X-Request-ID"]=request.state.id
            return response
        finally:
            m=app.state.metrics
            if request.url.path not in ("/metrics","/v1/telemetry","/health","/") and not request.url.path.startswith("/assets"):
                elapsed=time.monotonic()-start;m.inc("http_requests_total")
                if status>=400:m.inc("http_errors_total")
                m.observe("http_response_headers_seconds",elapsed);m.trace(request.state.id,"http",str(status),elapsed)
    def col(name):
        try:return app.state.store.get(name)
        except KeyError:raise HTTPException(404,"collection not found")
    def search(c,vector,k,algorithm,ef):
        start=time.monotonic()
        try:return c.search(vector,k,algorithm,ef)
        except ValueError as e:raise HTTPException(400,str(e))
        finally:
            app.state.metrics.inc("vector_searches_total");app.state.metrics.observe("vector_search_seconds",time.monotonic()-start)
    @app.get("/",include_in_schema=False)
    def dashboard():return FileResponse(ROOT/"web"/"index.html")
    @app.get("/health")
    def health():return {"status":"ok","version":"0.1.0","embedding":app.state.embedder.name,"workers":app.state.scheduler.status()}
    @app.get("/metrics",response_class=PlainTextResponse)
    def metrics():
        app.state.metrics.gauge("vector_count",sum(x["count"] for x in app.state.store.list()))
        return PlainTextResponse(app.state.metrics.render(),media_type="text/plain; version=0.0.4")
    @app.get("/v1/telemetry")
    def telemetry():
        app.state.metrics.gauge("vector_count",sum(x["count"] for x in app.state.store.list()))
        return app.state.metrics.snapshot()
    @app.get("/v1/collections")
    def collections():return app.state.store.list()
    @app.post("/v1/collections",status_code=201)
    def create(body:Create):
        try:return app.state.store.create(body.name,body.dimension).info()
        except KeyError:raise HTTPException(409,"collection exists")
        except ValueError as e:raise HTTPException(400,str(e))
    @app.post("/v1/collections/{name}/vectors")
    def upsert(name:str,body:Vector):
        c=col(name)
        try:c.upsert_many([(body.id,body.vector,body.metadata)])
        except ValueError as e:raise HTTPException(400,str(e))
        return c.info()
    @app.delete("/v1/collections/{name}/vectors/{id}")
    def erase(name:str,id:int):
        if not col(name).erase(id):raise HTTPException(404,"vector not found")
        return {"deleted":id}
    @app.post("/v1/collections/{name}/search")
    def query(name:str,body:Search,request:Request):
        start=time.monotonic();results=search(col(name),body.vector,body.top_k,body.algorithm,body.ef)
        return {"request_id":request.state.id,"algorithm":body.algorithm,"results":results,"latency_ms":round((time.monotonic()-start)*1000,3)}
    @app.get("/v1/workers")
    def workers_status():return app.state.scheduler.status()
    @app.get("/v1/models")
    def models():return {"models":sorted(set(w["name"] for w in app.state.scheduler.status())),"embedder":app.state.embedder.name}
    @app.delete("/v1/requests/{id}",status_code=202)
    def cancel(id:str):
        job=app.state.scheduler.get(id)
        if not job:raise HTTPException(404,"request not found")
        job.cancel.set();return {"id":id,"status":job.status}
    async def events(job):
        try:
            while not job.done.is_set() or not job.output.empty():
                try:event=await asyncio.to_thread(job.output.get,True,.1)
                except __import__("queue").Empty:continue
                yield event
            yield {"type":"done","status":job.status,"error":job.error}
        finally:
            if not job.done.is_set():job.cancel.set()
    async def generate(body,request,context=None):
        try:job=app.state.scheduler.submit(body.prompt,body.max_tokens,body.timeout_seconds,context,request.state.id)
        except Overloaded as e:raise HTTPException(429,str(e),headers={"Retry-After":"1"})
        if body.stream:
            async def sse():
                seq=0
                async for event in events(job):
                    yield "event: "+event["type"]+"\ndata: "+json.dumps(dict(event,request_id=job.id,seq=seq))+"\n\n";seq+=1
            return StreamingResponse(sse(),media_type="text/event-stream",headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
        async for event in events(job):pass
        if job.status!="completed":raise HTTPException(504 if job.status=="expired" else 503,job.error or job.status)
        return {"request_id":job.id,"text":job.result,"status":job.status,"model":app.state.scheduler.status()[0]["name"],"sources":context or []}
    @app.post("/v1/generate")
    @app.post("/v1/chat/completions")
    async def completion(body:Generate,request:Request):return await generate(body,request)
    @app.post("/v1/documents/ingest")
    def ingest(body:Document,collection:str="documents"):
        emb=app.state.embedder
        try:c=app.state.store.get(collection)
        except KeyError:
            try:c=app.state.store.create(collection,emb.dimension)
            except KeyError:c=col(collection)
            except ValueError as e:raise HTTPException(400,str(e))
        if c.dimension!=emb.dimension:raise HTTPException(409,"collection uses a different embedding dimension")
        words=body.text.split();rows=[];docid=uuid.uuid4().hex
        try:
            for i in range(0,len(words),180):
                chunk=" ".join(words[i:i+220])
                if not chunk:continue
                id=uuid.uuid4().int & ((1<<63)-1)
                rows.append((id,emb.embed(chunk),{"title":body.title,"text":chunk,"document_id":docid,"chunk":len(rows)}))
            if not rows:raise ValueError("document is empty")
            c.upsert_many(rows)
        except ValueError as e:raise HTTPException(400,str(e))
        return {"document_id":docid,"chunks":len(rows),"collection":collection,"embedding":emb.name}
    @app.post("/v1/rag/query")
    async def rag(body:RAG,request:Request):
        c=col(body.collection)
        question=body.query or body.prompt
        # Legacy preserves historical vector retrieval and generation.
        retrieval_text=body.prompt if body.answer_mode=="legacy" else question
        try:v=await asyncio.to_thread(app.state.embedder.embed,retrieval_text)
        except ValueError as e:raise HTTPException(400,str(e))
        hits=await asyncio.to_thread(search,c,v,body.top_k,"hnsw",64)
        sources=[dict(id=h["id"],score=h["score"],**{k:h["metadata"][k] for k in ("title","text") if k in h["metadata"]}) for h in hits if h["score"]>0 and "text" in h["metadata"]]
        if body.answer_mode=="legacy" and sources:
            return await generate(body,request,sources)
        if body.answer_mode=="legacy":
            return {"request_id":request.state.id,"text":"No matching document context found.","sources":[],"status":"completed"}
        evidence=select_evidence(question,sources)
        async def grounded_result():
            result={"request_id":request.state.id,"sources":sources,"status":"completed",
                    "model":None if body.answer_mode=="evidence" else app.state.scheduler.status()[0]["name"],
                    "answer_mode":body.answer_mode}
            if evidence is None:
                app.state.metrics.inc("rag_abstained_total")
                return dict(result,text="UNKNOWN — insufficient matching evidence.",answer_status="abstained",generation_used=False)
            if body.answer_mode=="evidence":
                app.state.metrics.inc("rag_evidence_only_total")
                return dict(result,text=fallback_quote(evidence),answer_status="evidence_only",
                            evidence_source=evidence.rank,evidence_coverage=evidence.coverage,
                            generation_used=False)
            # Give the model a single evidence excerpt, not competing sources.
            # Model citations refer to that excerpt; final citations are mapped
            # back to the original ANN search rank by the gateway.
            selected=dict(sources[evidence.rank-1],text=evidence.text)
            instruction=(question+"\nQuote the shortest text from the source that answers the question. "
                         "If it does not answer the question, return UNKNOWN. Give the answer before any citation.")
            bounded=body.model_copy(update={"prompt":instruction,"stream":False})
            generated=await generate(bounded,request,[selected])
            if explicitly_abstains(generated["text"]):
                app.state.metrics.inc("rag_model_abstained_total")
                return dict(result,text="UNKNOWN — the model did not identify an answer in the evidence.",
                            answer_status="model_abstained",evidence_source=evidence.rank)
            text=validated_quote(generated["text"],evidence)
            if text is None:
                app.state.metrics.inc("rag_evidence_fallback_total")
                return dict(result,text=fallback_quote(evidence),answer_status="evidence_fallback",
                            evidence_source=evidence.rank,evidence_coverage=evidence.coverage)
            app.state.metrics.inc("rag_validated_quote_total")
            return dict(result,text=text,answer_status="validated_quote",
                        evidence_source=evidence.rank,evidence_coverage=evidence.coverage)
        if not body.stream:
            return await grounded_result()
        # Grounded generation must be buffered until provenance is checked.
        # Keep the SSE contract, but do not expose unchecked model tokens.
        async def grounded_events():
            def event(kind,seq,**fields):
                return "event: "+kind+"\ndata: "+json.dumps(dict(type=kind,request_id=request.state.id,seq=seq,**fields))+"\n\n"
            try:
                result=await grounded_result()
                yield event("token",0,text=result["text"])
                yield event("done",1,status="completed",error=None,sources=sources,
                            answer_status=result["answer_status"],answer_mode=body.answer_mode)
            except HTTPException as exc:
                yield event("done",0,status="failed",error=str(exc.detail))
        return StreamingResponse(grounded_events(),media_type="text/event-stream",
                                 headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
    return app
app=create_app()
