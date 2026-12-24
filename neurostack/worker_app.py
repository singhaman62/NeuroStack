"""Independent runtime process; bind only to private network / loopback."""
import os,threading,json
from contextlib import asynccontextmanager
from fastapi import FastAPI,HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel,Field
from .runtime import make_runtime
class Work(BaseModel):
    prompt:str=Field(min_length=1,max_length=12000)
    max_tokens:int=Field(default=128,ge=1,le=512)
    context:list[dict]|None=None
def create_worker(runtime_factory=make_runtime):
    @asynccontextmanager
    async def lifespan(app):
        app.state.runtime=runtime_factory();app.state.lock=threading.Lock()
        yield
    app=FastAPI(title="NeuroStack inference worker",lifespan=lifespan)
    @app.get("/health")
    def health():return {"model":app.state.runtime.name,"busy":app.state.lock.locked()}
    @app.post("/generate")
    def generate(body:Work):
        if not app.state.lock.acquire(blocking=False):raise HTTPException(503,"worker busy")
        cancel=threading.Event()
        def emit():
            try:
                runtime=app.state.runtime
                if getattr(runtime,"supports_batch",False):raise RuntimeError("batched adapter must run inside gateway")
                for text,_ in runtime.stream(body.prompt,body.max_tokens,cancel,body.context):
                    yield json.dumps({"type":"token","text":text})+"\n"
                yield '{"type":"done"}\n'
            except Exception:yield '{"type":"error"}\n'
            finally:cancel.set();app.state.lock.release()
        return StreamingResponse(emit(),media_type="application/x-ndjson")
    return app
app=create_worker()
