"""Opt-in live HTTP integration test: two separate workers, gateway, failover."""
import os,subprocess,sys,tempfile,time,socket
import httpx

def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));return sock.getsockname()[1]
def launch(module,port,env):
    return subprocess.Popen([sys.executable,"-m","uvicorn",module,"--host","127.0.0.1","--port",str(port),"--log-level","warning"],env=env)
def wait(url):
    for _ in range(100):
        try:
            if httpx.get(url+"/health",timeout=.25,trust_env=False).status_code==200:return
        except httpx.HTTPError:pass
        time.sleep(.05)
    raise RuntimeError("service failed to start: "+url)
def main():
    ports=[free_port() for _ in range(3)]
    urls=[f"http://127.0.0.1:{p}" for p in ports]
    processes=[]
    env=dict(os.environ)
    for key in ("NEUROSTACK_MODEL","TRANSFORMERS_MODEL","NEUROSTACK_EMBEDDING_MODEL","NEUROSTACK_WORKER_URLS"):env.pop(key,None)
    try:
        with tempfile.TemporaryDirectory() as data:
            for port in ports[:2]:
                processes.append(launch("neurostack.worker_app:app",port,env))
            for url in urls[:2]:wait(url)
            env.update(NEUROSTACK_DATA=data,NEUROSTACK_WORKER_URLS=",".join(urls[:2]))
            processes.append(launch("neurostack.api:app",ports[2],env));wait(urls[2])
            with httpx.Client(base_url=urls[2],timeout=15,trust_env=False) as c:
                for _ in range(2):
                    r=c.post("/v1/generate",json={"prompt":"hello"});r.raise_for_status();assert "Demo runtime" in r.json()["text"]
                processes[0].terminate();processes[0].wait(5)
                for _ in range(3):
                    r=c.post("/v1/generate",json={"prompt":"after worker failure"});r.raise_for_status();assert "Demo runtime" in r.json()["text"]
                assert "neurostack_inference_retries_total" in c.get("/metrics").text
                print("PASS: separate HTTP workers, worker termination, pre-output failover")
    finally:
        for p in reversed(processes):
            if p.poll() is None:p.terminate()
        for p in processes:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait()
if __name__=="__main__":main()
