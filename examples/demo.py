"""Run against the local server; indexes a sample public/synthetic policy and asks a question."""
import httpx
with httpx.Client(base_url="http://127.0.0.1:8000",timeout=120,trust_env=False) as c:
    response=c.post("/v1/documents/ingest",json={"title":"Example leave policy (synthetic)","text":"Employees may request annual leave using the employee portal. A manager must approve the request. Submit requests five working days in advance."})
    response.raise_for_status();print(response.json())
    response=c.post("/v1/rag/query",json={"prompt":"How do employees request annual leave?"})
    response.raise_for_status();print(response.json())
