"""Explicit demo runtime plus optional genuine local model adapters."""
import os,re,hashlib,math
from pathlib import Path

class HashEmbedder:
    name="hash-lexical (demo)"
    dimension=384
    def embed(self,text):
        v=[0.0]*self.dimension
        for word in re.findall(r"\w+",text.lower()):
            h=hashlib.blake2b(word.encode(),digest_size=8).digest()
            i=int.from_bytes(h,"little")%self.dimension;v[i]+=1
        if not any(v):raise ValueError("text must contain a word")
        return v
class SentenceEmbedder:
    name="sentence-transformers"
    def __init__(self,model):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer(model,local_files_only=True)
        self.dimension=self.model.get_sentence_embedding_dimension()
    def embed(self,text):return self.model.encode(text,normalize_embeddings=True).tolist()

class DemoRuntime:
    name="extractive-demo (not an LLM)"
    supports_batch=False
    def stream(self,prompt,max_tokens,cancel,context=None):
        if context:
            terms=set(re.findall(r"\w+",prompt.lower()))
            chunks=[(i,s) for i,c in enumerate(context,1) for s in re.split(r"(?<=[.!?])\s+|\n",c["text"]) if s.strip()]
            best=sorted(chunks,key=lambda t:len(terms&set(re.findall(r"\w+",t[1].lower()))),reverse=True)[:2]
            answer="Extractive demo: "+" ".join(f"{s} [source {i}]" for i,s in best) if best else "No matching text."
        else:answer="Demo runtime is active. Set NEUROSTACK_MODEL to a licensed local GGUF file for actual LLM generation."
        for word in re.findall(r"\S+\s*",answer)[:max_tokens]:
            if cancel.is_set():break
            yield word,0 # no fabricated LLM token count

class LlamaRuntime:
    supports_batch=False
    def __init__(self,path):
        from llama_cpp import Llama
        path=Path(path)
        if not path.is_file():raise ValueError("GGUF model not found")
        self.name=path.name
        self.llm=Llama(model_path=str(path),n_ctx=int(os.getenv("NEUROSTACK_CONTEXT","2048")),n_threads=int(os.getenv("NEUROSTACK_THREADS","4")),verbose=False)
    def stream(self,prompt,max_tokens,cancel,context=None):
        if context:
            sources="\n".join(f"[source {i}] {c['text']}" for i,c in enumerate(context,1))
            prompt=f"Answer using the sources below. If unsupported, say you do not know. Cite source numbers.\n{sources}\nQuestion: {prompt}"
        # Chat template is provided by the GGUF/model runtime.
        for part in self.llm.create_chat_completion(messages=[{"role":"user","content":prompt}],max_tokens=max_tokens,stream=True,temperature=0.0):
            if cancel.is_set():break
            text=part["choices"][0]["delta"].get("content","")
            if text:yield text,0 # streaming chunks are not necessarily tokens; count at completion separately
    def count_tokens(self,text):return len(self.llm.tokenize(text.encode(),add_bos=False,special=False))

def make_runtime():
    if os.getenv("TRANSFORMERS_MODEL"):return TransformersBatchRuntime(os.environ["TRANSFORMERS_MODEL"])
    if os.getenv("NEUROSTACK_MODEL"):return LlamaRuntime(os.environ["NEUROSTACK_MODEL"])
    return DemoRuntime()
def make_embedder():return SentenceEmbedder(os.environ["NEUROSTACK_EMBEDDING_MODEL"]) if os.getenv("NEUROSTACK_EMBEDDING_MODEL") else HashEmbedder()

class TransformersBatchRuntime:
    """Optional true tensor batching. Emits complete generations, not live tokens."""
    supports_batch=True
    def __init__(self,path):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        if not Path(path).is_dir():raise ValueError("TRANSFORMERS_MODEL must be a downloaded model folder")
        self.name=Path(path).name+" (batched, non-incremental)"
        self.torch=torch
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
        if self.tokenizer.pad_token_id is None:self.tokenizer.pad_token=self.tokenizer.eos_token
        self.model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True).eval()
    def generate_batch(self,jobs):
        prompts=[]
        for j in jobs:
            prompt=j.prompt
            if j.context:prompt="Answer using these sources only:\n"+"\n".join(f"[source {i}] {c['text']}" for i,c in enumerate(j.context,1))+"\nQuestion: "+prompt
            messages=[{"role":"user","content":prompt}]
            prompts.append(self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True) if self.tokenizer.chat_template else prompt)
        cap=int(os.getenv("NEUROSTACK_CONTEXT","2048"))
        max_tokens=max(j.max_tokens for j in jobs)
        if max_tokens>=cap:raise ValueError("output exceeds context")
        encoding=self.tokenizer(prompts,return_tensors="pt",padding=True,truncation=True,max_length=cap-max_tokens)
        with self.torch.inference_mode():
            output=self.model.generate(**encoding,max_new_tokens=max_tokens,do_sample=False,pad_token_id=self.tokenizer.pad_token_id)
        width=encoding["input_ids"].shape[1]
        return [self.tokenizer.decode(row[width:width+j.max_tokens],skip_special_tokens=True) for row,j in zip(output,jobs)]
    def count_tokens(self,text):return len(self.tokenizer.encode(text,add_special_tokens=False))

class RemoteRuntime:
    """HTTP worker adapter. Each scheduler slot is assigned a worker; retry can rotate."""
    supports_batch=False
    def __init__(self,urls,primary=0):
        self.urls=urls;self.next=primary;self.name="remote:"+urls[primary]+" (runtime configured on worker)"
    def stream(self,prompt,max_tokens,cancel,context=None):
        import httpx,json
        url=self.urls[self.next%len(self.urls)]
        self.next+=1
        with httpx.Client(timeout=httpx.Timeout(15,read=120),trust_env=False) as client:
            with client.stream("POST",url.rstrip("/")+"/generate",json={"prompt":prompt,"max_tokens":max_tokens,"context":context}) as response:
                response.raise_for_status()
                done=False
                for line in response.iter_lines():
                    if cancel.is_set():return
                    item=json.loads(line)
                    if item["type"]=="error":raise RuntimeError("remote runtime failed")
                    if item["type"]=="done":done=True;break
                    if item["type"]=="token":yield item["text"],0
                if not done:raise RuntimeError("remote stream ended unexpectedly")
