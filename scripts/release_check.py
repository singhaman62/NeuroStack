"""Read-only release preflight for the exact Git index (tracked/staged files).

This is a limited filename/size/pattern check, not a complete secret scanner.
It prints file paths and issue types, never the matching secret values.
"""
import re
import subprocess
from pathlib import PurePosixPath

MAX_BYTES=10*1024*1024
BLOCKED_DIRS={".venv","venv","build","data","models",".cache",".wal-upgrade-backups",
              "node_modules","__pycache__"}
BLOCKED_SUFFIXES={".gguf",".safetensors",".bin",".pt",".pth",".ckpt",".onnx",
                  ".wal",".db",".sqlite",".sqlite3",".pem",".key",".zip",".exe",
                  ".dll",".so",".dylib",".pyc"}
SECRET_PATTERNS={
    "private key marker":re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "AWS access-key pattern":re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "GitHub token pattern":re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b"),
    "API key pattern":re.compile(rb"\bsk-[A-Za-z0-9_-]{32,}\b")
}

def git(*args):
    return subprocess.check_output(["git",*args])

def main():
    try:
        root=git("rev-parse","--show-toplevel").decode().strip()
        entries=git("ls-files","--stage","-z").split(b"\0")
    except (OSError,subprocess.CalledProcessError):
        raise SystemExit("Initialize or enter the NeuroStack Git repository first.")
    issues=[]; checked=0
    for entry in entries:
        if not entry:continue
        meta,pathbytes=entry.split(b"\t",1)
        mode,oid,stage=meta.decode().split()
        path=pathbytes.decode("utf-8",errors="replace")
        parts=PurePosixPath(path).parts
        lower=[p.lower() for p in parts]
        filename=lower[-1]
        checked+=1
        if stage!="0":
            issues.append((path,"unresolved merge"));continue
        if mode not in ("100644","100755"):
            issues.append((path,"non-regular indexed file"));continue
        if (any(p in BLOCKED_DIRS or p.startswith(("data-",".venv-","cmake-build")) for p in lower[:-1])
                or filename==".env" or (filename.startswith(".env.") and filename!=".env.example")
                or PurePosixPath(filename).suffix in BLOCKED_SUFFIXES):
            issues.append((path,"blocked local data/model/credential/artifact path"));continue
        size=int(git("cat-file","-s",oid))
        if size>MAX_BYTES:
            issues.append((path,"indexed blob exceeds 10 MiB"));continue
        blob=git("cat-file","blob",oid)
        for label,pattern in SECRET_PATTERNS.items():
            if pattern.search(blob):
                issues.append((path,label))
    print(f"Repository: {root}\nIndexed files inspected: {checked}")
    if issues:
        print("BLOCKED: review and unstage/remove the following from Git's index, not from disk:")
        for path,label in issues:print(f"  {path}: {label}")
        raise SystemExit(1)
    print("PASS: no blocked paths, oversized blobs or listed key patterns detected.")
    print("Still review staged diffs and prior history; this heuristic cannot guarantee absence of secrets.")
if __name__=="__main__":main()
