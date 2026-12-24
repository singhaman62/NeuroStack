"""Evaluate NeuroStack's actual ingestion, retrieval and generation API paths.

Original fictional facts prevent relying on known world facts. The default
runs local models in-process through FastAPI TestClient with temporary storage;
no real collection, model weights, or external services are modified.
"""
import argparse
import json
import os
import platform
import re
import tempfile
import time
from pathlib import Path

from benchmarks.hnsw_compare import timings

# Written specifically for this benchmark. Each answer is intentionally an
# arbitrary, exact token: easy to score without calling a paid LLM judge.
# The similarly themed documents are deliberate retrieval distractors.
CASES = [
    ("Aster backup restoration", "The Aster application's restore recovery runbook specifies recovery authorization code ASR-417. Operators must use this code when requesting a backup restore, rather than the backup creation approval.",
     "What is the recovery authorization code for restoring an Aster backup?", "ASR-417"),
    ("Aster backup creation", "Aster's backup creation procedure uses the creation authorization code ABC-205. This code is distinct from the code used to restore a previously created archive.",
     "Which authorization code should I use to create an Aster backup?", "ABC-205"),
    ("Boreal payments replay", "The Boreal payment processor's duplicate transaction replay instruction lists the replay permit identifier BPR-832. The permit applies to reprocessing a transaction after a transient payment failure.",
     "What is the replay permit identifier for a Boreal payment transaction?", "BPR-832"),
    ("Boreal payments reconciliation", "Boreal payment reconciliation is approved under reconciliation permit BRC-614. This permit is used to compare submitted payments with the ledger, not to replay failed transactions.",
     "What permit identifier approves Boreal payment reconciliation?", "BRC-614"),
    ("Cinder deployment rollback", "The Cinder service deployment rollback runbook identifies rollback bundle CDR-308. The bundle is used to return a service to its prior deployment version after a failed rollout.",
     "Which bundle is specified for a Cinder deployment rollback?", "CDR-308"),
    ("Cinder deployment rollout", "The Cinder service initial rollout procedure specifies deployment bundle CDO-742. The initial rollout bundle is different from the rollback bundle used to recover from a failed deployment.",
     "Which deployment bundle is specified for an initial Cinder rollout?", "CDO-742"),
    ("Delta customer export", "Delta's customer-data CSV export process requires export job tag DCE-159. The tag identifies the scheduled customer records export job, not the cleanup job.",
     "Which job tag identifies Delta's customer records export?", "DCE-159"),
    ("Delta customer cleanup", "Delta's customer-record deduplication and cleanup process uses cleanup job tag DCC-963. The cleanup process removes duplicate records and does not perform the CSV export.",
     "What job tag is used for customer-record deduplication in Delta?", "DCC-963"),
    ("Ember incident escalation", "The Ember service escalation guide specifies incident escalation queue EIE-526. Operators use that queue to request escalation of unresolved service incidents.",
     "Which queue handles escalation of unresolved Ember incidents?", "EIE-526"),
    ("Ember incident reporting", "The Ember incident reporting guide directs operators to reporting queue EIR-281 when submitting a completed incident report. This queue is for reporting rather than active incident escalation.",
     "Which queue receives completed Ember incident reports?", "EIR-281"),
    ("Frost certificate renewal", "The Frost certificate maintenance instructions specify renewal ticket category FCR-374 for certificates approaching expiration. This category is for certificate renewal requests.",
     "What ticket category is used to renew an expiring Frost certificate?", "FCR-374"),
    ("Frost certificate revocation", "The Frost certificate maintenance instructions specify revocation ticket category FCV-819 when formally revoking a certificate. Revocation is different from renewal of an expiring certificate.",
     "What ticket category is used to revoke a Frost certificate?", "FCV-819"),
]
UNANSWERABLE = [
    "What is the root administrator password for the Aster application?",
    "What is the exact monthly subscription price of the Boreal payment processor?",
    "What is the personal phone number of Cinder's deployment lead?",
    "What is the ticket category for renewing an expired Glacier certificate?",
]
# Additional authored cases in different domains, not used to tune the
# evidence selector. This is a transfer check, not an independent public benchmark.
TRANSFER_CASES = [
    ("Juniper laboratory calibration", "The Juniper laboratory microscope calibration procedure requires reference slide JL-58. Technicians should log the slide before taking measurements.",
     "Which reference slide is required for Juniper microscope calibration?", "JL-58"),
    ("Juniper laboratory cleaning", "For Juniper microscope lens cleaning, the approved cleaning solution is LC-93. Do not substitute the calibration reference slide for cleaning solution.",
     "Which solution is approved for Juniper microscope lens cleaning?", "LC-93"),
    ("Saffron library return", "The Saffron library returns desk uses locker group LR-62 for after-hours book returns. The lockers are located beside the entrance.",
     "Where can I return a Saffron library book after hours? Which locker group?", "LR-62"),
    ("Saffron library reservations", "The Saffron library study room reservations must use booking portal SR-19. Guests should reserve a study room in advance.",
     "What booking portal is used to reserve a Saffron study room?", "SR-19"),
    ("Willow equipment shipment", "Willow equipment shipments departing the depot are tracked using dispatch label WD-73. The label must be attached to the shipment manifest.",
     "Which label tracks outgoing Willow equipment shipments?", "WD-73"),
    ("Willow equipment inspection", "The Willow incoming equipment inspection checklist requires form WI-46 before items enter storage. Inspectors must complete the form.",
     "Which form is required before Willow incoming equipment enters storage?", "WI-46"),
    ("Harbor conference registration", "Harbor conference attendee registration uses event reference HR-82. Attendees must include the reference in their registration form.",
     "What is the event reference for Harbor conference registration?", "HR-82"),
    ("Harbor conference reimbursement", "The Harbor conference travel reimbursement procedure requires expense account HA-35. Participants submit claims after the conference.",
     "Which expense account applies to Harbor conference travel reimbursement?", "HA-35"),
]
TRANSFER_UNANSWERABLE = [
    "What is the Juniper laboratory network administrator password?",
    "What is the annual membership fee for the Saffron library?",
    "Which dispatch label tracks outgoing Pine equipment shipments?",
    "What is the Harbor conference keynote speaker's biography?",
]
# All questions request the same short format in both RAG and plain generation.
INSTRUCTION = ("Return the requested identifier only. If it is not available, "
               "return UNKNOWN. If numbered sources support your answer, append "
               "a citation in the form [source 1].")


def prompt(question):
    return question + "\n" + INSTRUCTION


def contains(text, expected):
    return bool(re.search(r"(?<![A-Za-z0-9-])" + re.escape(expected) +
                          r"(?![A-Za-z0-9-])", text, re.IGNORECASE))


def abstains(text):
    # Deliberately conservative lexical heuristic, not a semantic judge.
    return bool(re.search(r"\bunknown\b|\b(?:i\s+)?(?:do not|don't) know\b|"
                          r"\bnot (?:provided|available|specified|mentioned|found)\b|"
                          r"\bno matching document context found\b",
                          text, re.IGNORECASE))


def score_answer(text, sources, expected_title, expected_answer):
    ranks = [i for i, source in enumerate(sources, 1)
             if source.get("title") == expected_title]
    rank = ranks[0] if ranks else None
    cited = [int(n) for n in re.findall(r"\[\s*source\s+(\d+)\s*\]",
                                       text, re.IGNORECASE)]
    return {"hit_at_k": bool(rank), "reciprocal_rank": 1 / rank if rank else 0,
            "expected_token_present": contains(text, expected_answer),
            "citation_to_expected_source": any(i in ranks for i in cited),
            "citation_numbers_valid": bool(cited) and all(1 <= i <= len(sources) for i in cited),
            "abstained": abstains(text)}


def request(client, route, payload=None, params=None):
    t = time.perf_counter_ns()
    if payload is None:
        response = client.get(route)
    else:
        response = client.post(route, json=payload, params=params)
    ms = (time.perf_counter_ns() - t) / 1e6
    response.raise_for_status()
    return response.json(), ms


def evaluate(client, top_k=3, max_tokens=64, answer_mode="grounded", dataset="original"):
    cases, unanswerable = (CASES, UNANSWERABLE) if dataset=="original" else (TRANSFER_CASES,TRANSFER_UNANSWERABLE)
    health, _ = request(client, "/health")
    print("Runtime:", health, flush=True)
    collection = "rag_eval"
    ingest_times = []
    for title, text, _, _ in cases:
        result, elapsed = request(client, "/v1/documents/ingest",
                                  {"title": title, "text": text}, {"collection": collection})
        if result["chunks"] != 1:
            raise RuntimeError("Evaluation documents must remain single chunks")
        ingest_times.append(elapsed)
    rows = []
    base_times, rag_times = [], []
    for i, (title, _, question, expected) in enumerate(cases, 1):
        payload = {"prompt": prompt(question), "max_tokens": max_tokens,
                   "timeout_seconds": 120, "stream": False}
        # Alternate within-pair order to reduce the systematic warm-up advantage.
        def baseline():
            return request(client, "/v1/generate", payload)
        def grounded():
            return request(client, "/v1/rag/query",
                           dict(payload, collection=collection, top_k=top_k, query=question, answer_mode=answer_mode))
        if i % 2:
            base, bt = baseline()
            rag, rt = grounded()
        else:
            rag, rt = grounded()
            base, bt = baseline()
        base_times.append(bt)
        rag_times.append(rt)
        score = score_answer(rag["text"], rag["sources"], title, expected)
        rows.append({"question": question, "expected_token": expected,
                     "expected_source": title, "baseline_text": base["text"],
                     "baseline_expected_token_present": contains(base["text"], expected),
                     "rag_text": rag["text"], "answer_status": rag.get("answer_status", "legacy"),
                     "rag_source_titles": [s["title"] for s in rag["sources"]],
                     "baseline_ms": round(bt, 3), "rag_ms": round(rt, 3), **score})
        print(f"  {i}/{len(cases)} answerable: hit={score['hit_at_k']}, "
              f"answer={score['expected_token_present']}", flush=True)
    unknown = []
    for question in unanswerable:
        result, elapsed = request(client, "/v1/rag/query",
                                  {"prompt": prompt(question), "collection": collection,
                                   "top_k": top_k, "max_tokens": max_tokens, "query": question, "answer_mode": answer_mode,
                                   "timeout_seconds": 120, "stream": False})
        unknown.append({"question": question, "rag_text": result["text"],
                        "abstained_heuristic": abstains(result["text"]),
                        "answer_status": result.get("answer_status", "legacy"),
                        "source_titles": [s["title"] for s in result["sources"]],
                        "rag_ms": round(elapsed, 3)})
        print(f"  Unanswerable {len(unknown)}/{len(unanswerable)}", flush=True)
    n = len(rows)
    avg = lambda field: round(sum(r[field] for r in rows) / n, 4)
    def latencies(samples):
        t = timings(samples)
        return {"p50_ms": t["p50_ms"], "p95_ms": t["p95_ms"]}
    return {
        "runtime": health, "documents": len(cases), "answerable_questions": n,
        "unanswerable_questions": len(unknown), "top_k": top_k, "max_tokens": max_tokens,
        "answer_mode": answer_mode, "dataset": dataset, "answer_status_counts": {status: sum(r["answer_status"]==status for r in rows+unknown) for status in sorted({r["answer_status"] for r in rows+unknown})},
        "metrics": {"retrieval_hit_at_k": avg("hit_at_k"),
                    "mean_reciprocal_rank_at_k": avg("reciprocal_rank"),
                    "baseline_expected_token_rate": avg("baseline_expected_token_present"),
                    "rag_expected_token_rate": avg("expected_token_present"),
                    "rag_expected_source_citation_rate": avg("citation_to_expected_source"),
                    "rag_valid_citation_number_rate": avg("citation_numbers_valid"),
                    "unanswerable_abstention_heuristic_rate": round(
                        sum(r["abstained_heuristic"] for r in unknown) / len(unknown), 4),
                    "ingest_request_latency": latencies(ingest_times),
                    "baseline_request_latency": latencies(base_times),
                    "rag_request_latency": latencies(rag_times)},
        "answerable_details": rows, "unanswerable_details": unknown,
        "limitations": ("Small authored fictional corpus with known labels, not a general RAG "
                        "quality benchmark. Token presence and abstention are lexical heuristics, "
                        "not semantic correctness or hallucination guarantees. Full evidence excerpts can increase token presence without proving model generation accuracy. Inspect raw answers. "
                        "In-process ASGI request latency includes retrieval, embedding, scheduling and "
                        "generation; excludes network sockets. Ingestion includes storage writes. "
                        "Cold initialization is separate. Single run, sequential requests.")
    }


def choose_model(value):
    if value:
        path = Path(value).expanduser()
        if not path.is_file():
            raise SystemExit("Local GGUF model not found: " + str(path))
        return path.resolve()
    models = Path(__file__).resolve().parents[1] / "models"
    candidates = sorted(models.rglob("*.gguf")) if models.is_dir() else []
    if len(candidates) == 1:
        return candidates[0].resolve()
    raise SystemExit("Set NEUROSTACK_MODEL or pass --model with your existing GGUF path. "
                     "The automatic lookup requires exactly one GGUF in the project's models folder.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.environ.get("NEUROSTACK_MODEL"))
    p.add_argument("--embedding-model", default=os.environ.get("NEUROSTACK_EMBEDDING_MODEL")
                   or "sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--answer-mode", choices=["grounded","legacy","evidence"], default="grounded")
    p.add_argument("--dataset",choices=["original","transfer"],default="original")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--smoke", action="store_true", help="Demo-only validation; not real AI results")
    a = p.parse_args()
    if not 1 <= a.max_tokens <= 512 or not 1 <= a.top_k <= 10:
        p.error("Use 1..512 max tokens and 1..10 top-k")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.pop("NEUROSTACK_WORKER_URLS", None)
    os.environ.pop("TRANSFORMERS_MODEL", None)
    os.environ["NEUROSTACK_HNSW_DIVERSITY"] = "0"
    from fastapi.testclient import TestClient
    from neurostack.api import create_app
    from neurostack.runtime import DemoRuntime, HashEmbedder, LlamaRuntime, SentenceEmbedder
    if a.smoke:
        runtime, embedder = DemoRuntime, HashEmbedder
    else:
        path = choose_model(a.model)
        runtime = lambda: LlamaRuntime(path)
        embedder = lambda: SentenceEmbedder(a.embedding_model)
    with tempfile.TemporaryDirectory(prefix="neurostack-rag-eval-") as d:
        start = time.perf_counter()
        with TestClient(create_app(data_path=d, runtime_factory=runtime,
                                   embedder_factory=embedder, workers=1)) as client:
            initialization = time.perf_counter() - start
            result = evaluate(client, a.top_k, a.max_tokens, a.answer_mode,a.dataset)
    result["environment"] = {"platform": platform.platform(), "python": platform.python_version(),
                             "processor": platform.processor()}
    result["mode"] = "demo smoke (not LLM or semantic embeddings)" if a.smoke else "local GGUF + local semantic embeddings"
    result["startup_seconds"] = round(initialization, 3)
    text = json.dumps(result, indent=2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("answerable_details", "unanswerable_details")}, indent=2))
    print(f"Full per-question responses: {a.out}")


if __name__ == "__main__":
    main()
