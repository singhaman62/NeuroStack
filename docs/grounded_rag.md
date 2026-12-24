# Grounded RAG — conservative extractive mode

The original pipeline retrieved the expected document for 12/12 authored fact
questions but the local 0.5B GGUF model returned the expected identifier for only
4/12 and did not abstain on the four missing-answer questions. A citation is not
itself an answer.

The new default `answer_mode: "grounded"` is a local heuristic, not a learned
reranker or a hallucination detector:

1. Embed the raw question (optional `query` separates it from format instructions).
2. Preserve the ANN retrieval order and original `sources` list.
3. Select a short source span (one or two adjacent sentences, max 600 characters)
   by lexical question coverage, title overlap and explicit case-marked entities.
   Weak evidence produces UNKNOWN.
4. Ask the existing model to quote an answer from that span alone. Accept only
   contiguous source text, mapped back to the original source rank. Explicit model
   abstention is respected. For citation-only or non-quoting output, return the
   selected source excerpt with its citation as an evidence fallback.
5. Return `answer_status` (validated_quote, evidence_fallback, abstained,
   model_abstained). Prometheus counters separately track these outcomes.

The fallback is deterministic evidence display, not generated token output; the
600-character bound is independent of max_tokens, which limits model generation.
Grounded SSE sends a validated answer as one chunk after generation; legacy
streaming remains incremental. A model timeout or error still returns a failure.

Opt out with request field `answer_mode: "legacy"`, which preserves the original
retrieval and generation behavior. The API's `top_k` now also applies to evidence
selection. Existing vector index, data, WAL, models and generation endpoints are
unchanged.

Evaluate both modes using the same authored benchmark, retaining original JSON:

    python -m benchmarks.rag_evaluation --answer-mode grounded --out benchmarks/local_grounded_rag_results.json
    python -m benchmarks.rag_evaluation --answer-mode legacy --out benchmarks/local_legacy_rag_results.json

Use the Windows DLL-path wrapper if required. Compare token presence, source
citation, abstention, answer_status counts and raw answers. The original cases
informed the development; do not report improved scores as holdout generalization.
An evidence quote containing an answer token does not establish model-generated
answer accuracy. Lexical heuristics can reject valid paraphrases or accept
irrelevant text; source attribution is not semantic entailment, and this is not a
security boundary against hostile documents. Add independent labeled test data
for a stronger quality evaluation.

## Evidence-only answer mode

The December 24 laptop results demonstrate the trade-off: grounded mode
retrieved all 12 expected documents and abstained on all four missing-answer
questions, but the small model also abstained on eight answerable cases.
Use `answer_mode: "evidence"` to explicitly select the non-generative alternative.
The same evidence gate either returns UNKNOWN or the selected excerpt with its
original source citation. Evidence-only requests do not submit a model job.
The response includes `answer_status: "evidence_only"`, `model: null`,
and `generation_used: false`. It is an extractive search feature, not an LLM
answer or entailment guarantee. The dashboard exposes all three modes.

Compare on the original authored dataset and also the newly authored transfer
dataset (different examples, still small and not an independent benchmark):

    python -m benchmarks.rag_evaluation --answer-mode evidence --out benchmarks/local_evidence_results.json
    python -m benchmarks.rag_evaluation --answer-mode evidence --dataset transfer --out benchmarks/local_evidence_transfer_results.json

The evaluation still loads the model and runs closed-book baseline generation
for a fair comparison; evidence-only RAG requests themselves bypass inference.
Report extractive answer-token presence separately from LLM accuracy.
