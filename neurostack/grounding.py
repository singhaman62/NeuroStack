"""Conservative, dependency-free lexical evidence selection and quote validation.

This is an evidence heuristic, not an entailment model. It can abstain on
valid paraphrases and select a relevant-looking but non-answering sentence.
It does not know the benchmark's answer labels or special identifier formats.
"""
import re
from dataclasses import dataclass

WORDS = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
CITATIONS = re.compile(r"\[\s*source\s+\d+\s*\]", re.I)
STOP = set("""
a an the this that these those of to for with from in on at by as and or
is are was were be been being do does did can could would should will may
might must i we you they he she it my our your their its what which who
whom whose when where why how please tell me use used using give provide
specify specified specifies return answer question only identifier
""".split())


def terms(text):
    return {t.lower().removesuffix("'s")
            for t in WORDS.findall(text) if t.lower() not in STOP and len(t) > 1}


def matches(term, candidates):
    if term in candidates:
        return True
    # Small prefix heuristic handles common inflections without a new model.
    # Require >=5 letters; do not match arbitrary codes/numbers by prefix.
    return term.isalpha() and len(term) >= 5 and any(
        w.isalpha() and len(w) >= 5 and term[:5] == w[:5] for w in candidates)


def entity_terms(question):
    words = WORDS.findall(question)
    return {w.lower().removesuffix("'s") for i, w in enumerate(words)
            if (i > 0 and w[0].isupper() or w.isupper() and len(w)>1)
            and w.lower() not in STOP and len(w)>1}


@dataclass(frozen=True)
class Evidence:
    rank: int
    text: str
    coverage: float


def select_evidence(question, sources, min_coverage=.65):
    """Rank source sentences by question-term coverage and title overlap.

    Missing explicit capitalized entities cause an abstention rather than
    silently substituting a different entity. Scores are not probabilities.
    """
    q = terms(question)
    entities = entity_terms(question)
    if not q:
        return None
    best = None
    best_key = None
    for rank, source in enumerate(sources, 1):
        title = str(source.get("title", ""))
        text = str(source.get("text", ""))
        source_terms = terms(title + " " + text)
        if not all(e in source_terms for e in entities):
            continue
        title_terms = terms(title)
        sentences=[s.strip() for s in SENTENCES.split(text) if s.strip()]
        # Include adjacent sentences to retain facts followed by a qualifier.
        # Preserve surrounding context when coverage and direct matches tie.
        spans=sentences+[" ".join(sentences[i:i+2]) for i in range(len(sentences)-1)]
        for sentence in spans:
            if not 8 <= len(sentence) <= 600:
                continue
            st = terms(sentence)
            combined = st | title_terms
            hits = sum(matches(t, combined) for t in q)
            direct = sum(matches(t, st) for t in q)
            coverage = hits / len(q)
            if hits < min(2, len(q)) or direct < min(2, len(q)) or coverage < min_coverage:
                continue
            # Prioritize answer-like local evidence over broad document matches.
            key = (coverage, direct / len(q), sum(matches(t, title_terms) for t in q), -rank, len(sentence))
            if best_key is None or key > best_key:
                best_key = key
                best = Evidence(rank, sentence, coverage)
    return best


def explicitly_abstains(generated):
    answer=CITATIONS.sub("",generated).strip().lower()
    return bool(re.match(r"^(?:unknown\b|i (?:do not|don't) know\b|not enough evidence\b|insufficient evidence\b)",answer))


def validated_quote(generated, evidence):
    """Accept only an actual contiguous excerpt, not a citation-only answer.

    The caller generates using one selected source. Reattach the citation to
    its original retrieval rank, regardless of the model's citation strings.
    This validates textual provenance, not whether the quote answers the query.
    """
    answer = CITATIONS.sub("", generated).strip()
    answer = answer.strip(" `*\"'\n\r\t")
    if not answer or not re.search(r"[A-Za-z0-9]", answer):
        return None
    if answer.lower().rstrip(".!?") in {"unknown", "i don't know", "i do not know"}:
        return None
    normalized = " ".join(answer.split())
    original = " ".join(evidence.text.split())
    match = re.search(r"(?<![\w-])" + re.escape(normalized) + r"(?![\w-])",
                      original, re.I)
    if match is None:
        return None
    # Returning a copied question keyword alone (e.g. 'the') is unhelpful.
    if not terms(normalized):
        return None
    return match.group(0) + f" [source {evidence.rank}]"


def fallback_quote(evidence):
    return evidence.text + f" [source {evidence.rank}]"
