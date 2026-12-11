"""Extractive baselines: copy whole sentences out of the retrieved chunks, no language model.

lead_summary        first sentence of each chunk, in retrieval order (the simplest possible baseline)
extractive_summary  query-focused: score every sentence by TF-IDF cosine with the query, then pick
                    with Maximal Marginal Relevance (MMR) so the summary is not five copies of the
                    same fact.

    rel(s)  = cos(q, s) + beta / rank(chunk of s)          small prior for higher-ranked chunks
    MMR(s)  = lam * rel(s) - (1 - lam) * max_{t in S} cos(s, t)

Sentence vectors use the same weighting as ranking/tfidf.py (1 + log10 tf) * log10(N / df), with
document frequencies taken from the chunk collection, so the preprocessing (stop words, Porter
stemming) is exactly the one used by the index.

Both functions return the same shape as the RAG summarizer:
    {"summary": "Sentence. [1] Sentence. [3]", "sentences": [{"text", "cites"}], "summarizer": ...}
Citation numbers [n] are 1-based positions in the `chunks` list.
"""
import math
from collections import Counter
from .text import split_header, split_sentences, word_count, format_cited

MAX_WORDS = 100      # about the length the RAG prompt asks for, so ROUGE compares like with like


def _vector(tokens, index):
    tf = Counter(tokens)
    v = {}
    for t, f in tf.items():
        df = index.df(t)
        if df:
            v[t] = (1 + math.log10(f)) * math.log10(index.N / df)
    norm = math.sqrt(sum(w * w for w in v.values()))
    return {t: w / norm for t, w in v.items()} if norm else {}


def _cos(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(t, 0.0) for t, w in a.items())


def candidate_sentences(chunks, index):
    """Every sentence of every chunk body, with its chunk number (1-based) and position."""
    out = []
    for n, ch in enumerate(chunks, 1):
        _, body = split_header(ch["text"])
        for pos, s in enumerate(split_sentences(body)):
            vec = _vector(index.analyze(s), index)
            if vec:
                out.append({"chunk": n, "pos": pos, "text": s, "vec": vec})
    return out


def _result(picked, summarizer):
    picked = sorted(picked, key=lambda c: (c["chunk"], c["pos"]))     # keep reading order
    sentences = [{"text": c["text"], "cites": [c["chunk"]]} for c in picked]
    return {"summary": format_cited(sentences), "sentences": sentences, "summarizer": summarizer}


def lead_summary(query, chunks, index, max_words=MAX_WORDS):
    """First usable sentence of each chunk until the word budget is used up."""
    picked, words, seen = [], 0, set()
    for c in candidate_sentences(chunks, index):
        if c["chunk"] in seen:
            continue
        seen.add(c["chunk"])
        w = word_count(c["text"])
        if picked and words + w > max_words:
            break
        picked.append(c)
        words += w
    return _result(picked, "lead")


def extractive_summary(query, chunks, index, max_words=MAX_WORDS, lam=0.7, beta=0.05):
    """Query-focused MMR sentence selection under a word budget."""
    q = _vector(index.analyze(query), index)
    cands = candidate_sentences(chunks, index)
    for c in cands:
        c["rel"] = _cos(q, c["vec"]) + beta / c["chunk"]
    picked, words = [], 0
    while cands:
        best = max(cands, key=lambda c: lam * c["rel"]
                   - (1 - lam) * max((_cos(c["vec"], p["vec"]) for p in picked), default=0.0))
        cands.remove(best)
        w = word_count(best["text"])
        if picked and words + w > max_words:
            continue                      # too long: try a shorter one that still fits
        picked.append(best)
        words += w
        if words >= max_words * 0.9:
            break
    return _result(picked, "extractive")
