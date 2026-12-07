"""One entry point for the Summarization and Streamlit parts.

    from ranking.search import search
    hits = search("getting from Phnom Penh to Siem Reap", method="bm25", k=5)
    for h in hits:  h["id"], h["score"], h["title"], h["section"], h["url"], h["text"]

method: "bm25" | "tfidf" | "boolean"   (boolean = OR of query terms, unordered, score 1.0)
Indexes are built once per (stopwords, stemming) setting and cached in memory.
"""
import json
from functools import lru_cache
from indexing.inverted_index import InvertedIndex
from indexing.boolean_retrieval import boolean_search
from .tfidf import TfidfRanker
from .bm25 import BM25Ranker

CORPUS = "data/corpus.json"
METHODS = ("bm25", "tfidf", "boolean")


@lru_cache(maxsize=None)
def load_corpus(path=CORPUS):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def get_index(remove_stopwords=True, use_stemming=True, path=CORPUS):
    return InvertedIndex.from_corpus(load_corpus(path), remove_stopwords=remove_stopwords,
                                     use_stemming=use_stemming)


@lru_cache(maxsize=None)
def _tfidf(remove_stopwords, use_stemming, path):
    return TfidfRanker(get_index(remove_stopwords, use_stemming, path))   # caches doc norms


def boolean_or_ids(index, query):
    terms = index.analyze(query)
    return boolean_search(index, " OR ".join(terms)) if terms else []


def rank(query, method="bm25", k=5, remove_stopwords=True, use_stemming=True,
         k1=1.5, b=0.75, path=CORPUS):
    """[(chunk_id, score), ...] best first (boolean: unordered, score 1.0)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    idx = get_index(remove_stopwords, use_stemming, path)
    if method == "boolean":
        ids = boolean_or_ids(idx, query)
        return [(d, 1.0) for d in (ids[:k] if k else ids)]
    if method == "tfidf":
        return _tfidf(remove_stopwords, use_stemming, path).search(query, k)
    return BM25Ranker(idx, k1, b).search(query, k)


def search(query, method="bm25", k=5, **kw):
    """Top-k chunks with metadata and text, ready to pass to a summarizer or display."""
    corpus = load_corpus(kw.get("path", CORPUS))
    out = []
    for rank_no, (d, s) in enumerate(rank(query, method, k, **kw), 1):
        c = corpus[d]
        out.append({"rank": rank_no, "id": d, "score": round(s, 4), "title": c["title"],
                    "section": c["section"], "url": c["url"], "text": c["text"]})
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    q = " ".join(a for a in sys.argv[1:] if not a.startswith("--")) or "Phnom Penh to Siem Reap by bus"
    m = next((a[2:] for a in sys.argv[1:] if a[2:] in METHODS), "bm25")
    for h in search(q, m, 5):
        print(f"{h['rank']}. [{h['score']}] {h['id']} | {h['title']} – {h['section']}\n   {h['text'][:160]}...")
