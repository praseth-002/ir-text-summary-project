"""Run from project root:  python -m ranking.test_ranking"""
import math
from indexing.inverted_index import InvertedIndex
from .tfidf import TfidfRanker
from .bm25 import BM25Ranker
from .evaluate import precision_at_k, recall_at_k, reciprocal_rank

corpus = {k: {"text": t, "title": "t", "section": "s", "url": "u"} for k, t in {
    "d1": "Take a bus from Phnom Penh to Siem Reap. The bus takes six hours.",
    "d2": "Taxi from Phnom Penh to Kampot costs more.",
    "d3": "Angkor Wat temples near Siem Reap.",
    "d4": "Hotels and guesthouses in Kampot are cheap.",
}.items()}
idx = InvertedIndex.from_corpus(corpus)

for R in (TfidfRanker(idx), BM25Ranker(idx)):
    r = R.search("bus Siem Reap", 0)
    assert r[0][0] == "d1", (R.name, r)
    assert all(r[i][1] >= r[i + 1][1] for i in range(len(r) - 1))
    assert R.search("zzzunknown") == []                   # no matching terms
    assert len(R.search("phnom penh", k=1)) == 1

# cosine score of a doc against itself is 1
t = TfidfRanker(idx)
assert all(0 < s <= 1 + 1e-9 for _, s in t.search("bus siem reap phnom", 0))

# BM25 hand check: term 'kampot' (df=2, N=4), doc d4
b = BM25Ranker(idx, k1=1.2, b=0.75)
idf = math.log(1 + (4 - 2 + .5) / (2 + .5))
tf, dl = 1, idx.doc_len["d4"]
exp = idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl / idx.avgdl))
assert abs(dict(b.search("kampot", 0))["d4"] - exp) < 1e-9
# b=0 -> length has no effect
assert abs(dict(BM25Ranker(idx, 1.2, 0).search("kampot", 0))["d4"] - idf * 2.2 / 2.2) < 1e-9

assert precision_at_k(["a", "b", "c"], {"a", "c"}, 2) == 0.5
assert recall_at_k(["a", "b", "c"], {"a", "c"}, 2) == 0.5
assert reciprocal_rank(["x", "a"], {"a"}) == 0.5


# set metrics + unified search interface
from .evaluate import set_metrics
assert set_metrics(["a", "b"], {"a", "c"}) == (0.5, 0.5, 0.5)
from .search import search, rank
hits = search("how to get from Phnom Penh to Siem Reap by bus", "bm25", 3)
assert len(hits) == 3 and {"id", "score", "title", "url", "text"} <= hits[0].keys()
assert hits[0]["score"] >= hits[-1]["score"]
assert len(rank("Angkor Wat", "tfidf", 4)) == 4 and len(rank("Angkor Wat", "boolean", 4)) == 4
print("search interface ok")
print("all ranking tests passed")
