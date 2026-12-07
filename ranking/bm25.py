"""Okapi BM25.

    score(q,d) = sum_{t in q} idf(t) * tf*(k1+1) / (tf + k1*(1 - b + b*|d|/avgdl))
    idf(t)     = ln(1 + (N - df + 0.5) / (df + 0.5))     (never negative)

k1 controls term-frequency saturation; b controls length normalisation
(b=0: none, b=1: full).  Both are constructor args so they can be swept.
"""
import math


class BM25Ranker:
    name = "bm25"

    def __init__(self, index, k1=1.5, b=0.75):
        self.index, self.k1, self.b = index, k1, b

    def idf(self, term):
        df, N = self.index.df(term), self.index.N
        return math.log(1 + (N - df + 0.5) / (df + 0.5)) if df else 0.0

    def search(self, query, k=10):
        idx, k1, b = self.index, self.k1, self.b
        avgdl = idx.avgdl or 1.0
        scores = {}
        for term in set(idx.analyze(query)):          # each distinct query term counts once
            idf = self.idf(term)
            if not idf:
                continue
            for d, tf in idx.get_postings(term).items():
                norm = tf + k1 * (1 - b + b * idx.doc_len[d] / avgdl)
                scores[d] = scores.get(d, 0.0) + idf * tf * (k1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:k] if k else ranked
