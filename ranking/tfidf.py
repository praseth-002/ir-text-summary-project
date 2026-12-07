"""TF-IDF ranking with cosine similarity (SMART ltc.ltc: log tf, idf, cosine on both sides).

    doc weight   w(t,d) = (1 + log10 tf) * log10(N / df)    -> cosine-normalised
    query weight w(t,q) = (1 + log10 tf) * log10(N / df)    -> cosine-normalised
    score(q,d)   = sum_t w(t,q) * w(t,d)  (= cosine similarity)
"""
import math
from collections import Counter


class TfidfRanker:
    name = "tfidf"

    def __init__(self, index):
        self.index = index
        self._norm = None

    def idf(self, term):
        df = self.index.df(term)
        return math.log10(self.index.N / df) if df else 0.0

    @staticmethod
    def _tf_weight(tf):
        return 1 + math.log10(tf) if tf > 0 else 0.0

    def _doc_norms(self):
        """Euclidean length of every document vector (computed once, lazily)."""
        if self._norm is None:
            sq = {}
            for term, post in self.index.postings.items():
                idf = self.idf(term)
                for d, tf in post.items():
                    sq[d] = sq.get(d, 0.0) + (self._tf_weight(tf) * idf) ** 2
            self._norm = {d: math.sqrt(v) for d, v in sq.items()}
        return self._norm

    def search(self, query, k=10):
        """Return [(doc_id, score), ...] best first, only docs with score > 0."""
        q_tf = Counter(self.index.analyze(query))
        norms = self._doc_norms()
        scores, q_sq = {}, 0.0
        for term, qf in q_tf.items():
            idf = self.idf(term)
            wq = self._tf_weight(qf) * idf
            q_sq += wq * wq
            if wq == 0.0:
                continue
            for d, tf in self.index.get_postings(term).items():
                scores[d] = scores.get(d, 0.0) + wq * self._tf_weight(tf) * idf
        q_norm = math.sqrt(q_sq) or 1.0
        ranked = [(d, s / (norms[d] * q_norm)) for d, s in scores.items() if norms.get(d)]
        ranked.sort(key=lambda x: (-x[1], x[0]))      # ties broken by id -> deterministic
        return ranked[:k] if k else ranked
