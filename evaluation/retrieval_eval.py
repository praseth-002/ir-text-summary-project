"""Per-query retrieval scores and significance tests (research questions 1 and 2).

ranking/sweep.py gives the averaged tables. This module keeps the per-query numbers, so the
report can say *how often* one setting beats another and whether the gap could be chance:

    python -m evaluation.retrieval_eval        # -> data/eval/retrieval_eval.json

Systems compared (all with the shared index from indexing/):
    bm25                k1=1.5, b=0.75, stop words removed, Porter stemming  (the default)
    tfidf               ltc.ltc cosine, same preprocessing
    bm25_nostem / bm25_nostop / tfidf_nostem / tfidf_nostop      the preprocessing switches
    bm25_b0 / bm25_b1   length normalisation off / full
Boolean OR / AND return unordered sets, so they get set precision / recall / F1 per query.
"""
import json
import os
import sys

from indexing.inverted_index import InvertedIndex
from ranking.tfidf import TfidfRanker
from ranking.bm25 import BM25Ranker
from ranking.evaluate import precision_at_k, recall_at_k, reciprocal_rank, set_metrics
from ranking.sweep import boolean_or, boolean_and
from .stats import paired_randomization_test, wins_ties_losses

KS = (5, 10)
OUT = "data/eval/retrieval_eval.json"

# (name of A, name of B, metric) -- the comparisons the report needs
COMPARISONS = [
    ("bm25", "tfidf", "P@5"), ("bm25", "tfidf", "R@5"), ("bm25", "tfidf", "RR"),
    ("bm25", "tfidf", "P@10"),
    ("bm25", "bm25_nostem", "P@5"), ("bm25", "bm25_nostem", "P@10"),
    ("bm25", "bm25_nostop", "P@5"), ("bm25", "bm25_nostop", "RR"),
    ("tfidf", "tfidf_nostem", "P@5"), ("tfidf", "tfidf_nostop", "P@5"),
    ("bm25", "bm25_b0", "P@5"), ("bm25", "bm25_b1", "P@5"), ("bm25", "bm25_b1", "RR"),
]


def per_query_metrics(runs, qrels, ks=KS):
    """runs: {system: {query: ranked ids}} -> {system: {query: {P@k, R@k, RR}}}."""
    out = {}
    for sysname, by_q in runs.items():
        out[sysname] = {}
        for q, rel in qrels.items():
            ranked = by_q[q]
            m = {"RR": reciprocal_rank(ranked, rel)}
            for k in ks:
                m[f"P@{k}"] = precision_at_k(ranked, rel, k)
                m[f"R@{k}"] = recall_at_k(ranked, rel, k)
            out[sysname][q] = m
    return out


def compare(a, b, trials=10000):
    """a, b: {query: score}. Means, wins/ties/losses of a over b, randomization-test p-value."""
    qs = sorted(set(a) & set(b))
    xa, xb = [a[q] for q in qs], [b[q] for q in qs]
    n = len(qs) or 1
    return {"n": len(qs), "mean_a": sum(xa) / n, "mean_b": sum(xb) / n,
            "diff": (sum(xa) - sum(xb)) / n, **wins_ties_losses(xa, xb),
            "p": paired_randomization_test(xa, xb, trials=trials)}


def build_runs(corpus, qrels):
    idx = {(sw, st): InvertedIndex.from_corpus(corpus, remove_stopwords=sw, use_stemming=st)
           for sw in (True, False) for st in (True, False)}
    d = idx[(True, True)]
    rankers = {
        "bm25": BM25Ranker(d), "tfidf": TfidfRanker(d),
        "bm25_nostem": BM25Ranker(idx[(True, False)]), "bm25_nostop": BM25Ranker(idx[(False, True)]),
        "tfidf_nostem": TfidfRanker(idx[(True, False)]),
        "tfidf_nostop": TfidfRanker(idx[(False, True)]),
        "bm25_b0": BM25Ranker(d, 1.5, 0.0), "bm25_b1": BM25Ranker(d, 1.5, 1.0),
    }
    runs = {name: {q: [doc for doc, _ in r.search(q, 0)] for q in qrels}
            for name, r in rankers.items()}
    sets = {}
    for name, fn in (("boolean_or", boolean_or(d)), ("boolean_and", boolean_and(d))):
        sets[name] = {}
        for q, rel in qrels.items():
            got = fn(q)
            p, r, f = set_metrics(got, rel)
            sets[name][q] = {"P": p, "R": r, "F1": f, "size": len(got)}
    return runs, sets


def run(corpus_path="data/corpus.json", qrels_path="data/qrels.json", out=OUT):
    corpus = json.load(open(corpus_path, encoding="utf-8"))
    qrels = {q: set(r) for q, r in json.load(open(qrels_path, encoding="utf-8")).items()}
    runs, sets = build_runs(corpus, qrels)
    pq = per_query_metrics(runs, qrels)
    tests = []
    for a, b, metric in COMPARISONS:
        c = compare({q: pq[a][q][metric] for q in qrels}, {q: pq[b][q][metric] for q in qrels})
        tests.append({"a": a, "b": b, "metric": metric, **c})
    result = {"n_queries": len(qrels), "per_query": pq, "boolean_sets": sets, "tests": tests,
              "n_relevant": {q: len(r) for q, r in qrels.items()}}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = run()
    for t in r["tests"]:
        print(f"{t['a']:>12} vs {t['b']:<13} {t['metric']:5} {t['mean_a']:.3f} vs {t['mean_b']:.3f}"
              f"  W/T/L {t['wins']}/{t['ties']}/{t['losses']}  p={t['p']:.4f}")
    print(f"saved {OUT}")
