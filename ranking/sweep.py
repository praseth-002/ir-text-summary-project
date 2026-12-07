"""Experiments for the ranking part.  Run from the project root:

    python -m ranking.sweep --qrels data/qrels.json [--k 5]

qrels.json: {"query text": ["siem_reap_01", "siem_reap_07", ...], ...}
(the relevance labels made by the Data role).  Prints three tables:
  1. Boolean(OR) vs TF-IDF vs BM25
  2. stop words / stemming on/off (for TF-IDF and BM25)
  3. BM25 k1 x b grid
and writes everything to data/sweep_results.json.
"""
import argparse, json, sys
from indexing.inverted_index import InvertedIndex
from indexing.boolean_retrieval import boolean_search
from .tfidf import TfidfRanker
from .bm25 import BM25Ranker
from .evaluate import evaluate, evaluate_set

K1S = [1.2, 1.5, 1.8, 2.0]
BS = [0.0, 0.75, 1.0]


def boolean_or(index):
    def fn(q):
        terms = index.analyze(q)
        return boolean_search(index, " OR ".join(terms)) if terms else []   # unordered set
    return fn


def boolean_and(index):
    def fn(q):
        terms = index.analyze(q)
        return boolean_search(index, " AND ".join(terms)) if terms else []
    return fn


def show_set(title, rows):
    print(f"\n== {title}")
    cols = ["P", "R", "F1", "|ret|"]
    print(f"{'config':38}" + "".join(f"{c:>9}" for c in cols))
    for name, m in rows:
        print(f"{name:38}" + "".join(f"{m[c]:9.3f}" if c != "|ret|" else f"{m[c]:9.1f}" for c in cols))


def show(title, rows, k):
    print(f"\n== {title}")
    cols = [f"P@{k}", f"R@{k}", "MRR"]
    print(f"{'config':38}" + "".join(f"{c:>9}" for c in cols))
    for name, m in rows:
        print(f"{name:38}" + "".join(f"{m[c]:9.3f}" for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.json")
    ap.add_argument("--qrels", default="data/qrels.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="data/sweep_results.json")
    a = ap.parse_args()
    corpus = json.load(open(a.corpus, encoding="utf-8"))
    qrels = {q: set(r) for q, r in json.load(open(a.qrels, encoding="utf-8")).items()}
    ids = lambda ranker: (lambda q: [d for d, _ in ranker.search(q, 0)])
    results = {}

    # 1. method comparison (default preprocessing)
    idx = InvertedIndex.from_corpus(corpus)
    rows = [("Boolean OR (unranked, id order)", evaluate(boolean_or(idx), qrels, a.k)),
            ("TF-IDF cosine", evaluate(ids(TfidfRanker(idx)), qrels, a.k)),
            ("BM25 (k1=1.5, b=0.75)", evaluate(ids(BM25Ranker(idx)), qrels, a.k))]
    show("Method comparison", rows, a.k); results["methods"] = dict(rows)

    # 1b. Boolean returns a set, so judge it (and the rankers' top-k sets) as sets
    top = lambda R: (lambda q: [d for d, _ in R.search(q, a.k)])
    rows = [("Boolean OR", evaluate_set(boolean_or(idx), qrels)),
            ("Boolean AND", evaluate_set(boolean_and(idx), qrels)),
            (f"TF-IDF top-{a.k}", evaluate_set(top(TfidfRanker(idx)), qrels)),
            (f"BM25 top-{a.k}", evaluate_set(top(BM25Ranker(idx)), qrels))]
    show_set("Set-based precision / recall", rows); results["set_based"] = dict(rows)

    # 2. preprocessing switches
    rows = []
    for sw in (True, False):
        for st in (True, False):
            ix = InvertedIndex.from_corpus(corpus, remove_stopwords=sw, use_stemming=st)
            for R in (TfidfRanker(ix), BM25Ranker(ix)):
                rows.append((f"{R.name} stop={'on' if sw else 'off'} stem={'on' if st else 'off'}",
                             evaluate(ids(R), qrels, a.k)))
    show("Preprocessing switches", rows, a.k); results["preprocessing"] = dict(rows)

    # 3. BM25 parameter grid
    rows = [(f"BM25 k1={k1} b={b}", evaluate(ids(BM25Ranker(idx, k1, b)), qrels, a.k))
            for k1 in K1S for b in BS]
    show("BM25 k1 x b", rows, a.k); results["bm25_grid"] = dict(rows)

    json.dump(results, open(a.out, "w"), indent=1)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
