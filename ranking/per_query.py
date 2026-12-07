"""Per-query P@k for each method (for the failure analysis).

    python -m ranking.per_query [--k 5] [--show "query text"]

--show prints the top-k chunks each ranker returns for one query, marking relevant ones (*).
"""
import argparse, json, sys
from indexing.inverted_index import InvertedIndex
from .tfidf import TfidfRanker
from .bm25 import BM25Ranker
from .evaluate import precision_at_k, set_metrics
from .sweep import boolean_or, boolean_and


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--show")
    a = ap.parse_args()
    corpus = json.load(open("data/corpus.json", encoding="utf-8"))
    qrels = {q: set(r) for q, r in json.load(open("data/qrels.json", encoding="utf-8")).items()}
    idx = InvertedIndex.from_corpus(corpus)
    tf, bm = TfidfRanker(idx), BM25Ranker(idx)
    rankers = {"TFIDF": lambda q: [d for d, _ in tf.search(q, 0)],
               "BM25": lambda q: [d for d, _ in bm.search(q, 0)]}

    if a.show:
        rel = qrels.get(a.show, set())
        print(f"query: {a.show}   analysed: {idx.analyze(a.show)}   #relevant={len(rel)}")
        for name, f in rankers.items():
            print(f"\n-- {name}")
            for d in f(a.show)[:a.k]:
                print(f"  {'*' if d in rel else ' '} {d:28} {corpus[d]['text'][:110]!r}")
        return

    bor, band = boolean_or(idx), boolean_and(idx)
    print(f"{'query':58}{'#rel':>5}{'OR F1':>7}{'AND F1':>7}{'TFIDF':>7}{'BM25':>7}   (P@{a.k} for rankers)")
    for q, rel in qrels.items():
        cells = [set_metrics(bor(q), rel)[2], set_metrics(band(q), rel)[2]]
        cells += [precision_at_k(f(q), rel, a.k) for f in rankers.values()]
        print(f"{q[:57]:58}{len(rel):5}" + "".join(f"{c:7.2f}" for c in cells))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
