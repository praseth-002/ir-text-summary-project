"""Unit tests for the evaluation package. Run from the project root:

    python -m evaluation.test_evaluation
"""
import json
import math
import os
import tempfile

from .stats import paired_randomization_test, wins_ties_losses, pearson, spearman, ranks
from .rouge_ref import lcs_length, rouge_l, rouge_scores
from .retrieval_eval import per_query_metrics, compare
from .summary_eval import rouge_table, has_rag_key


def close(a, b, eps=1e-9):
    return abs(a - b) < eps


def test_randomization():
    # identical systems -> no evidence of a difference
    assert paired_randomization_test([0.5, 0.2, 0.9], [0.5, 0.2, 0.9]) == 1.0
    # a always better by a clear margin on 12 queries -> exact p = 2 / 2^12, estimate must be small
    a, b = [1.0] * 12, [0.0] * 12
    assert paired_randomization_test(a, b, trials=20000) < 0.002
    # symmetric: swapping the systems does not change the p-value
    x, y = [0.3, 0.6, 0.2, 0.8, 0.5], [0.4, 0.5, 0.2, 0.6, 0.1]
    assert close(paired_randomization_test(x, y), paired_randomization_test(y, x))
    # p is a probability
    assert 0 < paired_randomization_test(x, y) <= 1
    # deterministic with a seed
    assert paired_randomization_test(x, y, seed=3) == paired_randomization_test(x, y, seed=3)


def test_wtl():
    assert wins_ties_losses([1, 2, 3, 4], [0, 2, 5, 1]) == {"wins": 2, "ties": 1, "losses": 1}


def test_correlation():
    assert close(pearson([1, 2, 3], [2, 4, 6]), 1.0)
    assert close(pearson([1, 2, 3], [3, 2, 1]), -1.0)
    assert pearson([1, 1, 1], [1, 2, 3]) is None          # no variance -> undefined
    assert ranks([10, 20, 20, 30]) == [1, 2.5, 2.5, 4]      # ties get the average rank
    assert close(spearman([1, 2, 3, 4], [1, 4, 9, 16]), 1.0)   # monotone, not linear


def test_rouge_l():
    # hand-computed: LCS("a b c d e", "a c e f") = "a c e" -> 3
    assert lcs_length("a b c d e".split(), "a c e f".split()) == 3
    r = rouge_l("a b c d e".split(), "a c e f".split())
    assert close(r["p"], 3 / 5) and close(r["r"], 3 / 4)
    assert close(r["f"], 2 * 0.6 * 0.75 / 1.35)
    assert rouge_l([], ["a"])["f"] == 0.0
    s = rouge_scores("Boats take 6 hours [1].", "The boats take about 6 hours.")
    # stemmed tokens: boat take 6 hour  vs  the boat take about 6 hour
    assert close(s["r1"]["p"], 1.0) and close(s["r1"]["r"], 4 / 6)
    assert "[1]" not in json.dumps(s)          # citation markers are stripped before scoring
    assert set(s) == {"r1", "r2", "rl"}


def test_per_query_metrics():
    qrels = {"q": {"a", "b"}}
    runs = {"x": {"q": ["a", "c", "b"]}}
    rows = per_query_metrics(runs, qrels, ks=(1, 3))
    m = rows["x"]["q"]
    assert close(m["P@1"], 1.0) and close(m["P@3"], 2 / 3) and close(m["R@3"], 1.0)
    assert close(m["RR"], 1.0)
    c = compare({"q1": 1.0, "q2": 0.5, "q3": 0.2}, {"q1": 0.0, "q2": 0.5, "q3": 0.1})
    assert c["wins"] == 2 and c["ties"] == 1 and c["losses"] == 0
    assert close(c["mean_a"], 1.7 / 3) and close(c["diff"], (1.0 + 0.1) / 3)


def test_rouge_table():
    rows = [
        {"query": "q1", "method": "bm25", "summarizer": "extractive", "summary": "bus takes 6 hours [1]"},
        {"query": "q1", "method": "bm25", "summarizer": "lead", "summary": "boats are slow [2]"},
        {"query": "q2", "method": "bm25", "summarizer": "lead", "summary": "no reference here"},
    ]
    refs = {"q1": "The bus takes 6 hours."}
    table, per = rouge_table(rows, refs)
    by = {(t["method"], t["summarizer"]): t for t in table}
    assert by[("bm25", "extractive")]["n"] == 1         # q2 has no reference -> skipped
    assert by[("bm25", "extractive")]["rouge1_f"] > by[("bm25", "lead")]["rouge1_f"]
    assert len(per) == 2


def test_has_rag_key():
    old = os.environ.pop("GEMINI_API_KEY", None), os.environ.pop("GOOGLE_API_KEY", None)
    try:
        with tempfile.TemporaryDirectory() as d:
            env = os.path.join(d, ".env")
            assert not has_rag_key(env)
            open(env, "w").write("GEMINI_API_KEY=paste-your-key-here\n")
            assert not has_rag_key(env)                     # placeholder from .env.example
            open(env, "w").write("GEMINI_API_KEY=AIzaRealLookingKey\n")
            assert has_rag_key(env)
    finally:
        for k, v in zip(("GEMINI_API_KEY", "GOOGLE_API_KEY"), old):
            if v is not None:
                os.environ[k] = v


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name} ok")
    print("all evaluation tests passed")
