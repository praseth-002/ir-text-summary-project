"""ROUGE-N, written from scratch (Lin, 2004). Used by checks.grounding().

Tokens: lower-cased letters/digits, Porter-stemmed (as `rouge-score` does with use_stemmer=True).
Stop words are kept and numbers are kept, because prices and durations matter in this corpus.

    ROUGE-N  P = |overlap n-grams| / |summary n-grams|,  R = ... / |reference n-grams|
             (overlap counted with clipping: min of the two counts per n-gram)
    F1       = 2PR / (P + R)
"""
import re
from collections import Counter
from indexing.preprocess import cached_stem

_TOK = re.compile(r"[a-z0-9]+")


def rouge_tokens(text, stem=True):
    toks = _TOK.findall(text.lower())
    return [cached_stem(t) for t in toks] if stem else toks


def _prf(overlap, n_sum, n_ref):
    p = overlap / n_sum if n_sum else 0.0
    r = overlap / n_ref if n_ref else 0.0
    return {"p": p, "r": r, "f": 2 * p * r / (p + r) if p + r else 0.0}


def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def rouge_n(summary_toks, ref_toks, n=1):
    s, r = _ngrams(summary_toks, n), _ngrams(ref_toks, n)
    return _prf(sum((s & r).values()), sum(s.values()), sum(r.values()))
