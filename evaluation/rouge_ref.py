"""ROUGE against hand-written reference summaries (proposal, Evaluation plan).

Reuses the tokenizer and ROUGE-N of summarization/rouge.py (lower-case, Porter stems, stop words and
numbers kept) and adds ROUGE-L, the longest common subsequence version (Lin, 2004):

    ROUGE-L  P = LCS / |summary|,  R = LCS / |reference|,  F1 = 2PR / (P + R)

Citation markers such as [2] are removed before scoring.
"""
import re
from summarization.rouge import rouge_tokens, rouge_n, _prf

_CITE = re.compile(r"\[\d+\]")


def lcs_length(a, b):
    """Length of the longest common subsequence, O(len(a)·len(b)) time, O(len(b)) memory."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(summary_toks, ref_toks):
    return _prf(lcs_length(summary_toks, ref_toks), len(summary_toks), len(ref_toks))


def rouge_scores(summary, reference):
    """{"r1": {p, r, f}, "r2": {...}, "rl": {...}} for one summary against one reference."""
    s = rouge_tokens(_CITE.sub("", summary))
    r = rouge_tokens(reference)
    return {"r1": rouge_n(s, r, 1), "r2": rouge_n(s, r, 2), "rl": rouge_l(s, r)}
