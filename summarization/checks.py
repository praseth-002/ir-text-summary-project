"""Automatic checks on a summary that need no reference summary.

citation_support   Faithfulness proxy. For each sentence, the share of its content words (index
                   preprocessing: stop words out, Porter stems) that occur in the passages it cites,
                   plus every number in the sentence must appear in a cited passage. A sentence is
                   flagged if it cites nothing, cites a passage that does not exist, has support
                   below SUPPORT_MIN, or has a number that is not in its sources. Flags mark
                   sentences for the human check; they are not a verdict, because a correct
                   paraphrase can use words the passage does not.

relevant_citations Share of the cited passages that are relevant to the query in data/qrels.json:
                   does the summary rest on the right material?

grounding          ROUGE-1/2 precision of the summary against all relevant chunks of the query
                   pooled together (a "pseudo-reference"): how much of what the summary says comes
                   from material judged relevant. Precision only, because the pool is far longer
                   than any summary.
"""
import re
from .rouge import rouge_tokens, rouge_n
from .rag import NO_ANSWER, GAP_PREFIX

SUPPORT_MIN = 0.6
_NUM = re.compile(r"\d+(?:[.,:]\d+)*")


def _numbers(text):
    return {n.replace(",", "") for n in _NUM.findall(text)}


def is_gap_note(text):
    """Sentences the prompt allows without a citation."""
    t = text.strip()
    return t.startswith(GAP_PREFIX) or t.startswith(NO_ANSWER.rstrip("."))


def citation_support(sentences, chunks, index):
    """Per-sentence support plus averages over the sentences that make claims."""
    rows = []
    for s in sentences:
        if is_gap_note(s["text"]):
            rows.append({**s, "kind": "gap", "support": None, "flag": False})
            continue
        bad = [n for n in s["cites"] if not 1 <= n <= len(chunks)]
        src = " ".join(chunks[n - 1]["text"] for n in s["cites"] if 1 <= n <= len(chunks))
        words = set(index.analyze(s["text"]))
        src_words = set(index.analyze(src))
        support = len(words & src_words) / len(words) if words else 1.0
        missing_nums = sorted(_numbers(s["text"]) - _numbers(src))
        flag = (not s["cites"]) or bool(bad) or support < SUPPORT_MIN or bool(missing_nums)
        rows.append({**s, "kind": "claim", "support": round(support, 3), "bad_cites": bad,
                     "missing_numbers": missing_nums, "flag": flag})
    claims = [r for r in rows if r["kind"] == "claim"]
    n = len(claims) or 1
    return {
        "sentences": rows,
        "n_claims": len(claims),
        "mean_support": sum(r["support"] for r in claims) / n if claims else None,
        "flagged_rate": sum(r["flag"] for r in claims) / n if claims else None,
        "uncited_rate": sum(not r["cites"] for r in claims) / n if claims else None,
        "has_gap_note": any(r["kind"] == "gap" for r in rows),
    }


def relevant_citations(sentences, chunks, relevant):
    """Share of distinct cited passages whose chunk id is in the relevant set (None if none cited)."""
    cited = {n for s in sentences for n in s["cites"] if 1 <= n <= len(chunks)}
    if not cited:
        return None
    return sum(chunks[n - 1]["id"] in relevant for n in cited) / len(cited)


def grounding(summary_text, relevant_texts):
    """ROUGE-1 / ROUGE-2 precision against the pooled relevant chunks."""
    s = rouge_tokens(re.sub(r"\[\d+\]", "", summary_text))
    pool = rouge_tokens(" ".join(relevant_texts))
    return {"g1": rouge_n(s, pool, 1)["p"], "g2": rouge_n(s, pool, 2)["p"]}
