"""One entry point for the Streamlit page and the experiments.

    from summarization.pipeline import summarize
    out = summarize("getting from Phnom Penh to Siem Reap", method="bm25", summarizer="rag")
    out["summary"]    # "Buses leave ... [1] ... [3]"
    out["sources"]    # [{"n": 1, "id", "title", "section", "url", "text"}, ...] only the cited ones
    out["chunks"]     # all k retrieved chunks, numbered 1..k as in the citations

summarizer: "rag" (Gemini, see rag.py) | "extractive" (query-focused MMR) | "lead" (first sentences)
method:     "bm25" | "tfidf" | "boolean"  (passed to ranking.search.search)

Run from the project root:
    python -m summarization.pipeline getting from Phnom Penh to Siem Reap --extractive --tfidf
"""
from ranking.search import search, get_index
from .extractive import extractive_summary, lead_summary
from .rag import rag_summary

SUMMARIZERS = ("rag", "extractive", "lead")


def summarize_chunks(query, chunks, summarizer="rag", **kw):
    if summarizer == "rag":
        out = rag_summary(query, chunks, **kw)
    elif summarizer == "extractive":
        out = extractive_summary(query, chunks, get_index())
    elif summarizer == "lead":
        out = lead_summary(query, chunks, get_index())
    else:
        raise ValueError(f"summarizer must be one of {SUMMARIZERS}")
    cited = sorted({n for s in out["sentences"] for n in s["cites"] if 1 <= n <= len(chunks)})
    out["sources"] = [{"n": n, **chunks[n - 1]} for n in cited]
    out["chunks"] = [{"n": n, **c} for n, c in enumerate(chunks, 1)]
    return out


def summarize(query, method="bm25", summarizer="rag", k=5, **kw):
    """Retrieve top-k chunks with `method`, then summarize them with `summarizer`."""
    return summarize_chunks(query, search(query, method, k), summarizer, **kw)


def format_sources(out):
    return "\n".join(f"[{s['n']}] {s['title']} – {s['section']}  {s['url']}" for s in out["sources"])


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    q = " ".join(a for a in args if not a.startswith("--")) or "getting from Phnom Penh to Siem Reap"
    method = next((a[2:] for a in args if a[2:] in ("bm25", "tfidf", "boolean")), "bm25")
    summ = next((a[2:] for a in args if a[2:] in SUMMARIZERS), "rag")
    out = summarize(q, method, summ)
    print(f"Query: {q}   ({method}, {summ})\n\n{out['summary']}\n\nSources:\n{format_sources(out)}")
