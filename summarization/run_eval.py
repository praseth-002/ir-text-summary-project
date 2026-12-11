"""All summarization experiments -> data/summary_results.json (+ every summary in data/summaries/).

For each of the 22 queries in data/qrels.json, each retriever (BM25, TF-IDF, Boolean OR) gives its
top-5 chunks, and each summarizer (lead, extractive MMR, RAG) summarizes them. Scores per
(retriever, summarizer), averaged over queries:

  P@5          retrieval precision of the chunks the summarizer received (context for the rest)
  rel_cite     share of cited passages that are relevant (qrels)
  g1, g2       ROUGE-1/2 precision against the pooled relevant chunks (checks.grounding)
  support      mean citation support of claim sentences (checks.citation_support)
  flagged      share of claim sentences flagged for the human check

Run from the project root:
    python -m summarization.run_eval                 # everything; RAG needs credentials
    python -m summarization.run_eval --no-rag        # baselines only, no API calls
    python -m summarization.run_eval --human-sheet   # also write the blinded human-check sheet
    python -m summarization.run_eval --score-human   # average the filled-in human-check sheet
"""
import csv
import json
import os
import random
import sys
from ranking.search import search, get_index, load_corpus
from ranking.evaluate import precision_at_k
from .pipeline import summarize_chunks
from .checks import citation_support, relevant_citations, grounding
from .text import word_count

METHODS = ("bm25", "tfidf", "boolean")
SUMMARIZERS = ("lead", "extractive", "rag")
K = 5
OUTPUTS = "data/summaries/outputs.json"
RESULTS = "data/summary_results.json"
SHEET = "data/human_check.csv"
SHEET_KEY = "data/summaries/human_check_key.json"
HUMAN_QUERIES = 10                      # "a small human check" (proposal, Objectives)
HUMAN_SYSTEMS = [("bm25", "extractive"), ("bm25", "rag"), ("boolean", "rag")]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def run(summarizers=SUMMARIZERS, refresh=False):
    qrels = json.load(open("data/qrels.json", encoding="utf-8"))
    corpus, index = load_corpus(), get_index()
    rag_ok, rows = "rag" in summarizers, []
    for q, rel_ids in qrels.items():
        rel = set(rel_ids)
        rel_texts = [corpus[d]["text"] for d in rel_ids]
        for m in METHODS:
            chunks = search(q, m, K)
            p5 = precision_at_k([c["id"] for c in chunks], rel, K)
            for s in summarizers:
                if s == "rag" and not rag_ok:
                    continue
                try:
                    out = summarize_chunks(q, chunks, s, **({"refresh": refresh} if s == "rag" else {}))
                except Exception as e:                      # no credentials, network, refusal ...
                    if s != "rag":
                        raise
                    print(f"\n[RAG off] {type(e).__name__}: {e}\n"
                          "  Baselines will still be scored. Summaries made so far are cached, so\n"
                          "  re-running continues from here. Gemini (default): pip install -U\n"
                          "  google-genai and set GEMINI_API_KEY. See summarization/README.md.\n",
                          file=sys.stderr)
                    rag_ok = False
                    continue
                sup = citation_support(out["sentences"], chunks, index)
                plain = " ".join(x["text"] for x in out["sentences"])     # without [n] markers
                row = {"query": q, "method": m, "summarizer": s, "P@5": p5,
                       "summary": out["summary"], "chunk_ids": [c["id"] for c in chunks],
                       "words": word_count(plain),
                       "rel_cite": relevant_citations(out["sentences"], chunks, rel),
                       **grounding(out["summary"], rel_texts),
                       "support": sup["mean_support"], "flagged": sup["flagged_rate"],
                       "gap_note": sup["has_gap_note"], "check": sup["sentences"]}
                if s == "rag":
                    row["model"], row["usage"] = out.get("model"), out.get("usage")
                rows.append(row)
            print(".", end="", flush=True)
    print()
    return rows


def aggregate(rows):
    table = []
    for m in METHODS:
        for s in SUMMARIZERS:
            rs = [r for r in rows if r["method"] == m and r["summarizer"] == s]
            if not rs:
                continue
            agg = {"method": m, "summarizer": s, "n": len(rs)}
            for key in ("P@5", "words", "rel_cite", "g1", "g2", "support", "flagged"):
                agg[key] = _mean(r.get(key) for r in rs)
            agg["gap_notes"] = sum(r["gap_note"] for r in rs)
            table.append(agg)
    return table


def paired(rows, summarizer, a, b, metric="g1"):
    """Per-query wins / ties / losses of retriever a over retriever b for one summarizer."""
    by = {(r["query"], r["method"]): r.get(metric) for r in rows if r["summarizer"] == summarizer}
    w = t = l = 0
    for q in {r["query"] for r in rows}:
        x, y = by.get((q, a)), by.get((q, b))
        if x is None or y is None:
            continue
        if abs(x - y) < 1e-9:
            t += 1
        elif x > y:
            w += 1
        else:
            l += 1
    return {"wins": w, "ties": t, "losses": l}


def print_table(table):
    cols = ["method", "summarizer", "P@5", "words", "rel_cite", "g1", "g2", "support", "flagged",
            "gap_notes"]
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for a in table:
        cells = []
        for c in cols:
            v = a[c]
            cells.append("–" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v))
        print("| " + " | ".join(cells) + " |")


# ---------------------------------------------------------------- human check
SCORE_COLS = ["answers_query_1to5", "readability_1to5", "faithful_1to5", "unsupported_claims"]


def write_human_sheet(rows, n_queries=HUMAN_QUERIES, seed=0, path=SHEET, key_path=SHEET_KEY):
    """Blinded sheet: one row per summary, system names hidden, order shuffled.

    The score columns come right after the summary. Then come passage_1 .. passage_5, with the
    full text of the chunks the summary was made from (header, text, URL), so a grader can check
    every [n] citation from the sheet alone.
    """
    by = {(r["query"], r["method"], r["summarizer"]): r for r in rows}
    queries = sorted({r["query"] for r in rows})
    rnd = random.Random(seed)
    picked = rnd.sample(queries, min(n_queries, len(queries)))
    items = [(q, m, s) for q in picked for (m, s) in HUMAN_SYSTEMS if (q, m, s) in by]
    rnd.shuffle(items)
    corpus = load_corpus()
    key = {}
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "query", "summary", *SCORE_COLS, "notes",
                    *[f"passage_{n}" for n in range(1, K + 1)]])
        for i, (q, m, s) in enumerate(items, 1):
            r = by[(q, m, s)]
            passages = [f"[{n}] {corpus[d]['title']} – {corpus[d]['section']}\n\n"
                        f"{corpus[d]['text']}\n\n{corpus[d]['url']}"
                        for n, d in enumerate(r["chunk_ids"], 1)]
            passages += [""] * (K - len(passages))          # fewer than K chunks retrieved
            w.writerow([i, q, r["summary"], *[""] * len(SCORE_COLS), "", *passages])
            key[i] = {"query": q, "method": m, "summarizer": s}
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key, f, indent=1)
    print(f"wrote {path} ({len(items)} summaries, systems hidden; key in {key_path})")


def sheet_has_scores(path=SHEET):
    """True if a grader has already typed a score into the sheet (so it must not be overwritten)."""
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8-sig") as f:
        return any((row.get(c) or "").strip() for row in csv.DictReader(f) for c in SCORE_COLS)


def score_human_sheet(paths=(SHEET,), key_path=SHEET_KEY):
    """Average the scores per system over one or more filled-in copies of the sheet."""
    key = json.load(open(key_path, encoding="utf-8"))
    acc = {}
    for path in paths:
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                k = key[row["item"]]
                a = acc.setdefault((k["method"], k["summarizer"]), {c: [] for c in SCORE_COLS})
                for c in SCORE_COLS:
                    if (row.get(c) or "").strip():
                        a[c].append(float(row[c]))
    print(f"{len(paths)} sheet(s): " + ", ".join(paths))
    print("| system | scores | " + " | ".join(SCORE_COLS) + " |\n|" + "---|" * (len(SCORE_COLS) + 2))
    for (m, s), a in sorted(acc.items()):
        n = max(len(v) for v in a.values())
        cells = ["–" if not a[c] else f"{sum(a[c]) / len(a[c]):.2f}" for c in SCORE_COLS]
        print(f"| {m} + {s} | {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if "--score-human" in args:
        files = [a for a in args if a.lower().endswith(".csv")] or [SHEET]
        score_human_sheet(files)
        sys.exit()
    summ = tuple(s for s in SUMMARIZERS if not (s == "rag" and "--no-rag" in args))
    rows = run(summ, refresh="--refresh" in args)
    os.makedirs(os.path.dirname(OUTPUTS), exist_ok=True)
    with open(OUTPUTS, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    table = aggregate(rows)
    comparisons = {s: {f"bm25_vs_{b}": paired(rows, s, "bm25", b) for b in ("tfidf", "boolean")}
                   for s in SUMMARIZERS if any(r["summarizer"] == s for r in rows)}
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump({"k": K, "table": table, "paired_g1": comparisons}, f, indent=1)
    print_table(table)
    print("\nPer-query grounding (g1), BM25 vs weaker retrievers:")
    for s, c in comparisons.items():
        print(f"  {s:10s} " + "   ".join(f"{k}: {v['wins']}W {v['ties']}T {v['losses']}L"
                                          for k, v in c.items()))
    if "--human-sheet" in args:
        if sheet_has_scores():
            print(f"\n{SHEET} already has scores in it: not overwriting it. Rename or move it "
                  "first if you really want a new sheet.")
        else:
            write_human_sheet(rows)
