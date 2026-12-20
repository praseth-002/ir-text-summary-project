"""Summary evaluation on top of summarization/run_eval.py (research question 3).

Reads data/summaries/outputs.json (every summary run_eval made) and adds:

  1. ROUGE-1/2/L F1 against the reference summaries in data/reference_summaries.json
     (the proposal's evaluation plan; run_eval itself only has reference-free checks).
  2. Paired tests per query: BM25 vs weaker retrievers for each summarizer, and summarizer vs
     summarizer with the same retriever.
  3. Correlation between retrieval precision of the input (P@5) and summary quality: "if we use
     a weaker retriever, does the summary get worse?"

    python -m evaluation.summary_eval          # -> data/eval/summary_eval.json
"""
import json
import os
import sys

from .rouge_ref import rouge_scores
from .stats import paired_randomization_test, wins_ties_losses, pearson, spearman

OUTPUTS = "data/summaries/outputs.json"
REFS = "data/reference_summaries.json"
OUT = "data/eval/summary_eval.json"
METHODS = ("bm25", "tfidf", "boolean")
SUMMARIZERS = ("lead", "extractive", "rag")


def has_rag_key(env_path=".env"):
    """True if a real (non-placeholder) Gemini key is in the environment or in .env."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key and os.path.exists(env_path):
        with open(env_path, encoding="utf-8-sig") as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k.strip().removeprefix("export ").strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                    key = v.strip().strip('"').strip("'")
    return bool(key) and not key.startswith("paste-")


def load_refs(path=REFS):
    if not os.path.exists(path):
        return {}
    return json.load(open(path, encoding="utf-8"))["summaries"]


def rouge_table(rows, refs):
    """Mean ROUGE F1 per (retriever, summarizer) over the queries that have a reference."""
    per = []
    for r in rows:
        ref = refs.get(r["query"])
        if not ref:
            continue
        s = rouge_scores(r["summary"], ref)
        per.append({"query": r["query"], "method": r["method"], "summarizer": r["summarizer"],
                    "rouge1_f": s["r1"]["f"], "rouge2_f": s["r2"]["f"], "rougeL_f": s["rl"]["f"],
                    "rouge1_r": s["r1"]["r"], "rouge1_p": s["r1"]["p"]})
    table = []
    for m in METHODS:
        for z in SUMMARIZERS:
            xs = [p for p in per if p["method"] == m and p["summarizer"] == z]
            if not xs:
                continue
            row = {"method": m, "summarizer": z, "n": len(xs)}
            for key in ("rouge1_f", "rouge2_f", "rougeL_f", "rouge1_p", "rouge1_r"):
                row[key] = sum(x[key] for x in xs) / len(xs)
            table.append(row)
    return table, per


def _scores(rows, method, summarizer, metric):
    return {r["query"]: r[metric] for r in rows
            if r["method"] == method and r["summarizer"] == summarizer and r.get(metric) is not None}


def paired(rows, a, b, metric):
    """a, b: (method, summarizer). Compared on the queries where both have a score."""
    sa, sb = _scores(rows, *a, metric), _scores(rows, *b, metric)
    qs = sorted(set(sa) & set(sb))
    if not qs:
        return None
    xa, xb = [sa[q] for q in qs], [sb[q] for q in qs]
    return {"a": "+".join(a), "b": "+".join(b), "metric": metric, "n": len(qs),
            "mean_a": sum(xa) / len(qs), "mean_b": sum(xb) / len(qs),
            **wins_ties_losses(xa, xb), "p": paired_randomization_test(xa, xb)}


def run(outputs=OUTPUTS, refs_path=REFS, out=OUT):
    rows = json.load(open(outputs, encoding="utf-8"))
    refs = load_refs(refs_path)
    rtable, rper = rouge_table(rows, refs)
    present = {r["summarizer"] for r in rows}

    tests = []
    for z in SUMMARIZERS:
        if z not in present:
            continue
        for weak in ("tfidf", "boolean"):
            for metric in ("g1", "rel_cite"):
                t = paired(rows, ("bm25", z), (weak, z), metric)
                if t:
                    tests.append(t)
    pairs = [("extractive", "lead")] + [("rag", s) for s in ("extractive", "lead") if "rag" in present]
    for x, y in pairs:
        if x in present and y in present:
            for metric in ("g1", "rel_cite", "support"):
                t = paired(rows, ("bm25", x), ("bm25", y), metric)
                if t:
                    tests.append(t)
    # same comparisons on ROUGE against references
    for z in SUMMARIZERS:
        for weak in ("tfidf", "boolean"):
            t = paired(rper, ("bm25", z), (weak, z), "rouge1_f")
            if t:
                tests.append(t)
    for x, y in pairs:
        t = paired(rper, ("bm25", x), ("bm25", y), "rouge1_f")
        if t:
            tests.append(t)

    corr = {}
    for z in SUMMARIZERS:
        rs = [r for r in rows if r["summarizer"] == z and r.get("rel_cite") is not None]
        if len(rs) > 2:
            p5, g1, rc = [r["P@5"] for r in rs], [r["g1"] for r in rs], [r["rel_cite"] for r in rs]
            corr[z] = {"n": len(rs), "pearson_p5_g1": pearson(p5, g1),
                       "spearman_p5_g1": spearman(p5, g1),
                       "spearman_p5_relcite": spearman(p5, rc)}

    result = {"n_references": len(refs), "summarizers_present": sorted(present),
              "rouge": rtable, "rouge_per_query": rper, "tests": tests, "correlation": corr}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = run()
    for t in r["rouge"]:
        print(f"{t['method']:8} {t['summarizer']:10} n={t['n']:2}  R1 {t['rouge1_f']:.3f}  "
              f"R2 {t['rouge2_f']:.3f}  RL {t['rougeL_f']:.3f}")
    for t in r["tests"]:
        print(f"{t['a']:>18} vs {t['b']:<18} {t['metric']:9} {t['mean_a']:.3f} vs {t['mean_b']:.3f}"
              f"  W/T/L {t['wins']}/{t['ties']}/{t['losses']}  p={t['p']:.4f}")
    print(json.dumps(r["correlation"], indent=1))
    print(f"saved {OUT}")
