"""Write evaluation/RESULTS.md from the JSON results (no experiment is run here).

    python -m evaluation.results_md

Inputs: data/sweep_results.json, data/eval/sweep_k10.json, data/eval/retrieval_eval.json,
data/summary_results.json, data/eval/summary_eval.json, data/corpus.json, data/qrels.json.
"""
import datetime
import json
import os

OUT = "evaluation/RESULTS.md"


def _load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def fp(p):
    return "–" if p is None else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


NAMES = {"bm25": "BM25", "tfidf": "TF-IDF", "boolean": "Boolean OR",
         "bm25_nostem": "BM25 stem off", "bm25_nostop": "BM25 stop words kept",
         "tfidf_nostem": "TF-IDF stem off", "tfidf_nostop": "TF-IDF stop words kept",
         "bm25_b0": "BM25 b=0", "bm25_b1": "BM25 b=1"}


def _name(s):
    if "+" in s:
        m, z = s.split("+")
        return f"{NAMES.get(m, m)} + {z}"
    return NAMES.get(s, s)


def retrieval_section(sweep, sweep10, rev):
    L = ["## 1. Retrieval: Boolean vs TF-IDF vs BM25 (research question 1)", ""]
    m5, m10 = sweep["methods"], (sweep10 or {}).get("methods", {})
    rows = []
    for name in m5:
        a, b = m5[name], m10.get(name, {})
        rows.append([name, f3(a["P@5"]), f3(a["R@5"]), f3(b.get("P@10")), f3(b.get("R@10")),
                     f3(a["MRR"])])
    L += [table(["Method", "P@5", "R@5", "P@10", "R@10", "MRR"], rows), ""]
    L += ["Boolean OR is an unordered set; the row above ranks it in chunk-id order only to show "
          "that P@k is meaningless for it. It is judged as a set below.", ""]
    rows = [[n, f3(m["P"]), f3(m["R"]), f3(m["F1"]), f"{m['|ret|']:.1f}"]
            for n, m in sweep["set_based"].items()]
    L += [table(["Method (as a set)", "Precision", "Recall", "F1", "avg. results"], rows), ""]
    empty = sum(1 for v in rev["boolean_sets"]["boolean_and"].values() if v["size"] == 0)
    L += [f"Boolean AND returns nothing for {empty} of the {rev['n_queries']} queries.", ""]

    L += ["### Significance (paired randomization test, 10,000 permutations, two-sided)", "",
          "W/T/L = queries where A is better / equal / worse than B. With 22 queries, one query "
          "changes a mean P@5 by about 0.009 per relevant chunk.", ""]
    rows = [[_name(t["a"]), _name(t["b"]), t["metric"], f3(t["mean_a"]), f3(t["mean_b"]),
             f"{t['wins']}/{t['ties']}/{t['losses']}", fp(t["p"])] for t in rev["tests"]]
    L += [table(["A", "B", "Metric", "A", "B", "W/T/L", "p"], rows), ""]
    return L


def preprocessing_section(sweep):
    L = ["## 2. Stop words, stemming and BM25 parameters (research question 2)", ""]
    pre = sweep["preprocessing"]
    rows = []
    for sw in ("on", "off"):
        for st in ("on", "off"):
            t, b = pre[f"tfidf stop={sw} stem={st}"], pre[f"bm25 stop={sw} stem={st}"]
            rows.append([f"stop {sw}, stem {st}", f3(t["P@5"]), f3(t["MRR"]), f3(b["P@5"]),
                         f3(b["MRR"])])
    L += [table(["Config", "TF-IDF P@5", "TF-IDF MRR", "BM25 P@5", "BM25 MRR"], rows), ""]
    grid = sweep["bm25_grid"]
    k1s = sorted({float(k.split("k1=")[1].split()[0]) for k in grid})
    bs = sorted({float(k.split("b=")[1]) for k in grid})
    rows = []
    for k1 in k1s:
        cells = []
        for b in bs:
            m = grid[f"BM25 k1={k1} b={b}"]
            cells.append(f"{m['P@5']:.3f} / {m['MRR']:.3f}")
        rows.append([k1, *cells])
    L += ["BM25 grid, each cell P@5 / MRR:", "",
          table(["k1 \\ b", *[str(b) for b in bs]], rows), ""]
    return L


def per_query_section(rev):
    L = ["## Per-query scores (for the failure analysis)", ""]
    pq, bs = rev["per_query"], rev["boolean_sets"]
    rows = []
    for q in rev["n_relevant"]:
        rows.append([q, rev["n_relevant"][q], f"{bs['boolean_or'][q]['F1']:.2f}",
                     f"{bs['boolean_and'][q]['F1']:.2f}", f"{pq['tfidf'][q]['P@5']:.2f}",
                     f"{pq['bm25'][q]['P@5']:.2f}", f"{pq['bm25'][q]['RR']:.2f}"])
    L += [table(["Query", "#rel", "OR F1", "AND F1", "TF-IDF P@5", "BM25 P@5", "BM25 RR"], rows),
          ""]
    zero = [q for q in rev["n_relevant"] if pq["bm25"][q]["P@5"] == 0 and pq["tfidf"][q]["P@5"] == 0]
    if zero:
        L += ["Queries where both rankers have P@5 = 0: " + "; ".join(f"*{q}*" for q in zero), ""]
    return L


def summary_section(sres, sev):
    L = ["## 3. Summaries: extractive vs RAG, and the effect of the retriever (research question 3)",
         ""]
    present = set(sev["summarizers_present"])
    if "rag" not in present:
        L += ["> **RAG rows are missing.** This run had no Gemini key, so only the two "
              "baselines were scored. Put a key in `.env` and run `python -m evaluation.run_all` "
              "again; the RAG rows, tests and the human-check sheet are then filled in.", ""]
    L += ["### Reference-free checks (all 22 queries, k = 5)", "",
          "`rel_cite` = share of cited chunks that are relevant; `g1`/`g2` = ROUGE-1/2 precision "
          "against the pooled relevant chunks; `support` / `flagged` = citation support of each "
          "sentence (see summarization/README.md).", ""]
    rows = [[NAMES[t["method"]], t["summarizer"], f3(t["P@5"]), f"{t['words']:.1f}",
             f3(t["rel_cite"]), f3(t["g1"]), f3(t["g2"]), f3(t["support"]), f3(t["flagged"])]
            for t in sres["table"]]
    L += [table(["Retriever", "Summarizer", "P@5 of input", "words", "rel_cite", "g1", "g2",
                 "support", "flagged"], rows), ""]

    L += [f"### ROUGE F1 against reference summaries ({sev['n_references']} queries)", "",
          "References are in `data/reference_summaries.json` (paraphrased, not copied from the "
          "chunks).", ""]
    rows = [[NAMES[t["method"]], t["summarizer"], t["n"], f3(t["rouge1_f"]), f3(t["rouge2_f"]),
             f3(t["rougeL_f"]), f3(t["rouge1_p"]), f3(t["rouge1_r"])] for t in sev["rouge"]]
    L += [table(["Retriever", "Summarizer", "n", "ROUGE-1 F", "ROUGE-2 F", "ROUGE-L F",
                 "ROUGE-1 P", "ROUGE-1 R"], rows), ""]

    L += ["### Paired tests on summaries", ""]
    rows = [[_name(t["a"]), _name(t["b"]), t["metric"], t["n"], f3(t["mean_a"]), f3(t["mean_b"]),
             f"{t['wins']}/{t['ties']}/{t['losses']}", fp(t["p"])] for t in sev["tests"]]
    L += [table(["A", "B", "Metric", "n", "A", "B", "W/T/L", "p"], rows), ""]

    L += ["### Does retrieval precision predict summary quality?", "",
          "Correlation over all (query, retriever) pairs between the P@5 of the chunks the "
          "summarizer received and the summary's score.", ""]
    rows = [[z, c["n"], f3(c["pearson_p5_g1"]), f3(c["spearman_p5_g1"]),
             f3(c["spearman_p5_relcite"])] for z, c in sev["correlation"].items()]
    L += [table(["Summarizer", "n", "Pearson P@5~g1", "Spearman P@5~g1", "Spearman P@5~rel_cite"],
                rows), ""]
    L += ["Read the `rel_cite` column with care: `lead` cites every retrieved chunk, so its "
          "rel_cite is almost P@5 by construction. The informative numbers are `g1` for both "
          "baselines and `rel_cite` for summarizers that choose what to cite (extractive, RAG).",
          "",
          "ROUGE here is our own implementation (`evaluation/rouge_ref.py`). Checked against "
          "Google's `rouge-score` package (use_stemmer=True) on these 60 summaries: ROUGE-2 is "
          "identical; ROUGE-1 and ROUGE-L differ by 0.004 and 0.001 on average (max 0.03), "
          "because `rouge-score` stems only tokens longer than 3 characters.", ""]
    return L


def status_section(sev):
    L = ["## Status of the evaluation plan", ""]
    rag = "rag" in sev["summarizers_present"]
    human = os.path.exists("data/human_check.csv")
    items = [
        ("Precision / recall for Boolean, TF-IDF, BM25 on 15-20 labelled queries", True),
        ("Stop words on/off, stemming on/off", True),
        ("BM25 k1 in 1.2-2.0, b in {0, 0.75, 1}", True),
        ("ROUGE against reference summaries", sev["n_references"] > 0),
        ("Extractive vs RAG summaries", rag),
        ("Human check of faithfulness and coverage", human and rag),
        ("Failure analysis (vocabulary mismatch)", True),
    ]
    L += [f"- [{'x' if ok else ' '}] {name}" for name, ok in items]
    return L + [""]


def write(out=OUT):
    sweep = _load("data/sweep_results.json")
    sweep10 = _load("data/eval/sweep_k10.json")
    rev = _load("data/eval/retrieval_eval.json")
    sres = _load("data/summary_results.json")
    sev = _load("data/eval/summary_eval.json")
    corpus = _load("data/corpus.json")
    qrels = _load("data/qrels.json")
    L = ["# Results", "",
         f"Generated by `python -m evaluation.run_all` on {datetime.date.today().isoformat()}. "
         "Do not edit by hand: change the code or the data, then re-run.", "",
         f"Collection: {len(corpus)} chunks from {len({c['url'] for c in corpus.values()})} "
         f"Wikivoyage pages. Queries: {len(qrels)} ({sum(len(v) for v in qrels.values())} "
         "relevant query-chunk pairs, reviewed labels in `data/qrels.json`). Default "
         "preprocessing: stop words removed, Porter stemming. Default BM25: k1 = 1.5, b = 0.75. "
         "Main cutoff k = 5, the number of chunks the summarizer receives.", ""]
    L += status_section(sev)
    L += retrieval_section(sweep, sweep10, rev)
    L += preprocessing_section(sweep)
    L += summary_section(sres, sev)
    L += per_query_section(rev)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return out


if __name__ == "__main__":
    print(f"wrote {write()}")
