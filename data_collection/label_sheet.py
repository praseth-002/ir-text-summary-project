"""Manual relevance labelling: build a sheet to fill in, then turn it into data/qrels.json.

Pooling (as in TREC): for each query, the chunks to judge are the union of
  * every chunk the rule-based labels (ranking/make_qrels.py) mark relevant, and
  * the top 10 of BM25 and of TF-IDF under all four preprocessing settings
    (stop words on/off x stemming on/off), i.e. every list the experiments score.
Chunks outside the pool are treated as not relevant.

Run from the project root:
    python -m data_collection.label_sheet build    # writes data/label_sheet.csv
    (open it in Excel / Google Sheets, fill in the `relevant` column, save as CSV)
    python -m data_collection.label_sheet apply    # checks the sheet, writes data/qrels.json

Labelling guideline: put 1 if the chunk contains information that helps answer the query
(you would want it among the 5 passages the summarizer gets), otherwise 0. A chunk that
only mentions the place or topic in passing is 0.

The `relevant` column starts with the rule-based label so you only change the wrong ones.
`apply` saves the old rule-based labels to data/qrels_rules.json before overwriting
data/qrels.json, so the two can be compared in the report. After `apply`, do not run
ranking/make_qrels.py again: it would overwrite the manual labels.
"""
import csv
import json
import os
import sys

from ranking.search import load_corpus, rank

QRELS = "data/qrels.json"
RULES_BACKUP = "data/qrels_rules.json"
SHEET = "data/label_sheet.csv"
POOL_DEPTH = 10
FIELDS = ["qid", "query", "chunk_id", "relevant", "note", "rule_label",
          "best_rank", "pooled_by", "source", "text", "url"]


def pool(query, rule_rel):
    """{chunk_id: (best rank, sorted list of runs that retrieved it)} for one query."""
    found = {d: [99, {"rules"}] for d in rule_rel}
    for method in ("bm25", "tfidf"):
        for sw in (True, False):
            for st in (True, False):
                for r, (d, _) in enumerate(rank(query, method, POOL_DEPTH,
                                                remove_stopwords=sw, use_stemming=st), 1):
                    entry = found.setdefault(d, [99, set()])
                    entry[0] = min(entry[0], r)
                    entry[1].add(method)
    return {d: (r, sorted(runs)) for d, (r, runs) in found.items()}


def build():
    if os.path.exists(SHEET) and "--force" not in sys.argv:
        sys.exit(f"{SHEET} already exists (it may hold your labels). Use --force to overwrite.")
    corpus = load_corpus()
    qrels = json.load(open(QRELS, encoding="utf-8"))
    rows = []
    for qid, (query, rel) in enumerate(qrels.items(), 1):
        rel = set(rel)
        items = pool(query, rel)
        # rule-relevant first, then by how high any ranker put the chunk
        for d in sorted(items, key=lambda d: (d not in rel, items[d][0], d)):
            c = corpus[d]
            r, runs = items[d]
            rows.append({"qid": qid, "query": query, "chunk_id": d,
                         "relevant": int(d in rel), "note": "", "rule_label": int(d in rel),
                         "best_rank": r if r < 99 else "", "pooled_by": "+".join(runs),
                         "source": f"{c['title']} – {c['section']}", "text": c["text"],
                         "url": c["url"]})
    # utf-8-sig so Excel shows the dashes and Khmer script correctly
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {SHEET}: {len(rows)} rows for {len(qrels)} queries.")


def apply():
    corpus = load_corpus()
    with open(SHEET, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    errors, qrels, rule = [], {}, {}
    for i, row in enumerate(rows, 2):                    # row 1 is the header
        q, d, v = row["query"], row["chunk_id"], row["relevant"].strip()
        if d not in corpus:
            errors.append(f"row {i}: unknown chunk_id {d!r}")
        if v not in ("0", "1"):
            errors.append(f"row {i}: relevant must be 0 or 1, got {v!r} ({q} / {d})")
        qrels.setdefault(q, [])
        rule.setdefault(q, set())
        if v == "1":
            qrels[q].append(d)
        if row["rule_label"] == "1":
            rule[q].add(d)
    if errors:
        print("\n".join(errors[:30]))
        sys.exit(f"{len(errors)} problem(s): nothing written.")

    old = json.load(open(QRELS, encoding="utf-8"))
    if set(old) != set(qrels):
        sys.exit(f"The sheet's queries differ from {QRELS}: nothing written.")
    if not os.path.exists(RULES_BACKUP):
        with open(RULES_BACKUP, "w", encoding="utf-8") as f:
            json.dump(old, f, indent=1, ensure_ascii=False)
        print(f"Saved the rule-based labels to {RULES_BACKUP}")

    out = {q: sorted(set(qrels[q])) for q in old}        # keep the original query order
    with open(QRELS, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    # agreement with the rules, for the report
    added = removed = 0
    print(f"\n{'query':<58} rules  manual  +add  -removed")
    for q in old:
        man = set(out[q])
        a, r = len(man - rule[q]), len(rule[q] - man)
        added, removed = added + a, removed + r
        print(f"{q[:57]:<58} {len(rule[q]):>5}  {len(man):>6}  {a:>4}  {r:>8}")
        if not man:
            print("   ^ no relevant chunks: P@k and recall are 0 for this query")
    agree = sum(r["relevant"].strip() == r["rule_label"] for r in rows) / len(rows)
    print(f"\nWrote {QRELS}. {added} labels added, {removed} removed; "
          f"rules agree with you on {agree:.1%} of the {len(rows)} judged pairs.")
    print("Next: python -m ranking.sweep  and  python -m summarization.run_eval --no-rag")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "apply":
        apply()
    else:
        sys.exit(__doc__)
