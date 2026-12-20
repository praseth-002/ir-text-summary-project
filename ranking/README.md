# Ranking — TF-IDF, BM25, parameter sweeps

Owner: Soeum Reaseychanbopich (Ranking role, proposal §6)

All code is written from scratch on top of `indexing/` (Hak Kimly). Run everything from the project root.

| File | What it does |
|---|---|
| `tfidf.py` | TF-IDF with cosine similarity (SMART ltc.ltc: `(1+log tf)·log(N/df)` on both query and chunk, cosine-normalised) |
| `bm25.py` | Okapi BM25, `idf = ln(1 + (N−df+0.5)/(df+0.5))`; `k1` and `b` are constructor arguments |
| `search.py` | **Entry point for Summarization / Streamlit**: `search(query, method="bm25"/"tfidf"/"boolean", k=5)` returns top-k chunks with `id, score, title, section, url, text` |
| `evaluate.py` | P@k, R@k, MRR for ranked lists; set precision / recall / F1 for Boolean |
| `make_qrels.py` | Builds `data/qrels.json` (22 queries) from rules written from the information need, not from ranker output |
| `sweep.py` | All experiments → `data/sweep_results.json` |
| `per_query.py` | Per-query scores and `--show "query"` to inspect top chunks (failure analysis) |
| `test_ranking.py` | Unit tests (hand-computed BM25 score, cosine ≤ 1, metrics, search API) |

```bash
python -m ranking.test_ranking
python -m ranking.sweep            # --k 10 for P@10
python -m ranking.per_query        # --show "automobile transport between cities"
python -m ranking.search bus to Kampot --tfidf
```

Usage from other modules:

```python
from ranking.search import search
chunks = search("getting from Phnom Penh to Siem Reap", method="bm25", k=5)
```

## Setup

- Collection: 789 Wikivoyage chunks (median 84 tokens after preprocessing, avgdl 77.2; 29 chunks are under 15 tokens).
- 22 queries: 19 information needs over the 4 proposal topics, plus 3 vocabulary-mismatch queries for the failure analysis.
- Default preprocessing: stop words removed and Porter stemming on. Default BM25 settings: k1 = 1.5, b = 0.75. Main cutoff: k = 5, because that is how many chunks the summarizer receives.

> **Note from Evaluation (2026-12-19):** the tables in sections 1–3 below were computed with the earlier rule-based labels. With the reviewed labels now in `data/qrels.json`, every number changed. BM25 is now P@5 0.618 / MRR 0.870, TF-IDF 0.436 / 0.609, and BM25 beats TF-IDF on P@5 in 15 queries, ties 5 and loses 2 (p ≈ 0.001). Some details changed too: stemming now helps BM25 P@5 by +0.063, and b = 0 ties b = 0.75 at k1 = 1.2. The conclusions still hold. For the current numbers, see [`evaluation/RESULTS.md`](../evaluation/RESULTS.md) (regenerate with `python -m evaluation.run_all`). The significance tests are in `evaluation/retrieval_eval.py`.

## 1. Boolean vs TF-IDF vs BM25

| Method | P@5 | R@5 | MRR |
|---|---|---|---|
| TF-IDF cosine | 0.364 | 0.295 | 0.556 |
| **BM25** | **0.527** | **0.409** | **0.767** |

At k = 10: TF-IDF P@10 0.350 / R@10 0.519, BM25 P@10 0.423 / R@10 0.613.

Boolean retrieval returns an unordered set, so it is judged as a set rather than with P@k:

| Method | Precision | Recall | F1 | avg. results |
|---|---|---|---|---|
| Boolean OR | 0.066 | 0.936 | 0.113 | 223.2 |
| Boolean AND | 0.430 | 0.331 | 0.329 | 4.4 |
| TF-IDF top-5 | 0.364 | 0.295 | 0.272 | 5 |
| BM25 top-5 | 0.527 | 0.409 | 0.397 | 5 |

- **Boolean OR** finds almost every relevant chunk (R = 0.94), but it returns about 220 of the 789 chunks per query, so it can't feed a summarizer.
- **Boolean AND** is precise when it works. It returns nothing at all on 7 of the 22 queries, because one extra word such as "much", "tips" or "such" removes every match.
- **BM25 beats TF-IDF clearly, even on this small collection.**
  - Per query (P@5), BM25 wins 14, ties 7 and loses 1 (paired randomization test, p ≈ 0.001).
  - For MRR, BM25 wins 12, ties 7 and loses 3 (p ≈ 0.01).

## 2. Stop words and stemming

| Config | TF-IDF P@5 | TF-IDF MRR | BM25 P@5 | BM25 MRR |
|---|---|---|---|---|
| stop on, stem on (default) | 0.364 | 0.556 | **0.527** | 0.767 |
| stop on, stem off | **0.391** | **0.562** | 0.491 | 0.773 |
| stop off, stem on | 0.355 | 0.550 | 0.518 | 0.791 |
| stop off, stem off | 0.391 | 0.553 | 0.491 | **0.821** |

- These differences are small: one query is worth 0.045 in P@5 (one more relevant chunk in its top 5), so most of these gaps come down to one or two queries.
- **Stemming** helps BM25 P@5 (+0.036) and slightly hurts TF-IDF P@5 (−0.027). At k = 10 it helps both (BM25 0.373 → 0.423, TF-IDF 0.309 → 0.350), because more relevant chunks get matched further down the list (e.g. temple and temples both become templ, and guesthouses becomes guesthous).
- **Stop-word removal** barely changes TF-IDF, because idf already gives frequent words a weight near zero. For BM25, keeping stop words raises MRR but not P@5.
- The proposal asked whether these differences "wash out". Mostly they do: the choice of ranker matters about 4× more than either preprocessing switch.

## 3. BM25 k1 × b grid

| k1 \ b | 0.0 | 0.75 | 1.0 |
|---|---|---|---|
| 1.2 | 0.509 / 0.777 | **0.527** / 0.767 | 0.518 / 0.704 |
| 1.5 | 0.500 / 0.779 | **0.527** / 0.767 | 0.500 / 0.706 |
| 1.8 | 0.500 / 0.779 | 0.518 / 0.745 | 0.491 / 0.746 |
| 2.0 | 0.500 / 0.779 | 0.509 / 0.745 | 0.491 / 0.771 |

Each cell is P@5 / MRR.

- **b = 0.75 gives the best P@5** at every k1. Full length normalisation (b = 1) costs the most MRR, because it over-rewards the many very short chunks (5–15 tokens), such as one-line "Go next" entries.
- **k1 barely matters** in the range 1.2–2.0: P@5 moves by at most 0.03. That is expected, since most chunks are short and term frequencies are mostly 1–2, so tf saturation rarely comes into play.
- The default (k1 = 1.5, b = 0.75) is tied for best, so we keep it.

## 4. Failure analysis

These cases come from `per_query.py` and `--show`.

1. **Vocabulary mismatch: "automobile transport between cities"** scores P@5 = 0 for every method.
   - The relevant chunks say *car, taxi, minivan, shared taxi*. The word *automobile* doesn't appear in the corpus at all, so the stemmed term `automobil` has df = 0 and contributes nothing.
   - The ranking is then driven only by `transport` and `citi`, which return general "Get in" pages.
   - Neither TF-IDF nor BM25 can fix this; it would need query expansion or dense retrieval.
2. **Short-chunk bias in TF-IDF cosine: "how much does a hotel cost in Siem Reap"**.
   - TF-IDF's top hit is the 5-token chunk *"Battambang – Go next. Siem Reap (for Angkor)"*. Cosine normalisation makes any tiny chunk containing "Siem Reap" look like a near-perfect match.
   - BM25 with b = 0.75 ranks a real "Siem Reap – Sleep" chunk first.
   - This is the main reason BM25 wins.
3. **Generic words dilute the query: "ATM and exchanging money in Cambodia"** and **"taxi from Phnom Penh to Kampot"**.
   - "Cambodia", "Phnom Penh" and "Siem Reap" appear on hundreds of chunks, but they still add score.
   - Chunks that mention the place names many times beat chunks about the actual subject (ATMs, taxis).
4. **Partial mismatch: "motorbike rental"**. The corpus mostly says *moto*, *motorbike hire* or *scooter*.
   - Stemming doesn't link *rental* and *rent*, or *hire*: Porter leaves *rental* unchanged and stems *rent* to *rent*.
   - Both rankers still do well here, because *motorbike* alone is distinctive.

## Notes for the other roles

- **Summarization**: call `ranking.search.search(query, "bm25", k=5)` and cite with `h["title"]`, `h["section"]` and `h["url"]`. To test "does a weaker retriever give a worse summary", run the same queries with `method="tfidf"` or `"boolean"`.
- **Evaluation / Streamlit**:
  - The numbers above are in `data/sweep_results.json`.
  - `search()` caches indexes per preprocessing setting, so switching between methods in the UI is instant.
  - Each `(stopwords, stemming)` combination is built once, in about 0.1 s.
- **Relevance labels**: `data/qrels.json` comes from rules in `make_qrels.py`, not from fully hand-labelled judgements. Run `python -m ranking.make_qrels --show 5` to spot-check them, and the Data role (Sokha Praseth) should review them before the final report.
