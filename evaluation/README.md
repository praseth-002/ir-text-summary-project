# Evaluation and integration

Owner: Phon Sokleaphea (Evaluation and integration role)

This package re-runs every experiment against the current labels, adds the parts of the evaluation plan that the other modules don't cover, and writes all the numbers into one page: [`RESULTS.md`](RESULTS.md). The Streamlit demo (`app.py` in the project root) is also part of this role. Run everything from the project root.

```bash
python -m evaluation.test_evaluation      # unit tests
python -m evaluation.run_all              # every experiment -> data/eval/ and evaluation/RESULTS.md
python -m evaluation.run_all --no-rag     # same, but never call Gemini
streamlit run app.py                      # the demo page
```

| File | What it does |
|---|---|
| `run_all.py` | Runs `ranking.sweep` (k = 5 and 10), `summarization.run_eval`, then the two modules below, then writes `RESULTS.md`. Includes RAG and writes the blinded human-check sheet automatically when a Gemini key is in `.env` |
| `retrieval_eval.py` | Per-query P@5, P@10, R@k and RR for every ranker setting, Boolean OR/AND set scores per query, and paired significance tests → `data/eval/retrieval_eval.json` |
| `summary_eval.py` | ROUGE-1/2/L against the reference summaries, paired tests between retrievers and between summarizers, correlation between retrieval P@5 and summary quality → `data/eval/summary_eval.json` |
| `rouge_ref.py` | ROUGE-L (longest common subsequence), on top of the ROUGE-N in `summarization/rouge.py` |
| `stats.py` | Paired randomization test, wins/ties/losses, Pearson and Spearman correlation (standard library only) |
| `results_md.py` | Builds `RESULTS.md` from the JSON files. No experiment runs here |
| `test_evaluation.py` | Unit tests: hand-computed ROUGE-L and P@k, a randomization test on identical and clearly different systems, correlations with ties, and detection of the `.env` placeholder |

## What this adds to the other modules

1. **One source of truth.** The tables in `ranking/README.md` and `summarization/README.md` were computed with the old rule-based labels. After the Data role reviewed the labels, every number changed: BM25 P@5 went from 0.527 to 0.618, and TF-IDF from 0.364 to 0.436. `run_all` regenerates everything from `data/qrels.json`, so the report, the READMEs and the app show the same numbers.
2. **Significance tests.** With only 22 queries, a gap of 0.03 in P@5 can come from a single query. Each comparison reports wins/ties/losses and a two-sided paired randomization test (10,000 sign flips of the per-query differences; Smucker et al., 2007).
3. **ROUGE against references.** The proposal planned *"short reference summaries for a subset of the queries"* scored with ROUGE. `data/reference_summaries.json` has one for each of 10 queries, covering all four topics. They paraphrase the relevant chunks instead of copying sentences, so ROUGE does not automatically favour the extractive baseline. **They were drafted with Claude and the team should read and correct them before the final report.** After editing, run `python -m evaluation.run_all --skip-experiments`.
4. **"Does a weaker retriever make the summary worse?"** This is checked in two ways: paired tests of BM25 against TF-IDF and Boolean for each summarizer, and the correlation between the P@5 of the chunks the summarizer received and the summary's grounding score.

The ROUGE implementation was checked against Google's `rouge-score` package (`use_stemmer=True`) on the 60 scored summaries. ROUGE-2 is identical. ROUGE-1 and ROUGE-L differ by 0.004 and 0.001 on average (max 0.03), because `rouge-score` only stems tokens longer than 3 characters.

## Still to do (needs people or a key)

- **RAG rows.** Put a Gemini key in `.env` (see `summarization/README.md`) and run `python -m evaluation.run_all`. That takes about 66 API calls on the free tier. Commit `data/summaries/rag_cache.json` afterwards so nobody has to spend quota again.
- **Human check.** That same run writes `data/human_check.csv` (30 blinded summaries). Each grader fills in a copy (`data/human_check_<name>.csv`), then run `python -m summarization.run_eval --score-human data/human_check_*.csv`.
- **Reference summaries.** Review them, as described above.

## The demo page (`app.py`)

- **Search & summarize.** You choose a retriever, k, a summarizer, the preprocessing switches and the BM25 k1/b. The page shows the summary with `[n]` citations and linked sources, then every retrieved chunk with the query terms highlighted. Showing the source chunks next to the summary is the mitigation the proposal's risk plan promised for unreliable summaries.
- **Compare retrievers.** Boolean OR, TF-IDF and BM25 run side by side on the same query, optionally each with its own summary.
- **Experiment results.** Displays `RESULTS.md`.
- For the 22 labelled test queries, relevant chunks are labelled "relevant" and P@k and recall@k are shown, so the app works as a failure-analysis tool too. Try *automobile transport between cities*.
- If no Gemini key is set, the RAG option still shows cached summaries and explains what's missing for the rest.
