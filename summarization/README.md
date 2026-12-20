# Summarization: extractive baseline and RAG

Owner: Chhorn Norakjed (Summarization role, proposal §8)

This package takes the top-5 chunks from `ranking.search.search()` and writes a short summary that cites its sources as `[n]`, where n is the chunk's position in the retrieved list. Run everything from the project root.

| File | What it does |
|---|---|
| `pipeline.py` | **Entry point for Streamlit**: `summarize(query, method="bm25", summarizer="rag", k=5)` returns the summary, the cited `sources` and all retrieved `chunks` |
| `extractive.py` | Two baselines with no language model: `lead` (first sentence of each chunk) and `extractive` (query-focused sentence selection with TF-IDF cosine + MMR) |
| `rag.py` | The RAG prompt and the Gemini call (`gemini-3.8-flash`, free tier). Responses are cached in `data/summaries/rag_cache.json` |
| `rouge.py` | ROUGE-N written from scratch, with stemming; used for the grounding score |
| `checks.py` | Checks that need no reference: citation support (faithfulness proxy), relevant-citation rate, grounding |
| `run_eval.py` | All experiments, written to `data/summary_results.json` and `data/summaries/outputs.json`. Also writes and scores the blinded human-check sheet |
| `test_summarization.py` | Unit tests: hand-computed ROUGE, sentence splitting, citation parsing, MMR, checks, and RAG with a fake client (no API calls) |

```bash
python -m summarization.test_summarization
python -m summarization.pipeline how to get from Phnom Penh to Siem Reap by bus --extractive
python -m summarization.pipeline ferry to Koh Rong island --rag --tfidf
python -m summarization.run_eval --no-rag          # baselines only, free
python -m summarization.run_eval --human-sheet     # everything, incl. RAG (about 66 API calls)
python -m summarization.run_eval --score-human     # after the sheet has been filled in
```

From Streamlit:

```python
from summarization.pipeline import summarize, format_sources
out = summarize(query, method="bm25", summarizer="rag")
st.write(out["summary"]); st.text(format_sources(out))
for c in out["chunks"]: st.expander(f"[{c['n']}] {c['title']} – {c['section']}").write(c["text"])
```

The proposal's risk plan says to show the source chunks next to each summary. `out["chunks"]` exists for that.

## Setup for the RAG summarizer

The RAG summarizer uses **Gemini on the Google AI Studio free tier** (`gemini-3.8-flash`).

Each team member uses their own free API key, stored in a `.env` file that stays on their own computer.

1. **Create a key.** Go to https://aistudio.google.com/apikey, sign in with your Google account, and click **Create API key**. Copy the key.
2. **Install the SDK:** `pip install -U google-genai`
3. **Create your `.env` file.** In the project root, copy `.env.example` and name the copy `.env`:
4. **Put your key in `.env`.** Open the file in any editor and replace the placeholder, so the line reads:
   ```
   GEMINI_API_KEY=AIzaSy...your-key...
   ```
   - The variable name must be exactly `GEMINI_API_KEY`.
   - Put no spaces around `=`. Quotes are optional.
5. **Test one query:** `py -m summarization.pipeline ferry to Koh Rong island --rag`. You should see a summary with `[1]`-style citations and a list of sources. If you see "Set GEMINI_API_KEY", the file is in the wrong folder, has the wrong name, or has a typo in the variable name.

`rag.py` reads `.env` automatically. A key set in the terminal (`$env:GEMINI_API_KEY = "..."` or `setx GEMINI_API_KEY "..."`) takes precedence over the file.

The experiment's summaries are cached in `data/summaries/rag_cache.json`. If that file is committed, running `run_eval` again uses no quota.

Notes:

- Free-tier limits are per Google project, and requests-per-day resets at midnight Pacific time. The limits are shown at https://aistudio.google.com/rate-limit.
  - On HTTP 429 the code waits and retries, up to 6 times.
  - If the daily quota runs out, `run_eval` keeps the summaries made so far in the cache. Run it again later and it continues where it stopped.
- On the free tier, Google may use the prompts to improve its products. The corpus is public Wikivoyage text, so that is fine here. Don't send private data on the free tier.

## Design

### Extractive baseline (`extractive.py`)

1. Strip the `Page – Section.` header from each chunk and split the body into sentences. Abbreviations such as *St.* and *e.g.* are re-joined, and listing fragments with fewer than 4 words are dropped.
2. Give each sentence a TF-IDF vector with the same weighting and preprocessing as `ranking/tfidf.py`. Document frequencies come from the chunk index.
3. relevance(s) = cos(query, s) + 0.05 / rank(chunk of s), a small prior for higher-ranked chunks.
4. Pick sentences with MMR: λ·relevance − (1−λ)·max cos(s, already picked), with λ = 0.7, until about 100 words are used. Without the redundancy term, five sentences saying "buses leave from Phnom Penh" would win.
5. Print the picked sentences in reading order, each with the `[n]` of the chunk it came from.

The `lead` baseline (first sentence of each chunk) is the floor: it shows what you get with no query-focused selection at all.

### RAG prompt (`rag.py`)

The prompt follows the risk plan for unreliable summaries:

- use only the passages, with no outside knowledge;
- cite the passage(s) after every sentence;
- 3–5 sentences and at most 120 words;
- if the passages only partly answer the query, end with *"The passages do not cover …"*;
- if nothing is relevant, reply with a fixed sentence.

Passages go first in `<passage id="n" source="Page – Section">` tags, and the query comes last. The call goes through Gemini's Interactions API. On a rate-limit error (HTTP 429) or a temporary server error, it waits and retries. The model that answered is stored with each cached summary.

## Evaluation

The evaluation uses no hand-written reference summaries. It has two parts:

1. **Automatic, available now.** These measures need no reference:
   - `rel_cite`: share of cited chunks that are relevant according to `qrels.json`.
   - `g1`/`g2` (grounding): ROUGE-1/2 *precision* against all relevant chunks of the query pooled together, i.e. how much of the summary comes from material judged relevant.
   - `support`/`flagged`: share of each sentence's content words found in the chunk it cites, plus every number in the sentence must appear there. Sentences below 0.6 support are flagged for the human check.
2. **Human check** (`--human-sheet`):
   - 10 random queries × {BM25 + extractive, BM25 + RAG, Boolean + RAG} = 30 summaries, shuffled, with system names hidden (the key is in `data/summaries/human_check_key.json`).
   - Each row has the query, the summary and the score columns, followed by `passage_1` … `passage_5`: the full text of the chunks the summary was made from, with header and URL. Every `[n]` citation can be checked from the sheet alone.
   - Graders score answers-the-query, readability and faithfulness (1–5) and count unsupported claims.
   - Each grader fills in their own copy, for example `human_check_norakjed.csv`. `py -m summarization.run_eval --score-human data/human_check_a.csv data/human_check_b.csv` averages the scores per system over all the copies. With no file names, it scores `data/human_check.csv`.
   - If the sheet already has scores in it, `--human-sheet` won't overwrite it.

> **Note from Evaluation (2026-12-19):** the table below was computed with the earlier rule-based labels. With the reviewed labels, BM25 + extractive now has rel_cite 0.711 and g1 0.915, and Boolean + extractive has 0.045 and 0.640. The ordering BM25 > TF-IDF > Boolean is unchanged. For the current numbers, ROUGE against reference summaries and the significance tests, see [`evaluation/RESULTS.md`](../evaluation/RESULTS.md).

## Results so far (baselines, k = 5)

| Retriever | Summarizer | P@5 of input | words | rel_cite | g1 | g2 | support | flagged |
|---|---|---|---|---|---|---|---|---|
| BM25 | lead | 0.527 | 75.8 | 0.533 | 0.833 | 0.592 | 1.000 | 0.000 |
| BM25 | extractive | 0.527 | 94.6 | **0.556** | **0.871** | **0.640** | 1.000 | 0.000 |
| TF-IDF | lead | 0.364 | 74.1 | 0.370 | 0.797 | 0.471 | 1.000 | 0.000 |
| TF-IDF | extractive | 0.364 | 94.4 | 0.434 | 0.852 | 0.570 | 1.000 | 0.000 |
| Boolean OR | lead | 0.045 | 87.0 | 0.045 | 0.589 | 0.166 | 1.000 | 0.000 |
| Boolean OR | extractive | 0.045 | 95.5 | 0.061 | 0.638 | 0.202 | 1.000 | 0.000 |

Per query (g1), BM25 vs Boolean: 22 wins, 0 ties, 0 losses for both baselines. BM25 vs TF-IDF: lead 15–4–3, extractive 10–5–7 (wins–ties–losses).

- **A weaker retriever gives a worse summary.** Grounding follows retrieval precision: BM25 > TF-IDF > Boolean. This answers the second half of research question 3 for the baselines.
- **Boolean OR** returns an unordered set of about 220 chunks, and the summarizer gets its first 5. That is close to random, so its summaries are mostly about other topics.
- **Query-focused selection partly makes up for a weaker retriever.** The extractive summary cites more relevant chunks than lead with every retriever: TF-IDF 0.370 → 0.434, BM25 0.533 → 0.556. It can skip off-topic chunks when it picks sentences.
- **Support is 1.0 for both baselines by construction**, because they copy sentences word for word. They can't make unsupported claims. They can only pick unhelpful sentences, which is what `rel_cite` and `g1` measure. RAG is where support and flags become informative.

### Still to fill in

- **RAG rows:** run `python -m summarization.run_eval --human-sheet` with credentials.
- **Human scores:** fill in `data/human_check.csv`, then run `--score-human`.

## Failure cases to discuss in the report

- **Vocabulary mismatch** (*"automobile transport between cities"*). BM25 retrieves general "transport" chunks, about helicopters and border crossings. The summary then faithfully summarizes the wrong material. Each sentence is supported, but the summary does not answer the query. Citation support alone cannot catch this; `rel_cite` and the human "answers the query" score can.
- **Prices and dates.** The corpus has dated prices ("as of Mar 2024"). The extractive baseline keeps them word for word. The RAG prompt asks for conflicting values to be reported with their citations. The number check in `checks.py` flags any figure that is not in the cited chunk.
- **Lexical support is a proxy.** A correct paraphrase ("six hours" for "6 hrs") gets flagged, and a wrong sentence that reuses the chunk's words can pass. Flags pick the sentences for human review; they are not a verdict.
