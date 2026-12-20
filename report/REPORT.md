# Query-Focused Summarization with a Custom Search Engine and RAG

**Final report — DRAFT** · Team 3 · Information Web Retrieval Analytics · Lecturer: Mr. KORAT Natt

CHHORN Norakjed · HAK Kimly · PHON Sokleaphea · SOKHA Praseth · SOEUM Reaseychanbopich

> Draft assembled by the Evaluation role. Every number comes from `evaluation/RESULTS.md`
> (`python -m evaluation.run_all`). Parts marked **[TODO]** wait for the RAG run and the human
> check. Owners should check the sections about their own module.

---

## 1. Introduction

Suppose you want to know how to get from Phnom Penh to Siem Reap. You don't want to read ten pages to find the paragraph that answers it. We built a system that takes a question like this, finds the passages in a collection of travel pages that answer it, and writes a short summary that cites each passage it used.

Summarizing one document needs no search. Summarizing what many documents say about one topic does: if the engine retrieves the wrong passages, even a strong language model will write a wrong summary. So we wrote the retrieval side ourselves, using the techniques from the course, and measured how much it changes the summaries.

## 2. Research questions

1. On a small collection that we labelled ourselves, how far apart are Boolean retrieval, TF-IDF with cosine similarity, and BM25?
2. Do stop-word removal, stemming and the BM25 parameters k1 and b visibly change the results, or do the differences wash out?
3. Is an LLM summary built from retrieved chunks better than a plain extractive baseline? And does a weaker retriever make the summary worse?

## 3. Data

**Corpus.** We used 30 English Wikivoyage pages about Cambodia: cities, provinces, islands, sights, plus the *Cambodia*, *Cambodian cuisine* and *Bangkok to Ho Chi Minh City overland* pages. They cover all four topics in the proposal: transport between cities, attractions, costs and accommodation, and practical tips. `data_collection/scrape.py` downloads each page once, with a 3-second pause between requests and an identifying User-Agent as Wikimedia asks. It then keeps only the article body, removes tables, navigation boxes, phone numbers and citation marks, and splits each section into chunks of about 150 words without cutting a line in half. Every chunk starts with `Page – Section.`, so even a short chunk names its own topic. The result is **789 chunks** (mean 137 words, median 151, about 108,000 words in total).

**Change from the proposal.** We planned 100–200 pages from several kinds of sources and ended up with 30 pages from one source, because of time. Wikivoyage pages are long and well structured, so the collection still has 789 searchable passages and many questions need more than one of them.

**Queries and labels.** We wrote 22 test queries: 19 information needs spread over the four topics, plus 3 that deliberately use words the corpus doesn't (e.g. *automobile*), for the failure analysis. Relevance labels were made in three steps:
1. Rules written from each information need gave a first set of labels.
2. We pooled every chunk that any ranker put in its top 10, under all four preprocessing settings, together with every chunk the rules marked. An LLM then reviewed each of the 545 pooled pairs.
3. The Data owner checked by hand all 115 pairs where the review and the rules disagreed.

The final `data/qrels.json` has **231 relevant query–chunk pairs**. A chunk counts as relevant if any part of it helps answer the query.

## 4. System design

The system works in two stages.

**Indexing (once).**
1. Each chunk is lower-cased and tokenized.
2. Stop-word removal and Porter stemming are optional switches, so we can measure their effect.
3. Tokens go into an inverted index (`term → {chunk: tf}`). The index also stores every chunk's length and the average length, which BM25 needs. Everything is written from scratch in Python with no IR libraries.

**Query processing (every query).**
1. The query goes through the same preprocessing as the chunks.
2. One of three methods ranks the chunks:
   - **Boolean OR / AND** returns an unordered set; it is the baseline.
   - **TF-IDF** uses SMART ltc.ltc weights, `(1 + log tf) · log(N/df)` on both query and chunk, with cosine similarity.
   - **Okapi BM25** uses `idf = ln(1 + (N − df + 0.5)/(df + 0.5))`, with k1 = 1.5 and b = 0.75 by default.
3. The top k = 5 chunks go to one of the summarizers:
   - **Lead** takes the first sentence of each chunk. It is the floor.
   - **Extractive** splits the chunks into sentences, scores each one by TF-IDF cosine with the query (plus a small bonus for higher-ranked chunks), and picks about 100 words with Maximal Marginal Relevance (λ = 0.7), so the summary doesn't repeat one fact five times.
   - **RAG** sends the five passages to Gemini (`gemini-3.8-flash`). The prompt says to use only the passages, cite them after every sentence as `[n]`, write 3–5 sentences, say what the passages don't cover, and report conflicting prices with both citations. Responses are cached, so the experiment can be reproduced.
4. A Streamlit page (`app.py`) shows the summary, its cited sources, and every retrieved chunk with the query terms highlighted, so a reader can check each claim against its source. A second tab runs the three retrievers side by side.

## 5. Evaluation setup

| What | How |
|---|---|
| Ranked retrieval | P@5, R@5, P@10, R@10, MRR, averaged over the 22 queries. k = 5 is the main cutoff because that is what the summarizer receives |
| Boolean retrieval | Set precision, recall and F1, because Boolean returns an unordered set |
| Significance | Paired randomization test on the per-query scores (10,000 sign flips, two-sided), plus per-query wins/ties/losses |
| Summaries, no reference needed (22 queries) | `rel_cite`: share of cited chunks that are relevant. `g1`/`g2`: ROUGE-1/2 precision against all relevant chunks of the query pooled together. `support`: share of each sentence's content words (and all its numbers) found in the chunk it cites |
| Summaries against references (10 queries) | ROUGE-1, ROUGE-2 and ROUGE-L F1 against short paraphrased reference summaries |
| Human check | 10 queries × 3 systems = 30 summaries, shuffled with the system names hidden; graders score answers-the-query, readability and faithfulness (1–5) and count unsupported claims |

All metrics, including ROUGE, are our own implementations. We checked our ROUGE against Google's `rouge-score` package on 60 summaries. ROUGE-2 was identical, and ROUGE-1 and ROUGE-L differed by at most 0.03.

## 6. Results

### 6.1 Boolean vs TF-IDF vs BM25 (RQ1)

| Method | P@5 | R@5 | P@10 | R@10 | MRR |
|---|---|---|---|---|---|
| TF-IDF cosine | 0.436 | 0.306 | 0.391 | 0.536 | 0.609 |
| **BM25** | **0.618** | **0.457** | **0.450** | **0.616** | **0.870** |

| As a set | Precision | Recall | F1 | Avg. results |
|---|---|---|---|---|
| Boolean OR | 0.064 | 0.949 | 0.112 | 223.2 |
| Boolean AND | 0.510 | 0.353 | 0.350 | 4.4 |
| TF-IDF top-5 | 0.436 | 0.306 | 0.320 | 5 |
| BM25 top-5 | 0.618 | 0.457 | 0.472 | 5 |

- **BM25 is clearly better than TF-IDF, even on this small collection.** It wins on P@5 in 15 queries, ties 5 and loses 2 (p = 0.001). For MRR it wins 11, ties 8 and loses 3 (p = 0.007). The gap narrows at k = 10 (0.450 vs 0.391, p = 0.047), because both methods find the obvious chunks eventually; BM25 puts them first.
- **Boolean OR** finds 95% of the relevant chunks, but returns about 220 of the 789 chunks per query, in no order. It cannot feed a summarizer.
- **Boolean AND** is fairly precise (0.51), but it returns nothing at all for 7 of the 22 queries: one extra word such as *much*, *tips* or *such* removes every match.
- The main reason BM25 wins is length normalisation. TF-IDF cosine over-rewards very short chunks: for *how much does a hotel cost in Siem Reap*, its top hit is the five-token chunk *"Battambang – Go next. Siem Reap (for Angkor)"*. BM25 with b = 0.75 ranks a real *Siem Reap – Sleep* chunk first.

### 6.2 Stop words, stemming, k1 and b (RQ2)

| Config | TF-IDF P@5 | TF-IDF MRR | BM25 P@5 | BM25 MRR |
|---|---|---|---|---|
| stop on, stem on (default) | 0.436 | 0.609 | **0.618** | 0.870 |
| stop on, stem off | 0.445 | 0.626 | 0.555 | 0.882 |
| stop off, stem on | 0.436 | 0.604 | **0.618** | 0.896 |
| stop off, stem off | 0.455 | 0.616 | 0.545 | 0.908 |

| k1 \ b (P@5 / MRR) | 0.0 | 0.75 | 1.0 |
|---|---|---|---|
| 1.2 | 0.618 / 0.910 | 0.618 / 0.870 | 0.600 / 0.831 |
| 1.5 | 0.609 / 0.887 | **0.618 / 0.870** | 0.573 / 0.833 |
| 1.8 | 0.591 / 0.887 | 0.609 / 0.847 | 0.555 / 0.857 |
| 2.0 | 0.591 / 0.887 | 0.600 / 0.847 | 0.545 / 0.857 |

- **Mostly, the differences wash out.** None of the preprocessing or parameter changes is statistically significant (all p > 0.06), while the choice of ranker is (p = 0.001). Changing the ranker moves P@5 by 0.18; the largest preprocessing effect moves it by 0.06.
- **Stemming** is the only switch close to mattering. It raises BM25 P@5 from 0.555 to 0.618: it helps on 5 queries and hurts on none (p = 0.064). For example, *temple* and *temples* both become *templ*. It makes no difference to TF-IDF (0.436 vs 0.445).
- **Stop-word removal** changes almost nothing. In TF-IDF, idf already gives very frequent words a weight near zero. BM25 P@5 is identical either way (0.618).
- **k1 barely matters** in 1.2–2.0 (P@5 moves by at most 0.03). Most chunks are short and most term frequencies are 1 or 2, so tf saturation rarely comes into play.
- **b = 1 is the worst setting.** Full length normalisation over-rewards the many 5–15-token chunks, such as one-line "Go next" entries. b = 0 and b = 0.75 are close. We keep the default (k1 = 1.5, b = 0.75), which is tied for the best P@5.

### 6.3 Summaries (RQ3)

**Reference-free checks, all 22 queries:**

| Retriever | Summarizer | P@5 of input | rel_cite | g1 | g2 |
|---|---|---|---|---|---|
| BM25 | lead | 0.618 | 0.632 | 0.878 | 0.680 |
| BM25 | extractive | 0.618 | **0.711** | **0.915** | **0.749** |
| TF-IDF | lead | 0.436 | 0.445 | 0.835 | 0.545 |
| TF-IDF | extractive | 0.436 | 0.522 | 0.872 | 0.636 |
| Boolean OR | lead | 0.027 | 0.027 | 0.594 | 0.149 |
| Boolean OR | extractive | 0.027 | 0.045 | 0.640 | 0.192 |
| BM25 | RAG | **[TODO]** | | | |

**ROUGE F1 against references, 10 queries:**

| Retriever | Summarizer | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| BM25 | lead | 0.333 | 0.092 | 0.180 |
| BM25 | extractive | **0.410** | **0.125** | **0.218** |
| TF-IDF | lead | 0.326 | 0.071 | 0.169 |
| TF-IDF | extractive | 0.397 | 0.104 | 0.206 |
| Boolean OR | lead | 0.211 | 0.015 | 0.121 |
| Boolean OR | extractive | 0.239 | 0.023 | 0.131 |
| BM25 | RAG | **[TODO]** | | |

- **A weaker retriever gives a worse summary.** With either baseline, BM25 beats Boolean on grounding (g1) in all 22 queries (p < 0.001) and on ROUGE-1 in all 10 queries with a reference (p = 0.002). Against TF-IDF, BM25 summaries cite relevant chunks more often (extractive: rel_cite 0.711 vs 0.522, p = 0.002). Across every query and retriever, the P@5 of the input correlates with the summary's grounding (Spearman ρ = 0.84 for extractive, 0.86 for lead). The ROUGE gap between BM25 and TF-IDF is small (0.410 vs 0.397, not significant). TF-IDF still usually puts one or two relevant chunks in the top 5, and the summarizer can build on those.
- **Query-focused selection beats taking the first sentences.** With BM25, extractive beats lead on ROUGE-1 (0.410 vs 0.333, 8 wins and 2 losses, p = 0.010). It also cites relevant chunks more often (0.711 vs 0.632), because it can skip an off-topic chunk. That second gap is not significant (p = 0.096).
- **Both baselines have citation support 1.0 by construction**, because they copy sentences word for word. They can't invent facts; they can only choose unhelpful sentences. The support check only becomes informative for RAG.
- **RAG vs extractive: [TODO]** after the RAG run. Expected comparison: rel_cite, g1, support/flagged and ROUGE for BM25 + RAG against BM25 + extractive, plus BM25 + RAG against Boolean + RAG for the "weaker retriever" question.
- **Human check: [TODO]** (the scores of the three blinded systems).

## 7. Failure analysis

1. **Vocabulary mismatch: *automobile transport between cities*** has P@5 = 0 with every method. The relevant chunks say *car* (df = 39), *taxi* (df = 81), *minivan* or *shared taxi*. The stemmed term *automobil* appears in no chunk, so it contributes nothing, and the ranking depends only on *transport* and *citi*. The top results are general "Get in" chunks, including one about helicopters. The summarizers then faithfully summarize the wrong material: every sentence is supported by its source, yet the summary doesn't answer the question. Citation support can't catch this; `rel_cite` and the human "answers the query" score can. Neither TF-IDF nor BM25 can fix vocabulary mismatch; it would take query expansion (e.g. a synonym list or pseudo-relevance feedback) or dense retrieval.
2. **Short-chunk bias in cosine similarity: *how much does a hotel cost in Siem Reap*.** TF-IDF ranks *"Battambang – Go next. Siem Reap (for Angkor)"* first (P@5 = 0). BM25 does better (P@5 = 0.2): it ranks a "Siem Reap – Sleep – Mid-range" chunk first, but the rest of its top 5 is about transport and restaurants. The words *hotel* and *cost* are weak, because the corpus lists hotels by name and price without those words.
3. **Page names everywhere: *temples to see at Koh Ker*** (P@5 = 0.2 for both). Every chunk of the Koh Ker page starts with "Koh Ker –" and mentions the site, so *koh* and *ker* match the whole page equally. The "Get in" and "Sleep" chunks outrank the "See" chunks that actually describe the temples. The same thing happens with *Phnom Penh*, *Siem Reap* and *Cambodia*, which appear in hundreds of chunks and push the real subject down, e.g. *ATM and exchanging money in Cambodia*, *taxi from Phnom Penh to Kampot*.
4. **Partial mismatch: *motorbike rental*.** The corpus mostly says *moto*, *motorbike hire* or *scooter*, and Porter stemming doesn't link *rental* with *rent* or *hire*. Both rankers still do reasonably (P@5 0.6–0.8), because *motorbike* on its own is distinctive.
5. **Outdated facts.** Many prices carry dates from 2015–2026, and some services have stopped (e.g. the Phnom Penh–Siem Reap ferry). The summaries repeat whatever the passages say. The RAG prompt asks for conflicting values to be reported with both citations, and the number check flags any figure that is not in the cited chunk.

## 8. Limitations

- One source (Wikivoyage) and 30 pages instead of the planned 100–200, from several sources.
- 22 queries is enough to show the BM25 vs TF-IDF gap clearly, but too few to separate small effects (preprocessing, k1).
- The labels are binary and come from one LLM review plus one human check of the disagreements, not from several independent judges.
- The reference summaries were drafted with an LLM from the relevant chunks and then reviewed by the team. **[TODO: confirm once reviewed]** ROUGE also measures word overlap, not correctness; that is why the plan includes a human check.
- The citation-support check is lexical. A correct paraphrase ("six hours" for "6 hrs") can be flagged, and a wrong sentence that reuses the source's words can pass.

## 9. Conclusion

With retrieval code written from scratch, BM25 clearly beats TF-IDF on our collection (P@5 0.618 vs 0.436, p = 0.001), mainly because its length normalisation stops very short chunks from winning. The preprocessing switches and BM25 parameters change the results much less, and none of their effects is significant with 22 queries. Retrieval quality carries straight into the summaries: the better the input chunks, the more grounded and relevant the summary, and Boolean retrieval makes both baselines almost useless. Query-focused extractive selection beats taking the first sentences. **[TODO: one or two sentences on RAG vs extractive and the human check.]** The clearest remaining weakness is vocabulary mismatch, which keyword ranking cannot fix.

## 10. Team contributions

| Member | Role | Work |
|---|---|---|
| Sokha Praseth | Data | Scraper and cleaning, chunking, 22 queries, relevance labels and their review |
| Hak Kimly | Indexing | Tokenizer, stop words, Porter stemmer, inverted index, Boolean retrieval |
| Soeum Reaseychanbopich | Ranking | TF-IDF, BM25, evaluation metrics, parameter sweeps, ranking failure analysis |
| Chhorn Norakjed | Summarization | Lead and extractive (MMR) baselines, RAG prompt and Gemini client, reference-free checks, human-check sheet |
| Phon Sokleaphea | Evaluation & integration | `evaluation/` (re-run of all experiments, significance tests, ROUGE-L and reference summaries, results page), Streamlit app, project README, this report |

## Appendix: reproducing the results

```bash
pip install -r requirements.txt
python -m evaluation.run_all          # all experiments -> evaluation/RESULTS.md
streamlit run app.py                  # demo
```
