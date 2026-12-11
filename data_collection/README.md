# Data: corpus, chunking and relevance labels

Owner: Sokha Praseth (Data role)

This folder builds the collection everything else searches (`data/corpus.json`) and the relevance labels the evaluation uses (`data/qrels.json`). Run everything from the project root.

| File | What it does |
|---|---|
| `scrape.py` | Downloads the 30 Wikivoyage pages, cleans them and splits them into chunks → `data/corpus.json` |
| `links.py` | Lists pages linked from a downloaded page, to choose more pages to scrape |
| `label_sheet.py` | Builds the relevance-labelling sheet and turns the filled-in sheet into `data/qrels.json` |

```bash
pip install -r requirements.txt
python -m data_collection.scrape               # rebuild data/corpus.json
python -m data_collection.links                # candidate pages linked from the Cambodia page
python -m data_collection.label_sheet build    # write data/label_sheet.csv
python -m data_collection.label_sheet apply    # check the sheet, write data/qrels.json
```

## Corpus

| | |
|---|---|
| Source | English Wikivoyage, 30 pages (cities, provinces, islands, sights, plus the Cambodia, Cambodian cuisine and Bangkok-to-Ho-Chi-Minh-City-overland pages) |
| Chunks | 789 |
| Chunk length | mean 137 words, median 151 (range 8–510) |
| Total | about 108,000 words |

Each chunk is stored as:

```json
"siem_reap_01": {"url": "...", "title": "Siem Reap", "section": "Overview",
                 "text": "Siem Reap – Overview. The town of Siem Reap ..."}
```

### How `scrape.py` works

1. **Download.** Each page is fetched once with a User-Agent that identifies the project (Wikimedia asks for this), with a 3-second pause after every request. The HTML is cached in `data/raw_pages/` (not in git), so a re-run makes no requests for pages already downloaded. With the cache in place, a re-run gives exactly the same `corpus.json`.
2. **Parse.** The script takes the article body only, and drops tables, navigation boxes, edit links, images and footnote marks. It reads headings (`h2`, `h3`), paragraphs and list items, and labels every line with its section, e.g. `Get in – By bus`.
3. **Clean.** The script strips citation marks, "updated" stamps, phone numbers and e-mail addresses. It drops fragments under 4 words, which are mostly menu items. List items that appear twice, once inside their parent item and once on their own, are kept only once.
4. **Chunk.** Each section is chunked separately, so a chunk never mixes topics. Whole lines are packed until a chunk reaches about 150 words, and a line is never cut in the middle. A leftover piece under 40 words is attached to the previous chunk. Every chunk starts with `Page – Section.`, so it names its own topic. A short chunk such as "Battambang – Go next. Siem Reap" is therefore still findable.

To add pages, put the URL in the `urls` list in `scrape.py` and run it again. After that, the other roles must rerun indexing, ranking and evaluation, because chunk IDs and statistics change.

## Relevance labels (`data/qrels.json`)

`qrels.json` maps each of the 22 test queries to the list of relevant chunk IDs. It currently has 231 relevant pairs.

The labels were made in three steps:

1. **Rules.** `ranking/make_qrels.py` labelled chunks with regex rules written from each query's information need. These labels are kept in `data/qrels_rules.json`.
2. **Pooling and review.** `label_sheet.py build` collects every chunk that any experiment ranks in its top 10: BM25 and TF-IDF, each with all four stop-word and stemming settings. It adds every chunk the rules marked relevant. Each pair was then judged by an LLM (Claude). Relevant chunks that no ranker found were added by keyword search; these are marked `pooled_by = manual`. The sheet has 545 judged pairs in total.
3. **Human check.** The 115 pairs where the review disagreed with the rules are marked `CHECK` in `data/label_sheet.csv`, and the Data owner checked each one. The rules agree with the final labels on 79% of the pairs.

A chunk counts as relevant (1) if any part of it helps answer the query, even if most of it is about something else. A chunk that only names the topic in passing counts as 0. Chunks outside the pool count as not relevant.

To change a label, edit `relevant` in `data/label_sheet.csv` and run `label_sheet apply`. **Do not run `ranking/make_qrels.py` again:** it overwrites `qrels.json` with the rule-based labels.

## Limitations

- **One source.** We planned several kinds of sources, but used Wikivoyage only because of time. Its pages are well structured and cover all four topics of the proposal: transport, attractions, costs and accommodation, and tips.
- **Fewer pages.** The corpus has 30 pages instead of the planned 100–200. Each page is long, so the corpus still has 789 searchable passages.
- **Dated prices.** Many prices carry dates between 2015 and 2026, and some services (e.g. the Phnom Penh–Siem Reap ferry) have stopped. Summaries can repeat outdated facts. Wikivoyage itself has the same problem.
- **Labels.** The labels are binary and come from one reviewer plus one human check. They are not judged independently by several people.
