"""Run from project root:  python -m summarization.test_summarization   (no API calls)"""
import os
import tempfile
from types import SimpleNamespace
from indexing.inverted_index import InvertedIndex
from .text import split_header, split_sentences, parse_cited_sentences, format_cited
from .rouge import rouge_n, rouge_tokens
from .extractive import extractive_summary, lead_summary
from .checks import citation_support, relevant_citations, grounding
from .rag import build_prompt, rag_summary, NO_ANSWER
from . import rag

# ---------------------------------------------------------------- text
assert split_header("Siem Reap – Get in. By bus is easy.") == ("Siem Reap – Get in", "By bus is easy.")
assert split_header("No header here. Second.") == ("", "No header here. Second.")
s = split_sentences("Walk down St. Mary road to the pier. The ferry costs US$10 each way. "
                    "Morn , . 08:00 . Buses leave at 7 every morning.")
assert s == ["Walk down St. Mary road to the pier.", "The ferry costs US$10 each way.",
             "Buses leave at 7 every morning."], s

p = parse_cited_sentences("Buses take 6 hours [1]. Boats are slower [2][3]. Prices vary [1, 3]. "
                          "The passages do not cover trains.")
assert [x["cites"] for x in p] == [[1], [2, 3], [1, 3], []], p
assert p[0]["text"] == "Buses take 6 hours." and p[3]["text"] == "The passages do not cover trains."
assert format_cited([{"text": "A b c.", "cites": [1, 2]}]) == "A b c. [1][2]"
assert [x["cites"] for x in parse_cited_sentences(format_cited(p))] == [[1], [2, 3], [1, 3], []]

# ---------------------------------------------------------------- ROUGE (hand-computed)
a, b = "the cat sat on the mat".split(), "the cat lay on the mat".split()
r1 = rouge_n(a, b, 1)                       # overlap: the x2, cat, on, mat = 5 of 6
assert abs(r1["p"] - 5 / 6) < 1e-12 and abs(r1["r"] - 5 / 6) < 1e-12
r2 = rouge_n(a, b, 2)                       # bigrams: "the cat", "on the", "the mat" = 3 of 5
assert abs(r2["p"] - 3 / 5) < 1e-12
assert rouge_n([], b, 1)["f"] == 0.0
assert rouge_tokens("Temples, temple!") == ["templ", "templ"]          # stemmed

# ---------------------------------------------------------------- extractive
corpus = {
    "d1": "Phnom Penh – Get in. Buses to Siem Reap leave every hour from the central market. "
          "The bus ride takes about six hours. Tickets cost around US$10.",
    "d2": "Siem Reap – Get in. Boats run to Battambang in the wet season. "
          "The boat trip is scenic but slow and often crowded.",
    "d3": "Kampot – Sleep. Many budget guesthouses line the river in Kampot town.",
}
chunks = [{"id": k, "title": t.split(" – ")[0], "section": "x", "url": "u", "text": t}
          for k, t in corpus.items()]
idx = InvertedIndex.from_corpus({c["id"]: c for c in chunks})
ex = extractive_summary("bus from Phnom Penh to Siem Reap", chunks, idx, max_words=25)
assert ex["sentences"][0]["cites"] == [1], ex            # the bus sentence comes from chunk 1
assert "bus" in ex["sentences"][0]["text"].lower()
assert sum(len(x["text"].split()) for x in ex["sentences"]) <= 25
assert all(len(x["cites"]) == 1 for x in ex["sentences"])
ld = lead_summary("anything", chunks, idx, max_words=100)
assert [x["cites"][0] for x in ld["sentences"]] == [1, 2, 3]
assert ld["sentences"][0]["text"].startswith("Buses to Siem Reap")   # header stripped

# ---------------------------------------------------------------- checks
sents = parse_cited_sentences("Buses to Siem Reap leave every hour [1]. "
                              "Tickets cost US$25 [1]. Trains are fast [9]. Boats are slow.")
c = citation_support(sents, chunks, idx)
rows = c["sentences"]
assert rows[0]["flag"] is False and rows[0]["support"] == 1.0
assert rows[1]["flag"] is True and rows[1]["missing_numbers"] == ["25"]   # $25 not in chunk 1
assert rows[2]["bad_cites"] == [9] and rows[2]["flag"]
assert rows[3]["flag"] and c["uncited_rate"] == 0.25
gap = citation_support(parse_cited_sentences("Boats run [2]. The passages do not cover prices."),
                       chunks, idx)
assert gap["n_claims"] == 1 and gap["has_gap_note"] and gap["flagged_rate"] == 0.0
assert relevant_citations(sents, chunks, {"d1"}) == 1.0            # only [1] is a valid citation
assert relevant_citations(parse_cited_sentences("x y z w [1][2]."), chunks, {"d1"}) == 0.5
assert relevant_citations([{"text": "a", "cites": []}], chunks, {"d1"}) is None
g = grounding("Boats run to Battambang [2].", [corpus["d2"]])
assert g["g1"] == 1.0                                              # citation marker ignored

# ---------------------------------------------------------------- RAG (fake client, no network)
prompt = build_prompt("bus to Siem Reap", chunks)
assert prompt.index("<passage id=\"1\"") < prompt.index("Query: bus to Siem Reap")
assert 'source="Phnom Penh – x"' in prompt and "</passages>" in prompt


from google.genai import errors as gerrors


class FakeInteractions:
    """Fake Gemini Interactions client; `fail_first` 429s are raised before it answers."""
    def __init__(self, fail_first=0, text="Buses leave hourly [1]. Boats run [2]."):
        self.calls, self.fail_first, self.text = [], fail_first, text

    def create(self, **kw):
        self.calls.append(kw)
        if len(self.calls) <= self.fail_first:
            raise gerrors.ClientError(429, {"error": {"code": 429, "message": "quota",
                                                      "status": "RESOURCE_EXHAUSTED"}})
        return SimpleNamespace(output_text=self.text, model=kw["model"], status="completed",
                               usage=None)


rag.time.sleep = lambda s: None                                   # do not really wait in tests
fi = FakeInteractions()
client = SimpleNamespace(interactions=fi)
with tempfile.TemporaryDirectory() as tmp:
    cache = os.path.join(tmp, "cache.json")
    out = rag_summary("bus to Siem Reap", chunks, client=client, cache_path=cache)
    assert out["summary"] == "Buses leave hourly [1]. Boats run [2]." and not out["cached"]
    assert [x["cites"] for x in out["sentences"]] == [[1], [2]]
    call = fi.calls[0]
    assert call["model"] == rag.MODEL and call["system_instruction"] == rag.SYSTEM
    assert call["input"] == build_prompt("bus to Siem Reap", chunks)
    again = rag_summary("bus to Siem Reap", chunks, client=client, cache_path=cache)
    assert again["cached"] and len(fi.calls) == 1                  # served from the cache
    rag_summary("bus to Siem Reap", chunks[:2], client=client, cache_path=cache)
    assert len(fi.calls) == 2                                      # different chunks -> new call

# rate limit: two 429s, then an answer
fi = FakeInteractions(fail_first=2)
gout = rag_summary("ferry", chunks, client=SimpleNamespace(interactions=fi), cache_path=None)
assert len(fi.calls) == 3 and gout["sentences"][0]["cites"] == [1]
# still rate-limited after every retry -> the error is raised
fi = FakeInteractions(fail_first=99)
try:
    rag_summary("ferry", chunks, client=SimpleNamespace(interactions=fi), cache_path=None)
    raise AssertionError("429 after all retries should raise")
except gerrors.ClientError:
    assert len(fi.calls) == rag.RETRIES + 1
# empty answer -> error, not an empty summary
try:
    rag_summary("q", chunks, client=SimpleNamespace(interactions=FakeInteractions(text="")),
                cache_path=None)
    raise AssertionError("empty output should raise")
except RuntimeError:
    pass
assert rag_summary("q", [], client=None)["summary"] == NO_ANSWER     # nothing retrieved, no call

with tempfile.TemporaryDirectory() as tmp:                        # .env loader
    p = os.path.join(tmp, ".env")
    with open(p, "w", encoding="utf-8") as f:
        f.write('# comment\nTEST_RAG_KEY_A="abc=1"\nexport TEST_RAG_KEY_B=xyz\nTEST_RAG_KEY_C=\n')
    os.environ["TEST_RAG_KEY_B"] = "from-shell"
    rag.load_dotenv(p)
    assert os.environ["TEST_RAG_KEY_A"] == "abc=1"
    assert os.environ["TEST_RAG_KEY_B"] == "from-shell"            # the shell wins over .env
    assert "TEST_RAG_KEY_C" not in os.environ                      # empty values are skipped

# ---------------------------------------------------------------- human-check sheet
import csv
import io
import contextlib
from ranking.search import load_corpus
from . import run_eval

real = load_corpus()
ids = list(real)[:5]
fake_rows = [{"query": f"q{i}", "method": m, "summarizer": s, "summary": f"S {i} {m} {s} [1].",
              "chunk_ids": ids if m == "bm25" else ids[:3]}
             for i in range(3) for (m, s) in run_eval.HUMAN_SYSTEMS]
with tempfile.TemporaryDirectory() as tmp:
    sheet, key = os.path.join(tmp, "sheet.csv"), os.path.join(tmp, "key.json")
    with contextlib.redirect_stdout(io.StringIO()):
        run_eval.write_human_sheet(fake_rows, n_queries=3, path=sheet, key_path=key)
    rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    assert len(rows) == 9                                          # 3 queries x 3 systems
    head = list(rows[0])
    assert head[:3] == ["item", "query", "summary"] and head[3:7] == run_eval.SCORE_COLS
    assert head[-5:] == [f"passage_{n}" for n in range(1, 6)]
    assert all("bm25" not in r["item"] for r in rows)              # blinded: no system names
    bm = next(r for r in rows if " bm25 " in r["summary"])
    assert real[ids[0]]["text"] in bm["passage_1"] and real[ids[0]]["url"] in bm["passage_1"]
    assert bm["passage_1"].startswith("[1] ")
    bo = next(r for r in rows if " boolean " in r["summary"])
    assert bo["passage_3"] and bo["passage_4"] == "" and bo["passage_5"] == ""   # 3 chunks only
    assert not run_eval.sheet_has_scores(sheet)

    # two graders: A gives 4 to everything, B gives 2 -> average 3 for every system
    for name, score in (("a.csv", "4"), ("b.csv", "2")):
        with open(os.path.join(tmp, name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=head)
            w.writeheader()
            for r in rows:
                w.writerow({**r, **{c: score for c in run_eval.SCORE_COLS}})
    assert run_eval.sheet_has_scores(os.path.join(tmp, "a.csv"))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_eval.score_human_sheet([os.path.join(tmp, "a.csv"), os.path.join(tmp, "b.csv")], key)
    lines = [l for l in buf.getvalue().splitlines() if l.startswith("| bm25 + rag")]
    assert lines == ["| bm25 + rag | 6 | 3.00 | 3.00 | 3.00 | 3.00 |"], buf.getvalue()

print("all summarization tests passed")
