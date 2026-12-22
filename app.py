"""Streamlit demo: search the Cambodia travel collection and summarize the top chunks.

    streamlit run app.py

Tabs
  Search & summarize   one retriever + one summarizer, the summary with [n] citations, and every
                       retrieved chunk underneath so each claim can be checked (proposal risk plan)
  Compare retrievers   Boolean OR, TF-IDF and BM25 side by side on the same query
  Experiment results   evaluation/RESULTS.md (re-generate with: python -m evaluation.run_all)

For the 22 test queries, chunks judged relevant in data/qrels.json are labelled "relevant" and P@k is shown.
"""
import html
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)                      # the modules use paths relative to the project root
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st

from ranking.search import search, rank, get_index, load_corpus
from summarization.pipeline import summarize_chunks
from evaluation.summary_eval import has_rag_key

METHOD_LABELS = {"bm25": "BM25", "tfidf": "TF-IDF (cosine)", "boolean": "Boolean OR"}
SUMMARIZER_LABELS = {"extractive": "Extractive (query-focused, MMR)",
                     "lead": "Lead (first sentence of each chunk)",
                     "rag": "RAG (Gemini, cites sources)"}
WORD = re.compile(r"[A-Za-z0-9]+")

st.set_page_config(page_title="Cambodia Travel Search", layout="wide")


@st.cache_data
def load_qrels():
    with open("data/qrels.json", encoding="utf-8") as f:
        return {q: set(v) for q, v in json.load(f).items()}


@st.cache_data(show_spinner=False)
def run_search(query, method, k, stop, stem, k1, b):
    return search(query, method, k, remove_stopwords=stop, use_stemming=stem, k1=k1, b=b)


@st.cache_data(show_spinner=False)
def boolean_match_count(query, stop, stem):
    return len(rank(query, "boolean", 0, remove_stopwords=stop, use_stemming=stem))


@st.cache_data(show_spinner=False)
def run_summary(query, chunks_json, summarizer):
    chunks = json.loads(chunks_json)
    return summarize_chunks(query, chunks, summarizer)


def highlight(text, query, stop, stem):
    """HTML-escape the chunk text and bold the words that match a query term after preprocessing."""
    idx = get_index(stop, stem)
    qterms = set(idx.analyze(query))
    out, last = [], 0
    for m in WORD.finditer(text):
        out.append(html.escape(text[last:m.start()]))
        w = m.group(0)
        terms = idx.analyze(w)
        out.append(f"<mark>{html.escape(w)}</mark>" if terms and terms[0] in qterms
                   else html.escape(w))
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def precision_line(chunks, rel, k):
    if rel is None:
        return None
    hits = sum(c["id"] in rel for c in chunks)
    return f"P@{k} = {hits}/{k} = {hits / k:.2f}  ·  recall@{k} = {hits}/{len(rel)} = {hits / len(rel):.2f}"


def show_summary(query, chunks, summarizer):
    if not chunks:
        st.warning("No chunk matches this query.")
        return
    try:
        with st.spinner("Summarizing ..."):
            out = run_summary(query, json.dumps(chunks), summarizer)
    except Exception as e:                       # RAG without a key, network, quota ...
        st.error(f"The {SUMMARIZER_LABELS[summarizer]} summarizer failed: {e}")
        return
    st.markdown(f"<div class='summary'>{html.escape(out['summary'])}</div>",
                unsafe_allow_html=True)
    if out.get("sources"):
        st.caption("Sources: " + "  ·  ".join(
            f"[{s['n']}] [{s['title']} – {s['section']}]({s['url']})" for s in out["sources"]))
    if summarizer == "rag" and out.get("model"):
        st.caption(f"Model: {out['model']}{' (cached)' if out.get('cached') else ''}")


def show_chunks(query, chunks, rel, stop, stem, compact=False):
    for c in chunks:
        mark = "relevant · " if rel is not None and c["id"] in rel else ""
        score = "" if c["score"] == 1.0 and compact else f" · score {c['score']}"
        label = f"{mark}[{c['rank']}] {c['title']} – {c['section']}{score}"
        with st.expander(label, expanded=False):
            st.markdown(f"<div class='chunk'>{highlight(c['text'], query, stop, stem)}</div>",
                        unsafe_allow_html=True)
            st.caption(f"`{c['id']}` · [{c['url']}]({c['url']})")


st.markdown("""
<style>
.summary {font-size: 1.08rem; line-height: 1.6; padding: .9rem 1.1rem; border-radius: .5rem;
          border-left: 4px solid #2e7d6b; background: rgba(46,125,107,.08);}
.chunk {line-height: 1.55;}
mark {background: rgba(255, 196, 0, .35); padding: 0 .1rem; border-radius: .15rem; color: inherit;}
</style>""", unsafe_allow_html=True)

qrels = load_qrels()
rag_ready = has_rag_key()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    method = st.radio("Retrieval method", list(METHOD_LABELS), format_func=METHOD_LABELS.get)
    k = st.slider("Chunks passed to the summarizer (k)", 1, 10, 5)
    summ_options = list(SUMMARIZER_LABELS)
    summarizer = st.radio("Summarizer", summ_options, format_func=SUMMARIZER_LABELS.get)
    if summarizer == "rag" and not rag_ready:
        st.warning("No GEMINI_API_KEY found in `.env`, so only cached RAG summaries will work. "
                   "See summarization/README.md.")
    st.subheader("Preprocessing")
    stop = st.checkbox("Remove stop words", True)
    stem = st.checkbox("Porter stemming", True)
    k1, b = 1.5, 0.75                    # BM25 defaults, also used by the Compare tab
    if method == "bm25":
        st.subheader("BM25 parameters")
        k1 = st.slider("k1 (term-frequency saturation)", 1.2, 2.0, k1, 0.1)
        b = st.select_slider("b (length normalisation)", [0.0, 0.25, 0.5, 0.75, 1.0], b)
    st.caption(f"Collection: {len(load_corpus())} Wikivoyage chunks · {len(qrels)} labelled test "
               "queries")

# ---------------------------------------------------------------- query box
st.title("Cambodia travel: search and summarize")
st.write("Type a travel question. The engine retrieves the best-matching passages and writes a "
         "short summary that cites them, so you can check every claim against its source.")

c1, c2 = st.columns([3, 2])
with c2:
    example = st.selectbox("…or pick one of the labelled test queries",
                           ["(none)"] + list(qrels), index=0)
with c1:
    default = "" if example == "(none)" else example
    query = st.text_input("Query", value=default or "how to get from Phnom Penh to Siem Reap by bus",
                          key=f"q_{example}")
query = query.strip()
rel = qrels.get(query)
if rel is not None:
    st.caption(f"This is a labelled test query: {len(rel)} chunks are judged relevant and labelled \"relevant\" below.")

tab1, tab2, tab3 = st.tabs(["Search & summarize", "Compare retrievers", "Experiment results"])

# ---------------------------------------------------------------- tab 1
with tab1:
    if not query:
        st.info("Enter a query to start.")
    else:
        chunks = run_search(query, method, k, stop, stem, k1, b)
        st.subheader("Summary")
        show_summary(query, chunks, summarizer)
        st.subheader(f"Retrieved chunks ({METHOD_LABELS[method]}, top {k})")
        if method == "boolean":
            st.caption(f"Boolean OR matched {boolean_match_count(query, stop, stem)} chunks. It "
                       "returns an unordered set, so these are just the first k by chunk id. "
                       "That is why it is a poor input for a summarizer.")
        line = precision_line(chunks, rel, k)
        if line:
            st.caption(line)
        analysed = get_index(stop, stem).analyze(query)
        st.caption("Query terms after preprocessing: " + (" ".join(f"`{t}`" for t in analysed)
                                                          or "(none)"))
        show_chunks(query, chunks, rel, stop, stem)

# ---------------------------------------------------------------- tab 2
with tab2:
    if not query:
        st.info("Enter a query to start.")
    else:
        also_sum = st.checkbox(f"Also summarize each retriever's chunks with "
                               f"{SUMMARIZER_LABELS[summarizer]}", value=summarizer != "rag")
        cols = st.columns(3)
        for col, m in zip(cols, METHOD_LABELS):
            with col:
                st.markdown(f"### {METHOD_LABELS[m]}")
                ch = run_search(query, m, k, stop, stem, k1, b)
                line = precision_line(ch, rel, k)
                if line:
                    st.metric(f"P@{k}", f"{sum(c['id'] in rel for c in ch) / k:.2f}")
                if m == "boolean":
                    st.caption(f"{boolean_match_count(query, stop, stem)} matches, unordered")
                if also_sum:
                    show_summary(query, ch, summarizer)
                show_chunks(query, ch, rel, stop, stem, compact=True)

# ---------------------------------------------------------------- tab 3
with tab3:
    path = "evaluation/RESULTS.md"
    if os.path.exists(path):
        st.markdown(open(path, encoding="utf-8").read())
    else:
        st.info("No results yet. Run `python -m evaluation.run_all` from the project root.")
