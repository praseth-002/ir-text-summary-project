"""RAG summarizer: retrieved chunks + query -> Gemini -> short summary with [n] citations.

Model: gemini-3.8-flash on the Google AI Studio free tier.
Needs:  pip install -U google-genai   and GEMINI_API_KEY in .env (see summarization/README.md).

The prompt follows the proposal's risk plan for unreliable summaries:
  * the model may use only the numbered passages (no outside knowledge),
  * every sentence must cite the passage(s) it comes from,
  * when the passages do not cover the query, it must say so instead of filling the gap.

Responses are cached in data/summaries/rag_cache.json, keyed by a hash of (model, system prompt,
user prompt). Re-running the experiments costs nothing unless the prompt or the retrieved chunks
change, and the numbers in the report can be reproduced exactly. This matters on the free tier:
if a run stops at the daily request limit, running it again the next day continues where it
stopped.
"""
import hashlib
import json
import os
import time
from .text import parse_cited_sentences

MODEL = "gemini-3.8-flash"              # stable, free tier (aistudio.google.com/docs/models)
RETRIES = 6                             # free-tier rate limit (HTTP 429): wait and retry
CACHE = "data/summaries/rag_cache.json"
NO_ANSWER = "The retrieved passages do not answer this query."
GAP_PREFIX = "The passages do not cover"

SYSTEM = f"""You write short, query-focused summaries for travellers in Cambodia. Your only source is a set of numbered passages that a search engine retrieved for the query; the summary is used to test that search engine, so anything not in the passages must stay out of the summary, even if you know it to be true.

Rules:
- Use only facts stated in the passages.
- End every sentence with the number of each passage that supports it, in square brackets, e.g. [2] or [1][3].
- Write 3 to 5 sentences and at most 120 words, as one plain paragraph: no title, list, preamble or closing remark.
- Prefer concrete details a traveller can act on: routes, prices, durations, times, place names.
- If the passages answer the query only in part, summarize what they say, then add one last sentence that starts with "{GAP_PREFIX}" and names what is missing. That sentence needs no citation.
- If no passage is relevant to the query, reply with exactly: "{NO_ANSWER}"
- Passages can disagree (prices and timetables change). Report both values with their citations rather than choosing one."""


def build_prompt(query, chunks):
    """Passages first, query last (long material before the question)."""
    parts = ["<passages>"]
    for n, ch in enumerate(chunks, 1):
        src = f"{ch['title']} – {ch['section']}"
        parts.append(f'<passage id="{n}" source="{src}">\n{ch["text"]}\n</passage>')
    parts.append("</passages>\n")
    parts.append(f"Query: {query}\n\nWrite the summary for this query.")
    return "\n".join(parts)


def _key(model, prompt):
    return hashlib.sha1("\n\x00".join([model, SYSTEM, prompt]).encode("utf-8")).hexdigest()


def _load_cache(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_dotenv(path=".env"):
    """Read KEY=VALUE lines from the project's .env file into os.environ."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v


def make_client():
    """Gemini client from GEMINI_API_KEY (shell or .env). Raises RuntimeError with a hint."""
    load_dotenv()
    try:
        from google import genai
    except ImportError as e:
        raise RuntimeError("The RAG summarizer needs: pip install -U google-genai") from e
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in .env (create a key at "
                           "https://aistudio.google.com/apikey; see summarization/README.md)")
    if key.startswith("paste-"):
        raise RuntimeError("GEMINI_API_KEY in .env is still the placeholder from .env.example: "
                           "replace it with your own key")
    return genai.Client()


def call_gemini(client, prompt, model=MODEL, retries=RETRIES):
    """One Gemini Interactions API call, retrying on the free tier's rate limit (HTTP 429).

    Returns (summary text, usage dict, model that answered).
    """
    from google.genai import errors
    for attempt in range(retries + 1):
        try:
            it = client.interactions.create(model=model, system_instruction=SYSTEM, input=prompt)
            break
        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == retries:
                raise
            wait = min(10 * 2 ** attempt, 120)
            print(f"\n  [gemini {e.code}] waiting {wait}s before retrying ...", flush=True)
            time.sleep(wait)
    text = (it.output_text or "").strip()
    if not text:
        raise RuntimeError(f"Gemini returned no text (status: {getattr(it, 'status', None)})")
    usage = getattr(it, "usage", None)
    usage = usage.model_dump(exclude_none=True) if hasattr(usage, "model_dump") else {}
    return text, usage, getattr(it, "model", None) or model


def rag_summary(query, chunks, client=None, model=MODEL, cache_path=CACHE, refresh=False):
    """Summarize `chunks` for `query`. Same return shape as the extractive summarizers, plus usage."""
    if not chunks:
        return {"summary": NO_ANSWER, "sentences": [{"text": NO_ANSWER, "cites": []}],
                "summarizer": "rag", "cached": True}
    prompt = build_prompt(query, chunks)
    key = _key(model, prompt)
    cache = _load_cache(cache_path) if cache_path else {}
    hit = cache.get(key)
    if hit is None or refresh:
        text, usage, served_by = call_gemini(client or make_client(), prompt, model)
        hit = {"query": query, "chunk_ids": [c.get("id") for c in chunks], "model": served_by,
               "summary": text, "usage": usage}
        if cache_path:
            cache = _load_cache(cache_path)          # re-read: another run may have written to it
            cache[key] = hit
            _save_cache(cache, cache_path)
        cached = False
    else:
        cached = True
    return {"summary": hit["summary"], "sentences": parse_cited_sentences(hit["summary"]),
            "summarizer": "rag", "model": hit["model"], "usage": hit["usage"], "cached": cached}
