"""Sentence handling shared by the summarizers and the checks.

Chunk text in data/corpus.json starts with a header "Page – Section. " (see data_collection/scrape.py),
so split_header() removes it before sentences are picked out of the body.
"""
import re

# Words that end with "." but do not end a sentence (lower-case, without the dot).
_ABBREV = {"st", "rd", "mr", "mrs", "ms", "dr", "no", "nos", "approx", "etc", "eg", "ie",
           "e.g", "i.e", "vs", "km", "hr", "hrs", "min", "mins", "tel", "ca", "jan", "feb",
           "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "mt", "ave"}

_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_CITE_SPLIT_RE = re.compile(r"(?<=[.!?\]])\s+(?=[\"'(]?[A-Z0-9])")   # also after "... [2]"
_WORD_RE = re.compile(r"[A-Za-z]+")


def split_header(text):
    """'Siem Reap – Get in. By bus ...' -> ('Siem Reap – Get in', 'By bus ...')."""
    head, sep, body = text.partition(". ")
    if sep and "–" in head and len(head) < 150:
        return head, body
    return "", text


def _ends_with_abbrev(piece):
    last = piece.rstrip(".").rsplit(None, 1)[-1].lower() if piece.strip(". ") else ""
    return last in _ABBREV or (len(last) == 1 and last.isalpha())     # "St." "e.g." "A."


def split_sentences(text, min_words=4, splitter=_SPLIT_RE):
    """Split on . ! ? followed by a capital letter or digit, re-joining abbreviations.

    Pieces with fewer than `min_words` alphabetic words (listing fragments such as ", . 08:00")
    are dropped.
    """
    out = []
    for piece in splitter.split(text.strip()):
        piece = piece.strip()
        if not piece:
            continue
        if out and _ends_with_abbrev(out[-1]):
            out[-1] = out[-1] + " " + piece
        else:
            out.append(piece)
    out = [re.sub(r"\s+([,.;:!?])", r"\1", s) for s in out]        # "Morn , ." -> "Morn,."
    return [s for s in out if len(_WORD_RE.findall(s)) >= min_words]


def word_count(text):
    return len(_WORD_RE.findall(text))


# ---------------------------------------------------------------- citations "[n]"
_CITE_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def parse_cited_sentences(summary):
    """'A [1]. B [2][3].' -> [{'text': 'A.', 'cites': [1]}, {'text': 'B.', 'cites': [2, 3]}]

    Citation markers are removed from the text; numbers keep their order and are de-duplicated.
    """
    out = []
    for s in split_sentences(summary, min_words=1, splitter=_CITE_SPLIT_RE):
        cites = []
        for group in _CITE_RE.findall(s):
            for n in re.split(r"\s*[,;]\s*", group):
                if int(n) not in cites:
                    cites.append(int(n))
        clean = re.sub(r"\s+([.,;:!?])", r"\1", _CITE_RE.sub("", s)).strip()
        out.append({"text": clean, "cites": cites})
    return out


def format_cited(sentences):
    """Inverse of parse_cited_sentences: [{'text', 'cites'}] -> 'A. [1] B. [2][3]'."""
    parts = []
    for s in sentences:
        marks = "".join(f"[{n}]" for n in s["cites"])
        parts.append(f"{s['text']} {marks}".strip())
    return " ".join(parts)
