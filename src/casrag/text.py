"""HTML extraction, proposition segmentation and hash normalisation."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
import warnings
from functools import lru_cache

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

_WS = re.compile(r"\s+")
_ALPHA = re.compile(r"[A-Za-z]")
_TRANSLATE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u2022": " ",
    }
)

MIN_WORDS = 4
MAX_WORDS = 120


def html_to_text(raw: bytes) -> str:
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "head", "title"]):
        tag.decompose()
    # Inline XBRL hidden header carries machine tags, not filing prose
    for tag in soup.find_all(["ix:header", "ix:hidden"]):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with(" ")
    block_tags = ["p", "div", "td", "th", "li", "h1", "h2", "h3", "h4", "h5", "h6", "pre"]
    blocks = []
    for el in soup.find_all(block_tags):
        if el.find(block_tags):
            continue
        txt = el.get_text("").strip()
        if txt:
            blocks.append(txt)
    if not blocks:
        blocks = [soup.get_text("\n", strip=True)]
    text = "\n".join(blocks)
    text = html.unescape(text).translate(_TRANSLATE)
    lines = [_WS.sub(" ", ln).strip() for ln in text.split("\n")]
    out, prev = [], None
    for ln in lines:
        if ln and ln != prev:
            if out and _continues(out[-1], ln):
                out[-1] = f"{out[-1]} {ln}"
            else:
                out.append(ln)
        prev = ln
    return "\n".join(out)


def _continues(prev: str, nxt: str) -> bool:
    """True when a block is a visual line-wrap of the previous sentence."""
    if prev[-1] in ".!?:;" or len(prev.split()) < 4:
        return False
    return nxt[0].islower() or prev[-1] in ",(-" or prev.split()[-1].islower()


@lru_cache(maxsize=1)
def _nlp():
    import spacy

    return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])


def _clause_splits(sent) -> list[str]:
    """Split a sentence at coordinated independent clauses that have their own subject."""
    cuts = []
    for tok in sent:
        if (
            tok.dep_ == "conj"
            and tok.head == sent.root
            and tok.pos_ in ("VERB", "AUX")
            and any(c.dep_ in ("nsubj", "nsubjpass") for c in tok.children)
        ):
            start = tok.left_edge.i
            while start > sent.start and sent.doc[start - 1].dep_ in ("cc", "punct"):
                start -= 1
            cuts.append(start)
    if not cuts:
        return [sent.text]
    pieces, prev = [], sent.start
    for c in sorted(set(cuts)):
        if c > prev:
            pieces.append(sent.doc[prev:c].text)
        prev = c
    pieces.append(sent.doc[prev : sent.end].text)
    return pieces


def _clean_unit(unit: str) -> str | None:
    unit = unit.strip(" ;,-")
    unit = re.sub(r"^(and|but|or)\s+", "", unit, flags=re.I)
    words = unit.split()
    if len(words) < MIN_WORDS or not _ALPHA.search(unit):
        return None
    if len(words) > MAX_WORDS:
        unit = " ".join(words[:MAX_WORDS])
    return unit


def segment_many(texts: list[str], n_process: int = 1) -> list[list[str]]:
    """Return proposition-level units for each document."""
    nlp = _nlp()
    docs_lines = [[ln for ln in t.split("\n") if ln.strip()] for t in texts]
    flat, owner = [], []
    for d, lines in enumerate(docs_lines):
        for ln in lines:
            for part in re.split(r";\s+", ln):
                flat.append(part[:20000])
                owner.append(d)
    results: list[list[str]] = [[] for _ in texts]
    for d, sdoc in zip(owner, nlp.pipe(flat, batch_size=256, n_process=n_process)):
        for sent in sdoc.sents:
            for piece in _clause_splits(sent):
                unit = _clean_unit(piece)
                if unit:
                    results[d].append(unit)
    return results


def normalise(unit: str) -> str:
    s = unicodedata.normalize("NFKC", unit).translate(_TRANSLATE).lower()
    s = _WS.sub(" ", s).strip()
    return s.rstrip(" .")


def content_hash(unit: str) -> str:
    return hashlib.sha256(normalise(unit).encode("utf-8")).hexdigest()
