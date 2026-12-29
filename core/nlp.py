"""Thin wrapper around spaCy (tokenizing, POS tags, dependencies, vectors)."""
import re
from functools import lru_cache

import lemminflect  # noqa: F401  (registers token._.inflect)
import spacy

MODEL = "en_core_web_md"


@lru_cache(maxsize=1)
def model():
    try:
        return spacy.load(MODEL)
    except OSError as exc:
        raise SystemExit(
            f"Language model missing. Run: python -m spacy download {MODEL}") from exc


@lru_cache(maxsize=8192)
def parse(text):
    return model()(text)


def normalize(text):
    """Straighten quotes and collapse stray spaces; keep line breaks."""
    for a, b in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'),
                 ("\u201d", '"'), ("\u00a0", " "), ("\r\n", "\n")):
        text = text.replace(a, b)
    return re.sub(r"[ \t]+", " ", text).strip()


def sentences(text):
    return [s.text.strip() for s in parse(text).sents if s.text.strip()]


def words(text):
    return [t for t in parse(text) if not t.is_punct and not t.is_space]


def inflect(lemma, tag):
    """Put a verb into the form given by a Penn Treebank tag."""
    if lemma == "have" and tag == "VBZ":
        return "has"
    if tag in ("VB", "VBP"):
        return lemma
    forms = lemminflect.getInflection(lemma, tag=tag)
    return forms[0] if forms else None


def cap(s):
    return s[:1].upper() + s[1:]


def article_for(word):
    w = word.lower()
    if re.match(r"(hour|honest|heir|honou?r)", w):
        return "an"
    if re.match(r"(uni([^n]|$)|use|usu|eu|one\b|once)", w):
        return "a"
    return "an" if w[:1] in "aeiou" else "a"


# Text that must never be edited: quotations, citations, links, code.
PROTECTED = re.compile(
    r'"[^"\n]+"|`[^`\n]+`|https?://\S+|\[\d+(?:[,\-\u2013 ]+\d+)*\]'
    r"|\([^()\n]*\b(?:1[5-9]|20)\d\d[a-z]?[^()\n]*\)")


def protected_spans(text):
    return [m.span() for m in PROTECTED.finditer(text)]


def syllables(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)
