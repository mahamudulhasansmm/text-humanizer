"""Checks that a rewrite still says the same thing and is still well formed."""
import re
from collections import Counter

from .dsa import Graph
from .nlp import PROTECTED, article_for, parse


def _content(text):
    return [t for t in parse(text)
            if t.pos_ in ("NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM")
            and not t.is_stop]


def _match(a, b):
    if a.lemma_.lower() == b.lemma_.lower():
        return 1.0
    if a.has_vector and b.has_vector and a.vector_norm and b.vector_norm:
        return max(0.0, float(a.vector @ b.vector) / (a.vector_norm * b.vector_norm))
    return 0.0


def similarity(a, b):
    """Soft word alignment (0-1): each content word is matched to its closest
    counterpart by word-vector cosine; returns F1 of the two directions."""
    x, y = _content(a), _content(b)
    if not x or not y:
        return 1.0 if len(x) == len(y) else 0.0
    grid = [[_match(p, q) for q in y] for p in x]
    recall = sum(max(row) for row in grid) / len(x)
    precision = sum(max(col) for col in zip(*grid)) / len(y)
    total = precision + recall
    return min(1.0, float(2 * precision * recall / total)) if total else 0.0


def _numbers(text):
    return Counter(re.findall(r"\d+(?:[.,]\d+)*%?", text))


def _names(text):
    return {t.text for t in parse(text) if t.pos_ == "PROPN"}


def _negations(text):
    text = re.sub(r"\bnot only\b", "", text, flags=re.I)
    return len(re.findall(r"\b(?:not|cannot|never|no|none|nor|neither|without)\b|n't\b",
                          text, flags=re.I))


def meaning_problem(original, rewritten, threshold):
    """Return a reason to reject the rewrite, or None if it is safe."""
    if _numbers(original) != _numbers(rewritten):
        return "numbers changed"
    if Counter(PROTECTED.findall(original)) != Counter(PROTECTED.findall(rewritten)):
        return "quotation or citation changed"
    if any(name not in rewritten for name in _names(original)):
        return "a name was lost"
    if _negations(original) != _negations(rewritten):
        return "negation changed"
    if similarity(original, rewritten) < threshold:
        return "meaning drifted"
    return None


def _complete(sent):
    root = sent.root
    return any(c.dep_ in ("nsubj", "nsubjpass", "expl", "csubj") for c in root.children)


def grammar_problem(original, rewritten):
    """Structural checks relative to the original sentence(s)."""
    doc = parse(rewritten)
    before = {(a.lower(), b.lower()) for a, b in
              re.findall(r"\b(\w+) (?=(\w+))", original)}
    for a, b in re.findall(r"\b(\w+) (?=(\w+))", rewritten):
        pair = (a.lower(), b.lower())
        if pair in before:
            continue
        if a.lower() == b.lower():
            return "doubled word"
        if a.lower() in ("a", "an") and b.isalpha() and not b.isupper() \
                and article_for(b) != a.lower():
            return "wrong article"
    if re.search(r"\s[,.;:]|,,|\.\.(?!\.)|,\.", rewritten):
        return "bad punctuation"
    if all(_complete(s) for s in parse(original).sents) \
            and not all(_complete(s) for s in doc.sents):
        return "incomplete sentence"
    return None


def central_sentences(sents, share=0.25):
    """TextRank: sentences are nodes, shared vocabulary gives edge weights.
    The highest-ranked ones carry the main points and get a stricter check."""
    if len(sents) < 4:
        return set()
    bags = [{t.lemma_.lower() for t in _content(s)} for s in sents]
    g = Graph()
    for i in range(len(sents)):
        g.add_node(i)
        for j in range(i):
            if bags[i] and bags[j]:
                w = len(bags[i] & bags[j]) / (len(bags[i]) + len(bags[j]))
                if w:
                    g.add_edge(i, j, w)
    rank = g.pagerank()
    k = max(1, int(len(sents) * share))
    return set(sorted(rank, key=rank.get, reverse=True)[:k])
