"""Finds repetitive and formulaic patterns and measures readability."""
import re
import statistics
from functools import lru_cache

from .dsa import HashMap, MaxHeap, Trie
from .nlp import model, parse, protected_spans, sentences, syllables, words
from .rules import RULES


@lru_cache(maxsize=1)
def phrase_trie():
    trie = Trie()
    for pattern, replacement, weight, flags in RULES:
        keys = []
        for part in pattern.split():
            if part.startswith("{"):
                keys.append(part[1:-1])
            else:
                keys.extend(t.text.lower() for t in model().make_doc(part))
        options = replacement if isinstance(replacement, list) else [replacement]
        trie.insert(keys, (pattern, options, weight, set(flags.split())))
    return trie


def token_keys(t):
    keys = [t.text.lower()]
    if t.pos_ in ("VERB", "AUX"):
        keys.append("v:" + t.lemma_.lower())
    if t.pos_ == "ADJ":
        keys.append("a:" + t.text.lower())
    return keys


def find_phrases(doc):
    """Yield (start, end, rule) for every stock phrase, longest match first."""
    keys = [token_keys(t) for t in doc]
    shielded = protected_spans(doc.text)
    i = 0
    while i < len(doc):
        hit = phrase_trie().longest_match(keys, i)
        if hit:
            end, rule = hit
            a, b = doc[i].idx, doc[end - 1].idx + len(doc[end - 1])
            at_start = doc[i].is_sent_start or i == 0
            if not any(a < y and x < b for x, y in shielded) \
                    and ("start" not in rule[3] or at_start):
                yield i, end, rule
                i = end
                continue
        i += 1


def top_repeats(tokens, n, minimum, k=6):
    """Count n-grams in a HashMap, then take the top k from a priority queue."""
    counts = HashMap()
    for i in range(len(tokens) - n + 1):
        gram = tokens[i:i + n]
        if n == 1 and gram[0].is_stop:
            continue
        if n > 1 and all(t.is_stop for t in gram):
            continue
        key = " ".join((t.lemma_ if n == 1 else t.text).lower() for t in gram)
        counts.increment(key)
    heap = MaxHeap()
    for key, c in counts.items():
        if c >= minimum:
            heap.push(c, key)
    out = []
    while len(heap) and len(out) < k:
        c, key = heap.pop()
        out.append({"text": key, "count": c})
    return out


def analyze(text):
    sents = [s for line in text.split("\n") if line.strip() for s in sentences(line)]
    toks = words(text)
    n_words = max(1, len(toks))
    lengths = [max(1, len(words(s))) for s in sents] or [1]
    mean = statistics.mean(lengths)
    variation = statistics.pstdev(lengths) / mean if len(lengths) > 1 else 0

    stock = [parse(s)[i:j].text.rstrip(",") for s in sents
             for i, j, _ in find_phrases(parse(s))]
    openers = HashMap()
    for s in sents:
        first = re.match(r"\w+", s)
        if first:
            openers.increment(first.group().lower())
    repeated_openers = sum(c - 1 for _, c in openers.items()) / max(1, len(sents))
    phrases = top_repeats(toks, 3, 2)

    syl = sum(syllables(t.text) for t in toks)
    flesch = 206.835 - 1.015 * mean - 84.6 * syl / n_words
    grade = 0.39 * mean + 11.8 * syl / n_words - 15.59

    # Our own 0-100 indicator of formulaic style. NOT an AI probability.
    index = (45 * min(1, len(stock) / n_words / 0.06)
             + 30 * max(0, min(1, (0.55 - variation) / 0.45))
             + 15 * min(1, repeated_openers / 0.6)
             + 10 * min(1, sum(p["count"] for p in phrases) / n_words / 0.08))
    return {
        "words": len(toks), "sentences": len(sents),
        "avg_sentence": round(mean, 1), "variation": round(variation, 2),
        "flesch": round(flesch, 1), "grade": round(grade, 1),
        "pattern_index": round(index),
        "stock_phrases": stock,
        "repeated_words": top_repeats(toks, 1, 3),
        "repeated_phrases": phrases,
    }
