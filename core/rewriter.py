"""Generates and selects rewrites.

1. Word level: candidate edits go into a priority queue; the best is applied
   first and each one must pass the meaning and grammar checks.
2. Sentence level: split, reorder or join sentences to make alternatives.
3. Paragraph level: dynamic programming picks the sequence of alternatives
   with the best mix of sentence lengths and openings.
"""
import re
from dataclasses import dataclass

from .analyzer import find_phrases
from .dsa import HashMap, MaxHeap, best_path
from .nlp import (article_for, cap, inflect, normalize, parse, protected_spans,
                  sentences)
from .rules import CONTRACTIONS, NEEDS_NO_TO, RESULT_VERBS, SYNONYMS
from .semantics import central_sentences, grammar_problem, meaning_problem

TONES = ("academic", "neutral", "casual")


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    new: str
    reason: str


@dataclass(frozen=True)
class Variant:
    text: str
    bonus: float
    reason: str = ""


class Rewriter:
    def __init__(self, tone="neutral", restructure=True, threshold=0.72):
        if tone not in TONES:
            raise ValueError(f"tone must be one of {TONES}")
        self.tone = tone
        self.restructure = restructure
        self.threshold = threshold
        self.used = HashMap()      # how often each replacement was chosen
        self.recent = HashMap()    # lemma -> word position last seen
        self.position = 0
        self.log = []
        self.rejected = 0

    # ---------- word level ----------

    def _least_used(self, options):
        return min(options, key=lambda o: self.used.get(o, 0))

    def _edit(self, doc, i, j, new, reason):
        """Replace doc[i:j], repairing a/an and capitals around the change."""
        a, b = doc[i].idx, doc[j - 1].idx + len(doc[j - 1])
        if not new:  # deletion: also swallow the following space, recapitalize
            nxt = doc[j] if j < len(doc) else None
            if nxt is None:
                return None
            return Edit(a, nxt.idx + 1, nxt.text[0].upper(), reason)
        if doc[i].text[0].isupper() and (i == 0 or doc[i].is_sent_start):
            new = cap(new)
        prev = doc[i - 1] if i else None
        if prev is not None and prev.text.lower() in ("a", "an"):
            art = article_for(new)
            if art != prev.text.lower():
                if prev.text[0].isupper():
                    art = cap(art)
                return Edit(prev.idx, b, f"{art} {new}", reason)
        return Edit(a, b, new, reason)

    def _allowed(self, doc, i, j, flags):
        if "casual" in flags and self.tone != "casual":
            return False
        if "-academic" in flags and self.tone == "academic":
            return False
        if "present" in flags:
            if doc[i].tag_ not in ("VBZ", "VBP"):
                return False
        if "plural" in flags:
            noun = next((t for t in doc[j:j + 5] if t.pos_ in ("NOUN", "PROPN")), None)
            if noun is None or noun.tag_ not in ("NNS", "NNPS"):
                return False
            head = doc[i:j].root
            if head.dep_ in ("nsubj", "nsubjpass"):
                verbs = [head.head, *head.head.children]
                if any(v.tag_ == "VBZ" or v.text.lower() == "was" for v in verbs):
                    return False  # changing the subject would break agreement
            if i and doc[i - 1].pos_ in ("DET", "PRON", "NUM") and doc[i].text.lower() != "a":
                return False
        return True

    def _phrase_edits(self, doc):
        for i, j, (pattern, options, weight, flags) in find_phrases(doc):
            if not self._allowed(doc, i, j, flags):
                continue
            option = self._least_used(options)
            verb = next((t for t in doc[i:j] if t.pos_ in ("VERB", "AUX")), None)
            new = option
            m = re.search(r"\{v:(\w+)\}", option)
            if m:
                form = inflect(m.group(1), verb.tag_) if verb is not None else None
                if form is None:
                    continue
                new = option.replace(m.group(), form)
            edit = self._edit(doc, i, j, new, "stock phrase")
            if edit:
                yield weight, edit, option

    def _repeat_edits(self, doc):
        """Replace a word only if it was already used within the last 60 words."""
        for t in doc:
            lemma = t.lemma_.lower()
            options = SYNONYMS.get((lemma, t.pos_))
            last = self.recent.get(lemma)
            if not options or last is None or self.position + t.i - last > 60:
                continue
            if t.pos_ == "VERB":
                takes_clause = any(c.dep_ in ("xcomp", "ccomp") for c in t.children)
                has_object = any(c.dep_ in ("dobj", "nsubjpass") for c in t.children)
                options = [o for o in options if has_object and not (
                    takes_clause and (o in NEEDS_NO_TO or lemma == "help"))]
            elif t.pos_ == "ADJ":
                if t.dep_ != "amod" or any(c.dep_ == "advmod" for c in t.children):
                    continue
            elif t.head.i > t.i and "well" in options:
                continue
            if not options:
                continue
            # context-aware choice: closest to the word in vector space,
            # discounted by how often it has already been used
            word = max(options, key=lambda o: t.similarity(parse(o)[0])
                       - 0.4 * self.used.get(o, 0))
            new = inflect(word, t.tag_) if t.pos_ == "VERB" else word
            if new:
                yield 1.0, self._edit(doc, t.i, t.i + 1, new, "repeated word"), word

    def _contraction_edits(self, doc):
        for a, b in zip(doc, doc[1:]):
            short = CONTRACTIONS.get((a.text.lower(), b.text.lower()))
            if not short or (b.i + 1 < len(doc) and doc[b.i + 1].text.lower() == "only"):
                continue
            if b.i + 1 >= len(doc) or doc[b.i + 1].is_punct:
                continue
            yield 0.5, self._edit(doc, a.i, b.i + 1, short, "contraction"), short

    def _correlative_edit(self, doc):
        """'not only improves X but also reduces Y' -> 'improves X and reduces Y'"""
        m = re.search(r"\bnot only (.+?),? but (?:also )?", doc.text)
        if m and "," not in m.group(1):
            yield 3.0, Edit(m.start(), m.end(), f"{m.group(1)} and ",
                            "not only / but also"), "and"

    def polish(self, sentence, threshold):
        """Apply word-level edits greedily, highest value first."""
        doc = parse(sentence)
        heap = MaxHeap()
        sources = [self._phrase_edits(doc), self._repeat_edits(doc),
                   self._correlative_edit(doc)]
        if self.tone == "casual":
            sources.append(self._contraction_edits(doc))
        for source in sources:
            for weight, edit, option in source:
                heap.push(weight, (edit, option))

        shielded = protected_spans(sentence)
        chosen, text = [], sentence
        while len(heap):
            _, (edit, option) = heap.pop()
            blocked = shielded + [(e.start, e.end) for e in chosen]
            if any(edit.start < y and x < edit.end for x, y in blocked):
                continue
            trial = self._apply(sentence, chosen + [edit])
            if meaning_problem(sentence, trial, threshold) or grammar_problem(sentence, trial):
                self.rejected += 1
                continue
            chosen.append(edit)
            text = trial
            self.used.increment(option)
        for t in parse(text):
            if not t.is_stop and t.is_alpha:
                self.recent.put(t.lemma_.lower(), self.position + t.i)
        self.position += len(doc)
        for e in chosen:
            self.log.append({"kind": e.reason, "before": sentence[e.start:e.end].strip(),
                             "after": e.new})
        return text

    @staticmethod
    def _apply(text, edits):
        for e in sorted(edits, key=lambda e: e.start, reverse=True):
            text = text[:e.start] + e.new + text[e.end:]
        return text

    # ---------- sentence level ----------

    def _splits(self, s):
        doc = parse(s)
        root = next(iter(doc.sents)).root
        starts_subordinate = any(
            c.dep_ in ("advcl", "mark") and c.left_edge.i == 0 for c in root.children)

        m = re.search(r"; (?!and\b)", s)
        if m and s.count(";") == 1:
            yield Variant(s[:m.start()] + ". " + cap(s[m.end():]), 0.6, "split at semicolon")

        if root.pos_ in ("VERB", "AUX") and not starts_subordinate:
            for c in root.conjuncts:
                first = c.left_edge
                if first.i < 2 or not any(k.dep_ in ("nsubj", "nsubjpass") for k in c.children):
                    continue
                cc, comma = doc[first.i - 1], doc[first.i - 2]
                if comma.text != "," or cc.text not in ("and", "but"):
                    continue
                if first.i - 2 < 6 or len(doc) - first.i < 6:
                    continue
                left, right = s[:comma.idx], s[first.idx:]
                if cc.text == "but":
                    right = ("However, " if self.tone == "academic" else "But ") \
                        + self._lower_first(first, right)
                yield Variant(f"{left}. {cap(right)}", 0.4, "split long sentence")

        for v in doc:
            if (v.tag_ == "VBG" and v.lemma_ in RESULT_VERBS and v.i > 6
                    and v.dep_ == "advcl" and v.head == root
                    and doc[v.i - 1].text == "," and len(doc) - v.i > 4
                    and v.right_edge.i >= len(doc) - 2
                    and not any(k.tag_ == "VBG" for k in v.conjuncts)):
                past = root.tag_ == "VBD" or any(
                    k.tag_ == "VBD" for k in root.children if k.dep_.startswith("aux"))
                verb = inflect(v.lemma_, "VBD" if past else "VBZ")
                rest = s[v.idx + len(v):]
                yield Variant(f"{s[:doc[v.i - 1].idx]}. This {verb}{rest}", 0.8,
                              "trailing -ing clause")

    @staticmethod
    def _lower_first(token, text):
        keep = token.pos_ == "PROPN" or token.text == "I" or token.ent_type_ \
            or token.text.isupper() and len(token.text) > 1
        return text if keep else text[:1].lower() + text[1:]

    def _reorder(self, s):
        """Move a because/when/if clause to the other end of the sentence."""
        doc = parse(s)
        if len(list(doc.sents)) != 1 or not s.endswith("."):
            return
        root = next(doc.sents).root
        for c in root.children:
            if c.dep_ != "advcl":
                continue
            mark = c.left_edge
            if mark.text.lower() not in ("because", "when", "if", "although", "once"):
                continue
            end = c.right_edge.i
            clause = s[mark.idx:doc[end].idx + len(doc[end])]
            subject = next((k for k in root.children if k.dep_.startswith("nsubj")), None)
            if subject is None:
                continue
            if mark.i == 0 and doc[end + 1].text == ",":
                if subject.pos_ == "PRON" or root.conjuncts:
                    continue
                main = cap(s[doc[end + 2].idx:-1])
                sep = ", " if mark.text.lower() == "although" else " "
                yield Variant(f"{main}{sep}{self._lower_first(mark, clause)}.", 0.1,
                              "moved clause")
            elif end == len(doc) - 2 and mark.i > 3 and doc[0].pos_ != "ADV":
                if any(t.pos_ == "PRON" and t.text.lower() != "it" or t.text.lower() in
                       ("it", "this", "these") for t in doc[mark.i:end + 1]):
                    continue
                if any(t.text == "," for t in doc[:mark.i - 1]) or root.conjuncts:
                    continue
                main = s[:mark.idx].rstrip(" ,")
                yield Variant(f"{cap(clause)}, {self._lower_first(doc[0], main)}.", 0.1,
                              "moved clause")

    def _join(self, a, b):
        """Join two short neighbours with 'and'."""
        da, db = parse(a), parse(b)
        if not (a.endswith(".") and b.endswith(".")) or len(da) > 11 or len(db) > 11:
            return None
        if " and " in a + b or "," in a + b or db[0].pos_ not in ("PRON", "DET", "NOUN"):
            return None
        if da[0].text.lower() == db[0].text.lower():
            return None
        if len(list(da.sents)) != 1 or len(list(db.sents)) != 1:
            return None
        return Variant(f"{a[:-1]}, and {self._lower_first(db[0], b)}", 0.1,
                       "joined short sentences")

    def _variants(self, original, polished, threshold):
        yield Variant(polished, 0.0)
        for v in [*self._splits(polished), *self._reorder(polished)]:
            if meaning_problem(original, v.text, threshold) or grammar_problem(original, v.text):
                self.rejected += 1
            else:
                yield v

    # ---------- paragraph level ----------

    @staticmethod
    def _shape(sentence):
        n = len(sentence.split())
        first = re.match(r"\W*(\w+)", sentence)
        return (0 if n <= 9 else 1 if n <= 17 else 2 if n <= 27 else 3,
                first.group(1).lower() if first else "")

    def _step(self, state, variant):
        score = variant.bonus
        for s in sentences(variant.text):
            size, opener = self._shape(s)
            if state is not None:
                score -= 0.6 * (size == state[0]) + 0.8 * (opener == state[1])
            score -= 0.8 * (size == 3)
            state = (size, opener)
        return score, state

    def paragraph(self, text):
        sents = sentences(text)
        central = central_sentences(sents)
        limits = [min(0.95, self.threshold + 0.08 * (i in central))
                  for i in range(len(sents))]
        polished = [self.polish(s, t) for s, t in zip(sents, limits)]
        if not self.restructure:
            return " ".join(polished)

        table = [list(self._variants(s, p, t))
                 for s, p, t in zip(sents, polished, limits)]

        def options(i):
            for v in table[i]:
                yield 1, v
            if i + 1 < len(sents):
                joined = self._join(polished[i], polished[i + 1])
                if joined and not grammar_problem(sents[i] + " " + sents[i + 1], joined.text):
                    yield 2, joined

        _, path = best_path(len(sents), options, self._step, None)
        for v in path:
            if v.reason:
                self.log.append({"kind": v.reason, "before": "", "after": v.text})
        return " ".join(v.text for v in path)

    def rewrite(self, text):
        """Rewrite a document. Headings, list markers and code stay in place."""
        out, in_code = [], False
        for line in normalize(text).split("\n"):
            body = line.strip()
            if body.startswith("```"):
                in_code = not in_code
            heading = body.startswith("#") or (
                len(body.split()) < 12 and not re.search(r"[.!?]$", body))
            if in_code or not body or heading or body.startswith(("```", "|")):
                out.append(line)
                continue
            marker = re.match(r"\s*(?:[-*\u2022]|\d+[.)])\s+", line)
            lead = marker.group() if marker else ""
            out.append(lead + self.paragraph(line[len(lead):].strip()))
        return "\n".join(out)
