# NLP-Based DSA-Assisted Text Humanization System

Finds repetitive and formulaic patterns in English text and rewrites them into
plainer, more varied prose, while checking that the meaning is preserved.
No existing humanizer tool or text-generation model is used.

## Run it

```
python -m venv .venv
.venv\Scripts\activate          (Windows)     source .venv/bin/activate  (Mac/Linux)
pip install -r requirements.txt
python -m spacy download en_core_web_md
python app.py                   then open http://127.0.0.1:5000
```

Tested on Python 3.13. Command line: `python -m core.pipeline samples/education.txt --tone academic`.
Tests: `python -m pytest`.

## How it works

1. **Preprocess** (`core/nlp.py`): normalize, split sentences, tokenize, POS tag, parse.
2. **Analyze** (`core/analyzer.py`): find stock phrases, repeated words and phrases,
   repeated sentence openings, uniform sentence lengths, and readability.
3. **Word-level edits** (`core/rewriter.py`): replace phrases and nearby repeats, in the
   right verb form, highest-value edit first.
4. **Sentence-level options**: split a long sentence, turn a trailing "-ing" clause into its
   own sentence, move a because/when/if clause, or join two short sentences.
5. **Paragraph selection**: choose the sequence of options with the best sentence rhythm.
6. **Checks** (`core/semantics.py`): an edit is rejected if it changes a number, name,
   negation, quotation or citation, if similarity falls below the threshold, or if it breaks
   an article, punctuation or sentence structure.

## Where each DSA concept is used

All are written from scratch in `core/dsa.py`.

| Concept | Purpose | Complexity |
|---|---|---|
| Array / list | Tokens, sentences, edits | O(1) access |
| HashMap (separate chaining) | Counts of words, phrases and openings; trie edges; recently used words | O(1) average |
| Trie | Longest stock-phrase match from each position | O(L) typical per position, L = phrase length |
| Graph + PageRank | Sentence graph; central sentences get a stricter meaning check | O(k(V + E)) |
| Priority queue (max heap) | Applies the best edit first; top repeated phrases | O(log n) per operation |
| Dynamic programming (Viterbi) | Best sequence of sentence options | O(n · states · options) |
| Edit distance + traceback | Percentage changed and the highlighted differences | O(n · m) |
| Greedy choice | Skips edits that overlap a better one | O(e²), e = edits per sentence |

## Libraries used

spaCy (tokenizer, tagger, parser, word vectors), lemminflect (verb forms), Flask (web page).

## Detector evaluation

The app does not call any detector. Paste both versions into Turnitin, QuillBot, ZeroGPT and
Copyleaks, enter the scores in the app, and download them as CSV. Report the scores you get,
including ones that miss the target. Use several texts of at least 300 words on different topics.

The 10-20% figure is a target, not a result of this project. The **pattern index** shown in the
app is this project's own style measure; a lower index does not mean a lower detector score.

Turnitin needs at least 300 words of prose and shows `*%` instead of a number for scores of
1-19%, so leave that cell empty and note "below 20%" in your report.

## Limitations

- English only. Rules cover common patterns, so unusual text may change little.
- Word-vector similarity cannot catch every shift in meaning. Read the output before using it.
- It edits existing sentences; it does not add ideas, examples or a personal voice.
- Detectors use statistical models that rule-based edits may not affect much, and they
  can be wrong in both directions.
- Rewriting does not change where a text came from. Follow your institution's AI disclosure rules.
