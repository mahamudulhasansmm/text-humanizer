"""One call that runs the whole system. Also usable from the command line:

    python -m core.pipeline samples/sample.txt --tone academic
"""
import argparse
import re

from .analyzer import analyze
from .dsa import edit_script
from .nlp import normalize
from .rewriter import TONES, Rewriter
from .semantics import similarity


def word_diff(before, after):
    """Word-level diff, one line at a time to keep the DP table small."""
    a_lines, b_lines = before.split("\n"), after.split("\n")
    changed, total, out = 0, 0, []
    for k, (a, b) in enumerate(zip(a_lines, b_lines)):
        aw, bw = a.split(), b.split()
        distance, ops = edit_script(aw, bw)
        changed += distance
        total += max(len(aw), len(bw))
        out += [{"op": op, "a": " ".join(x), "b": " ".join(y)} for op, x, y in ops]
        if k < len(a_lines) - 1:
            out.append({"op": "newline", "a": "", "b": ""})
    return round(100 * changed / total, 1) if total else 0.0, out


def humanize(text, tone="neutral", restructure=True):
    original = normalize(text)
    if not re.search(r"[A-Za-z]", original):
        raise ValueError("Please enter some English text.")
    rewriter = Rewriter(tone, restructure)
    output = rewriter.rewrite(original)
    changed, diff = word_diff(original, output)
    return {
        "original": original, "output": output, "diff": diff,
        "changed_percent": changed,
        "similarity": round(100 * similarity(original, output), 1),
        "before": analyze(original), "after": analyze(output),
        "changes": rewriter.log, "rejected": rewriter.rejected,
    }


def main():
    p = argparse.ArgumentParser(description="Rewrite formulaic text.")
    p.add_argument("file")
    p.add_argument("--tone", choices=TONES, default="neutral")
    p.add_argument("--keep-sentences", action="store_true",
                   help="only change words, never split, move or join sentences")
    args = p.parse_args()
    with open(args.file, encoding="utf-8") as f:
        r = humanize(f.read(), args.tone, not args.keep_sentences)
    print(r["output"])
    print(f"\n--- {r['changed_percent']}% of words changed, similarity "
          f"{r['similarity']}%, pattern index {r['before']['pattern_index']} -> "
          f"{r['after']['pattern_index']}, {r['rejected']} unsafe edits rejected")


if __name__ == "__main__":
    main()
