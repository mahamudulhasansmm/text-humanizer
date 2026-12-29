import random
from pathlib import Path

import pytest

import app as web
from core.dsa import Graph, HashMap, MaxHeap, Trie, best_path, edit_script
from core.pipeline import humanize
from core.semantics import grammar_problem, meaning_problem

SAMPLES = Path(__file__).parent.parent / "samples"


def test_hashmap_matches_dict():
    ours, real = HashMap(2), {}
    for _ in range(2000):
        k = random.randrange(300)
        ours.increment(k)
        real[k] = real.get(k, 0) + 1
    assert dict(ours.items()) == real and len(ours) == len(real)


def test_heap_sorts():
    heap, data = MaxHeap(), [random.random() for _ in range(500)]
    for x in data:
        heap.push(x, x)
    assert [heap.pop()[1] for _ in data] == sorted(data, reverse=True)


def test_trie_prefers_longest():
    t = Trie()
    t.insert(["in", "order"], "short")
    t.insert(["in", "order", "to"], "long")
    assert t.longest_match([["in"], ["order"], ["to"], ["go"]], 0) == (3, "long")
    assert t.longest_match([["go"]], 0) is None


def test_pagerank_finds_hub():
    g = Graph()
    for leaf in "abcd":
        g.add_edge("hub", leaf)
    rank = g.pagerank()
    assert max(rank, key=rank.get) == "hub"
    assert sum(rank.values()) == pytest.approx(1, abs=1e-3)


def test_edit_distance():
    d, ops = edit_script("kitten", "sitting")
    assert d == 3
    assert "".join("".join(a) for _, a, _ in ops) == "kitten"
    assert "".join("".join(b) for _, _, b in ops) == "sitting"
    assert edit_script("", "abc")[0] == 3


def test_best_path_beats_greedy():
    # Taking two items at once (5) beats the best single first step (3 + 1).
    def options(i):
        yield 1, 3 if i == 0 else 1
        if i == 0:
            yield 2, 5
    assert best_path(2, options, lambda s, c: (c, None), None) == (5.0, [5])


@pytest.mark.parametrize("a,b", [
    ("Sales rose 12% in May.", "Sales rose 15% in May."),
    ("The drug did not help.", "The drug did help."),
    ("Dhaka is growing fast.", "The city is growing fast."),
    ("The engine burns fuel slowly.", "Children enjoy music lessons."),
])
def test_meaning_guard_rejects(a, b):
    assert meaning_problem(a, b, 0.72)


def test_grammar_guard():
    assert grammar_problem("It is a crucial step.", "It is a important step.")
    assert grammar_problem("He uses the tool.", "He uses the the tool.")


def one(s, **kw):
    return humanize(s, **kw)["output"]


@pytest.mark.parametrize("before,after", [
    ("She utilized a crucial tool.", "She used an important tool."),
    ("Teams are utilizing new software.", "Teams are using new software."),
    ("The plan plays a vital role in reducing waste.",
     "The plan contributes greatly to reducing waste."),
    ("The bridge is a testament to good design.", "The bridge shows good design."),
    ("The tool not only saves time but also reduces cost.",
     "The tool saves time and reduces cost."),
])
def test_rewrites(before, after):
    assert one(before) == after


def test_split_clause_keeps_tense():
    s = "The engineers tested the complex model twice, ensuring that errors were caught early."
    assert "twice. This ensured that errors were" in one(s)


def test_protected_text_is_untouched():
    s = ('Khan said, "we must utilize crucial data" and the paper agreed '
         "(we utilize it, 2020).")
    assert one(s) == s


def test_contractions_follow_tone():
    s = "The team does not agree with the plan."
    assert "doesn't" in one(s, tone="casual")
    assert "does not" in one(s, tone="academic")


def test_layout_is_kept():
    text = "# Title Here\n\n- We utilize tools.\n\n```\nutilize = 1\n```"
    assert one(text) == "# Title Here\n\n- We use tools.\n\n```\nutilize = 1\n```"


@pytest.mark.parametrize("path", sorted(SAMPLES.glob("*.txt")), ids=lambda p: p.stem)
@pytest.mark.parametrize("tone", ["academic", "neutral", "casual"])
def test_samples(path, tone):
    r = humanize(path.read_text(encoding="utf-8"), tone)
    assert r["similarity"] > 85
    assert r["after"]["pattern_index"] < r["before"]["pattern_index"]


def test_web_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "RUNS", tmp_path)
    c = web.app.test_client()
    assert c.get("/").status_code == 200
    assert c.post("/api/humanize", json={"text": "  "}).status_code == 400
    r = c.post("/api/humanize", json={"text": "We utilize tools."}).get_json()
    url = f"/api/runs/{r['id']}/scores"
    assert c.post(url, json={"ZeroGPT": {"before": 140}}).status_code == 400
    assert c.post(url, json={"ZeroGPT": {"before": 90, "after": 40}}).status_code == 200
    assert "ZeroGPT,90.0,40.0,-50.0" in c.get("/scores.csv").get_data(as_text=True)
    assert c.post("/api/runs/nope/scores", json={}).status_code == 404
