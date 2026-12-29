"""Data structures and algorithms written from scratch for this project.

No external library is used here. n, m = input lengths; V, E = vertices, edges.
"""


class HashMap:
    """Hash table with separate chaining. Average O(1) get/put."""

    def __init__(self, capacity=16):
        self._buckets = [[] for _ in range(capacity)]
        self._size = 0

    def _bucket(self, key):
        return self._buckets[hash(key) % len(self._buckets)]

    def put(self, key, value):
        bucket = self._bucket(key)
        for pair in bucket:
            if pair[0] == key:
                pair[1] = value
                return
        bucket.append([key, value])
        self._size += 1
        if self._size > 0.75 * len(self._buckets):
            self._resize()

    def get(self, key, default=None):
        for k, v in self._bucket(key):
            if k == key:
                return v
        return default

    def increment(self, key, by=1):
        self.put(key, self.get(key, 0) + by)

    def _resize(self):
        old = self._buckets
        self._buckets = [[] for _ in range(2 * len(old))]
        for bucket in old:
            for pair in bucket:
                self._bucket(pair[0]).append(pair)

    def items(self):
        for bucket in self._buckets:
            for k, v in bucket:
                yield k, v

    def __contains__(self, key):
        return any(k == key for k, _ in self._bucket(key))

    def __len__(self):
        return self._size


class Trie:
    """Token-level trie. Each edge is one word key, so phrases share prefixes.

    A text position may match several keys (its spelling, its verb lemma...),
    so the search explores every matching edge and keeps the longest phrase.
    """

    class _Node:
        __slots__ = ("children", "value")

        def __init__(self):
            self.children = HashMap(4)
            self.value = None

    def __init__(self):
        self.root = self._Node()
        self.size = 0

    def insert(self, keys, value):
        node = self.root
        for key in keys:
            child = node.children.get(key)
            if child is None:
                child = self._Node()
                node.children.put(key, child)
            node = child
        if node.value is None:
            self.size += 1
        node.value = value

    def longest_match(self, key_options, start):
        """key_options[i] lists the keys for word i. Returns (end, value) or None."""
        best = None
        stack = [(self.root, start)]
        while stack:
            node, i = stack.pop()
            if node.value is not None and (best is None or i > best[0]):
                best = (i, node.value)
            if i < len(key_options):
                for key in key_options[i]:
                    child = node.children.get(key)
                    if child is not None:
                        stack.append((child, i + 1))
        return best


class MaxHeap:
    """Binary heap priority queue. push/pop O(log n). Ties: first in, first out."""

    def __init__(self):
        self._a = []
        self._count = 0

    def push(self, priority, item):
        self._a.append((priority, -self._count, item))
        self._count += 1
        i = len(self._a) - 1
        while i and self._a[i][:2] > self._a[(i - 1) // 2][:2]:
            parent = (i - 1) // 2
            self._a[i], self._a[parent] = self._a[parent], self._a[i]
            i = parent

    def pop(self):
        a = self._a
        if not a:
            raise IndexError("pop from an empty heap")
        top, last = a[0], a.pop()
        if a:
            a[0] = last
            i = 0
            while True:
                largest = i
                for c in (2 * i + 1, 2 * i + 2):
                    if c < len(a) and a[c][:2] > a[largest][:2]:
                        largest = c
                if largest == i:
                    break
                a[i], a[largest] = a[largest], a[i]
                i = largest
        return top[0], top[2]

    def __len__(self):
        return len(self._a)


class Graph:
    """Weighted undirected graph on an adjacency map."""

    def __init__(self):
        self.adj = {}

    def add_node(self, u):
        self.adj.setdefault(u, {})

    def add_edge(self, u, v, w=1.0):
        self.add_node(u)
        self.add_node(v)
        self.adj[u][v] = self.adj[u].get(v, 0) + w
        self.adj[v][u] = self.adj[v].get(u, 0) + w

    def pagerank(self, damping=0.85, iterations=40, tol=1e-6):
        """Weighted PageRank, O(iterations * (V + E))."""
        n = len(self.adj)
        if not n:
            return {}
        out = {u: sum(nb.values()) for u, nb in self.adj.items()}
        rank = {u: 1 / n for u in self.adj}
        for _ in range(iterations):
            dangling = sum(rank[u] for u in rank if not out[u]) / n
            new = {
                u: (1 - damping) / n
                + damping * (dangling + sum(rank[v] * w / out[v] for v, w in nb.items()))
                for u, nb in self.adj.items()
            }
            change = sum(abs(new[u] - rank[u]) for u in rank)
            rank = new
            if change < tol:
                break
        return rank


def edit_script(a, b):
    """Levenshtein distance over any two sequences, with traceback.

    Returns (distance, [(op, a_items, b_items)]) where op is one of
    'equal', 'delete', 'insert', 'replace'. O(n*m) time and space.
    """
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        row, prev, x = dp[i], dp[i - 1], a[i - 1]
        for j in range(1, m + 1):
            row[j] = prev[j - 1] if x == b[j - 1] else 1 + min(
                prev[j - 1], prev[j], row[j - 1])

    steps, i, j = [], n, m
    while i or j:
        if i and j and a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i, j = i - 1, j - 1
            steps.append(("equal", [a[i]], [b[j]]))
        elif i and j and dp[i][j] == dp[i - 1][j - 1] + 1:
            i, j = i - 1, j - 1
            steps.append(("replace", [a[i]], [b[j]]))
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
            steps.append(("delete", [a[i]], []))
        else:
            j -= 1
            steps.append(("insert", [], [b[j]]))
    steps.reverse()

    merged = []
    for op, x, y in steps:
        if merged and merged[-1][0] == op:
            merged[-1][1].extend(x)
            merged[-1][2].extend(y)
        else:
            merged.append((op, list(x), list(y)))
    return dp[n][m], merged


def best_path(n, options, step_score, start_state):
    """Viterbi-style dynamic programming over a sequence of n items.

    options(i) yields (consumed, choice): `choice` covers items i..i+consumed-1.
    step_score(state, choice) -> (score, next_state).
    Returns (best total score, list of choices). O(n * states * options).
    """
    layers = [dict() for _ in range(n + 1)]
    layers[0][start_state] = (0.0, None, None)
    for i in range(n):
        if not layers[i]:
            continue
        opts = list(options(i))
        for state, (total, _, _) in layers[i].items():
            for consumed, choice in opts:
                gain, nxt = step_score(state, choice)
                target = layers[i + consumed]
                if nxt not in target or total + gain > target[nxt][0]:
                    target[nxt] = (total + gain, (i, state), choice)
    state = max(layers[n], key=lambda s: layers[n][s][0])
    score, i, path = layers[n][state][0], n, []
    while layers[i][state][1] is not None:
        _, (pi, pstate), choice = layers[i][state]
        path.append(choice)
        i, state = pi, pstate
    return score, path[::-1]
