"""Figures, traces and counted costs for the deck "Graph Representation and Traversal".

Run from the repository root:
    python LaTeX/images/_scripts/graph_traversal_topological_sort.py
Needs numpy and Matplotlib. It runs in under a minute and downloads nothing.

Every cost is a count made by running the algorithm. An entry is one cell of an
adjacency matrix or one element of an adjacency list that a traversal reads.
"""
import random
from collections import deque
from itertools import permutations

import numpy as np

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, plt, save, setup

TOPIC = "graph-traversal-topological-sort"

# Eight buildings and ten walkways (undirected).
CAMPUS = ["AB", "AC", "BD", "CD", "CE", "DF", "EF", "EG", "FH", "GH"]
# Six web pages and nine links (directed).
PAGES = ["AB", "AC", "BC", "BD", "CA", "DC", "ED", "EF", "FE"]
# Eight courses and eight requirements (directed, without a cycle).
COURSES = [("Calculus", "Probability"), ("Discrete", "Structures"), ("Linear", "Learning"), ("Linear", "Vision"),
           ("Probability", "Learning"), ("Programming", "Structures"), ("Structures", "Learning"), ("Learning", "Vision")]


def lists(edges, directed, vertices=()):
    """Adjacency lists in alphabetical order."""
    adj = {v: [] for v in sorted({*vertices, *(x for e in edges for x in e)})}
    for u, v in edges:
        adj[u].append(v)
        if not directed:
            adj[v].append(u)
    return {v: sorted(w) for v, w in adj.items()}


def bfs(adj, source):
    """Distances, parents and a log of (vertex removed, vertices found, queue after)."""
    dist, parent, queue, log = {source: 0}, {source: None}, deque([source]), []
    while queue:
        u = queue.popleft()
        found = []
        for v in adj[u]:
            if v not in dist:
                dist[v], parent[v] = dist[u] + 1, u
                queue.append(v)
                found.append(v)
        assert not queue or dist[queue[-1]] - dist[queue[0]] in (0, 1)
        log.append((u, found, list(queue)))
    return dist, parent, log


def all_pairs(adj):
    """Hop distances by repeated relaxation, used as an independent check."""
    names = list(adj)
    d = {(u, v): 0 if u == v else float("inf") for u in names for v in names}
    for u in names:
        for v in adj[u]:
            if u != v:
                d[u, v] = 1
    for k in names:
        for u in names:
            for v in names:
                d[u, v] = min(d[u, v], d[u, k] + d[k, v])
    return d


def dfs(adj, order=None):
    """Discovery and finish times, parents, and the class of every directed edge."""
    start, finish, parent, kind, clock = {}, {}, {}, {}, 0

    def visit(u):
        nonlocal clock
        clock += 1
        start[u] = clock
        for v in adj[u]:
            if v not in start:
                parent[v] = u
                kind[u, v] = "tree"
                visit(v)
            elif v not in finish:
                kind[u, v] = "back"
            else:
                kind[u, v] = "forward" if start[u] < start[v] else "cross"
        clock += 1
        finish[u] = clock

    for s in order or adj:
        if s not in start:
            parent[s] = None
            visit(s)
    return start, finish, parent, kind


def dfs_stack(adj):
    """The same traversal with an explicit stack of (vertex, position in its list)."""
    start, finish, clock, largest = {}, {}, 0, 0
    for s in adj:
        if s in start:
            continue
        clock += 1
        start[s] = clock
        stack = [[s, 0]]
        while stack:
            largest = max(largest, len(stack))
            u, i = stack[-1]
            if i < len(adj[u]):
                stack[-1][1] += 1
                v = adj[u][i]
                if v not in start:
                    clock += 1
                    start[v] = clock
                    stack.append([v, 0])
            else:
                stack.pop()
                clock += 1
                finish[u] = clock
    return start, finish, largest


def push_all(adj, source, mark_on_push):
    """Visiting order when all unmarked neighbours are pushed at once."""
    marked, stack, order, largest = ({source} if mark_on_push else set()), [source], [], 1
    while stack:
        u = stack.pop()
        if not mark_on_push:
            if u in marked:
                continue
            marked.add(u)
        order.append(u)
        for v in reversed(adj[u]):
            if v not in marked:
                if mark_on_push:
                    marked.add(v)
                stack.append(v)
        largest = max(largest, len(stack))
    return order, largest


def kahn(adj):
    """Topological order by removing vertices without incoming edges, and the largest-first log."""
    degree = {v: 0 for v in adj}
    for u in adj:
        for v in adj[u]:
            degree[v] += 1
    ready, order, log = deque(v for v in adj if degree[v] == 0), [], []
    first = dict(degree)
    while ready:
        u = ready.popleft()
        order.append(u)
        for v in adj[u]:
            degree[v] -= 1
            if degree[v] == 0:
                ready.append(v)
        log.append((u, list(ready)))
    return order, first, log


def traces():
    campus = lists(CAMPUS, False)
    print("campus lists:", campus, "| V", len(campus), "E", len(CAMPUS), "entries", sum(map(len, campus.values())))
    dist, parent, log = bfs(campus, "A")
    print("BFS from A:", dist, parent)
    for row in log:
        print("   ", row)
    reference = all_pairs(campus)
    assert all(dist[v] == reference["A", v] for v in campus)
    # A mark that is set only when a vertex leaves the queue lets copies in.
    queue, done, added = deque(["A"]), set(), 1
    while queue:
        u = queue.popleft()
        if u in done:
            continue
        done.add(u)
        for v in campus[u]:
            if v not in done:
                queue.append(v)
                added += 1
    print("campus, marked on removal: vertices added to the queue", added, "instead of", len(campus))

    pages = lists(PAGES, True)
    start, finish, parent, kind = dfs(pages)
    print("pages lists:", pages)
    print("DFS times:", {v: (start[v], finish[v]) for v in pages}, parent)
    print("DFS edges:", {a + b: k for (a, b), k in kind.items()})
    for (u, v), k in kind.items():
        inside = start[u] < start[v] and finish[v] < finish[u]
        outside = start[v] < start[u] and finish[u] < finish[v]
        assert (k in ("tree", "forward")) == inside and (k == "back") == outside
    s2, f2, largest = dfs_stack(pages)
    assert (s2, f2) == (start, finish)
    print("explicit stack gives the same times; largest stack", largest)
    print("push all, mark on removal:", push_all(pages, "A", False), "| mark on push:", push_all(pages, "A", True),
          "| recursive order:", sorted((v for v in start if start[v] < start["E"]), key=start.get))
    times = dfs(campus)[0]
    print("campus: push all, mark on push", push_all(campus, "A", True), "| mark on removal", push_all(campus, "A", False),
          "| recursive order", sorted(campus, key=times.get))

    courses = lists(COURSES, True)
    start, finish, _, kind = dfs(courses)
    order = sorted(courses, key=finish.get, reverse=True)
    print("courses:", courses)
    print("DFS times:", {v: (start[v], finish[v]) for v in courses}, "|", set(kind.values()))
    print("reverse finish order:", order)
    place = {v: i for i, v in enumerate(order)}
    assert all(place[u] < place[v] for u, v in COURSES)
    k_order, degree, log = kahn(courses)
    place = {v: i for i, v in enumerate(k_order)}
    assert all(place[u] < place[v] for u, v in COURSES) and len(k_order) == len(courses)
    print("in-degrees:", degree)
    print("Kahn:", k_order)
    for row in log:
        print("   ", row)
    names = list(courses)
    valid = sum(all(p.index(u) < p.index(v) for u, v in COURSES) for p in permutations(names))
    print("topological orders of the course graph:", valid)
    cyclic = lists(COURSES + [("Vision", "Programming")], True)
    _, _, parent, kind = dfs(cyclic)
    print("with Vision to Programming:", {e for e, k in kind.items() if k == "back"}, "| Kahn outputs", kahn(cyclic)[0], "| parents", parent)


def random_checks():
    rng = random.Random(42)
    for _ in range(400):
        n = rng.randint(1, 7)
        names = "ABCDEFG"[:n]
        edges = [(u, v) for u in names for v in names if u != v and rng.random() < 0.25]
        adj = lists(edges, True, names)
        start, finish, _, kind = dfs(adj)
        assert dfs_stack(adj)[:2] == (start, finish)
        ref = all_pairs(adj)
        cyclic = any(ref[u, v] < float("inf") and ref[v, u] < float("inf") for u in names for v in names if u < v)
        assert ("back" in kind.values()) == cyclic == (len(kahn(adj)[0]) < n)
        if not cyclic:
            assert all(finish[u] > finish[v] for u, v in edges)
        for s in names:
            dist = bfs(adj, s)[0]
            assert all(dist.get(v, float("inf")) == ref[s, v] for v in names)
    print("400 random graphs: BFS distances, DFS with a stack, cycle test and orders agree")


def storage(n=1000):
    """Entries stored for an undirected graph: V + 2E references in lists, V^2 cells in a matrix."""
    top = n * (n - 1) // 2
    share = np.linspace(0, 1, 200)
    edges = share * top
    fig, ax = plt.subplots(figsize=(4.3, 2.7))
    ax.plot(share * 100, (n + 2 * edges) * 8 / 1e6, color=BLUE, label="lists, 8 bytes per entry")
    ax.axhline(n * n * 8 / 1e6, color=RED, label="matrix, 8 bytes per cell")
    ax.axhline(n * n / 1e6, color=ORANGE, ls="--", label="matrix, 1 byte per cell")
    ax.axhline(n * n / 8 / 1e6, color=GREEN, ls=":", label="matrix, 1 bit per cell")
    ax.set(xlabel="edges present, percent of all pairs", ylabel="megabytes", ylim=(0, 12.5), xlim=(0, 100))
    ax.legend(loc="upper left", ncol=1, fontsize=7.5)
    save(fig, TOPIC, "storage")
    for bytes_per_cell, name in ((8, "8 bytes"), (1, "1 byte"), (1 / 8, "1 bit")):
        e = (n * n * bytes_per_cell / 8 - n) / 2
        print("storage, n 1000: lists are smaller than a matrix with", name, "up to", round(e), "edges,", round(100 * e / top, 2), "percent")


def scan_cost(degree=8):
    rng = np.random.default_rng(42)
    ns = [64, 128, 256, 512, 1024, 2048]
    by_list, by_matrix = [], []
    for n in ns:
        seen = np.zeros((n, n), dtype=bool)
        want = n * degree // 2
        while np.count_nonzero(seen) < 2 * want:
            u, v = rng.integers(n, size=2)
            if u != v:
                seen[u, v] = seen[v, u] = True
        reads = {"list": 0, "matrix": 0}
        adj = [np.flatnonzero(row) for row in seen]
        for name in reads:
            marked = np.zeros(n, dtype=bool)
            for s in range(n):
                if marked[s]:
                    continue
                marked[s] = True
                queue = deque([s])
                while queue:
                    u = queue.popleft()
                    near = adj[u] if name == "list" else np.flatnonzero(seen[u])
                    reads[name] += len(near) if name == "list" else n
                    for v in near:
                        if not marked[v]:
                            marked[v] = True
                            queue.append(v)
        assert reads == {"list": 2 * want, "matrix": n * n}
        by_list.append(reads["list"])
        by_matrix.append(reads["matrix"])
    fig, ax = plt.subplots(figsize=(4.3, 2.7))
    ax.loglog(ns, by_matrix, "o-", color=RED, label="matrix: cells read, $V^2$")
    ax.loglog(ns, by_list, "s-", color=BLUE, label="lists: entries read, $2E = 8V$")
    ax.set(xlabel="vertices $V$", ylabel="reads in one complete BFS", ylim=(200, 8e7))
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.legend(loc="upper left")
    save(fig, TOPIC, "scan_cost")
    print("scan cost:", list(zip(ns, by_list, by_matrix)))


def intervals():
    start, finish, parent, _ = dfs(lists(PAGES, True))
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    depth = {}
    for v in sorted(start, key=start.get):
        depth[v] = 0 if parent[v] is None else depth[parent[v]] + 1
        y = -depth[v]
        ax.add_patch(plt.Rectangle((start[v], y), finish[v] - start[v], 0.72, fc="#DCE7F1", ec=BLUE, lw=1.2))
        ax.text((start[v] + finish[v]) / 2, y + 0.36, v, ha="center", va="center", fontsize=10)
        ax.text(start[v] + 0.06, y + 0.36, str(start[v]), ha="left", va="center", fontsize=7, color=RED)
        ax.text(finish[v] - 0.06, y + 0.36, str(finish[v]), ha="right", va="center", fontsize=7, color=RED)
    ax.set(xlim=(0.7, 12.3), ylim=(-2.1, 0.95), xlabel="time", xticks=range(1, 13), yticks=[])
    ax.spines["left"].set_visible(False)
    save(fig, TOPIC, "intervals")


if __name__ == "__main__":
    setup()
    traces()
    random_checks()
    storage()
    scan_cost()
    intervals()
