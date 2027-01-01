"""Figures, checks and counts for the deck "NP-Completeness and Reductions".

Run from the repository root:
    python LaTeX/images/_scripts/np_completeness_reductions.py
Needs numpy and Matplotlib. It runs in about a minute and downloads nothing.

Four reductions are compared with exhaustive search on small inputs: CLIQUE to
VERTEX-COVER, HAM-CYCLE to TOUR, and VERTEX-COVER to the choice of actions and of features.
"""
import math
import random
from itertools import combinations, permutations

import numpy as np

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, plt, save, setup

TOPIC = "np-completeness-reductions"


def graph(n, chance, rng):
    return n, {(u, v) for u, v in combinations(range(n), 2) if rng.random() < chance}


def complement(g):
    n, edges = g
    return n, set(combinations(range(n), 2)) - edges


def is_clique(g, s):
    return all(p in g[1] for p in combinations(sorted(s), 2))


def is_cover(g, s):
    return all(u in s or v in s for u, v in g[1])


def has(g, k, test):
    return any(test(g, set(s)) for s in combinations(range(g[0]), k))


# The reduction from CLIQUE to VERTEX-COVER
def clique_to_cover():
    names = "ABCD"
    g = (4, {(0, 1), (0, 2), (1, 2), (2, 3)})
    h = complement(g)
    print("G:", ["".join(names[x] for x in e) for e in sorted(g[1])], "| complement:",
          ["".join(names[x] for x in e) for e in sorted(h[1])])
    for k in range(5):
        cliques = ["".join(names[x] for x in s) for s in combinations(range(4), k) if is_clique(g, s)]
        covers = ["".join(names[x] for x in s) for s in combinations(range(4), 4 - k) if is_cover(h, set(s))]
        print(f"  k = {k}: cliques {cliques} | covers of size {4 - k}: {covers}")
    rng, checked = random.Random(42), 0
    for _ in range(300):
        g = graph(rng.randint(1, 7), rng.random(), rng)
        n, h = g[0], complement(g)
        for k in range(n + 1):
            assert has(g, k, is_clique) == has(h, n - k, is_cover)
            for s in combinations(range(n), k):
                assert is_clique(g, s) == is_cover(h, set(range(n)) - set(s))
            checked += 1
    print("CLIQUE to VERTEX-COVER:", checked, "questions agree")


def hamilton_to_tour():
    """Weight 1 for an edge and 2 for a missing edge, bound n."""
    agree, yes = 0, 0
    for n in (3, 4, 5):
        pairs = list(combinations(range(n), 2))
        for mask in range(2 ** len(pairs)):
            edges = {p for i, p in enumerate(pairs) if mask >> i & 1}
            cost = [sum(1 if tuple(sorted(e)) in edges else 2 for e in zip((0,) + p, p + (0,)))
                    for p in permutations(range(1, n))]
            cycle = any(all(tuple(sorted(e)) in edges for e in zip((0,) + p, p + (0,))) for p in permutations(range(1, n)))
            assert cycle == (min(cost) <= n)
            agree, yes = agree + 1, yes + cycle
    print("HAM-CYCLE to TOUR:", agree, "graphs agree,", yes, "with a cycle")


def cover_to_features():
    """One positive example for each edge, one negative example with zeros only."""
    rng, checked = random.Random(42), 0
    for _ in range(200):
        g = graph(rng.randint(2, 6), rng.random(), rng)
        n = g[0]
        rows = [(tuple(int(x in e) for x in range(n)), 1) for e in g[1]] + [((0,) * n, 0)]
        goals = {v: {e for e in g[1] if v in e} for v in range(n)}
        for k in range(n + 1):
            features = any(not any(a[1] != b[1] and all(a[0][f] == b[0][f] for f in s) for a, b in combinations(rows, 2))
                           for s in combinations(range(n), k))
            actions = any(set().union(*(goals[v] for v in s)) == g[1] for s in combinations(range(n), k))
            assert has(g, k, is_cover) == features == actions
            checked += 1
    print("VERTEX-COVER to FEATURE-SUBSET and to ACTION-CHOICE:", checked, "questions agree")
    actions = {"a": {1, 3, 5}, "b": {2, 4, 6}, "c": {1, 2, 3, 4}}
    left, order = set(range(1, 7)), []
    while left:
        pick = max(actions, key=lambda a: len(actions[a] & left))
        order.append(pick)
        left -= actions[pick]
    print("greedy choice of actions:", order, "| best: a, b")


# What exhaustive search costs
def growth():
    second, year = 1e9, 3.156e7
    for n in (10, 15, 20, 25, 30, 40, 60, 80):
        subsets, tours = 2 ** n, math.factorial(n - 1) // 2
        print(f"n {n:2}: subsets {subsets:.3g} ({subsets / second:.3g} s, {subsets / second / year:.3g} years) | "
              f"tours {tours:.4g} ({tours / second:.3g} s, {tours / second / year:.3g} years)")
    print("subsets of 5 from 100 features:", math.comb(100, 5), "| of 10:", f"{math.comb(100, 10):.3g}")
    n = np.arange(3, 61)
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    ax.plot(n, [math.factorial(k - 1) / 2 for k in n], color=RED, label="tours, $(n-1)!/2$")
    ax.plot(n, 2.0 ** n, color=ORANGE, label="subsets, $2^n$")
    ax.plot(n, n ** 3.0, color=BLUE, label="$n^3$")
    ax.axhline(1e9 * 86400, color=GRAY, lw=0.9, ls="--")
    ax.text(20.5, 2.2e14, "one day at $10^9$ per second", ha="left", fontsize=7, color=GRAY)
    print(f"tours for n = 60: {math.factorial(59) / 2:.3g}")
    ax.annotate("", (28.3, 9e24), (28.3, 5e22), arrowprops=dict(arrowstyle="->", color=RED, lw=1))
    ax.text(29.3, 4e23, r"up to $7 \times 10^{79}$ at $n = 60$", color=RED, fontsize=7, va="center")
    ax.set(xlabel="$n$", ylabel="candidates or steps", yscale="log", ylim=(1, 1e25), xlim=(3, 60))
    ax.legend(loc=(0.66, 0.22), fontsize=7)
    save(fig, TOPIC, "exhaustive_growth")


# Vertex cover: branching, a matching, trees
def branch(edges, k, count):
    """Is there a cover with at most k vertices? One end of the first edge must be taken."""
    count[0] += 1
    if not edges:
        return set()
    if k == 0:
        return None
    u, v = min(edges)
    for x in (u, v):
        rest = branch({e for e in edges if x not in e}, k - 1, count)
        if rest is not None:
            return rest | {x}
    return None


def smallest_cover(edges):
    nodes = [0]
    for k in range(len(edges) + 1):
        found = branch(edges, k, nodes)
        if found is not None:
            return found, nodes[0]


def matching_cover(edges):
    cover = set()
    for u, v in sorted(edges):
        if u not in cover and v not in cover:
            cover |= {u, v}
    return cover


def degree_cover(edges):
    edges, cover = set(edges), set()
    while edges:
        ends = [x for e in edges for x in e]
        x = max(sorted(set(ends)), key=ends.count)
        cover.add(x)
        edges = {e for e in edges if x not in e}
    return cover


def tree_cover(edges):
    """Take the neighbour of a leaf, remove its edges, repeat."""
    edges, cover = set(edges), set()
    while edges:
        ends = [x for e in edges for x in e]
        leaf = next(x for x in ends if ends.count(x) == 1)
        e = next(e for e in edges if leaf in e)
        x = e[0] if e[1] == leaf else e[1]
        cover.add(x)
        edges = {e for e in edges if x not in e}
    return cover


def covers():
    rng, sizes, ratio, nodes = random.Random(42), (10, 15, 20, 25, 30), {}, {}
    for n in sizes:
        for _ in range(60):
            _, edges = graph(n, 3 / (n - 1), rng)
            best, visited = smallest_cover(edges)
            assert is_cover((n, edges), best)
            nodes.setdefault(n, []).append(visited)
            for name, rule in (("matching", matching_cover), ("degree", degree_cover)):
                got = rule(edges)
                assert is_cover((n, edges), got) and (name == "degree" or len(got) <= 2 * len(best))
                ratio.setdefault((name, n), []).append(len(got) / len(best))
    for n in sizes:
        print(f"cover n {n}: branching nodes mean {np.mean(nodes[n]):.0f} max {max(nodes[n])} | 2^n {2 ** n:,} | matching ratio "
              f"{np.mean(ratio['matching', n]):.2f} worst {max(ratio['matching', n]):.2f} | degree {np.mean(ratio['degree', n]):.3f} "
              f"worst {max(ratio['degree', n]):.2f}")
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    ax.axhline(2, color=GRAY, lw=1, ls="--")
    ax.text(20, 2.05, "guarantee for the matching", ha="center", fontsize=7, color=GRAY)
    for name, colour, label in (("matching", RED, "both ends of each matching edge"), ("degree", BLUE, "largest degree first")):
        ax.plot(sizes, [max(ratio[name, n]) for n in sizes], "s--", ms=4, lw=1, color=colour, label=label + ", worst")
        ax.plot(sizes, [np.mean(ratio[name, n]) for n in sizes], "o-", ms=4, color=colour, label=label + ", mean")
    ax.set(xlabel="vertices", ylabel="size relative to the smallest", ylim=(0.95, 2.95), xticks=sizes)
    ax.legend(loc="upper left", fontsize=6.5)
    save(fig, TOPIC, "cover_ratio")
    for _ in range(300):
        n = rng.randint(2, 14)
        edges = {(rng.randrange(v), v) for v in range(1, n)}
        assert len(tree_cover(edges)) == len(smallest_cover(edges)[0])
    print("trees: the leaf rule is optimal in 300 random trees")


# Tours in the plane
def best_tour(d):
    """Shortest tour by dynamic programming over subsets."""
    n = len(d)
    cost = {(1 << j, j): d[0][j] for j in range(1, n)}
    for size in range(2, n):
        for s in combinations(range(1, n), size):
            mask = sum(1 << j for j in s)
            for j in s:
                cost[mask, j] = min(cost[mask ^ 1 << j, i] + d[i][j] for i in s if i != j)
    full = 2 ** n - 2
    return min(cost[full, j] + d[j][0] for j in range(1, n))


def length(t, d):
    return sum(d[a][b] for a, b in zip(t, t[1:] + t[:1]))


def nearest(d):
    t, left = [0], set(range(1, len(d)))
    while left:
        t.append(min(left, key=lambda j: d[t[-1]][j]))
        left.remove(t[-1])
    return t


def double_tree(d):
    """Preorder of a smallest spanning tree."""
    n, children, key = len(d), {i: [] for i in range(len(d))}, {j: (d[0][j], 0) for j in range(1, len(d))}
    total = 0
    while key:
        j = min(key, key=key.get)
        w, parent = key.pop(j)
        total += w
        children[parent].append(j)
        for i in key:
            key[i] = min(key[i], (d[j][i], j))
    order, stack = [], [0]
    while stack:
        x = stack.pop()
        order.append(x)
        stack += reversed(children[x])
    return order, total


def two_opt(t, d):
    better = True
    while better:
        better = False
        for i, j in combinations(range(1, len(t)), 2):
            new = t[:i] + t[i:j + 1][::-1] + t[j + 1:]
            if length(new, d) < length(t, d) - 1e-12:
                t, better = new, True
    return t


def tours():
    rng, ratio = np.random.default_rng(42), {}
    for _ in range(100):
        p = rng.random((11, 2))
        d = np.linalg.norm(p[:, None] - p[None], axis=2).tolist()
        best = best_tour(d)
        order, tree = double_tree(d)
        near = nearest(d)
        assert tree <= best + 1e-9 and length(order, d) <= 2 * tree + 1e-9
        for name, t in (("nearest neighbour", near), ("tree walk", order), ("2-opt", two_opt(near, d))):
            assert sorted(t) == list(range(11)) and length(t, d) >= best - 1e-9
            ratio.setdefault(name, []).append(length(t, d) / best)
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    for name, colour in (("2-opt", GREEN), ("nearest neighbour", ORANGE), ("tree walk", RED)):
        r = np.sort(ratio[name])
        ax.step(r, np.arange(1, 101), where="post", color=colour, label=name)
        print(f"tour {name}: mean {r.mean():.3f}, worst {r.max():.3f}, optimal in {np.sum(r < 1 + 1e-9)} of 100")
    ax.set(xlabel="length relative to the shortest tour", ylabel="instances at or below (of 100)", xlim=(0.99, 1.6), ylim=(0, 102))
    ax.legend(loc="lower right")
    save(fig, TOPIC, "tour_heuristics")


if __name__ == "__main__":
    setup()
    clique_to_cover()
    hamilton_to_tour()
    cover_to_features()
    growth()
    covers()
    tours()
