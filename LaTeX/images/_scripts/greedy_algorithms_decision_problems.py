"""Figures, traces and counts for the deck "Greedy Algorithms and Decision Problems".

Run from the repository root:
    python LaTeX/images/_scripts/greedy_algorithms_decision_problems.py
Needs numpy and Matplotlib. It runs in under a minute and downloads nothing.

Every greedy result is compared with an exhaustive search or with a table.
"""
import heapq
import math
import random
from fractions import Fraction
from itertools import combinations, permutations, product

import numpy as np

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, plt, save, setup

TOPIC = "greedy-algorithms-decision-problems"

# One room, eight requests: start and finish, full hours.
REQUESTS = {"A": (8, 11), "B": (9, 10), "C": (10, 12), "D": (11, 13),
            "E": (12, 14), "F": (13, 15), "G": (14, 16), "H": (15, 18)}
ITEMS = [(10, 60), (20, 100), (30, 120)]                   # weight, value
FREQUENCIES = {"A": 38, "B": 21, "C": 16, "D": 11, "E": 9, "F": 5}
ROADS = {"AB": 2, "BC": 3, "CD": 4, "AD": 5, "AC": 6, "BD": 7}


# Interval selection
def compatible(chosen):
    chosen = sorted(chosen)
    return all(a[1] <= b[0] for a, b in zip(chosen, chosen[1:]))


def greedy(intervals, key):
    """Take intervals in the order of the key whenever they fit."""
    chosen = []
    for x in sorted(intervals, key=key):
        if compatible(chosen + [x]):
            chosen.append(x)
    return chosen


def conflicts(intervals):
    return {x: sum(x[0] < y[1] and y[0] < x[1] for y in intervals) - 1 for x in intervals}


def best_count(intervals):
    """Largest compatible set by exhaustive search."""
    return max(r for r in range(len(intervals) + 1)
               if any(compatible(c) for c in combinations(intervals, r)))


def rules(intervals):
    clash = conflicts(intervals)
    return {"earliest finish": lambda x: (x[1], x[0]), "earliest start": lambda x: (x[0], x[1]),
            "shortest": lambda x: (x[1] - x[0], x[1]), "fewest conflicts": lambda x: (clash[x], x[1])}


def interval_checks():
    chosen = greedy(list(REQUESTS.values()), lambda x: x[1])
    names = [k for k, v in REQUESTS.items() if v in chosen]
    print("room:", names, "| optimum", best_count(list(REQUESTS.values())))
    early = [(0, 10), (1, 3), (4, 6), (7, 9)]
    short = [(0, 5), (4, 7), (6, 11)]
    few = [(0, 3), (3, 6), (6, 9), (9, 12),                # four in a row: the optimum
           (2, 4), (2, 4.1), (2, 4.2), (5, 7), (8, 10), (8, 10.1), (8, 10.2)]
    for label, data, rule in (("earliest start", early, "earliest start"), ("shortest", short, "shortest"),
                              ("fewest conflicts", few, "fewest conflicts")):
        got = greedy(data, rules(data)[rule])
        print(f"failure of {label}: {len(got)} of {best_count(data)}", got)
    valued = {(0, 2): 1, (1, 5): 5, (4, 6): 1}
    best = max((sum(valued[x] for x in c) for r in range(4) for c in combinations(valued, r) if compatible(c)))
    print("with values: greedy", sum(valued[x] for x in greedy(list(valued), lambda x: x[1])), "best", best)


def rules_compare():
    rng, sizes = random.Random(42), (4, 6, 8, 10, 12)
    share = {}
    for n in sizes:
        for _ in range(400):
            data = []
            while len(data) < n:
                s, d = rng.randrange(0, 40), rng.randrange(1, 16)
                if (s, s + d) not in data:
                    data.append((s, s + d))
            best = best_count(data)
            for name, key in rules(data).items():
                got = greedy(data, key)
                assert compatible(got) and (name != "earliest finish" or len(got) == best)
                share.setdefault((name, n), []).append(len(got) == best)
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    for name, colour, mark in (("earliest finish", BLUE, "o"), ("fewest conflicts", CYAN, "D"),
                               ("shortest", ORANGE, "s"), ("earliest start", RED, "^")):
        values = [100 * np.mean(share[name, n]) for n in sizes]
        wide = name == "earliest finish"                     # drawn wider, since two lines almost coincide
        ax.plot(sizes, values, mark + "-", ms=8 if wide else 4, lw=4 if wide else 1.6, color=colour, label=name)
        print(f"optimal in percent, {name}: {np.round(values, 1)}")
    ax.set(xlabel="number of requests", ylabel="optimal answers (percent)", ylim=(0, 108), xticks=sizes)
    ax.legend(loc="lower left", fontsize=7)
    save(fig, TOPIC, "rules_compare")


# Knapsack
def fractional(items, capacity):
    total, room, parts = Fraction(0), capacity, []
    for w, v in sorted(items, key=lambda x: Fraction(x[1], x[0]), reverse=True):
        take = min(w, room)
        total += Fraction(v * take, w)
        room -= take
        parts.append((w, take))
    return total, parts


def whole_greedy(items, capacity):
    total = 0
    for w, v in sorted(items, key=lambda x: Fraction(x[1], x[0]), reverse=True):
        if w <= capacity:
            capacity -= w
            total += v
    return total


def whole_best(items, capacity):
    row = [0] * (capacity + 1)
    for w, v in items:
        for c in range(capacity, w - 1, -1):
            row[c] = max(row[c], row[c - w] + v)
    return row[capacity]


def knapsack():
    print("fractional", *fractional(ITEMS, 50), "| whole greedy", whole_greedy(ITEMS, 50), "| whole best", whole_best(ITEMS, 50))
    for c in product(range(0, 11), range(0, 21), range(0, 31)):      # whole units of every item
        if sum(c) == 50:
            assert 6 * c[0] + 5 * c[1] + 4 * c[2] <= 240
    print("bad case, W = 100:", whole_greedy([(1, 2), (100, 100)], 100), whole_best([(1, 2), (100, 100)], 100))
    rng, sizes, plain, fixed = random.Random(42), (3, 5, 10, 20, 40), {}, {}
    for n in sizes:
        for _ in range(500):
            items = [(rng.randint(1, 50), rng.randint(1, 50)) for _ in range(n)]
            capacity = max(50, sum(w for w, _ in items) // 3)
            best, got = whole_best(items, capacity), whole_greedy(items, capacity)
            better = max(got, max(v for _, v in items))
            assert got <= best <= fractional(items, capacity)[0] and 2 * better >= best
            plain.setdefault(n, []).append(got / best)
            fixed.setdefault(n, []).append(better / best)
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    ax.plot(sizes, [100 * np.mean(plain[n]) for n in sizes], "o-", ms=4, color=BLUE, label="mean of 500 instances")
    ax.plot(sizes, [100 * min(plain[n]) for n in sizes], "s-", ms=4, color=RED, label="worst of 500 instances")
    ax.axhline(100, color=GRAY, lw=0.8, ls=":")
    ax.set(xlabel="number of items", ylabel="greedy value (percent of best)", xscale="log", ylim=(0, 108))
    ax.set_xticks(sizes, sizes)
    ax.minorticks_off()
    ax.legend(loc="lower right")
    save(fig, TOPIC, "whole_items")
    for n in sizes:
        print(f"whole items n {n:2}: mean {np.mean(plain[n]):.3f} worst {min(plain[n]):.3f} | optimal in "
              f"{100 * np.mean(np.isclose(plain[n], 1)):.0f} percent")


# Huffman codes
def huffman(freq):
    heap, log = [(f, s) for s, f in freq.items()], []
    heapq.heapify(heap)
    depth = dict.fromkeys(freq, 0)
    while len(heap) > 1:
        (f, x), (g, y) = heapq.heappop(heap), heapq.heappop(heap)
        for s in x + y:
            depth[s] += 1
        log.append((x, f, y, g, f + g))
        heapq.heappush(heap, (f + g, x + y))
    return depth, log


def best_lengths(freq):
    """Smallest weighted length over all code lengths that fit in a binary tree (Kraft's inequality)."""
    f = sorted(freq.values(), reverse=True)
    return min(sum(a * b for a, b in zip(f, lengths)) for lengths in product(range(1, len(f)), repeat=len(f))
               if sum(Fraction(1, 2 ** k) for k in lengths) <= 1)


def codes():
    depth, log = huffman(FREQUENCIES)
    total = sum(FREQUENCIES[s] * d for s, d in depth.items())
    print("Huffman lengths", depth, "| weighted length", total, "| best", best_lengths(FREQUENCIES))
    for step in log:
        print("  merge", step)
    assert total == sum(step[-1] for step in log) == best_lengths(FREQUENCIES)
    rng = random.Random(42)
    for _ in range(40):
        freq = {s: rng.randint(1, 30) for s in "ABCDE"}
        d, steps = huffman(freq)
        assert sum(freq[s] * d[s] for s in freq) == sum(x[-1] for x in steps) == best_lengths(freq)
    code = {"A": "0", "C": "100", "B": "101", "D": "111", "F": "1100", "E": "1101"}
    assert {s: len(c) for s, c in code.items()} == depth
    assert not any(a != b and code[b].startswith(code[a]) for a in code for b in code)
    print("FACADE ->", " ".join(code[s] for s in "FACADE"), sum(len(code[s]) for s in "FACADE"), "bits")


# Decision questions and encoding length
def weight(a, b):
    return ROADS["".join(sorted(a + b))]


def decisions():
    tours = {("A",) + p: sum(weight(a, b) for a, b in zip(("A",) + p, p + ("A",))) for p in permutations("BCD")}
    print("tours", {"".join(k): v for k, v in tours.items()})
    trees = []
    for edges in combinations(ROADS, 3):
        seen = {"A"}
        for _ in range(3):
            seen |= {x for e in edges if set(e) & seen for x in e}
        if len(seen) == 4:
            trees.append((sum(ROADS[e] for e in edges), edges))
    print("trees", len(trees), "smallest", min(trees), "| smallest tour", min(tours.values()))
    low, high, asked = 0, sum(ROADS.values()), []
    while low < high:
        middle = (low + high) // 2
        answer = min(tours.values()) <= middle
        asked.append((middle, "yes" if answer else "no"))
        low, high = (low, middle) if answer else (middle + 1, high)
    print("binary search over B from 0 to", sum(ROADS.values()), asked, "->", low)
    left = set(ROADS)
    for e in list(ROADS):
        ok = any(v <= low and all("".join(sorted(a + b)) in left - {e} for a, b in zip(t, t[1:] + ("A",)))
                 for t, v in tours.items())
        print(f"  without {e}: {'yes, drop it' if ok else 'no, keep it'}")
        left -= {e} if ok else set()
    print("tour edges", sorted(left))
    numbers, T = [3, 5, 8, 13, 21], 29
    print("subset sum", numbers, T, [c for r in range(6) for c in combinations(numbers, r) if sum(c) == T],
          "| 28:", [c for r in range(6) for c in combinations(numbers, r) if sum(c) == 28])


def extra_checks():
    """Coins, shortest job first, rooms, growth in one hour, two alphabets."""
    def fewest(coins, amount):
        best = [0] + [math.inf] * amount
        for a in range(1, amount + 1):
            best[a] = 1 + min(best[a - c] for c in coins if c <= a)
        return best

    def largest_first(coins, amount):
        used = 0
        for c in sorted(coins, reverse=True):
            used, amount = used + amount // c, amount % c
        return used

    wrong = {c: [a for a in range(1, 200) if largest_first(c, a) != fewest(c, 199)[a]][:4] for c in ((1, 5, 10), (1, 3, 4))}
    print("coin rule is wrong for the amounts", wrong)
    jobs = {p: sum(sum(p[:i + 1]) for i in range(3)) for p in permutations((6, 2, 4))}
    print("sums of finish times", jobs)
    assert min(jobs, key=jobs.get) == (2, 4, 6)
    rooms, free = {}, []
    for name, (s, f) in sorted(REQUESTS.items(), key=lambda x: x[1]):
        room = heapq.heappop(free)[1] if free and free[0][0] <= s else len(free) + 1
        heapq.heappush(free, (f, room))
        rooms.setdefault(room, []).append(name)
    print("rooms", rooms, "| largest overlap", max(sum(s <= t < f for s, f in REQUESTS.values()) for t in range(8, 18)))
    for speed in (10 ** 9, 10 ** 12):
        budget, k = 3600 * speed, 1
        while math.factorial(k + 1) <= budget:
            k += 1
        cube = next(c for c in range(int(budget ** (1 / 3)) + 2, 0, -1) if c ** 3 <= budget)
        print("one hour at", f"{speed:.0e}:", f"{budget:.1e}", math.isqrt(budget), cube, budget.bit_length() - 1, k)
    for freq in ([1] * 8, [1, 1, 2, 4, 8, 16, 32, 64]):
        depth, _ = huffman(dict(zip("ABCDEFGH", freq)))
        print("mean bits", freq, round(sum(f * d for f, d in zip(freq, depth.values())) / sum(freq), 3), list(depth.values()))


def bits(value):
    return int(value).bit_length()


def table_cost():
    n = 40
    for T in (784, 10 ** 3, 10 ** 6, 10 ** 9, 10 ** 12, 10 ** 18):
        assert bits(T) == math.floor(math.log2(T)) + 1
        cells = (n + 1) * (T + 1)
        print(f"T {T:>20,}: {bits(T):3} bits, {cells:.3g} cells, {cells / 1e9:.3g} s at 1e9 cells per second, "
              f"{cells / 1e9 / 3.156e7:.3g} years")
    b = np.arange(4, 65)
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    ax.plot(b, (n + 1) * 2.0 ** b, color=RED, label=r"table: $(n+1)(T+1)$ cells, $T = 2^b - 1$")
    ax.plot(b, ((n + 1) * b) ** 3.0, color=BLUE, label=r"cube of the input length")
    ax.plot(b, (n + 1) * b, color=GREEN, ls="--", label=r"input length, $(n+1)\,b$ bits")
    ax.set(xlabel="bits $b$ of each number", ylabel="steps", yscale="log", xlim=(4, 64), ylim=(50, 1e22))
    ax.legend(loc="upper left", fontsize=7)
    save(fig, TOPIC, "numeric_target")
    cross = next(int(k) for k in b if (n + 1) * 2.0 ** k > ((n + 1) * k) ** 3)
    print("table above the cube from b =", cross, "for n = 40")


if __name__ == "__main__":
    setup()
    interval_checks()
    rules_compare()
    knapsack()
    codes()
    decisions()
    extra_checks()
    table_cost()
