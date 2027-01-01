"""Figures and counted costs for the deck "Search and Exact String Matching".

Run from the repository root:
    python LaTeX/images/_scripts/search_exact_string_matching.py
Needs numpy and Matplotlib. It runs in under a minute and downloads nothing.

Every cost is a count made by running the algorithm:
    key comparisons        two keys of an array are compared
    character comparisons  one text character meets one pattern character
    updates                the fingerprint of a window is computed from the last one
"""
import math
import random
from bisect import bisect_left, bisect_right

import numpy as np

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, plt, save, setup

TOPIC = "search-exact-string-matching"
SHELF = [3, 8, 12, 12, 12, 19, 25, 31, 31, 40, 47, 52, 58, 63, 70, 88]


# Searching an array

def first_at_least(a, x):
    """Binary search for the first index with a[i] >= x. Returns (index, ranges, probes)."""
    lo, hi, ranges, probes = 0, len(a), [(0, len(a))], []
    while lo < hi:
        mid = (lo + hi) // 2
        probes.append(mid)
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
        ranges.append((lo, hi))
    return lo, ranges, probes


def boundary_cost(a, x):
    """Key comparisons of a search for the boundary, with one equality test at the end."""
    i, _, probes = first_at_least(a, x)
    return len(probes) + (i < len(a))


def early_exit_cost(a, x):
    """Key comparisons when equality is tested first in every round."""
    lo, hi, cost = 0, len(a), 0
    while lo < hi:
        mid = (lo + hi) // 2
        cost += 1
        if a[mid] == x:
            return cost
        cost += 1
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return cost


def merge_sort(a):
    """Sorted copy and the number of key comparisons."""
    if len(a) < 2:
        return list(a), 0
    k = len(a) // 2
    (x, c), (y, d) = merge_sort(a[:k]), merge_sort(a[k:])
    out, i, j, count = [], 0, 0, c + d
    while i < len(x) and j < len(y):
        count += 1
        if y[j] < x[i]:
            out.append(y[j])
            j += 1
        else:
            out.append(x[i])
            i += 1
    return out + x[i:] + y[j:], count


def search_costs():
    """Mean key comparisons for every size. The table and the plot both use this one sample."""
    rng, costs = random.Random(42), {}
    for n in (64, 256, 1024, 4096, 16384):
        a = list(range(0, 2 * n, 2))
        hits, misses = a, range(-1, 2 * n, 2)
        row = {"sort": float(np.mean([merge_sort(rng.sample(a, n))[1] for _ in range(5)]))}
        for name, cost in (("boundary", boundary_cost), ("early", early_exit_cost)):
            for kind, keys in (("hit", hits), ("miss", misses)):
                row[name, kind] = float(np.mean([cost(a, x) for x in keys]))
        costs[n] = row
    return costs


def search_counts(costs):
    for x in (12, 45, 2, 90):
        i, ranges, probes = first_at_least(SHELF, x)
        assert i == bisect_left(SHELF, x)
        print("shelf: key", x, "| ranges", ranges, "| probes", probes, "| after the last copy", bisect_right(SHELF, x))
    for n, c in costs.items():
        hit, miss = c["boundary", "hit"], c["boundary", "miss"]
        assert (n + 1) / 2 > hit and n > miss      # otherwise sorting never pays
        print(f"n {n:5}: sort {c['sort']:9.0f} | boundary hit {hit:5.2f} miss {miss:5.2f} | early exit hit "
              f"{c['early', 'hit']:5.2f} miss {c['early', 'miss']:5.2f} | break-even hits "
              f"{c['sort'] / ((n + 1) / 2 - hit):5.1f} misses {c['sort'] / (n - miss):5.1f} | 2 log2 n {2 * math.log2(n):.0f}")
    harmonic = sum(1 / i for i in range(1, 1001))
    print("popularity 1/i, n 1000: mean comparisons", round(1000 / harmonic, 1), "| uniform", 500.5)


def search_intervals():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 1.9))
    for ax, x in zip(axes, (12, 45)):
        found, ranges, probes = first_at_least(SHELF, x)
        for row, (lo, hi) in enumerate(ranges):
            for i, v in enumerate(SHELF):
                inside, probe = lo <= i < hi, row < len(probes) and probes[row] == i
                ax.add_patch(plt.Rectangle((i, -row), 0.92, 0.82, fc=RED if probe else "#BFD3E6" if inside else "#F0F1F3", ec="white"))
                ax.text(i + 0.46, -row + 0.4, v, ha="center", va="center", fontsize=7,
                        color="white" if probe else "black" if inside else "#A0A4AA")
        ax.plot([found, found], [-len(ranges) + 1.0, -len(ranges) + 1.82], color=RED, lw=2.2)
        ax.text(0, 1.0, f"query {x}: boundary at index {found}", fontsize=8.5)
        ax.set(xlim=(-0.2, 16.1), ylim=(-len(ranges) + 0.9, 1.6))
        ax.axis("off")
    fig.subplots_adjust(wspace=0.06)
    save(fig, TOPIC, "search_intervals")


def break_even(costs, n=1024):
    sort, hit, miss = costs[n]["sort"], costs[n]["boundary", "hit"], costs[n]["boundary", "miss"]
    q = np.arange(0, 41)
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    ax.plot(q, q * n / 1000, color=ORANGE, label="scan, key missing")
    ax.plot(q, q * (n + 1) / 2 / 1000, color=RED, label="scan, key present")
    ax.plot(q, (sort + q * hit) / 1000, color=BLUE, lw=2.6, label="sort, then search: key present")
    ax.plot(q, (sort + q * miss) / 1000, color=CYAN, lw=1.2, ls="--", label="sort, then search: key missing")
    for scan, search in ((n, miss), ((n + 1) / 2, hit)):
        x = sort / (scan - search)
        ax.plot(x, scan * x / 1000, "o", color="black", ms=4, zorder=5)
    print(f"break-even plot, n {n}: sort {sort:.1f}, hit {hit:.3f}, miss {miss:.3f}")
    ax.set(xlabel="number of queries", ylabel="mean comparisons (thousands)", xlim=(0, 40), ylim=(0, 46))
    ax.legend(loc="upper left", fontsize=7)
    save(fig, TOPIC, "break_even")


# Matching

def naive(text, pattern):
    """All valid shifts and the character comparisons at each shift."""
    n, m, starts, costs = len(text), len(pattern), [], []
    for s in range(n - m + 1):
        k = 0
        while k < m and text[s + k] == pattern[k]:
            k += 1
        costs.append(min(k + 1, m))
        if k == m:
            starts.append(s)
    return starts, costs


def prefix_function(p):
    """pi[q] for q = 1..m (pi[0] is unused), and the character comparisons."""
    pi, k, count = [0] * (len(p) + 1), 0, 0
    for q in range(2, len(p) + 1):
        while True:
            count += 1
            if p[k] == p[q - 1]:
                k += 1
                break
            if k == 0:
                break
            k = pi[k]
        pi[q] = k
    return pi, count


def kmp(text, pattern):
    """All valid shifts, the scan comparisons, and a log of (i, q before, comparisons, q after the character)."""
    pi, _ = prefix_function(pattern)
    m, q, count, starts, log = len(pattern), 0, 0, [], []
    for i, c in enumerate(text):
        before, here = q, 0
        while True:
            here += 1
            if pattern[q] == c:
                q += 1
                break
            if q == 0:
                break
            q = pi[q]
        count += here
        log.append((i, c, before, here, q))
        if q == m:
            starts.append(i - m + 1)
            q = pi[q]
    return starts, count, log


def rabin_karp(text, pattern, modulus, base=256, code=ord):
    """All valid shifts, all fingerprint hits, verification comparisons, and the window fingerprints."""
    n, m = len(text), len(pattern)
    if m > n:
        return [], [], 0, []
    high = pow(base, m - 1, modulus)
    want = have = 0
    for k in range(m):
        want = (base * want + code(pattern[k])) % modulus
        have = (base * have + code(text[k])) % modulus
    starts, hits, count, prints = [], [], 0, []
    for s in range(n - m + 1):
        prints.append(have)
        if have == want:
            hits.append(s)
            k = 0
            while k < m and text[s + k] == pattern[k]:
                k += 1
            count += min(k + 1, m)
            if k == m:
                starts.append(s)
        if s < n - m:
            have = (base * (have - code(text[s]) * high) + code(text[s + m])) % modulus
    return starts, hits, count, prints


def traces():
    text, pattern = "ABABABA", "ABABA"
    print("naive:", naive(text, pattern), "| count() gives", text.count(pattern))
    for p in ("ABABA", "ABAABAB", "AAAAB", "ABCDE"):
        pi, count = prefix_function(p)
        for q in range(1, len(p) + 1):             # the definition, checked directly
            assert pi[q] == max(k for k in range(q) if p[:q].endswith(p[:k]))
        print("prefix function", p, pi[1:], "comparisons", count)
    print("KMP log for", text, kmp(text, pattern))
    print("KMP log for ABAABACABAABAB, ABAABAB:", kmp("ABAABACABAABAB", "ABAABAB"))
    digits = "3141592653"
    print("Rabin-Karp digits, 926, mod 13:", rabin_karp(digits, "926", 13, base=10, code=int), "100 mod 13 =", 100 % 13)
    print("last character only, base 256 mod 256:", [ord(c) % 256 for c in "AB"], rabin_karp("CABDABEAB", "AB", 256)[1])
    # Random checks against slices.
    rng = random.Random(42)
    for _ in range(4000):
        t = "".join(rng.choice("AB") for _ in range(rng.randint(0, 14)))
        p = "".join(rng.choice("AB") for _ in range(rng.randint(1, 5)))
        want = [s for s in range(len(t) - len(p) + 1) if t[s:s + len(p)] == p]
        assert naive(t, p)[0] == kmp(t, p)[0] == rabin_karp(t, p, 7)[0] == want
        assert kmp(t, p)[1] <= 2 * len(t) and prefix_function(p)[1] <= 2 * len(p)
    print("4,000 random checks passed")


def worst_case(n=1000):
    ms = sorted({*range(1, n + 1, 25), 500, n})
    worst = [sum(naive("A" * n, "A" * m)[1]) for m in ms]
    assert worst == [(n - m + 1) * m for m in ms]
    rng = random.Random(42)
    text = "".join(rng.choice("ACGT") for _ in range(n))
    usual = [np.mean([sum(naive(text, "".join(rng.choice("ACGT") for _ in range(m)))[1]) for _ in range(20)]) for m in ms]
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    ax.plot(ms, worst, color=RED, label="text AAA...A, pattern AA...A")
    ax.plot(ms, usual, color=BLUE, label="random letters A, C, G, T")
    ax.set(xlabel="pattern length $m$", ylabel="character comparisons", yscale="log", ylim=(0.8, 6e6), xlim=(0, n))
    ax.legend(loc="upper right")
    save(fig, TOPIC, "worst_case")
    print("naive worst at m = 500:", max(worst), "| random, m = 26:", usual[ms.index(26)], "per shift", usual[ms.index(26)] / (n - 25),
          "| model", (1 - 4.0 ** -26) / (1 - 1 / 4))


def spurious(n=20000, m=8):
    rng = random.Random(42)
    primes = [5, 11, 23, 53, 101, 211, 503, 1009, 2003, 5003, 10007, 100003]
    text = "".join(rng.choice("ACGT") for _ in range(n))
    absent = []
    while len(absent) < 20:
        p = "".join(rng.choice("ACGT") for _ in range(m))
        if p not in text:
            absent.append(p)
    found = [np.mean([len(rabin_karp(text, p, q)[1]) for p in absent]) for q in primes]
    model = [(n - m + 1) / q for q in primes]
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    ax.loglog(primes, model, color=GRAY, lw=1.1, label="$(n - m + 1)/q$")
    ax.loglog(primes, found, "o", color=RED, ms=4.5, label="measured")
    ax.set(xlabel="modulus $q$", ylabel="false candidates in one search", ylim=(0.08, 3e4))
    ax.legend(loc="upper right")
    save(fig, TOPIC, "spurious")
    for row in zip(primes, found, model):
        print("false candidates: q %6d | measured %9.2f | model %9.2f" % row)


def kmp_progress():
    text, pattern = "ABAABACABAABAB", "ABAABAB"
    pi, _ = prefix_function(pattern)
    q, xs, ys, t, ticks = 0, [0], [0], 0, []
    for c in text:
        first = t
        while True:
            t += 1
            if pattern[q] == c:
                q += 1
                xs.append(t)
                ys.append(q)
                break
            if q == 0:
                xs.append(t)
                ys.append(0)
                break
            q = pi[q]
            xs.append(t)
            ys.append(q)
        ticks.append(((first + 1 + t) / 2, c))
        if q == len(pattern):
            q = pi[q]
    fig, ax = plt.subplots(figsize=(6.6, 2.15))
    ax.step(xs, ys, where="post", color=GRAY, lw=0.8)
    for x, before, y in zip(xs[1:], ys, ys[1:]):
        ax.plot(x, y, "o", ms=5, color=BLUE if y > before else RED)
    ax.plot([], [], "o", color=BLUE, label="match: $q$ grows by 1")
    ax.plot([], [], "o", color=RED, label="mismatch")
    ax.set(xlabel="character comparison, with the text character it reads", ylabel="matched length $q$", ylim=(-0.4, 9.6), yticks=range(0, 8))
    ax.set_xticks([x for x, _ in ticks], [c for _, c in ticks])
    ax.legend(loc="upper left", ncol=2)
    save(fig, TOPIC, "kmp_progress")
    print("KMP progress: comparisons", t, "for n =", len(text), "| q after each", ys)


def matcher_counts(n=10000, m=20, modulus=1000003):
    rng = random.Random(42)
    letters = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n))
    dna = "".join(rng.choice("ACGT") for _ in range(n))
    cases = [
        ("26 letters", letters, letters[6000:6000 + m]),
        ("4 letters", dna, dna[6000:6000 + m]),
        ("A...A, pattern A...AB", "A" * n, "A" * (m - 1) + "B"),
        ("A...A, pattern A...A", "A" * n, "A" * m),
    ]
    rows = []
    for name, text, pattern in cases:
        starts, costs = naive(text, pattern)
        rk = rabin_karp(text, pattern, modulus)
        k_starts, scan, _ = kmp(text, pattern)
        _, prep = prefix_function(pattern)
        assert starts == rk[0] == k_starts
        rows.append((name, sum(costs), n - m, rk[2], prep, scan))
        print("matchers:", name, "| occurrences", len(starts), "| naive", sum(costs), "| RK updates", n - m, "hits", len(rk[1]),
              "verification", rk[2], "| KMP table", prep, "scan", scan)
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    y = np.arange(len(rows))
    for shift, name, values, colour in (
            (-0.27, "naive: comparisons", [r[1] for r in rows], RED),
            (0.0, "Rabin-Karp: updates and comparisons", [r[2] + r[3] for r in rows], ORANGE),
            (0.27, "Knuth-Morris-Pratt: comparisons", [r[4] + r[5] for r in rows], BLUE)):
        ax.barh(y + shift, values, height=0.25, color=colour, label=name)
        for yi, v in zip(y, values):
            ax.text(v * 1.05, yi + shift, f"{v:,}", va="center", fontsize=7)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set(xlabel="operations, logarithmic axis", xscale="log", xlim=(1000, 6e6))
    ax.legend(loc="upper right", fontsize=7)
    save(fig, TOPIC, "matcher_counts")


if __name__ == "__main__":
    setup()
    costs = search_costs()
    search_counts(costs)
    search_intervals()
    break_even(costs)
    traces()
    worst_case()
    spurious()
    kmp_progress()
    matcher_counts()
