"""Exact counts and original figures for Growth Rates and Array Costs."""
from collections import Counter
from itertools import permutations
from math import comb, log2

import numpy as np
from matplotlib.patches import Rectangle

from style import BLUE, CYAN, GRAY, ORANGE, RED, plt, save, setup


TOPIC = "growth-rates-array-costs"


def axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#dee6ec", lw=0.7)
    ax.set_axisbelow(True)


def curves():
    n = np.arange(1, 65)
    fig, ax = plt.subplots(figsize=(6.5, 2.25))
    ax.plot(n, 32 * n, color=BLUE, label=r"$32n$")
    ax.plot(n, n ** 2, color=RED, label=r"$n^2$")
    ax.scatter([32], [1024], c=BLUE, zorder=3)
    ax.annotate("32 records, 1,024 units", (32, 1024), (12, 2150),
                color=BLUE, arrowprops={"arrowstyle": "->", "color": BLUE})
    ax.set_xticks([1, 8, 16, 32, 48, 64])
    ax.legend(ncol=2, loc="upper left")
    axes(ax, "Records", "Work units")
    save(fig, TOPIC, "crossover")

    n = np.arange(1, 13)
    f = 3 * n ** 2 + 5 * n + 8
    assert list(n[f > 5 * n ** 2]) == [1, 2, 3]
    fig, ax = plt.subplots(figsize=(6.5, 2.25))
    ax.axvspan(4, 12, color=CYAN, alpha=0.08)
    ax.axvline(4, color=GRAY, ls=":", lw=1)
    ax.plot(n, f / n ** 2, "o-", ms=4, color=BLUE, label=r"$f(n)/n^2$")
    ax.axhline(5, ls="--", color=RED, label="Upper constant 5")
    ax.axhline(3, ls="-.", color=CYAN, label="Lower constant 3")
    ax.set_xticks(n)
    ax.set_yticks([0, 3, 5, 10, 16])
    ax.set_ylim(0, 17)
    ax.set_xlim(0.7, 12)
    ax.legend(ncol=1)
    axes(ax, "Input size n", "Ratio")
    save(fig, TOPIC, "witnesses")


def shifts(values):
    seq = list(values)
    count = 0
    for i in range(1, len(seq)):
        key, j = seq[i], i
        while j and seq[j - 1] > key:
            seq[j] = seq[j - 1]
            j -= 1
            count += 1
        seq[j] = key
    assert seq == sorted(values)
    return count


def expectation():
    multiset = [1, 2, 4, 4]
    unequal = comb(len(multiset), 2) - sum(comb(k, 2) for k in Counter(multiset).values())
    counts = Counter(shifts(p) for p in sorted(set(permutations(multiset))))
    assert sum(counts.values()) == 12 and unequal == 5
    assert sum(k * v for k, v in counts.items()) == 30
    assert shifts([4, 2, 4, 1]) == 4
    x = sorted(counts)
    heights = [counts[k] for k in x]
    print("Shifts 0 through 5:", heights)
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    ax.bar(x, heights, color=BLUE, width=0.68)
    ax.axvline(unequal / 2, color=RED, ls="--")
    ax.text(2.55, 3.3, "Mean 2.5", color=RED)
    ax.set_ylim(0, 3.75)
    ax.set_xticks(x)
    ax.set_yticks(range(4))
    axes(ax, "Shifts in one ordering", "Number of orderings")
    save(fig, TOPIC, "shift_distribution")


def strip(ax, y, name, entries, highlights):
    ax.text(-0.22, y, name, ha="right", va="center", color=BLUE, weight="bold")
    for i, value in enumerate(entries):
        ink = RED if i in highlights else BLUE
        colour = "#ffedea" if i in highlights else "#e9f4f7"
        if value is None:
            colour = "white"
        ax.add_patch(Rectangle((i, y - 0.35), 0.95, 0.7, facecolor=colour,
                               linewidth=1, edgecolor=ink))
        ax.text(i + 0.475, y, str(value) if value is not None else "free",
                color=ink if value is not None else GRAY, ha="center", va="center")


def storage(name, rows, width):
    fig, ax = plt.subplots(figsize=(6.8, 0.57 * len(rows) + 0.4))
    for i in range(width):
        ax.text(i + 0.475, len(rows) - 0.32, str(i), color=GRAY, ha="center")
    for idx, row in enumerate(rows):
        strip(ax, len(rows) - idx - 1, *row)
    ax.set_xlim(-1.9, width)
    ax.set_ylim(-0.45, len(rows))
    ax.axis("off")
    save(fig, TOPIC, name)


def arrays():
    storage("shift", [
        ("Start", [8, 14, 21, 30, None], []),
        ("Move 30", [8, 14, 21, 30, 30], [4]),
        ("Move 21", [8, 14, 21, 21, 30], [3]),
        ("Write 17", [8, 14, 17, 21, 30], [2]),
    ], 5)
    storage("full_insert", [
        ("Old", [8, 14, 21, 30], []),
        ("Copy prefix", [8, 14] + [None] * 6, [0, 1]),
        ("Write 17", [8, 14, 17] + [None] * 5, [2]),
        ("Copy suffix", [8, 14, 17, 21, 30] + [None] * 3, [3, 4]),
    ], 8)


def resizing():
    capacity = 1
    copies, capacities = [], []
    for length in range(32):
        if length == capacity:
            copies.append(length)
            capacity *= 2
        else:
            copies.append(0)
        capacities.append(capacity)
    n = np.arange(1, 33)
    totals = n + np.cumsum(copies)
    assert list(totals[[7, 8, 15, 16, 31]]) == [15, 24, 31, 48, 63]
    assert np.all(totals < 3 * n)
    assert np.all(n <= capacities)
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    ax.bar(n, [1] * len(n), color=BLUE, label="New item")
    ax.bar(n, copies, bottom=1, color=ORANGE, label="Copied items")
    ax.set_xticks([1, 2, 3, 5, 9, 17, 24, 32])
    ax.set_yticks([0, 1, 5, 9, 13, 17])
    ax.legend()
    axes(ax, "Append number", "Slots written")
    save(fig, TOPIC, "append_cost")

    fig, (ax, right) = plt.subplots(1, 2, figsize=(7.1, 2.3), layout="constrained")
    ax.step(n, capacities, where="post", color=BLUE, label="Capacity")
    ax.step(n, n, where="post", color=CYAN, label="Length")
    ax.fill_between(n, n, capacities, step="post", alpha=0.10, color=BLUE)
    right.plot(n, totals, color=BLUE, label="Total writes")
    right.plot(n, 3 * n, ls="--", color=RED, label=r"$3n$")
    for a, y in [(ax, "Slots"), (right, "Writes")]:
        a.set_xticks([1, 8, 16, 24, 32])
        a.legend(loc="upper left")
        axes(a, "Appends", y)
    save(fig, TOPIC, "capacity_and_work")


def check_examples():
    assert sum(range(1, 9)) / 8 == 4.5
    assert 0.75 * 4.5 + 0.25 * 8 == 5.375
    for n in (8, 16, 32):
        print("Doubling from", n, "to", 2 * n, [
            round(f(2 * n) / f(n), 3)
            for f in (log2, lambda i: i, lambda i: i * log2(i), lambda i: i ** 2)
        ])


if __name__ == "__main__":
    setup()
    check_examples()
    curves()
    expectation()
    arrays()
    resizing()
