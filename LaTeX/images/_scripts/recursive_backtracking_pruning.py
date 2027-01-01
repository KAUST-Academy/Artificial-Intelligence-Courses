"""Verify legal prefixes and draw the actual recursion trees and call counts."""
from itertools import product
from style import setup, save, plt, BLUE, RED, GREEN, GRAY, CYAN
from matplotlib.patches import Rectangle

TOPIC = "recursive-backtracking-pruning"


def legal(prefix, c):
    return all(c != x and abs(c - x) != len(prefix) - i
               for i, x in enumerate(prefix))


def boards():
    layer = [()]
    counts = [1]
    for _ in range(4):
        layer = [q + (c,) for q in layer for c in range(4) if legal(q, c)]
        counts.append(len(layer))
    assert counts == [1, 4, 6, 4, 2]
    assert layer == [(1, 3, 0, 2), (2, 0, 3, 1)]
    assert not any(legal([0, 2], c) for c in range(4))
    assert [c for c in range(4) if legal([0, 3], c)] == [1]
    assert not legal([0, 3, 1], 2)
    fig, axes = plt.subplots(1, 3, figsize=(7, 1.95))
    states = [([0, 2], "Blocked"), ([0], "Undo 2"), ([0, 3], "Try 3")]
    for ax, (q, title) in zip(axes, states):
        for r, c in product(range(4), repeat=2):
            shade = "#d5e5ef" if (r+c) % 2 else "#f6f9fc"
            ax.add_patch(Rectangle((c-.5, r-.5), 1, 1, fc=shade))
            if r < len(q) and q[r] == c:
                ax.text(c, r, "Q", ha="center", va="center", weight="bold",
                        fontsize=15, color=GREEN if (r,c) == (1,3) else BLUE)
            if r == len(q) and not legal(q, c):
                ax.plot(c, r, "x", color=RED, ms=8, mew=1.8)
        ax.set(xlim=(-.5, 3.5), ylim=(3.5, -.5), xticks=range(4), yticks=range(4),
               aspect="equal")
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_xlabel(title, fontsize=11, color=BLUE)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(fig, TOPIC, "rollback")


def run(a, target, prune=True, first=False, choices=(1, 0)):
    suffix = [0] * (len(a)+1)
    for i in reversed(range(len(a))):
        suffix[i] = suffix[i+1] + a[i]
    calls, hits = {}, []

    def visit(path, s):
        i = len(path)
        reject = prune and not s <= target <= s + suffix[i]
        calls[path] = (s, reject)
        if reject:
            return False
        if i == len(a):
            if s == target:
                hits.append(path)
            return first and s == target
        return any(visit(path+(bit,), s + bit*a[i]) for bit in choices)

    visit((), 0)
    return calls, hits


def tree(prune):
    calls, hits = run([5, 3, 2], 5, prune)
    assert len(calls) == (11 if prune else 15)
    assert hits == [(1, 0, 0), (0, 1, 1)]
    fig, ax = plt.subplots(figsize=(7.5, 2.42))
    pos = {(): (3.5, 3)}
    for path, (s, reject) in calls.items():
        if path:
            x, y = pos[path[:-1]]
            dx = (1-2*path[-1])*2**(2-len(path))
            pos[path] = (x+dx, y-1)
            ax.plot([x, x+dx], [y, y-1], color=GRAY, lw=1.3, zorder=0)
        x, y = pos[path]
        color = GREEN if path in hits else RED if reject else BLUE
        ax.scatter(x, y, s=470, color=color)
        ax.text(x, y, str(s), ha="center", va="center", color="white", fontsize=11)
    for y, label in enumerate(["Done", "Next: 2", "Next: 3", "Next: 5"]):
        ax.text(-.64, y, label, color=BLUE, ha="right", va="center", fontsize=10)
    ax.set(xlim=(-1.65, 7.45), ylim=(-.4, 3.4))
    ax.axis("off")
    save(fig, TOPIC, "pruned" if prune else "full")


def comparison():
    a = list(range(1, 11))
    assert len(run([2, 3, 5], 5)[0]) == 15
    assert len(run([2, 3, 3, 5], 8)[1]) == 3
    for t, expected in [(10, (17,12,415)), (45, (12,17,415)), (28, (14,67,1411))]:
        for first, order, count in zip([True, True, False, False],
                                       [(1,0), (0,1)]*2, expected+expected[-1:]):
            assert len(run(a, t, True, first, order)[0]) == count
    instances = [([2]*10, 1), ([2]*10, 9), (a, 10), (a, 28)]
    plain, bounded = [], []
    for items, t in instances:
        full, hits = run(items, t, False)
        pruned, found = run(items, t)
        assert found == hits
        plain.append(len(full))
        bounded.append(len(pruned))
    assert bounded == [21, 923, 415, 1411]
    fig, ax = plt.subplots(figsize=(7.3, 2.25))
    for offset, values, color, label in [(-.18, plain, BLUE, "Full tree"),
                                         (.18, bounded, CYAN, "Both bounds")]:
        bars = ax.bar([x+offset for x in range(4)], values, .35, color=color,
                      label=label)
        ax.bar_label(bars, padding=2)
    ax.set_xticks(range(4), ["All 2s, T=1", "All 2s, T=9", "1 to 10, T=10",
                             "1 to 10, T=28"])
    ax.set(ylim=(0, 2450), ylabel="Calls")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, .98), ncol=2)
    save(fig, TOPIC, "counts")


if __name__ == "__main__":
    setup()
    boards()
    tree(False)
    tree(True)
    comparison()
