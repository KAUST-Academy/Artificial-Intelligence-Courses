"""Rebuild the insertion traces, exact counts and small exhaustive checks."""
from itertools import product
from collections import Counter
from style import setup, save, plt, BLUE, CYAN, RED, GRAY
from matplotlib.patches import Rectangle

TOPIC = "correctness-insertion-sort"


def trace(values):
    """Pairs are (key, original label). A gap is represented by None."""
    a = values.copy()
    states = []
    passes = []
    for i in range(1, len(a)):
        saved = a[i]
        moves = tests = 0
        j = i
        gap = []
        while True:
            gap.append(a[:j] + [None] + a[j + 1:])
            if j == 0:
                break
            tests += 1
            if a[j - 1][0] <= saved[0]:
                break
            a[j] = a[j - 1]
            j -= 1
            moves += 1
        a[j] = saved
        states.append((i, gap, a.copy(), saved))
        passes.append((tests, moves))
    return states, passes, a


def check():
    for n in range(8):
        for keys in product(range(3), repeat=n):
            items = [(k, j) for j, k in enumerate(keys)]
            states, counts, result = trace(items)
            assert result == sorted(items, key=lambda r: r[0])
            for i, gaps, a, saved in states:
                assert a[:i+1] == sorted(items[:i+1], key=lambda r: r[0])
                for row in gaps:
                    held = Counter(x for x in row if x is not None)
                    assert held + Counter([saved]) == Counter(items)
            s = sum(m for c, m in counts)
            c = sum(t for t, m in counts)
            assert sum(x > y for j, x in enumerate(keys) for y in keys[j+1:]) == s
            assert s <= c <= s + max(n - 1, 0)
    for keys in [[4, 2, 4, 1], [1, 2, 3, 4], [4, 3, 2, 1], [2, 1, 3, 4],
                 [1, 3, 2, 4], [2, 3, 4, 1], [4, 1, 2, 3], [2, 1, 4, 3]]:
        _, costs, _ = trace([(k, j) for j, k in enumerate(keys)])
        print(keys, costs, 'comparisons / shifts', tuple(map(sum, zip(*costs))))
    bounded = sum(min(i, 3) for i in range(1, 100))
    assert bounded == 294 and bounded + 99 == 393
    for size in [8, 1000]:
        late = list(range(2, size + 1)) + [1]
        _, costs, _ = trace([(x, x) for x in late])
        assert sum(s for _, s in costs) == costs[-1][1] == size - 1
    for keys, score in [(range(8), 35), (range(8, 0, -1), 168)]:
        _, costs, _ = trace([(x, x) for x in keys])
        assert sum(c + 4 * (s + 1) for c, s in costs) == score
        assert sum(range(len(keys))) + 4 * len(keys) == 60
    for n in [4, 5, 6, 8, 10, 16, 32, 64, 100, 1000, 1024]:
        print(n, 'reverse shifts', n * (n - 1) // 2, 'ascending comparisons', n-1)


def draw_rows(rows, name):
    fig, ax = plt.subplots(figsize=(7.3, 0.46 * len(rows) + .2))
    for y, (label, row, boundary, saved) in enumerate(rows):
        ax.text(-.25, y, label, ha="right", va="center", color=BLUE, weight="bold")
        for j, item in enumerate(row):
            in_prefix = j < boundary
            color = BLUE if in_prefix else GRAY
            if item is None:
                face, color, style, text = "#ffeef0", RED, "--", "gap"
            else:
                face = "#def2f6" if in_prefix else "#f4f5f6"
                text = "$" + str(item[0]) + "_{" + item[1] + "}$"
                style = "-"
            ax.add_patch(Rectangle((j+.03, y-.37), .94, .74, ec=color, fc=face, ls=style))
            ax.text(j+.5, y, text, ha="center", va="center", color=color, fontsize=12)
        if saved:
            ax.text(4.25, y, "saved  $" + str(saved[0]) + "_{" + saved[1] + "}$",
                    ha="left", va="center", color=RED)
    ax.set(xlim=(-1.7, 5.4), ylim=(len(rows)-.5, -.5))
    ax.axis("off")
    save(fig, TOPIC, name)


def pair_map(items):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.1), layout="constrained")
    for ax, data in zip(axes, [items, [(4,"A"), (3,"B"), (2,"C"), (1,"D")]]):
        for i in range(4):
            for j in range(i+1, 4):
                x, y = data[i][0], data[j][0]
                color = RED if x > y else (GRAY if x == y else CYAN)
                ax.add_patch(Rectangle((j-.46, i-.46), .92, .92, color=color))
                ax.text(j, i, "shift" if x > y else ("tie" if x == y else "keep"),
                        ha="center", va="center", color="white", weight="bold")
        tags = [f"{k}{label}" for k, label in data]
        ax.set(xticks=[1, 2, 3], xticklabels=tags[1:], yticks=range(3),
               yticklabels=tags[:3], xlim=(.5, 3.5), ylim=(2.5, -.5),
               xlabel="Later record", ylabel="Earlier record")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(fig, TOPIC, "pair_map")


def triangle():
    n = 8
    _, costs, _ = trace([(k, k) for k in range(n, 0, -1)])
    fig, ax = plt.subplots(figsize=(6.2, 2.25))
    for i, (_, moves) in enumerate(costs, 1):
        for j in range(moves):
            ax.add_patch(Rectangle((i-.42, j+.04), .84, .92, color=BLUE))
        ax.text(i, moves+.18, str(moves), ha="center", color=RED, weight="bold")
    ax.set(xlim=(.3, n-.3), ylim=(0, n), xticks=range(1, n), yticks=range(0, n+1, 2),
           ylabel="Shifts", xlabel="Position of the incoming key")
    save(fig, TOPIC, "triangle")


def distribution():
    keys = list(range(1, 7))
    from itertools import permutations
    freq = Counter()
    for order in permutations(keys):
        _, costs, _ = trace([(x, x) for x in order])
        freq[sum(s for c, s in costs)] += 1
    print("All distinct six-key orders:", sorted(freq.items()))
    fig, ax = plt.subplots(figsize=(6.6, 2.2))
    ax.bar(list(freq), list(freq.values()), color=BLUE)
    for k, v in freq.items():
        ax.text(k, v + 1, str(v), ha="center", va="bottom", color=BLUE, fontsize=8)
    ax.set(xticks=range(16), xlabel="Shifts", ylabel="Number of orders",
           ylim=(0, max(freq.values())+12), xlim=(-.7, 15.7))
    save(fig, TOPIC, "orders")


if __name__ == "__main__":
    setup()
    check()
    items = [(4, "A"), (2, "C"), (4, "B"), (1, "D")]
    states, costs, result = trace(items)
    draw_rows([("Start", items, 1, None)] +
              [(f"Insert at pass {i}", a, i+1, None) for i, gaps, a, key in states],
              "prefixes")
    _, gaps, final, saved = states[-1]
    draw_rows([(f"Gap at {r.index(None)}", r, 4, saved) for r in gaps] +
              [("Place key", final, 4, None)], "gaps")
    pair_map(items)
    triangle()
    distribution()
