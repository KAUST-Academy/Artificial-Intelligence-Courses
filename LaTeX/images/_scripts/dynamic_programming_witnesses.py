"""Compute the tables and check their witnesses against exhaustive enumeration."""
from itertools import combinations
from style import setup, save, plt, BLUE, RED, CYAN, GREEN, GRAY
from matplotlib.patches import Rectangle

TOPIC = "dynamic-programming-witnesses"


def subsets(seq):
    for k in range(len(seq)+1):
        yield from combinations(seq, k)


def sums():
    weights = [2, 3, 3, 5]
    rows = [[True]+[False]*8]
    row = rows[0].copy()
    pred = {}
    for i, w in enumerate(weights, 1):
        prev = rows[-1]
        rows.append([prev[s] or (s >= w and prev[s-w]) for s in range(9)])
        for s in range(8, w-1, -1):
            if not row[s] and row[s-w]:
                row[s] = True
                pred[s] = (i, s-w)
        actual = {sum(x) for x in subsets(weights[:i])}
        assert row == rows[-1] == [s in actual for s in range(9)]
    assert pred[8] == (3, 5) and pred[5] == (2, 2) and pred[2] == (1, 0)
    s, chosen = 8, []
    for i in range(4, 0, -1):
        if not rows[i-1][s]:
            chosen.append(i)
            s -= weights[i-1]
    assert chosen == [3, 2, 1] and s == 0
    assert [101*2**b for b in (10, 11, 20)] == [103424, 206848, 105906176]
    return rows


def dependencies(rows):
    fig, ax = plt.subplots(figsize=(7.5, 2.68))
    points = {(4, 8): (3, 3), (3, 8): (2, 2), (3, 3): (5.3, 2),
              (2, 8): (1, 1), (2, 5): (3, 1),
              (1, 8): (0, 0), (1, 5): (2, 0), (1, 2): (4, 0)}
    for state in [(4, 8), (3, 8), (2, 8), (2, 5)]:
        i, s = state
        for change in (0, [2, 3, 3, 5][i-1]):
            target = i-1, s-change
            x, y = points[state]
            u, v = points[target]
            color = CYAN if change else BLUE
            ax.annotate("", xy=(u, v+.22), xytext=(x, y-.22),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.6))
    for (i, s), (x, y) in points.items():
        ax.text(x, y, f"F({i}, {s})", color="white", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=.24", fc=RED if (i,s)==(1,5) else BLUE,
                          ec="none"), fontsize=11)
    assert not rows[1][5]
    ax.text(5.3, 1, "Skip", ha="center", color=BLUE, fontsize=11)
    ax.text(5.3, .48, "Take", ha="center", color=CYAN, fontsize=11)
    ax.set(xlim=(-.55, 5.95), ylim=(-.3, 3.3))
    ax.axis("off")
    save(fig, TOPIC, "dependencies")


def grid(name, data, rows, cols, highlights, size, heading):
    fig, ax = plt.subplots(figsize=size)
    for i, line in enumerate(data):
        ax.text(-.72, i, rows[i], ha="right", va="center", color=BLUE, fontsize=11)
        for j, value in enumerate(line):
            color = highlights.get((i, j), "#edf3f7")
            ax.add_patch(Rectangle((j-.48, i-.46), .96, .92, fc=color))
            ax.text(j, i, str(value), ha="center", va="center", fontsize=12,
                    color=BLUE if (i, j) not in highlights else "white")
    for j, label in enumerate(cols):
        ax.text(j, -.97, label, color=BLUE, fontsize=11, ha="center", va="center")
    ax.text(-.72, -.97, heading, color=GRAY, ha="right", va="center", fontsize=10)
    ax.axis("off")
    ax.set(xlim=(-.6, len(cols)-.48), ylim=(len(rows)-.5, -1.46))
    save(fig, TOPIC, name)


def direction():
    data = [[1]+[0]*6]
    for steps in (range(3, 7), range(6, 2, -1)):
        row = data[0].copy()
        for s in steps:
            row[s] |= row[s-3]
        data.append(row)
    assert data[1][6] and not data[2][6]
    hits = {(i, s): BLUE for i, line in enumerate(data) for s, x in enumerate(line) if x}
    hits[1, 6] = RED
    grid("direction", data, ["Initial", "Ascending", "Descending"], range(7), hits,
         (5.7, 1.77), "Sum")


def knapsack():
    items = [(10, 60), (20, 100), (30, 120)]
    k = [[0]*51]
    for i, (w, v) in enumerate(items, 1):
        old = k[-1]
        k.append([max(old[c], v+old[c-w]) if c >= w else old[c] for c in range(51)])
        for c in range(51):
            assert k[i][c] == max(sum(x[1] for x in group)
                                  for group in subsets(items[:i])
                                  if sum(x[0] for x in group) <= c)
    c, taken = 50, []
    path = {(3, 5): GREEN}
    for i in range(3, 0, -1):
        if k[i][c] > k[i-1][c]:
            taken.append(i)
            c -= items[i-1][0]
        path[i-1, c//10] = BLUE
    assert k[3][50] == 220 and taken == [3, 2] and c == 0
    grid("packing", [row[::10] for row in k], ["No items", "Item 1", "Items 1, 2",
         "Items 1, 2, 3"], range(0, 51, 10), path, (5.8, 2.15), "Capacity")


def lcs():
    x, y = "ABC", "AC"
    table = [[0]*(len(y)+1) for _ in range(len(x)+1)]
    for i, a in enumerate(x, 1):
        for j, b in enumerate(y, 1):
            table[i][j] = (1+table[i-1][j-1] if a == b
                           else max(table[i-1][j], table[i][j-1]))
            actual = set(subsets(x[:i])) & set(subsets(y[:j]))
            assert table[i][j] == max(map(len, actual))
    i, j, answer = len(x), len(y), []
    path = {(i,j): GREEN}
    while i and j:
        if x[i-1] == y[j-1]:
            answer.append(x[i-1])
            i, j = i-1, j-1
        elif table[i-1][j] >= table[i][j-1]:
            i -= 1
        else:
            j -= 1
        path[i,j] = BLUE
    assert answer[::-1] == ["A", "C"] and table[-1][-1] == 2
    grid("lcs", table, ["Empty", *x], ["Empty", *y], path, (3.45, 2.24), "X / Y")


if __name__ == "__main__":
    setup()
    dependencies(sums())
    direction()
    knapsack()
    lcs()
