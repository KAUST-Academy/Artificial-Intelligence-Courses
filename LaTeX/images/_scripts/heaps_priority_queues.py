"""Reproduce the heap traces and draw the array diagrams and work bounds."""
from itertools import product
from math import floor, log2

from matplotlib.patches import Rectangle

from style import BLUE, CYAN, GRAY, RED, plt, save, setup


TOPIC = "heaps-priority-queues"
START = [90, 72, 81, 44, 65, 39, 53, 18, 22, 51]
RAW = [4, 1, 9, 2, 7, 6, 3, 8, 5]


def valid(a, m):
    return all(a[(i - 1) // 2] >= a[i] for i in range(1, m))


def up(a, i):
    path, rows = [i], [a.copy()]
    while i > 0:
        p = (i - 1) // 2
        if a[p] >= a[i]:
            break
        a[p], a[i] = a[i], a[p]
        i = p
        path.append(i)
        rows.append(a.copy())
    return path, rows


def down(a, i, m):
    path, rows = [i], [a.copy()]
    while 2 * i + 1 < m:
        child = 2 * i + 1
        if child + 1 < m and a[child + 1] > a[child]:
            child += 1
        if a[i] >= a[child]:
            break
        a[i], a[child] = a[child], a[i]
        i = child
        path.append(i)
        rows.append(a.copy())
    return path, rows


def build(a):
    states, paths = [a.copy()], []
    for i in reversed(range(len(a) // 2)):
        path, _ = down(a, i, len(a))
        paths.append(path)
        states.append(a.copy())
    assert valid(a, len(a))
    return states, paths


def sort_steps(a):
    original = sorted(a)
    build(a)
    rows = [a.copy()]
    for m in range(len(a) - 1, 0, -1):
        a[0], a[m] = a[m], a[0]
        down(a, 0, m)
        assert valid(a, m) and a[m:] == original[m:]
        rows.append(a.copy())
    assert a == original
    return rows


def matrix(rows, labels, name, path=None, ends=None):
    cols = len(rows[0])
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(rows) + 0.35))
    for col in range(cols):
        ax.text(col + 0.5, 0.78, str(col), ha="center", color=GRAY, fontsize=8)
    for r, (values, label) in enumerate(zip(rows, labels)):
        y = -r
        ax.text(-0.35, y, label, ha="right", va="center", weight="bold", color=BLUE)
        for j, v in enumerate(values):
            face, edge = "#e8f0fa", BLUE
            if path is not None and j == path[r]:
                face, edge = "#ffe6e6", RED
            if ends is not None and j >= ends[r]:
                face, edge = "#dcf5f2", "#00686c"
            ax.add_patch(Rectangle((j + 0.045, y - 0.34), 0.91, 0.68,
                                   facecolor=face, edgecolor=edge, lw=0.95))
            ax.text(j + 0.5, y, str(v), ha="center", va="center",
                    weight="bold", color=edge)
        if ends is not None:
            ax.plot([ends[r]] * 2, [y - 0.43, y + 0.43], color=RED, lw=1.7)
    ax.set_xlim(-2.0, cols + 0.1)
    ax.set_ylim(-len(rows) + 0.5, 1.1)
    ax.axis("off")
    save(fig, TOPIC, name)


def repairs():
    assert valid(START, len(START))
    a = START + [94]
    path, rows = up(a, 10)
    assert path == [10, 4, 1, 0] and valid(a, len(a))
    matrix(rows, ["Append", "Swap 10, 4", "Swap 4, 1", "Swap 1, 0"],
           "sift_up", path=path)
    a = START.copy()
    a[0] = a.pop()
    path, rows = down(a, 0, len(a))
    assert path == [0, 2, 6] and valid(a, len(a))
    matrix(rows, ["Move last", "Swap 0, 2", "Swap 2, 6"], "sift_down", path=path)
    for i, new, fn, target in [(8, 86, up, [8, 3, 1]), (1, 16, down, [1, 4, 9])]:
        a = START.copy()
        a[i] = new
        path, _ = fn(a, i) if fn is up else fn(a, i, len(a))
        assert path == target and valid(a, len(a))
        print("Priority change", i, new, a)


def construction():
    states, paths = build(RAW.copy())
    print("Build paths", paths)
    print("Build states", states)
    labels = ["Input"] + [f"Repair {p[0]}" for p in paths]
    matrix(states, labels, "build", path=[-1] + [p[0] for p in paths])
    heights = [floor(log2(15 / (i + 1))) for i in range(15)]
    assert [heights.count(h) for h in range(4)] == [8, 4, 2, 1]
    assert sum(heights) == 11
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.3), layout="constrained")
    for ax, sizes, title, colour in (
        (left, [heights.count(h) for h in range(4)], "Nodes of each height", BLUE),
        (right, [h * heights.count(h) for h in range(4)], "Budget for swaps", CYAN),
    ):
        bars = ax.bar(range(4), sizes, color=colour, width=0.68)
        ax.set_xticks(range(4))
        ax.set_xlabel("Height in edges")
        ax.set_ylim(0, 9.3)
        ax.set_yticks([0, 2, 4, 6, 8])
        ax.bar_label(bars, padding=2)
        ax.set_title(title, color=BLUE)
    save(fig, TOPIC, "height_budget")
    for n in (15, 31, 63, 127):
        a = []
        swaps = 0
        for v in range(n):
            a.append(v)
            swaps += len(up(a, v)[0]) - 1
        _, paths = build(list(range(n)))
        print(n, "Increasing input swaps", swaps, sum(len(p) - 1 for p in paths))


def ranking():
    stream = [12, 9, 12, 7, 14, 12, 15]
    heap, seen = [], []
    for t, value in enumerate(stream):
        seen.append((value, -t))
        # Negating both components uses the max-heap routines as a min-heap.
        item = (-value, t)
        if len(heap) < 3:
            heap.append(item)
            up(heap, len(heap) - 1)
        elif item < heap[0]:
            heap[0] = item
            down(heap, 0, len(heap))
        assert sorted((-v, -t) for v, t in heap) == sorted(seen)[-3:]
        print(t, value, "Retained indices", [index for _, index in heap])


def sorting():
    rows = sort_steps(RAW.copy())
    print("Sort states", rows)
    sample = [0, 1, 2, 4, 6, 8]
    ends = [len(RAW) - i for i in sample]
    matrix([rows[i] for i in sample], [f"m = {m}" for m in ends],
           "sorted_suffix", ends=ends)
    for n in range(8):
        for seq in product(range(3), repeat=n):
            sort_steps(list(seq))


if __name__ == "__main__":
    setup()
    repairs()
    construction()
    ranking()
    sorting()
