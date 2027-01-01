"""Original figures for binary search trees. Run with Python from any directory.
Optional argument: airports.csv from Kaggle ahmadrafiee/
airports-airlines-planes-and-routes-update-2024/versions/1. Recomputes the
three measurements from that exact file. Default run uses the recorded totals.
"""
import csv
import hashlib
from itertools import permutations
from math import log2
from pathlib import Path
import random
import sys

from style import setup, plt, save, BLUE, CYAN, RED, GRAY
from matplotlib.patches import Circle

TOPIC = "binary-search-tree-balance"
EXAMPLE = [40, 20, 70, 10, 30, 50, 80, 55]
# height in levels, total visits over all 255 successful queries
MEASURED = [(178, 16595), (255, 32640), (15, 2245)]


class Node:
    def __init__(self, k):
        self.k, self.l, self.r = k, None, None


def put(t, k):
    if not t:
        return Node(k)
    if k < t.k:
        t.l = put(t.l, k)
    if k > t.k:
        t.r = put(t.r, k)
    return t


def build(values):
    root = None
    for k in values:
        root = put(root, k)
    return root


def inorder(t):
    return inorder(t.l) + [t.k] + inorder(t.r) if t else []


def path(t, k):
    trace = []
    while t:
        trace.append(t.k)
        if k == t.k:
            break
        t = t.l if k < t.k else t.r
    return trace


def remove(t, k):
    if not t:
        return None
    if k < t.k:
        t.l = remove(t.l, k)
    elif k > t.k:
        t.r = remove(t.r, k)
    elif not t.l or not t.r:
        return t.l or t.r
    else:
        old = t
        t = old.r
        while t.l:
            t = t.l
        old.r = remove(old.r, t.k)
        t.l, t.r = old.l, old.r
    return t


def rotate(t):
    up = t.r
    t.r = up.l
    up.l = t
    return up


def draw(ax, t, title, marked=(), red=(), black=(), radius=.34, font_size=9):
    order = inorder(t)
    def walk(x, level):
        if not x:
            return
        px = .81 * order.index(x.k)
        py = -level
        for y in (x.l, x.r):
            if y:
                ax.plot([px, .81 * order.index(y.k)], [py, py-1],
                        color=GRAY, lw=1.5, zorder=0)
                walk(y, level+1)
        fill = RED if x.k in red else '#202832' if x.k in black else (
            '#d4f0f4' if x.k in marked else 'white')
        border = RED if x.k in red else CYAN if x.k in marked else BLUE
        ax.add_patch(Circle((px, py), radius, ec=border, fc=fill, lw=1.4))
        ax.text(px, py, str(x.k), ha='center', va='center', fontsize=font_size,
                color='white' if x.k in red or x.k in black else BLUE)
    walk(t, 0)
    ax.axis("equal")
    ax.axis("off")
    ax.set_title(title, color=BLUE, weight="bold")


def pair(name, a, b, titles, marks):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.5), layout='constrained')
    for ax, t, title in zip(axes, (a, b), titles):
        if name == "shape" and ax is axes[1]:
            draw(ax, t, title, marks, radius=.46, font_size=8)
        else:
            draw(ax, t, title, marks)
    save(fig, TOPIC, name)


def verify():
    t = build(EXAMPLE)
    assert inorder(t) == sorted(EXAMPLE)
    assert path(t, 55) == [40, 70, 50, 55]
    assert path(t, 52) == [40, 70, 50, 55]
    assert path(t, 35) == [40, 20, 30]
    assert sum(len(path(t, k)) for k in EXAMPLE) == 21
    assert sum(len(path(t, k))-1 for k in EXAMPLE) == 13
    assert path(put(build(EXAMPLE), 52), 52) == [40, 70, 50, 55, 52]
    for keys in permutations(range(6)):
        for k in range(-1, 7):
            assert inorder(remove(build(keys), k)) == sorted(set(keys)-{k})
        t = build(keys)
        if t.r:
            assert inorder(rotate(t)) == sorted(keys)
    for n in [7, 8, 255, 1023, 1024]:
        print(n, "min levels", n.bit_length(), "red-black upper", 2*log2(n+1))
    a, b = 0, 1
    for h in range(2, 17):
        a, b = b, a+b+1
        print("AVL minimum", h, b)


def measure(file):
    assert hashlib.sha256(file.read_bytes()).hexdigest() == (
        "f763a4cbe4ec87be1c5589c9453945aee1f784511358b864c98e022d8477ca80")
    with file.open(encoding="utf8", newline="") as f:
        codes = [row["IATA"] for row in csv.DictReader(f)]
    valid = list(dict.fromkeys(k for k in codes
                              if len(k) == 3 and k.isascii() and k.isalpha() and k.isupper()))
    assert len(valid) == 6071
    keys = valid[:255]
    shuffled = keys.copy()
    random.Random(42).shuffle(shuffled)
    measured = []
    for order in [keys, sorted(keys), shuffled]:
        tree = build(order)
        assert inorder(tree) == sorted(keys)
        counts = [len(path(tree, k)) for k in keys]
        measured.append((max(counts), sum(counts)))
    print("Measured", measured)
    assert measured == MEASURED


def queries():
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.15), layout='constrained')
    for i, ax in enumerate(axes):
        values = [x[i] / (255 if i else 1) for x in MEASURED]
        bars = ax.barh(["File", "Sorted", "Shuffled"], values, color=[BLUE, RED, CYAN])
        ax.bar_label(bars, fmt="%.2f" if i else "%.0f", padding=3)
        ax.set_xlim(0, max(values)*1.29)
        ax.invert_yaxis()
        ax.set_xlabel(["Height (levels)", "Mean visits per hit"][i])
    save(fig, TOPIC, "airport_cost")


def colours():
    cases = [([10, 20, 30], [20, 30], [10], "Red edge"),
             ([20, 10, 30], [10, 30], [20], "Rotate and recolour"),
             ([20, 10, 30, 15], [10, 15, 30], [20], "Insert 15"),
             ([20, 10, 30, 15], [15], [20, 10, 30], "Recolour")]
    fig, axes = plt.subplots(1, 4, figsize=(8.3, 2.0), layout='constrained')
    for ax, (keys, red, black, title) in zip(axes, cases):
        t = build(keys)
        def depths(x):
            if not x:
                return [1]
            return [k + (x.k in black) for k in depths(x.l)+depths(x.r)]
        assert len(set(depths(t))) == 1
        draw(ax, t, title, red=red, black=black)
        ax.set_aspect("equal", adjustable="box")
        ax.set(xlim=(-.55, 2.98), ylim=(-2.5, .5))
    save(fig, TOPIC, "colours")


if __name__ == "__main__":
    setup()
    verify()
    if len(sys.argv) > 1:
        measure(Path(sys.argv[1]))
    pair("shape", build([40, 20, 60, 10, 30, 50, 70]), build(range(10, 71, 10)),
         ["Middle keys first", "Increasing keys"], [70])
    pair("search", build(EXAMPLE), put(build(EXAMPLE), 52),
         ["Search for 52", "Insert 52"], [40, 70, 50, 55, 52])
    pair("transplant", build(EXAMPLE), remove(build(EXAMPLE), 40),
         ["Remove 40", "50 takes its place"], [50, 55])
    pair("rotation", build(EXAMPLE), rotate(build(EXAMPLE)),
         ["Before", "Left rotation at 40"], [50, 55])
    pair("simple", remove(build(EXAMPLE), 10), remove(build(EXAMPLE), 50),
         ["Remove leaf 10", "Remove 50 with one child"], [20, 55])
    queries()
    colours()
