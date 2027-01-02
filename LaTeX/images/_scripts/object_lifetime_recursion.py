"""Rebuild the lifetime and recursion traces with CPython 3.13."""
import sys
from statistics import mean
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, save, plt, BLUE, RED, CYAN, GRAY, GREEN

setup()


def diagram(name, nodes, edges, height=3):
    fig, ax = plt.subplots(figsize=(10, height))
    ax.set(xlim=(0, 10), ylim=(0, height))
    ax.axis("off")
    boxes = []
    for x, y, w, label, color in nodes:
        h = 0.42 + 0.22 * label.count("\n")
        box = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                             boxstyle="round,pad=0.04,rounding_size=0.08",
                             facecolor=color + "0D", edgecolor=color, lw=1.4)
        ax.add_patch(box)
        ax.text(x, y, label, color=BLUE, ha="center", va="center",
                fontsize=11, linespacing=1.35)
        boxes.append(box)
    for i, j, curve in edges:
        arrow = FancyArrowPatch(nodes[i][:2], nodes[j][:2], patchA=boxes[i],
                                patchB=boxes[j], mutation_scale=14, lw=1.4,
                                arrowstyle="-|>", color=GRAY, shrinkA=2, shrinkB=3,
                                connectionstyle=f"arc3,rad={curve}")
        ax.add_patch(arrow)
    save(fig, TOPIC, name)


TOPIC = "object-lifetime-recursion"


class PowerPlant:
    def __init__(self, name, mw):
        self.name, self.mw = name, mw


class Compact:
    __slots__ = ("name", "mw")

    def __init__(self, name, mw):
        self.name, self.mw = name, mw


def trace():
    p = PowerPlant("East", 18)
    counts = [sys.getrefcount(p)]
    grid = [p]
    counts.append(sys.getrefcount(p))
    index = {"E": p}
    counts.append(sys.getrefcount(p))
    alias = p
    counts.append(sys.getrefcount(p))
    del alias
    counts.append(sys.getrefcount(p))
    grid.clear()
    counts.append(sys.getrefcount(p))
    del index["E"]
    counts.append(sys.getrefcount(p))
    return counts


counts = trace()
print(sys.version, counts)
fig, ax = plt.subplots(figsize=(9, 2.7))
ax.plot(range(len(counts)), counts, marker="o", color=BLUE)
ax.set_xticks(range(7), ["p only", "+ list", "+ dict", "+ alias",
                         "- alias", "- list", "- dict"])
ax.set_yticks(sorted(set(counts)))
ax.set_ylabel("sys.getrefcount(p)")
ax.grid(axis="y", alpha=.25)
save(fig, TOPIC, "references")

class Ordinary:
    def __init__(self, name, mw):
        self.name, self.mw = name, mw


regular = [Ordinary("East", 18) for _ in range(10000)]
compact = [Compact("East", 18) for _ in range(10000)]
body = mean(map(sys.getsizeof, regular))
mapping = mean(sys.getsizeof(p.__dict__) for p in regular)
slotted = mean(map(sys.getsizeof, compact))
print("count, shell, mapping, sum, slotted", len(regular), body, mapping,
      body + mapping, slotted)
fig, ax = plt.subplots(figsize=(9, 2.4))
ax.barh([1, 0], [body, slotted], color=BLUE, height=.52, label="Instance")
ax.barh([1], [mapping], left=body, height=.52, color=CYAN, label="Dictionary")
for i, size in enumerate([slotted, body + mapping]):
    ax.text(size + 2, i, f"{size:g} bytes", va="center")
ax.set_yticks([1, 0], ["Ordinary", "Slotted"])
ax.set_xlim(0, (body + mapping) * 1.25)
ax.set_xlabel("Mean shallow bytes per record")
ax.legend(loc="lower right")
save(fig, TOPIC, "memory")

diagram("cycle", [
    (1.1, 2.25, 1.7, "root", BLUE), (4.4, 2.25, 2, "Grid", CYAN),
    (8.3, 2.25, 2, "Plant", CYAN),
    (1.1, .75, 1.7, "root gone", RED), (4.4, .75, 2, "Grid", RED),
    (8.3, .75, 2, "Plant", RED)],
    [(0, 1, 0), (1, 2, .22), (2, 1, .22), (4, 5, .22), (5, 4, .22)])

diagram("reduction", [
    (5, 3.1, 2.8, "count(root) = 3", BLUE),
    (2.6, 1.9, 2.6, "count(left) = 2", CYAN),
    (7.4, 1.9, 2.6, "count(right) = 1", GREEN),
    (1.2, .55, 1.8, "leaf: 1", GREEN), (4, .55, 1.8, "leaf: 1", GREEN)],
    [(0, 1, 0), (0, 2, 0), (1, 3, 0), (1, 4, 0)], 3.7)

# CountryStateCity, Kaggle mexwell version 1. All state IDs in this slice.
states = {18: [1992, 1996, 1995, 1994, 1993], 145: [4917, 4918, 4919], 9: []}
print("leaves", sum(max(1, len(ids)) for ids in states.values()))
diagram("geography", [
    (5, 4.45, 1.8, "World", BLUE),
    (1.8, 3.5, 2.4, "Asia", CYAN), (5, 3.5, 2.4, "Europe", CYAN),
    (8.2, 3.5, 2.4, "Polar", CYAN),
    (1.8, 2.55, 2.4, "Western Asia", CYAN),
    (5, 2.55, 2.4, "Western Europe", CYAN),
    (8.2, 2.55, 2.4, "Other", CYAN),
    (1.8, 1.6, 2.4, "Bahrain (18)", BLUE),
    (5, 1.6, 2.4, "Monaco (145)", BLUE),
    (8.2, 1.6, 2.4, "Antarctica (9)", GREEN),
    (1.8, .53, 3.25, "5 leaves\n1992, 1996, 1995,\n1994, 1993", GREEN),
    (5.0, .53, 2.65, "3 leaves\n4917, 4918, 4919", GREEN)],
    [(0, i, 0) for i in range(1, 4)] + [(i, i + 3, 0) for i in range(1, 9)], 4.9)
