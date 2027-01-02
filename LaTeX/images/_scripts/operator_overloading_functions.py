"""Draw original examples and verify capacities from the pinned CSV argument."""
import csv
import hashlib
import math
import sys
from pathlib import Path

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


source = Path(sys.argv[1])
digest = "4b1f93e0fd93664f18684d9b05d0a52ed9658c6a8cf0d21ff2520791379ba7fc"
assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
with source.open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))

TOPIC = "operator-overloading-functions"
plants = sorted((r for r in rows if r["country"] == "SAU"),
                key=lambda r: (r["primary_fuel"], -float(r["capacity_mw"])))
print(len(plants), math.fsum(float(p["capacity_mw"]) for p in plants))
for key in ("Gas", "Oil", "Solar"):
    group = [p for p in plants if p["primary_fuel"] == key]
    start = plants.index(group[0])
    print(key, len(group), start, start + len(group) - 1,
          group[0]["gppd_idnr"], float(group[0]["capacity_mw"]))

diagram("dispatch", [
    (1.35, 2.25, 2.4, "north + one", BLUE),
    (5, 2.25, 3.4, "PlantCatalog.__add__\n(north, one)", CYAN),
    (8.5, 2.25, 2.6, "NotImplemented", RED),
    (8.5, 0.75, 2.8, "SinglePlant.__radd__\n(one, north)", CYAN),
    (5, 0.75, 3.4, "north + catalogue of D", BLUE),
    (1.35, 0.75, 2.4, "A, B, D", GREEN)
], [(i, i + 1, 0) for i in range(5)])

diagram("passing", [
    (1.5, 2.3, 2.5, "plants: C, A, B", BLUE),
    (1.5, 0.7, 2.5, "rating function", CYAN),
    (5, 1.5, 2.5, "project(items, key)", BLUE),
    (8.5, 2.3, 2.5, "key(C) returns 70", CYAN),
    (8.5, 0.7, 2.5, "collect 70, 40, 70", GREEN),
], [(0, 2, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0)])

diagram("decorate", [
    (1.1, 1.5, 1.9, "Records\nC, A, B", BLUE),
    (3.75, 1.5, 2.1, "Attach keys\nC: 70\nA: 40\nB: 70", CYAN),
    (6.35, 1.5, 2.1, "Stable order\nA: 40\nC: 70\nB: 70", CYAN),
    (8.95, 1.5, 1.8, "Records\nA, C, B", GREEN)
], [(0, 1, 0), (1, 2, 0), (2, 3, 0)])

diagram("binding", [
    (1.6, 2.2, 2.8, "Stored: True", BLUE),
    (1.6, 0.8, 2.8, "Incoming: B", CYAN),
    (5, 1.5, 2.5, "rank(True, B)", BLUE),
    (8.5, 1.5, 2.6, "('Gas', -70)", GREEN)
], [(0, 2, 0), (1, 2, 0), (2, 3, 0)])
