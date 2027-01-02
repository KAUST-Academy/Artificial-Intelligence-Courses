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

TOPIC = "closures-functional-pipelines"
labels = sorted({p["primary_fuel"] for p in rows})
print(len(rows), len({p["gppd_idnr"] for p in rows}), len(labels))
for label in labels:
    data = [float(p["capacity_mw"]) for p in rows if p["primary_fuel"] == label]
    print(label, len(data), f"{math.fsum(data):,.2f}")
total = math.fsum(float(p["capacity_mw"]) for p in rows)
print(f"{total:,.3f} MW, {total / 1000:,.1f} GW")

late = [lambda x: x + i for i in range(4)]
fixed = [lambda x, i=i: x + i for i in range(4)]
for funcs in (late, fixed):
    print([f(10) for f in funcs])

diagram("capture", [
    (1.55, 2.3, 2.6, "Late lookup", RED),
    (4.95, 2.3, 3.1, "One cell: i = 3", RED),
    (8.4, 2.3, 2.6, "13, 13, 13, 13", BLUE),
    (1.55, 0.7, 2.6, "Bound defaults", CYAN),
    (4.95, 0.7, 3.1, "Defaults: 0, 1, 2, 3", GREEN),
    (8.4, 0.7, 2.6, "10, 11, 12, 13", BLUE),
], [(0, 1, 0), (1, 2, 0), (3, 4, 0), (4, 5, 0)])

diagram("purity", [
    (1.6, 2.35, 2.7, "gigawatts(2500)", GREEN),
    (5, 2.35, 2.7, "Return 2.5", BLUE),
    (1.6, 1.0, 2.7, "logged(2500)", RED),
    (5, 1.0, 2.7, "Append 2500", RED),
    (8.4, 1.0, 2.6, "Return 2.5", BLUE),
], [(0, 1, 0), (2, 3, 0), (3, 4, 0)])

diagram("pipeline", [
    (1.1, 1.5, 1.9, "Records\nA, B, C", BLUE),
    (3.7, 1.5, 2.1, "Filter Gas\nA, C", CYAN),
    (6.3, 1.5, 2.0, "Map MW\n40, 70", CYAN),
    (8.9, 1.5, 2.0, "Reduce\n0 + 40 + 70\n110 MW", GREEN),
], [(0, 1, 0), (1, 2, 0), (2, 3, 0)])
