"""Draw the portfolio and review diagrams. Pass GlobalPowerPlantDB.csv as argument.

Source: WRI and partners, Global Power Plant Database, CC BY 4.0.
Kaggle dianaddx/global-power-plant-database/versions/1.
"""
import csv
import hashlib
import math
import sys
from collections import Counter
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


TOPIC = "composition-ai-code-review"
path = Path(sys.argv[1])
digest = "4b1f93e0fd93664f18684d9b05d0a52ed9658c6a8cf0d21ff2520791379ba7fc"
assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
with path.open(encoding="utf-8-sig", newline="") as source:
    rows = list(csv.DictReader(source))
ids = [r["gppd_idnr"] for r in rows]
assert len(set(ids)) == len(ids)
print("IDs", len(ids), "repeated name entries", len(ids) - len({r["name"] for r in rows}))
sa = [(r["primary_fuel"], r["gppd_idnr"], float(r["capacity_mw"]))
      for r in rows if r["country"] == "SAU"]
capacity = math.fsum(mw for _, _, mw in sa)
print(len(sa), capacity, f"{capacity:,.1f}", Counter(f for f, _, _ in sa))
for fuel in ("Oil", "Gas", "Solar"):
    print(fuel, math.fsum(mw for f, _, mw in sa if f == fuel))


def allocate(order, demand):
    totals = Counter()
    for fuel, uid, limit in sorted(sa, key=lambda row: (order.index(row[0]), row[1])):
        if demand <= 0:
            break
        output = min(limit, demand)
        totals[fuel] += output
        demand -= output
    print(order, totals, demand)
    return totals


plans = [allocate(order, 1000) for order in (["Gas", "Oil", "Solar"],
                                            ["Solar", "Gas", "Oil"])]
allocate(["Gas", "Oil", "Solar"], 85000)
fig, ax = plt.subplots(figsize=(9, 2.6))
for y, plan in enumerate(plans):
    start = 0
    for fuel, color in (("Solar", CYAN), ("Gas", BLUE)):
        width = plan[fuel]
        if width:
            ax.barh(y, width, left=start, height=.56, color=color)
            ax.text(start + width / 2, y, f"{fuel}\n{width:g}", ha="center",
                    va="center", color="white", weight="bold", fontsize=10)
        start += width
ax.set_xlim(0, 1000)
ax.set_xlabel("Allocated power (MW)")
ax.set_yticks([0, 1], ["Illustrative merit", "Renewables first"])
save(fig, TOPIC, "allocation")

coords = (24.7136, 46.6753, 21.4858, 39.1925)
for a, b, c, d in (coords, tuple(map(math.radians, coords)), (0, 0, 0, math.pi / 2)):
    h = (math.sin((c - a) / 2) ** 2
         + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2)
    print(c - a, 12742 * math.asin(math.sqrt(h)))
print("Toy inputs", 60 + 80, 100 - 60, 100 - 80, 150 - 140)

diagram("hierarchy", [
    (1.8, 3.6, 2.9, "Grid", BLUE), (1.8, 2.6, 2.9, "SaudiGrid", BLUE),
    (1.8, 1.6, 2.9, "SaudiMeritGrid", BLUE),
    (1.8, .6, 3.3, "LoggedSaudiMeritGrid", RED),
    (5.2, 2.1, 2.5, "GridPortfolio", BLUE),
    (8.5, 3.3, 2.5, "Assets", CYAN),
    (8.5, 2.1, 2.5, "Dispatch policy", GREEN),
    (8.5, .9, 2.5, "Event log", CYAN)],
    [(3, 2, 0), (2, 1, 0), (1, 0, 0), (4, 5, 0), (4, 6, 0), (4, 7, 0)], 4.2)

fig, ax = plt.subplots(figsize=(9, 3.2))
ax.set(xlim=(0, 10), ylim=(0, 5))
ax.axis("off")
for x, label in [(1, "Caller"), (5, "Portfolio"), (9, "Policy")]:
    ax.text(x, 4.7, label, weight="bold", ha="center", color=BLUE, fontsize=12)
    ax.plot([x, x], [.2, 4.4], color=GRAY, lw=.8, ls=":")
for y, start, end, label in [(3.8, 1, 5, "dispatch(demand)"),
                             (2.8, 5, 9, "key(plant) for each asset"),
                             (1.8, 9, 5, "priority tuple"),
                             (.65, 5, 1, "plan and unmet demand")]:
    ax.annotate("", (end, y), (start, y), arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.text((start + end) / 2, y + .15, label, ha="center", va="bottom", fontsize=11)
save(fig, TOPIC, "sequence")

diagram("defects", [
    (1.7, 3, 2.9, "Shared default", RED),
    (1.7, 1.8, 2.9, "Silent exception", RED),
    (1.7, .6, 2.9, "Wrong angle unit", RED),
    (5, 3, 2.4, "Old state leaks", BLUE),
    (5, 1.8, 2.4, "Rows disappear", BLUE),
    (5, .6, 2.4, "Plausible number", BLUE),
    (8.3, 3, 2.9, "Call twice", GREEN),
    (8.3, 1.8, 2.9, "Reconcile row counts", GREEN),
    (8.3, .6, 2.9, "Use a known arc", GREEN)],
    [(0, 3, 0), (1, 4, 0), (2, 5, 0), (3, 6, 0), (4, 7, 0), (5, 8, 0)], 3.6)
