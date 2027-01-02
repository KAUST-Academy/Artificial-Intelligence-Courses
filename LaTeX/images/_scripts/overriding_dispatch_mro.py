"""Reproduce dispatch, the diamond and the C3 merge, then draw the traces."""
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


TOPIC = "overriding-dispatch-mro"


def merge(*orders):
    rows = [list(seq) for seq in orders]
    result = []
    while rows:
        heads = [row[0] for row in rows]
        for candidate in heads:
            if all(candidate not in row[1:] for row in rows):
                print("merge", rows, "choose", candidate)
                result.append(candidate)
                for row in rows:
                    if row[0] == candidate:
                        row.pop(0)
                rows = [row for row in rows if row]
                break
        else:
            raise ValueError("inconsistent order")
    return result


trace = []


class Asset:
    def __init__(self):
        trace.append("Asset")
        super().__init__()


class Thermal(Asset):
    def __init__(self):
        trace.append("Thermal")
        super().__init__()


class Storage(Asset):
    def __init__(self):
        trace.append("Storage")
        super().__init__()


class HybridPlant(Thermal, Storage):
    pass


HybridPlant()
order = ["HybridPlant"] + merge(["Thermal", "Asset", "object"],
                                ["Storage", "Asset", "object"],
                                ["Thermal", "Storage"])
assert order == [t.__name__ for t in HybridPlant.__mro__]
assert trace == order[1:-1]
print(order, trace, trace.count("Asset"))
trace.clear()


class Left(Asset):
    def __init__(self):
        trace.append("Thermal")
        Asset.__init__(self)


class Right(Asset):
    def __init__(self):
        trace.append("Storage")
        Asset.__init__(self)


class Direct(Left, Right):
    def __init__(self):
        Left.__init__(self)
        Right.__init__(self)


Direct()
assert trace.count("Asset") == 2
print(trace, trace.count("Asset"))
print("Example availability", 20 * .75, 20 * .5)

diagram("lookup", [
    (1.2, 1.2, 1.9, "plant.label()", BLUE),
    (4, 1.2, 2.2, "HybridPlant\nno definition", GRAY),
    (6.8, 1.2, 1.9, "Thermal\nlabel found", GREEN),
    (9, 1.2, 1.5, "bind to\nplant", CYAN)],
    [(0, 1, 0), (1, 2, 0), (2, 3, 0)], 2.4)

diagram("diamond", [
    (5, 3.2, 2.3, "Asset", BLUE),
    (2.6, 1.9, 2.3, "Thermal", CYAN), (7.4, 1.9, 2.3, "Storage", CYAN),
    (5, .55, 2.3, "HybridPlant", BLUE)],
    [(3, 1, 0), (3, 2, 0), (1, 0, 0), (2, 0, 0)], 3.8)

diagram("merge", [
    (1.3, 2.4, 2, "Thermal", GREEN), (4, 2.4, 2, "Asset", RED),
    (6.7, 2.4, 2, "object", GRAY),
    (1.3, 1.5, 2, "Storage", CYAN), (4, 1.5, 2, "Asset", RED),
    (6.7, 1.5, 2, "object", GRAY),
    (1.3, .6, 2, "Thermal", GREEN), (4, .6, 2, "Storage", CYAN),
    (8.9, 2.4, 1.6, "left order", BLUE), (8.9, 1.5, 1.6, "right order", BLUE),
    (8.9, .6, 1.6, "base list", BLUE)],
    [(0, 1, 0), (1, 2, 0), (3, 4, 0), (4, 5, 0), (6, 7, 0)])

diagram("paths", [
    (1.2, 2, 1.9, "Cooperative", BLUE),
    (3.4, 2, 1.6, "Thermal", CYAN), (5.6, 2, 1.6, "Storage", CYAN),
    (7.7, 2, 1.6, "Asset", GREEN),
    (1.2, .7, 1.9, "Direct", BLUE),
    (3.4, .7, 1.6, "Thermal", CYAN), (5.3, .7, 1.4, "Asset", RED),
    (7.2, .7, 1.6, "Storage", CYAN), (9.1, .7, 1.4, "Asset", RED)],
    [(1, 2, 0), (2, 3, 0), (5, 6, 0), (6, 7, 0), (7, 8, 0)], 2.7)

diagram("mixins", [
    (1.2, 1.25, 2, "Report", BLUE), (4, 1.25, 2.2, "PrefixMixin\nadd site", CYAN),
    (6.9, 1.25, 2.1, "UnitMixin\nappend MW", CYAN),
    (9.1, 1.25, 1.4, "Base\nvalue", GREEN)],
    [(0, 1, 0), (1, 2, 0), (2, 3, 0)], 2.5)
