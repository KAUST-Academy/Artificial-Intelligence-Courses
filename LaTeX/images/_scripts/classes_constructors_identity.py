"""Original object diagrams. Run this file to rebuild the vector graphics."""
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


TOPIC = "classes-constructors-identity"

diagram("lookup", [
    (1, 2.2, 1.4, "east", BLUE), (1, .8, 1.4, "west", BLUE),
    (4, 2.2, 2.5, "Instance dictionary\ncapacity_mw: 18", CYAN),
    (4, .8, 2.5, "Instance dictionary\ncapacity_mw: 25", CYAN),
    (8, 1.5, 3, "PowerPlant class\nunit: MW\ngigawatts: function", BLUE)],
    [(0, 2, 0), (1, 3, 0), (2, 4, 0), (3, 4, 0)])

diagram("shared", [
    (1, 2.2, 1.5, "Grid A", BLUE), (1, .8, 1.5, "Grid B", BLUE),
    (4, 1.5, 2.3, "Class attribute\nplants", RED),
    (8, 1.5, 3, "One list after A adds\n[East]", RED)],
    [(0, 2, 0), (1, 2, 0), (2, 3, 0)])

diagram("identity", [
    (1, 2.45, 1.5, "p1", BLUE), (1, 1.5, 1.5, "alias", BLUE),
    (1, .55, 1.5, "p2", BLUE),
    (4.4, 2, 2.6, "Object A\nEast, 18 MW", CYAN),
    (4.4, .55, 2.6, "Object B\nEast, 18 MW", CYAN),
    (8.1, 1.35, 3, "A and B\nDifferent identities\nEqual field values", GREEN)],
    [(0, 3, 0), (1, 3, 0), (2, 4, 0)])

diagram("factory", [
    (1.1, 1, 1.9, "CSV row\ntext fields", BLUE),
    (3.75, 1, 2.3, "from_csv_row\nselect columns", CYAN),
    (6.4, 1, 1.8, "cls(...)\nvalidate", CYAN),
    (8.9, 1, 1.8, "Plant\nnumeric MW", GREEN)],
    [(0, 1, 0), (1, 2, 0), (2, 3, 0)], 2)

diagram("generated", [
    (1.5, 1.5, 2.5, "Annotated fields\ncountry: str\nmw: float", BLUE),
    (5, 1.5, 2.4, "@dataclass\ndefault options", CYAN),
    (8.5, 2.5, 2.5, "__init__", GREEN),
    (8.5, 1.5, 2.5, "__repr__", GREEN),
    (8.5, .5, 2.5, "__eq__", GREEN)],
    [(0, 1, 0), (1, 2, 0), (1, 3, 0), (1, 4, 0)])
print("Example capacities (GW):", 18 / 1000, 25 / 1000, "total MW:", 18 + 25)
