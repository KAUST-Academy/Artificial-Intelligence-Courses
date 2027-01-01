"""Reproduce the search, merge, cost and remainder traces."""

from style import BLUE, CYAN, GRAY, RED, plt, save, setup
from matplotlib.patches import Rectangle

TOPIC = "divide-conquer-recurrences"
KEYS = [8, 3, 5, 9, 3, 6, 2, 7]
ORDERED = sorted(KEYS)
PALE = "#DBF1F4"
SOFT = "#EBEEF1"


def panel(size, bounds):
    fig, ax = plt.subplots(figsize=size)
    ax.axis("off")
    ax.axis(bounds)
    return fig, ax


def label(ax, x, y, text, color=BLUE, **kw):
    ax.text(x, y, text, ha="center", va="center", color=color, **kw)


def cells(ax, y, low, high, probe=None):
    for i, key in enumerate(ORDERED):
        live = low <= i < high
        edge = BLUE if live else "#C5CCD0"
        fill = RED if i == probe else ("white" if live else SOFT)
        ax.add_patch(Rectangle((i + .04, y - .33), .92, .66,
                               facecolor=fill, edgecolor=edge, lw=1))
        ink = "white" if i == probe else (BLUE if live else GRAY)
        label(ax, i + .5, y, str(key), ink, weight="bold")


def search():
    low, high = 0, len(ORDERED)
    trace = []
    while low < high:
        mid = (low + high) // 2
        trace.append((low, high, mid))
        if ORDERED[mid] < 3:
            low = mid + 1
        else:
            high = mid
    assert low == 1 and len(trace) == 4
    fig, ax = panel((7.4, 2.25), (-1.8, 10.2, -.5, 4.2))
    for j, (lo, hi, m) in enumerate(trace):
        y = 3 - j
        cells(ax, y, lo, hi, m)
        label(ax, -.9, y, f"[{lo}, {hi})")
        change = f"left = {m + 1}" if ORDERED[m] < 3 else f"right = {m}"
        label(ax, 9.1, y, change, RED)
    for i in range(8):
        label(ax, i + .5, 3.8, str(i), GRAY)
    label(ax, -.9, 3.8, "Range", weight="bold")
    label(ax, 9.1, 3.8, "Update", weight="bold")
    save(fig, TOPIC, "search_trace")

    fig, ax = panel((7.5, 1.45), (-.1, 8.1, -1.12, 1.1))
    cells(ax, 0, 1, 4)
    for i in range(8):
        label(ax, i + .5, .71, f"i = {i}", GRAY, fontsize=8)
    for left, right, group in [(0, 1, "< 3"), (1, 4, "Unresolved"),
                               (4, 8, "At least 3")]:
        ax.plot([left + .05, right - .05], [-.51] * 2, color=CYAN)
        label(ax, (left + right) / 2, -.84, group, weight="bold")
    save(fig, TOPIC, "partition")


def merge(left, right):
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i][0] <= right[j][0]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    return out + left[i:] + right[j:]


def merge_levels():
    fig, ax = panel((8.2, 2.5), (-1, 8.1, -.34, 3.37))
    runs = [[(key, i)] for i, key in enumerate(KEYS)]
    for y in range(4):
        width = len(runs[0])
        label(ax, -.55, y, f"{width} key" + ("s" if width > 1 else ""), GRAY)
        for j, run in enumerate(runs):
            x = j * width
            ax.add_patch(Rectangle((x + .07, y - .26), width - .14, .52,
                                   facecolor=PALE, edgecolor=BLUE, lw=.9))
            for k, (key, origin) in enumerate(run):
                tags = {1: "3a", 4: "3b"}
                label(ax, x + k + .5, y, tags.get(origin, str(key)),
                      RED if key == 3 else BLUE, weight="bold")
            if width < len(KEYS):
                parent = (j // 2 * 2 + 1) * width
                ax.plot([x + width / 2, parent], [y + .26, y + .74],
                        color=CYAN, lw=1)
        if len(runs) > 1:
            runs = [merge(runs[j], runs[j+1]) for j in range(0, len(runs), 2)]
    assert runs[0] == sorted((k, i) for i, k in enumerate(KEYS))
    save(fig, TOPIC, "merge_levels")


def tree():
    fig, ax = panel((8, 2.55), (-1.5, 10, -.35, 3.95))
    label(ax, -.8, 3.65, "Depth", GRAY)
    label(ax, 9, 3.65, "Level total", GRAY)
    total = 0
    for depth in range(4):
        y = 3 - depth
        span = 8 // (2 ** depth)
        work = span if span > 1 else 0
        label(ax, -.8, y, depth)
        label(ax, 9, y, work * (2 ** depth), RED, weight="bold")
        total += work * (2 ** depth)
        for j in range(2 ** depth):
            x = (j + .5) * span
            if depth:
                parent = (j // 2 * 2 + 1) * span
                ax.plot([x, parent], [y, y+1], color=CYAN, zorder=1, lw=1)
            ax.scatter(x, y, s=265, color=BLUE if work else SOFT, zorder=2)
            label(ax, x, y, work, "white" if work else GRAY, weight="bold")
    assert total == 24
    save(fig, TOPIC, "work_tree")


def costs():
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 2.25), layout="constrained")
    depths = range(6)
    for d, (ax, title) in enumerate(zip(axs, [r"$1$", r"$n$", r"$n^2$"])):
        ys = [2 ** j * (32 // 2 ** j) ** d for j in depths]
        assert ys[-1] == 32
        ax.bar(depths, ys, width=.68, color=[BLUE] * 5 + [CYAN])
        ax.set_xticks(list(depths))
        ax.set_xlabel("Depth")
        ax.set_title("Local cost  " + title, color=BLUE, weight="bold")
        ax.set_ylim(0, 1.12 * max(ys))
    axs[0].set_ylabel("Work per depth")
    save(fig, TOPIC, "level_costs")


def remainders():
    fig, ax = panel((7.7, 2.15), (-1, 8.15, -.34, 3.15))
    for x, word in [(0, "Inputs"), (3.5, "Division"), (7, "New pair")]:
        label(ax, x, 2.8, word, GRAY, weight="bold")
    a, b = 84, 30
    y = 2
    while b:
        q, r = divmod(a, b)
        label(ax, 0, y, f"({a}, {b})", weight="bold")
        label(ax, 3.5, y, rf"$ {a} = {q}\times {b} + {r}$")
        label(ax, 7, y, f"({b}, {r})", RED, weight="bold")
        for start in [1, 5]:
            ax.annotate("", xy=(start + 1, y), xytext=(start, y),
                        arrowprops=dict(arrowstyle="->", color=CYAN))
        a, b = b, r
        y -= 1
    assert a == 6 and y == -1
    save(fig, TOPIC, "remainders")


if __name__ == "__main__":
    setup()
    search()
    merge_levels()
    tree()
    costs()
    remainders()
