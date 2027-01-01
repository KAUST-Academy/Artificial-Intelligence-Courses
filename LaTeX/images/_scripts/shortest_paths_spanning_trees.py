"""Draw the weighted examples and verify their labels and tree costs."""
from itertools import combinations
from math import inf
from style import setup, save, plt, BLUE, RED, CYAN, GRAY
from matplotlib.patches import FancyBboxPatch

TOPIC = "shortest-paths-spanning-trees"
ROADS = {"SA": 6, "SB": 2, "BA": 1, "BC": 5, "AC": 2, "AT": 7, "CT": 2}
LINKS = {"AB": 1, "CD": 2, "EF": 3, "AC": 4, "BD": 5, "DE": 6, "CE": 7, "DF": 8}


def graph(ax, positions, edges, directed=False, active=None, selected=()):
    for e, w in edges.items():
        a, b = e
        x, y = positions[a]
        u, v = positions[b]
        live = active is None or e in active
        color = CYAN if e in selected else BLUE if live else GRAY
        curved = directed and b+a in edges
        ax.annotate("", (u, v), (x, y), arrowprops=dict(
            arrowstyle="-|>" if directed else "-", shrinkA=12, shrinkB=12,
            lw=4.5 if e in selected else 1.8, color=color, ls="-" if live else "--",
            connectionstyle="arc3,rad=.43" if curved else "arc3"))
        dy = (-.34 if u > x else .34) if curved else 0
        ax.text((x+u)/2, (y+v)/2+dy, str(w), color=RED if live else GRAY,
                ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
    for a, (x, y) in positions.items():
        ax.text(x, y, a, color="white", weight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=.45", fc=BLUE, ec=BLUE))
    ax.axis("off")


def trace(vertices, edges, passes):
    d = dict.fromkeys(vertices, inf)
    d["S"] = 0
    for _ in range(passes):
        for e, w in edges.items():
            u, v = e
            if d[u]+w < d[v]:
                d[v] = d[u]+w
                yield e, list(d.values())


def routes():
    fig, ax = plt.subplots(figsize=(7, 2))
    ax.set(xlim=(-.6, 6.6), ylim=(-.5, 2.5))
    graph(ax, dict(S=(0, 1), A=(2, 2), B=(2, 0), C=(4, 0), T=(6, 1)),
          ROADS, True)
    save(fig, TOPIC, "routes")
    rows = list(trace("SABCT", ROADS, 1))
    assert rows[-1][1] == [0, 3, 2, 5, 7]
    assert list(trace("SABCT", dict(ROADS, AC=-4), 1))[-1][1][-2:] == [-1, 1]
    delayed = dict(BT=3, AB=-2, SA=4, ST=9)
    assert [list(trace("SABT", delayed, j))[-1][1][-1] for j in (1, 2, 3)] == [9, 9, 5]
    fig, ax = plt.subplots(figsize=(6.1, 2.2))
    ax.axis("off")
    data = [[a+" to "+b]+[r"$\infty$" if x == inf else str(x) for x in d]
            for (a, b), d in rows]
    table = ax.table(cellText=data, colLabels=["Edge", *"SABCT"], cellLoc="center",
                     loc="center", bbox=[0, 0, 1, 1])
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        hot = i and j == 1+"SABCT".index(rows[i-1][0][1])
        cell.set_facecolor(BLUE if not i else CYAN if hot else "#eaf1f5")
        cell.get_text().set_color("white" if not i or hot else BLUE)
    save(fig, TOPIC, "labels")
    fig, ax = plt.subplots(figsize=(6, 1.6))
    ax.set(xlim=(-.45, 4.95), ylim=(-.72, .72))
    graph(ax, {a: (i*1.5, 0) for i, a in enumerate("SABT")},
          dict(SA=4, AB=1, BA=-3, BT=2), True)
    save(fig, TOPIC, "cycle")


def components(vertices, edges):
    groups = [{v} for v in vertices]
    for u, v in edges:
        a, b = [next(g for g in groups if k in g) for k in (u, v)]
        if a != b:
            a.update(b)
            groups.remove(b)
    return groups


def spanning():
    tri = dict(AB=2, AC=3, BC=2)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.2))
    for ax, selected, title in zip(axes, [("AB", "AC"), ("AB", "BC")],
                                   ["Shortest paths from A", "Minimum total length"]):
        ax.set(xlim=(-.6, 2.6), ylim=(-.5, 2.45))
        graph(ax, dict(A=(0, 0), B=(1, 2), C=(2, 0)), tri, active=selected)
        ax.set_title(f"{title}: {sum(tri[e] for e in selected)}", color=BLUE)
    save(fig, TOPIC, "trees")
    fig, ax = plt.subplots(figsize=(7, 2.35))
    ax.set(xlim=(-.5, 5.5), ylim=(-.55, 2.55))
    graph(ax, dict(A=(0, 2), B=(0, 0), C=(2.5, 2), D=(2.5, 0),
                   E=(5, 2), F=(5, 0)), LINKS, selected=("AB", "CD"))
    ax.axvline(.65, color=RED, ls="--", lw=1)
    save(fig, TOPIC, "cut")
    assert min(sum(LINKS[e] for e in es) for es in combinations(LINKS, 5)
               if len(components("ABCDEF", es)) == 1) == 16
    chosen, reached = [], {"A"}
    while len(reached) < 6:
        e = min((e for e in LINKS if len(set(e) & reached) == 1), key=LINKS.get)
        chosen.append(e)
        reached.update(e)
    assert chosen == ["AB", "AC", "CD", "DE", "EF"]
    fig, ax = plt.subplots(figsize=(6.8, 2.4))
    ax.set(xlim=(-2.4, 6.1), ylim=(-.55, 5.55))
    ax.axis("off")
    for i, e in enumerate(LINKS):
        if i == 6:
            break
        groups = components("ABCDEF", list(LINKS)[:i+1])
        ax.text(-.35, 5-i, ("Skip " if e == "BD" else "Join ")+e, ha="right",
                va="center", color=RED if e == "BD" else BLUE)
        for g in groups:
            start = min(ord(v)-65 for v in g)
            ax.add_patch(FancyBboxPatch((start+.06, 5-i-.34), len(g)-.12, .68,
                                        boxstyle="round,pad=.015,rounding_size=.12",
                                        ec=CYAN, fc="#eaf6f9"))
            for v in g:
                ax.text(ord(v)-64.5, 5-i, v, color=BLUE, ha="center", va="center")
    save(fig, TOPIC, "merges")


if __name__ == "__main__":
    setup()
    routes()
    spanning()
