"""Generate the quicksort and integer-sort figures and check the worked traces."""

from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from math import ceil, factorial, log2

from matplotlib.patches import Rectangle

from style import BLUE, CYAN, GRAY, RED, plt, save, setup

TOPIC = "quicksort-sorting-bounds"
LIGHT = "#DDF3F6"
PINK = "#FCE6EA"
SKY = "#E3EAF4"
GOLD = "#FCEDCB"


def panel(width, height, xlim, ylim):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set(xlim=xlim, ylim=ylim)
    ax.axis("off")
    return fig, ax


def label(ax, x, y, s, color=BLUE, size=10, bold=False):
    ax.text(x, y, s, ha="center", va="center", fontsize=size, color=color,
            weight="bold" if bold else "normal")


def box(ax, x, y, fill, edge=BLUE, w=.92, h=.68):
    ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, facecolor=fill,
                           edgecolor=edge, linewidth=.85))


def split_profile(n, divisor):
    active = [n]
    result = []
    while active:
        result.append(sum(k - 1 for k in active))
        children = []
        for size in active:
            left = size // divisor if divisor else 0
            children.extend([left, size - left - 1])
        active = [v for v in children if v > 1]
    return result


def splits():
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 2.45), layout="constrained")
    for ax, title, d, color in zip(axs, ["Median", "Minimum"], [2, 0], [BLUE, RED]):
        ys = split_profile(7, d)
        assert ys == ([6, 4] if d else [6, 5, 4, 3, 2, 1])
        bars = ax.bar(range(len(ys)), ys, width=.65, color=color)
        ax.bar_label(bars, padding=2, color=color)
        ax.set(xlim=(-.6, 5.6), ylim=(0, 7.5), xticks=range(6),
               xlabel="Depth", yticks=[0, 2, 4, 6])
        ax.set_title(f"{title} pivots    /    Total {sum(ys)}", color=color)
    axs[0].set_ylabel("Classifications")
    save(fig, TOPIC, "split_profiles")

    ns = [2 ** h - 1 for h in range(3, 10)]
    counts = {d: [sum(split_profile(n, d)) for n in ns] for d in (2, 4, 0)}
    for index, n in enumerate(ns):
        assert counts[2][index] == (n+1) * int(log2(n+1)) - 2*n
        assert counts[0][index] == n*(n-1)//2
    assert [counts[d][4] for d in counts] == [642, 790, 8001]
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 2.55), layout="constrained")
    for d, name, color, marker in [(2, "Median", BLUE, "o"), (4, "Quarter", CYAN, "s"),
                                    (0, "Extreme", RED, "D")]:
        ax = axs[int(d == 0)]
        ys = [c / (n*log2(n)) for n, c in zip(ns, counts[d])]
        ax.plot(range(len(ns)), ys, color=color, marker=marker, label=name, ms=4)
    for ax in axs:
        ax.set_xticks(range(len(ns)), ns)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Records")
        ax.legend(loc="upper left" if ax is axs[1] else "lower right")
    axs[0].set_ylabel(r"Classifications / $(n\log_2 n)$")
    save(fig, TOPIC, "split_costs")


def partition(items):
    arr = list(items)
    p = arr[0][0]
    a, i, b = 0, 1, len(arr)
    rows = []
    action = "Start"
    while True:
        assert all(k < p for k, _ in arr[:a])
        assert all(k == p for k, _ in arr[a:i])
        assert all(k > p for k, _ in arr[b:])
        assert sorted(arr) == sorted(items)
        rows.append((action, arr.copy(), a, i, b))
        if i == b:
            return rows
        x = arr[i][0]
        if x < p:
            arr[a], arr[i] = arr[i], arr[a]
            a, i = a+1, i+1
            action = f"{x} smaller"
        elif x > p:
            b -= 1
            arr[b], arr[i] = arr[i], arr[b]
            action = f"{x} larger"
        else:
            i += 1
            action = f"{x} equal"


def row(ax, state, y):
    _, arr, a, i, b = state
    for pos, (key, tag) in enumerate(arr):
        color = SKY if pos < a else PINK if pos < i else "white" if pos < b else LIGHT
        box(ax, pos+.5, y, color, GRAY if color == "white" else BLUE)
        label(ax, pos+.5, y, f"{key}{tag}", RED if color == PINK else BLUE, bold=True)


def partitions():
    example = [(4, "a"), (7, ""), (4, "b"), (2, ""), (5, ""), (1, ""), (4, "c")]
    states = partition(example)
    assert len(states) == 7 and states[-1][2:] == (2, 5, 5)
    assert states[-1][1][2:5] == [(4, "b"), (4, "a"), (4, "c")]
    fig, ax = panel(7.9, 1.55, (-.55, 7.55), (-1, 1.2))
    row(ax, states[4], 0)
    for x, text in [(0, "l = 0"), (1, "a = 1"), (4, "i = 4"), (6, "b = 6"),
                    (7, "r = 7")]:
        ax.plot([x, x], [.38, .63], color=GRAY, lw=.9)
        label(ax, x, .84, text, size=9)
    for x, txt in [(.5, "Smaller"), (2.5, "Equal"), (5, "Unknown"), (6.5, "Larger")]:
        label(ax, x, -.68, txt, size=9)
    save(fig, TOPIC, "regions")

    fig, ax = panel(8.0, 3.2, (-2, 9.45), (-.5, 7.2))
    for j, state in enumerate(states):
        y = 6-j
        row(ax, state, y)
        label(ax, -1, y, state[0], size=9)
        label(ax, 8.25, y, str(state[2:]), size=9)
    for i in range(7):
        label(ax, i+.5, 6.86, str(i), GRAY, size=9)
    label(ax, -1, 6.86, "Action", GRAY, size=9)
    label(ax, 8.25, 6.86, "(a, i, b)", GRAY, size=9)
    save(fig, TOPIC, "partition_trace")


def pivot_count(permutation):
    if len(permutation) < 2:
        return 0
    p = permutation[0]
    left = [v for v in permutation if v < p]
    right = [v for v in permutation if v > p]
    return len(permutation)-1 + pivot_count(left) + pivot_count(right)


def pivots():
    fig, ax = panel(7.8, 1.55, (-.5, 7.5), (-1.0, 1.1))
    for k in range(1, 8):
        fill = PINK if k in (2, 6) else LIGHT if 2 < k < 6 else SKY
        box(ax, k-.5, 0, fill)
        label(ax, k-.5, 0, str(k), RED if fill == PINK else BLUE, bold=True)
    ax.plot([1, 6], [.52, .52], color=RED, lw=1)
    label(ax, 3.5, .82, "Ranks 2 through 6", RED)
    for x, txt in [(.5, "Outside"), (1.5, "Compare"), (3.5, "Separate"),
                   (5.5, "Compare"), (6.5, "Outside")]:
        label(ax, x, -.68, txt, size=9)
    save(fig, TOPIC, "pair_event")

    n = 7
    hist = Counter(map(pivot_count, permutations(range(n))))
    mean = Fraction(sum(k*v for k, v in hist.items()), factorial(n))
    harmonic = sum(Fraction(1, i) for i in range(1, n+1))
    assert mean == 2*(n+1)*harmonic-4*n
    assert round(float(mean), 2) == 13.49
    assert min(hist) == 10 and max(hist) == 21 and hist[21] == 64
    fig, ax = plt.subplots(figsize=(7.5, 2.35), layout="constrained")
    ax.bar(sorted(hist), [100*hist[k]/factorial(n) for k in sorted(hist)], color=BLUE)
    ax.axvline(float(mean), ls="--", color=RED, label=f"Mean {float(mean):.2f}")
    ax.set(xticks=range(min(hist), max(hist)+1), xlabel="Classifications",
           ylabel="Probability (%)")
    ax.legend()
    save(fig, TOPIC, "pivot_distribution")


def scatter():
    keys = [2, 0, 2, 3, 0, 2]
    freq = [keys.count(k) for k in range(4)]
    starts = [sum(freq[:k]) for k in range(4)]
    assert starts == [0, 2, 2, 5]
    records = [f"{v}{chr(97 + keys[:i].count(v))}" for i, v in enumerate(keys)]
    out = [None]*len(keys)
    fig, ax = panel(7.6, 2.95, (-2.8, 6.2), (-.6, 6.25))
    for i, (k, rec) in enumerate(zip(keys, records)):
        dest = starts[k]
        starts[k] += 1
        out[dest] = rec
        label(ax, -2.12, 5-i, rec, bold=True)
        label(ax, -.88, 5-i, str(dest))
        for j, written in enumerate(out):
            fill = "white" if written is None else PINK if j == dest else LIGHT
            box(ax, j+.5, 5-i, fill, GRAY, h=.80)
            if written:
                label(ax, j+.5, 5-i, written, RED if j == dest else BLUE, bold=j==dest)
    assert out == ["0a", "0b", "2a", "2b", "2c", "3a"]
    label(ax, -2.12, 5.93, "Arrival", GRAY, size=9)
    label(ax, -.88, 5.93, "Slot", GRAY, size=9)
    for j in range(6):
        label(ax, j+.5, 5.93, f"B[{j}]", GRAY, size=9)
    save(fig, TOPIC, "stable_scatter")


def radix():
    keys = [321, 14, 221, 103, 212, 132]
    fig, ax = panel(7.7, 2.12, (-2.25, 6.1), (-.47, 3.45))
    for p, title in enumerate(["Input", "Units", "Tens", "Hundreds"]):
        if p:
            keys.sort(key=lambda k: k // 10**(p-1) % 10)
            assert keys == sorted(keys, key=lambda k: k % 10**p)
        label(ax, -1.2, 3-p, title, size=9, bold=True)
        for j, k in enumerate(keys):
            box(ax, j+.5, 3-p, SKY)
            for pos, digit in enumerate(f"{k:03}"):
                selected = pos == 3-p
                label(ax, j+.5+(pos-1)*.21, 3-p, digit,
                      RED if selected else BLUE, bold=selected)
    for r, total in [(4, 32896), (8, 17408), (16, 139264)]:
        assert ceil(32/r)*(4096+2**r) == total
    save(fig, TOPIC, "radix_passes")


def verify():
    for n in range(1, 8):
        for seq in product(range(3), repeat=n):
            assert len(partition(list(zip(seq, range(n))))) == n
    for a, b, c in permutations(range(3)):
        if a < b:
            order = "abc" if b < c else "acb" if a < c else "cab"
        else:
            order = "bac" if a < c else "bca" if b < c else "cba"
        assert order == "".join(sorted("abc", key=dict(a=a, b=b, c=c).get))
    assert [ceil(log2(factorial(n))) for n in [3, 4, 5, 8]] == [3, 5, 7, 16]


if __name__ == "__main__":
    setup()
    verify()
    splits()
    partitions()
    pivots()
    scatter()
    radix()
