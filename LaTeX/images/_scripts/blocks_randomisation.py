"""Figures for the lecture on two factors, blocks and randomisation.

Every data set is constructed or simulated with a fixed seed.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from style import BLUE, CYAN, GRAY, ORANGE, save, setup

TOPIC = "blocks-randomisation"
LIGHT = "#9FC3DC"
COLORS = (BLUE, ORANGE, CYAN)
# Rows are treatments, columns are blocks.
BLOCKED = np.array([[9, 9, 12, 14], [11, 15, 16, 18], [13, 15, 17, 19]])
# Keys are (water, fertiliser); three plots per cell.
CELLS = {("low", "none"): [3, 4, 5], ("low", "added"): [4, 5, 6],
         ("high", "none"): [5, 6, 7], ("high", "added"): [10, 11, 12]}


def two_factor_data():
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for name, c in (("low", ORANGE), ("high", BLUE)):
        means = []
        for k, level in enumerate(("none", "added")):
            v = np.array(CELLS[name, level])
            ax.plot(k + np.array([-0.04, 0, 0.04]), v, "o", color=c, ms=4, alpha=0.6)
            means.append(v.mean())
        ax.plot([0, 1], means, "-", color=c)
        ax.text(1.09, means[1], f"{name} water", color=c, va="center")
    ax.set_xticks([0, 1], ["no fertiliser", "fertiliser"])
    ax.set(ylabel="yield", xlim=(-0.3, 1.65), ylim=(2, 13))
    save(fig, TOPIC, "two_factor_data")


def interaction_patterns():
    patterns = (("parallel: no interaction", (4, 6), (7, 9)),
                ("not parallel: effect differs in size", (4, 5), (6, 11)),
                ("crossing: effect changes direction", (5, 9), (9, 6)))
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.3), sharey=True)
    for ax, (title, low, high) in zip(axes, patterns):
        ax.plot([0, 1], low, "o-", color=ORANGE, label="low water")
        ax.plot([0, 1], high, "o-", color=BLUE, label="high water")
        ax.set_xticks([0, 1], ["none", "added"])
        ax.set(title=title, xlim=(-0.25, 1.25), ylim=(2, 12), xlabel="fertiliser")
        ax.title.set_fontsize(8.5)
    axes[0].set_ylabel("mean yield")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, TOPIC, "interaction_patterns")


def log_scale():
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4))
    for ax, f, label in zip(axes, (lambda v: v, np.log10), ("mean count", "$\\log_{10}$ of mean count")):
        ax.plot([0, 1], [f(10), f(20)], "o-", color=ORANGE, label="cool")
        ax.plot([0, 1], [f(30), f(60)], "o-", color=BLUE, label="warm")
        ax.set_xticks([0, 1], ["no sugar", "sugar"])
        ax.set(ylabel=label, xlim=(-0.25, 1.25))
    axes[0].set_ylim(0, 68)
    axes[1].set_ylim(0.8, 1.95)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, TOPIC, "log_scale")


def block_lines():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    for k, (row, c) in enumerate(zip(BLOCKED, COLORS)):
        axes[0].plot(np.full(4, k) + np.array([-0.09, -0.03, 0.03, 0.09]), row, "o", color=c)
        axes[0].plot([k - 0.25, k + 0.25], [row.mean()] * 2, color=c, lw=2)
        axes[1].plot(range(4), row, "o-", color=c, label=f"treatment {'ABC'[k]}")
    axes[0].set_xticks(range(3), ["A", "B", "C"])
    axes[1].set_xticks(range(4), ["1", "2", "3", "4"])
    axes[0].set(xlabel="treatment", ylabel="yield", title="blocks ignored", ylim=(7.5, 20))
    axes[1].set(xlabel="block", title="blocks shown")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    save(fig, TOPIC, "block_lines")


def block_split():
    fig, ax = plt.subplots(figsize=(6.2, 1.7))
    ax.barh(1, 56, color=BLUE)
    ax.barh(1, 64, left=56, color=ORANGE)
    ax.barh(0, 56, color=BLUE)
    ax.barh(0, 60, left=56, color=LIGHT)
    ax.barh(0, 4, left=116, color=ORANGE)
    ax.text(28, 1, "treatments 56", color="white", ha="center", va="center")
    ax.text(88, 1, "residual 64", color="white", ha="center", va="center")
    ax.text(28, 0, "treatments 56", color="white", ha="center", va="center")
    ax.text(86, 0, "blocks 60", ha="center", va="center")
    ax.text(121, 0, "residual 4", color=ORANGE, va="center")
    ax.set_yticks([0, 1], ["with blocks", "without blocks"])
    ax.set(xlabel="sum of squares (total 120)", xlim=(0, 138))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, TOPIC, "block_split")


def field_layout():
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
    fill = dict(zip("ABC", COLORS))
    grouped = list("AAAABBBBCCCC")
    blocked = [name for _ in range(4) for name in rng.permutation(list("ABC"))]
    titles = ("grouped by treatment: confounded", "random order inside each block")
    for ax, plan, title in zip(axes, (grouped, blocked), titles):
        for x, name in enumerate(plan):
            ax.add_patch(Rectangle((x, 0), 0.94, 1, color=fill[name], alpha=0.85))
            ax.text(x + 0.47, 0.5, name, color="white", ha="center", va="center", fontsize=9)
        if plan is blocked:
            for b in range(4):
                ax.text(3 * b + 1.47, 1.18, f"block {b + 1}", ha="center", fontsize=8)
                if b > 0:
                    ax.plot([3 * b - 0.03, 3 * b - 0.03], [-0.1, 1.5], color=GRAY, lw=1)
        ax.imshow(np.linspace(0, 1, 100)[None, :], extent=(0, 12, -0.75, -0.3), aspect="auto", cmap="Greens", alpha=0.9)
        ax.text(0, -1.2, "dry", fontsize=8)
        ax.text(12, -1.2, "wet", fontsize=8, ha="right")
        ax.set(xlim=(-0.1, 12.1), ylim=(-1.4, 1.7), title=title)
        ax.axis("off")
    fig.tight_layout()
    save(fig, TOPIC, "field_layout")


def confounded_numbers():
    rng = np.random.default_rng(42)
    n = 200
    soil = rng.normal(0, 1, n)
    chosen = soil + rng.normal(0, 0.7, n) > 0
    assigned = rng.permutation(n) < n // 2
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
    for ax, t, title in zip(axes, (chosen, assigned), ("farmers chose the plots", "plots assigned at random")):
        y = 50 + 6 * soil + 2 * t + rng.normal(0, 2, n)
        ax.plot(soil[~t], y[~t], "o", color=ORANGE, ms=3, alpha=0.7, label="untreated")
        ax.plot(soil[t], y[t], "o", color=BLUE, ms=3, alpha=0.7, label="treated")
        gap = y[t].mean() - y[~t].mean()
        print(title, "difference", round(gap, 1), "soil gap", round(soil[t].mean() - soil[~t].mean(), 2))
        ax.set(title=f"{title}: difference {gap:.1f}", xlabel="soil quality")
        ax.title.set_fontsize(8.5)
    axes[0].set_ylabel("yield")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, TOPIC, "confounded_numbers")


def balance_by_chance():
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(4.7, 2.6))
    for n, c in ((5, ORANGE), (20, CYAN), (100, BLUE)):
        gap = rng.normal(size=(20000, n)).mean(1) - rng.normal(size=(20000, n)).mean(1)
        ax.hist(gap, np.arange(-2.5, 2.51, 0.1), density=True, histtype="step", color=c, lw=1.5, label=f"{n} units per group")
        print(n, "share of trials with a gap above half a standard deviation:", round((abs(gap) > 0.5).mean(), 3))
    ax.set(xlabel="difference in mean soil quality between the groups", yticks=[], xlim=(-2.2, 2.2))
    ax.legend(loc="upper right", fontsize=7)
    save(fig, TOPIC, "balance_by_chance")


def replication():
    rng = np.random.default_rng(6)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, (houses, plants), title in zip(axes, ((2, 10), (10, 2)), ("2 rooms per treatment, 10 plants each", "10 rooms per treatment, 2 plants each")):
        x = 0
        for name, c in (("A", BLUE), ("B", ORANGE)):
            start = x
            for _ in range(houses):
                level = rng.normal(20, 2)
                v = level + rng.normal(0, 3, plants) * 0.6
                ax.plot(np.full(plants, x), v, "o", color=c, ms=3, alpha=0.6)
                ax.plot([x - 0.3, x + 0.3], [level, level], color=c, lw=2)
                x += 1
            ax.text((start + x - 1) / 2, 13.2, f"treatment {name}", color=c, ha="center", fontsize=8)
            x += 1
        ax.set(title=title, xticks=[], xlabel="one column per room", ylim=(12.5, 27.5))
    axes[0].set_ylabel("growth")
    fig.tight_layout()
    save(fig, TOPIC, "replication")


def standard_error_budget():
    fig, ax = plt.subplots(figsize=(4.7, 2.7))
    k = np.arange(1, 31)
    for rooms, c in ((2, ORANGE), (5, CYAN), (10, BLUE)):
        ax.plot(k, np.sqrt(4 / rooms + 9 / (rooms * k)), color=c, label=f"{rooms} rooms")
        ax.axhline(np.sqrt(4 / rooms), color=c, ls=":", lw=1)
    ax.set(xlabel="plants measured in each room", ylabel="standard error of a mean", ylim=(0, 2.7), xlim=(1, 30))
    ax.legend(loc="upper right", ncols=3)
    save(fig, TOPIC, "standard_error_budget")


if __name__ == "__main__":
    setup()
    two_factor_data()
    interaction_patterns()
    log_scale()
    block_lines()
    block_split()
    field_layout()
    confounded_numbers()
    balance_by_chance()
    replication()
    standard_error_budget()
