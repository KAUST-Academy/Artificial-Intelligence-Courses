"""Figures for the lecture on exploring data with graphics.

Car figures use the Auto MPG table (R. Quinlan, UCI Machine Learning Repository,
CC BY 4.0), read from a pinned public copy. All other data are constructed.
"""
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, save, setup

TOPIC = "exploring-data"
WAITS = np.array([12, 15, 11, 18, 14, 13, 16, 45])
ORIGIN = {1: "USA", 2: "Europe", 3: "Japan"}
COLOURS = {"USA": BLUE, "Europe": ORANGE, "Japan": CYAN}


def load_cars():
    path = hf_hub_download("scikit-learn/auto-mpg", "auto-mpg.csv", repo_type="dataset",
                           revision="5df91be3ec941e3ce0e9e214d0be2d208bcb6b05")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert digest == "afa6a13c662fc0fb39168ad2e64ecb802b9aab7efef13639cc9937c6106b10b3"
    cars = pd.read_csv(path, na_values="?")
    return cars.assign(made=cars["origin"].map(ORIGIN))


def waits_mean_median():
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 2.5), sharex=True)
    for ax, values, label in zip(axes, (WAITS, WAITS[:-1]), ("all eight", "without 45")):
        ax.plot(values, np.zeros(len(values)), "o", color=BLUE, ms=7, alpha=0.75)
        ax.plot(values.mean(), 0.5, "v", color=RED, ms=9)
        ax.plot(np.median(values), 0.5, "D", color=GREEN, ms=7)
        ax.set(ylim=(-0.4, 1.1), yticks=[], ylabel=label)
        ax.spines["left"].set_visible(False)
    axes[0].annotate("mean 18.0", (18, 0.5), (19.2, 0.42), color=RED)
    axes[0].annotate("median 14.5", (14.5, 0.5), (6.3, 0.42), color=GREEN)
    axes[1].annotate("mean 14.1, median 14.0", (14.1, 0.5), (15.6, 0.42), color=GRAY)
    axes[1].set(xlabel="waiting time (minutes)", xlim=(5, 48))
    save(fig, TOPIC, "waits_mean_median")


def same_mean():
    rng = np.random.default_rng(3)
    one = rng.normal(0, 1, 200)
    two = np.concatenate([rng.normal(-1, 0.25, 100), rng.normal(1, 0.25, 100)])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), sharex=True, sharey=True)
    for ax, raw, name, colour in zip(axes, (one, two), ("service A", "service B"), (BLUE, ORANGE)):
        x = 20 + 5 * (raw - raw.mean()) / raw.std(ddof=1)
        assert abs(x.mean() - 20) < 1e-9 and abs(x.std(ddof=1) - 5) < 1e-9
        ax.hist(x, np.arange(4, 38, 2), color=colour, edgecolor="white")
        ax.axvline(20, color=RED, lw=1.5, ls="--")
        ax.set(title=name, xlabel="waiting time (minutes)")
    axes[0].set_ylabel("customers")
    save(fig, TOPIC, "same_mean")


def bin_widths(cars):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for ax, width in zip(axes, (1000, 250, 25)):
        ax.hist(cars["weight"], np.arange(1500, 5501, width), color=BLUE,
                edgecolor="white", lw=0.5 if width > 25 else 0)
        ax.set(title=f"bins of {width} pounds", xlabel="weight (pounds)", xlim=(1400, 5600))
    axes[0].set_ylabel("cars")
    fig.tight_layout()
    save(fig, TOPIC, "bin_widths")


def shape_words():
    rng = np.random.default_rng(11)
    data = {"symmetric": rng.normal(0, 1, 3000), "right-skewed": rng.gamma(2, 1, 3000),
            "left-skewed": -rng.gamma(2, 1, 3000),
            "two peaks": np.concatenate([rng.normal(-2, 0.7, 1500), rng.normal(2, 0.7, 1500)])}
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 1.9))
    for ax, (name, x) in zip(axes, data.items()):
        ax.hist(x, 26, color=CYAN, edgecolor="white", lw=0.4)
        ax.axvline(x.mean(), color=RED, lw=1.5, ls="--")
        ax.axvline(np.median(x), color=GREEN, lw=1.5)
        ax.set(title=name, xticks=[], yticks=[])
    axes[0].plot([], [], color=RED, ls="--", label="mean")
    axes[0].plot([], [], color=GREEN, label="median")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.13))
    save(fig, TOPIC, "shape_words")


def ecdf(ax, values, **kw):
    x = np.sort(values)
    span = x[-1] - x[0]
    xs = np.concatenate([[x[0] - 0.08 * span], x, [x[-1] + 0.08 * span]])
    ys = np.concatenate([[0], np.arange(1, len(x) + 1) / len(x), [1]])
    ax.step(xs, ys, where="post", **kw)


def ecdf_steps():
    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    ecdf(ax, WAITS, color=BLUE)
    x = np.sort(WAITS)
    ax.plot(x, np.arange(1, 9) / 8, "o", color=BLUE, ms=5)
    ax.plot([8, 16], [0.75, 0.75], ":", color=RED, lw=1.3)
    ax.plot([16, 16], [0, 0.75], ":", color=RED, lw=1.3)
    ax.annotate("6 of 8 waits are\n16 minutes or less", (16, 0.75), (20.5, 0.42), color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.set(xlabel="waiting time $x$ (minutes)", ylabel="share of values $\\leq x$", xlim=(8, 48),
           ylim=(0, 1.05), yticks=[0, 0.25, 0.5, 0.75, 1])
    save(fig, TOPIC, "ecdf_steps")


def ecdf_weight(cars):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    axes[0].hist(cars["weight"], np.arange(1500, 5501, 250), color=BLUE, edgecolor="white", lw=0.5)
    axes[0].set(xlabel="weight (pounds)", ylabel="cars")
    ecdf(axes[1], cars["weight"], color=BLUE)
    for share in (0.25, 0.5, 0.75):
        q = np.percentile(cars["weight"], 100 * share)
        axes[1].plot([1300, q, q], [share, share, 0], ":", color=RED, lw=1.2)
    axes[1].set(xlabel="weight (pounds)", ylabel="share of cars", xlim=(1300, 5500), ylim=(0, 1.03),
                yticks=[0, 0.25, 0.5, 0.75, 1])
    fig.tight_layout()
    save(fig, TOPIC, "ecdf_weight")


def box_anatomy():
    fig, ax = plt.subplots(figsize=(6.8, 2.1))
    ax.boxplot(WAITS, vert=False, widths=0.42, patch_artist=True, positions=[1],
               boxprops=dict(facecolor="#DCE8F2", edgecolor=BLUE), medianprops=dict(color=GREEN, lw=2.2),
               whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE),
               flierprops=dict(marker="o", markerfacecolor=RED, markeredgecolor=RED))
    ax.axvline(22.125, color=GRAY, ls=":", lw=1.3, ymax=0.8)
    notes = [("smallest value\n11", 11, 1.0, 7.6, 1.62), ("$Q_1$\n12.75", 12.75, 1.21, 11.9, 1.62),
             ("median\n14.5", 14.5, 1.21, 15.0, 1.62), ("$Q_3$\n16.5", 16.5, 1.21, 18.3, 1.62),
             ("upper fence\n22.1", 22.125, 1.3, 23.8, 1.62), ("beyond the fence\n45", 45, 1.06, 41, 1.62)]
    for text, x, y, tx, ty in notes:
        ax.annotate(text, (x, y), (tx, ty), ha="center", fontsize=8,
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7))
    ax.annotate("whisker ends\nat 18", (18, 0.92), (18.2, 0.42), fontsize=8, ha="center",
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7))
    ax.set(ylim=(0.3, 2.05), yticks=[], xlabel="waiting time (minutes)", xlim=(5, 48))
    ax.spines["left"].set_visible(False)
    save(fig, TOPIC, "box_anatomy")


def box_hides():
    rng = np.random.default_rng(5)
    one = np.sort(rng.uniform(0, 1, 400)) * 20 + 10
    low, high = rng.normal(15, 0.8, 200), rng.normal(25, 0.8, 200)
    two = np.concatenate([low, high])
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 2.7), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 1]))
    for col, (x, name, colour) in enumerate([(one, "evenly spread", BLUE), (two, "two clusters", ORANGE)]):
        axes[0, col].hist(x, np.arange(8, 33, 1), color=colour, edgecolor="white", lw=0.4)
        axes[0, col].set(title=name, yticks=[])
        axes[1, col].boxplot(x, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                             boxprops=dict(facecolor="#EEF2F6"), medianprops=dict(color=GREEN, lw=2))
        axes[1, col].set(yticks=[], xlabel="value")
    fig.tight_layout(h_pad=0.3)
    save(fig, TOPIC, "box_hides")


def origin_boxes(cars):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    order = ["USA", "Europe", "Japan"]
    for ax, column, label in zip(axes, ("mpg", "weight"), ("miles per gallon", "weight (pounds)")):
        parts = ax.boxplot([cars.loc[cars.made == m, column] for m in order], patch_artist=True,
                           widths=0.55, medianprops=dict(color="black", lw=1.6),
                           flierprops=dict(marker="o", ms=3))
        for box, m in zip(parts["boxes"], order):
            box.set(facecolor=COLOURS[m], alpha=0.55)
        ax.set_xticks([1, 2, 3], [f"{m}\n$n={(cars.made == m).sum()}$" for m in order])
        ax.set_ylabel(label)
    fig.tight_layout()
    save(fig, TOPIC, "origin_boxes")


def origin_histograms(cars):
    fig, axes = plt.subplots(3, 1, figsize=(4.0, 3.3), sharex=True)
    for ax, m in zip(axes, ("USA", "Europe", "Japan")):
        x = cars.loc[cars.made == m, "mpg"]
        ax.hist(x, np.arange(8, 50, 2), density=True, color=COLOURS[m], edgecolor="white", lw=0.4)
        ax.axvline(x.median(), color="black", lw=1.3)
        ax.set(yticks=[], ylim=(0, 0.1))
        ax.text(0.98, 0.72, m, transform=ax.transAxes, ha="right", color=COLOURS[m], weight="bold")
    axes[-1].set_xlabel("miles per gallon (line: median)")
    fig.tight_layout(h_pad=0.3)
    save(fig, TOPIC, "origin_histograms")


def scatter_weight(cars):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.plot(cars["weight"], cars["mpg"], "o", ms=3.2, color=BLUE, alpha=0.5, mew=0)
    ax.set(xlabel="weight (pounds)", ylabel="miles per gallon", xlim=(1500, 5300), ylim=(5, 50))
    save(fig, TOPIC, "scatter_weight")


def running_median(x, y, width, grid):
    return np.array([np.median(y[np.abs(x - g) <= width / 2]) for g in grid])


def smoother(cars):
    x, y = cars["weight"].to_numpy(), cars["mpg"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4), sharey=True)
    for ax, width in zip(axes, (100, 600, 3000)):
        grid = np.linspace(1850, 4650, 141)
        ax.plot(x, y, "o", ms=2.3, color=GRAY, alpha=0.45, mew=0)
        ax.plot(grid, running_median(x, y, width, grid), color=RED, lw=1.8)
        ax.set(title=f"window {width} pounds", xlabel="weight (pounds)")
    axes[0].set_ylabel("miles per gallon")
    fig.tight_layout()
    save(fig, TOPIC, "smoother")


def correlation_patterns():
    rng = np.random.default_rng(8)
    x = np.linspace(-2, 2, 81)
    cases = [(x, 0.8 * x + rng.normal(0, 0.5, 81)), (x, x ** 2 + rng.normal(0, 0.25, 81)),
             (np.append(rng.normal(0, 0.35, 40), 5), np.append(rng.normal(0, 0.35, 40), 5))]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for ax, (a, b), name in zip(axes, cases, ("straight trend", "curve", "one distant point")):
        ax.plot(a, b, "o", ms=3.3, color=CYAN, mew=0)
        ax.set(title=f"{name}: $r = {np.corrcoef(a, b)[0, 1]:.2f}$".replace("-0.00", "0.00"),
               xticks=[], yticks=[])
    save(fig, TOPIC, "correlation_patterns")


def anscombe():
    """Four data sets of F. J. Anscombe, The American Statistician 27(1), 1973."""
    x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
    sets = [(x, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
            (x, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
            (x, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
            ([8] * 7 + [19] + [8] * 3, [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89])]
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.1), sharex=True, sharey=True)
    for i, (ax, (a, b)) in enumerate(zip(axes, sets), 1):
        slope, intercept = np.polyfit(a, b, 1)
        assert np.mean(a) == 9 and round(np.mean(b), 1) == 7.5 and round(np.corrcoef(a, b)[0, 1], 2) == 0.82
        assert round(slope, 1) == 0.5 and round(intercept, 1) == 3.0
        ax.plot([3, 20], [intercept + 3 * slope, intercept + 20 * slope], color=RED, lw=1.2)
        ax.plot(a, b, "o", color=BLUE, ms=4)
        ax.set(title=f"data set {i}", xlabel="$x$", xlim=(3, 20), ylim=(2, 14))
    axes[0].set_ylabel("$y$")
    fig.tight_layout()
    save(fig, TOPIC, "anscombe")


def log_scale():
    rng = np.random.default_rng(2)
    x = np.exp(rng.normal(3, 1.0, 2000))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    axes[0].hist(x, 50, color=ORANGE, edgecolor="white", lw=0.3)
    axes[0].set(title="linear axis", xlabel="response time (ms)", ylabel="requests")
    axes[1].hist(x, np.logspace(-0.3, 3, 40), color=ORANGE, edgecolor="white", lw=0.3)
    axes[1].set(title="logarithmic axis", xlabel="response time (ms)", xscale="log")
    axes[1].set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    fig.tight_layout()
    save(fig, TOPIC, "log_scale")


def third_variable(cars):
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    for m, marker in (("USA", "o"), ("Europe", "s"), ("Japan", "^")):
        part = cars[cars.made == m]
        ax.plot(part["weight"], part["mpg"], marker, ms=3.4, color=COLOURS[m], alpha=0.65, mew=0, label=m)
    ax.axvspan(2500, 3500, color=GRAY, alpha=0.12, lw=0)
    ax.set(xlabel="weight (pounds)", ylabel="miles per gallon", xlim=(1500, 5300), ylim=(5, 50))
    ax.legend(markerscale=1.6)
    save(fig, TOPIC, "third_variable")


def truncated_axis():
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4))
    values, names = [82.1, 83.4, 84.0], ["A", "B", "C"]
    for ax, low, title in zip(axes, (81.5, 0), ("axis starts at 81.5", "axis starts at 0")):
        ax.bar(names, values, color=[GRAY, GRAY, RED], width=0.6)
        ax.set(ylim=(low, 84.3 if low else 100), title=title, xlabel="system", ylabel="accuracy (%)")
    fig.tight_layout()
    save(fig, TOPIC, "truncated_axis")


def hidden_sizes():
    rng = np.random.default_rng(21)
    groups = [("branch A", 200, 15.0), ("branch B", 180, 16.0), ("branch C", 4, 21.0)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for i, (name, n, centre) in enumerate(groups):
        x = rng.normal(0, 1, n)
        x = centre + 4.5 * (x - x.mean()) / x.std()
        axes[0].bar(i, x.mean(), color=BLUE, width=0.6)
        axes[1].plot(i + rng.uniform(-0.2, 0.2, n), x, "o", ms=3 if n > 10 else 6, color=BLUE, alpha=0.4, mew=0)
        axes[1].plot([i - 0.3, i + 0.3], [x.mean()] * 2, color=RED, lw=2)
    axes[0].set_xticks(range(3), [g[0] for g in groups])
    axes[1].set_xticks(range(3), [f"{g[0]}\n$n={g[1]}$" for g in groups])
    axes[0].set(ylabel="waiting time (minutes)", title="means only")
    axes[1].set(title="every customer, with the mean in red")
    fig.tight_layout()
    save(fig, TOPIC, "hidden_sizes")


if __name__ == "__main__":
    setup()
    table = load_cars()
    waits_mean_median()
    same_mean()
    shape_words()
    ecdf_steps()
    box_anatomy()
    box_hides()
    correlation_patterns()
    anscombe()
    log_scale()
    truncated_axis()
    hidden_sizes()
    for draw in (bin_widths, ecdf_weight, origin_boxes, origin_histograms, scatter_weight, smoother,
                 third_variable):
        draw(table)
