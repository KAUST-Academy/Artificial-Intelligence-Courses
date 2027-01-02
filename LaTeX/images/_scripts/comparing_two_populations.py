"""Figures for the lecture on comparing two populations.

Every data set is constructed or simulated with a fixed seed.
"""
from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, save, setup

TOPIC = "comparing-two-populations"
LIGHT = "#9FC3DC"
MIX_A = np.array([43, 45, 44, 46, 42, 44])
MIX_B = np.array([34, 46, 38, 42, 36, 44, 40, 40, 33, 47])
AFTER = np.array([23, 27, 25, 30, 25])
BEFORE = np.array([20, 22, 21, 26, 21])


def spread(n, width=0.16):
    return np.linspace(-width, width, n)


def two_mixes():
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    for k, (x, c) in enumerate(((MIX_A, BLUE), (MIX_B, ORANGE))):
        ax.plot(k + spread(len(x)), x, "o", color=c, ms=5)
        ax.plot([k - 0.28, k + 0.28], [x.mean()] * 2, color=c, lw=2)
        ax.text(k + 0.31, x.mean(), f"{x.mean():.0f}", va="center", color=c)
    ax.set_xticks([0, 1], ["mix A, $n = 6$", "mix B, $n = 10$"])
    ax.set(ylabel="strength (MPa)", xlim=(-0.5, 1.6))
    save(fig, TOPIC, "two_mixes")


def difference_sampling():
    rng = np.random.default_rng(42)
    a = rng.normal(44, 3, (20000, 9)).mean(1)
    b = rng.normal(40, 4, (20000, 16)).mean(1)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    bins = np.arange(35, 49, 0.25)
    axes[0].hist(a, bins, color=BLUE, alpha=0.6, label="$\\bar X$: standard error 1")
    axes[0].hist(b, bins, color=ORANGE, alpha=0.6, label="$\\bar Y$: standard error 1")
    axes[0].set(xlabel="sample mean", yticks=[], ylim=(0, 3000))
    axes[0].legend(loc="upper left")
    axes[1].hist(a - b, np.arange(-3, 11, 0.25), color=CYAN, alpha=0.7)
    axes[1].axvline(4, color=RED, lw=1.2)
    axes[1].set(xlabel="$\\bar X - \\bar Y$: standard error 1.41", yticks=[])
    fig.tight_layout()
    save(fig, TOPIC, "difference_sampling")


def pooled_goes_wrong():
    rng = np.random.default_rng(42)
    ratios = np.array([1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, (n1, n2) in zip(axes, ((20, 20), (10, 40))):
        out = {True: [], False: []}
        for r in ratios:
            x = rng.normal(0, r, (20000, n1))
            y = rng.normal(0, 1, (20000, n2))
            for equal in out:
                out[equal].append((stats.ttest_ind(x, y, axis=1, equal_var=equal).pvalue < 0.05).mean())
        ax.plot(ratios, out[True], "o-", color=RED, ms=4, label="pooled")
        ax.plot(ratios, out[False], "s-", color=BLUE, ms=4, label="Welch")
        ax.axhline(0.05, color=GRAY, ls=":", lw=1)
        ax.set(xscale="log", title=f"$n_1 = {n1}$, $n_2 = {n2}$", xlabel="$\\sigma_1 / \\sigma_2$")
        ax.set_xticks(ratios, ["1/4", "1/3", "1/2", "1", "2", "3", "4"])
        ax.minorticks_off()
    axes[0].set_ylabel("share of false alarms")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, TOPIC, "pooled_goes_wrong")


def same_ten_numbers():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    for k, (x, c) in enumerate(((BEFORE, ORANGE), (AFTER, BLUE))):
        axes[0].plot(k + spread(5), np.sort(x), "o", color=c)
        axes[0].plot([k - 0.28, k + 0.28], [x.mean()] * 2, color=c, lw=2)
    for b, a in zip(BEFORE, AFTER):
        axes[1].plot([0, 1], [b, a], "-", color=GRAY, lw=1)
    axes[1].plot(np.zeros(5), BEFORE, "o", color=ORANGE)
    axes[1].plot(np.ones(5), AFTER, "o", color=BLUE)
    axes[0].set(title="two groups of five values", ylabel="output")
    axes[1].set(title="five units, each measured twice")
    for ax in axes:
        ax.set_xticks([0, 1], ["before", "after"])
        ax.set_xlim(-0.5, 1.5)
    fig.tight_layout()
    save(fig, TOPIC, "same_ten_numbers")


def differences_axis():
    fig, ax = plt.subplots(figsize=(5.2, 1.7))
    d = AFTER - BEFORE
    for v, c in zip(*np.unique(d, return_counts=True)):
        ax.plot([v] * c, 0.12 + 0.16 * np.arange(c), "o", color=BLUE, ms=6)
    half = stats.t.ppf(0.975, 4) * d.std(ddof=1) / 5 ** 0.5
    ax.errorbar(4, -0.2, xerr=half, color=RED, capsize=4, marker="D", ms=4)
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.text(0.08, 0.5, "no change", color=GRAY, fontsize=8)
    ax.text(5.05, -0.24, "mean and 95% interval", color=RED, fontsize=8)
    ax.set(xlim=(-0.6, 7.4), ylim=(-0.4, 0.68), yticks=[], xlabel="after minus before")
    ax.spines["left"].set_visible(False)
    save(fig, TOPIC, "differences_axis")


def variation_removed():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1, 1.25]})
    axes[0].bar([0, 1], [AFTER.var(ddof=1) + BEFORE.var(ddof=1), (AFTER - BEFORE).var(ddof=1)],
                color=[ORANGE, BLUE], width=0.55)
    for k, v in enumerate((12.5, 0.5)):
        axes[0].text(k, v + 0.3, f"{v}", ha="center")
    axes[0].set_xticks([0, 1], ["independent", "paired"])
    axes[0].set(ylabel="variance of one difference", ylim=(0, 14.5))
    r = np.linspace(0, 0.99, 200)
    axes[1].plot(r, np.sqrt(1 - r), color=BLUE)
    for v in (0.5, 0.8, 0.95):
        axes[1].plot(v, np.sqrt(1 - v), "o", color=RED, ms=4)
        axes[1].text(v - 0.02, np.sqrt(1 - v) - 0.1, f"{np.sqrt(1 - v):.2f}", color=RED, ha="right", fontsize=8)
    axes[1].set(xlabel="correlation within pairs", ylabel="standard error ratio", ylim=(0, 1.05), xlim=(0, 1))
    fig.tight_layout()
    save(fig, TOPIC, "variation_removed")


def quantile_line(ax, x, color, title):
    x = np.sort(x)
    z = stats.norm.ppf((np.arange(1, len(x) + 1) - 0.5) / len(x))
    q1, q3 = np.percentile(x, [25, 75])
    ax.axline((0, (q1 + q3) / 2), slope=(q3 - q1) / 1.349, color=RED, lw=1)
    ax.plot(z, x, "o", color=color, ms=3.5)
    ax.set(title=title, xlabel="normal quantile")


def check_differences():
    rng = np.random.default_rng(8)
    unit = np.exp(rng.normal(3, 0.6, 40))
    before = unit + rng.normal(0, 1.5, 40)
    after = unit + 3 + rng.normal(0, 1.5, 40)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    quantile_line(axes[0], before, ORANGE, "before: skewed")
    quantile_line(axes[1], after, BLUE, "after: skewed")
    quantile_line(axes[2], after - before, GREEN, "differences: close to a line")
    fig.tight_layout()
    save(fig, TOPIC, "check_differences")


def permutation_distribution():
    pool = np.r_[AFTER, BEFORE]
    total = pool.sum()
    diffs = np.array([pool[list(c)].sum() for c in combinations(range(10), 5)])
    diffs = (2 * diffs - total) / 5
    signs = np.array([np.mean(np.array(s) * (AFTER - BEFORE)) for s in product((1, -1), repeat=5)])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, v, title in zip(axes, (diffs, signs), ("regroup ten values: 252 ways", "flip signs of five pairs: 32 ways")):
        values, counts = np.unique(v.round(6), return_counts=True)
        extreme = np.abs(values) >= 4 - 1e-6
        ax.bar(values[~extreme], counts[~extreme], width=0.26, color=LIGHT)
        ax.bar(values[extreme], counts[extreme], width=0.26, color=RED)
        ax.set(title=title, xlabel="mean difference", ylabel="arrangements", xlim=(-5.4, 5.4))
        ax.text(0.99, 0.9, f"{counts[extreme].sum()} of {counts.sum()}", color=RED, ha="right", transform=ax.transAxes)
    fig.tight_layout()
    save(fig, TOPIC, "permutation_distribution")


def importance():
    rows = [("A", 0.3, 0.1), ("B", 4.0, 3.2), ("C", 4.0, 0.9), ("D", 0.2, 0.7), ("E", 1.2, 4.0)]
    fig, ax = plt.subplots(figsize=(4.9, 2.6))
    ax.axvspan(-2, 2, color=LIGHT, alpha=0.35, lw=0)
    ax.plot([0, 0], [-4.6, 0.3], color=GRAY, ls="--", lw=1)
    for k, (name, m, h) in enumerate(rows):
        ax.errorbar(m, -k, xerr=h, color=BLUE, marker="o", ms=4, capsize=3)
    ax.set_yticks([-k for k in range(5)], [r[0] for r in rows])
    ax.set(xlabel="difference (MPa), with 95% interval", xlim=(-5, 8), ylim=(-4.6, 0.9))
    ax.text(0, 0.5, "too small to matter", ha="center", fontsize=8, color=BLUE)
    save(fig, TOPIC, "importance")


def effect_overlap():
    x = np.linspace(-3.5, 5, 400)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0), sharey=True)
    for ax, d in zip(axes, (0.2, 0.5, 1.5)):
        ax.fill_between(x, stats.norm.pdf(x), color=ORANGE, alpha=0.45, lw=0)
        ax.fill_between(x, stats.norm.pdf(x, d), color=BLUE, alpha=0.45, lw=0)
        ax.set(title=f"$d = {d}$", yticks=[], xlabel="standard deviations")
    fig.tight_layout()
    save(fig, TOPIC, "effect_overlap")


def units_per_group(d, power, alpha=0.05):
    """Size of each of two equal groups for a two-sided t-test."""
    def missing(n):
        df, shift = 2 * n - 2, d * np.sqrt(n / 2)
        cut = stats.t.ppf(1 - alpha / 2, df)
        return stats.nct.sf(cut, df, shift) + stats.nct.cdf(-cut, df, shift) - power
    return optimize.brentq(missing, 2, 60 / d ** 2)


def sample_size():
    d = np.linspace(0.15, 1.2, 60)
    fig, ax = plt.subplots(figsize=(4.7, 2.8))
    for p, c in ((0.9, ORANGE), (0.8, BLUE)):
        ax.plot(d, [units_per_group(v, p) for v in d], color=c, label=f"power {p:.0%}")
    for (v, n), off in zip(((0.2, 394), (0.5, 64), (0.8, 26)), ((5, 5), (5, 5), (-14, -12))):
        ax.plot(v, n, "o", color=RED, ms=4)
        ax.annotate(f"{n}", (v, n), off, textcoords="offset points", color=RED, fontsize=8)
    ax.set(yscale="log", xlabel="true difference in standard deviations", ylabel="units per group")
    ax.set_yticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.legend()
    save(fig, TOPIC, "sample_size")


if __name__ == "__main__":
    setup()
    two_mixes()
    difference_sampling()
    pooled_goes_wrong()
    same_ten_numbers()
    differences_axis()
    variation_removed()
    check_differences()
    permutation_distribution()
    importance()
    effect_overlap()
    sample_size()
