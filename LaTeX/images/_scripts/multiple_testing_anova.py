"""Figures for the lecture on multiple testing and the analysis of variance.

Every data set is constructed or simulated with a fixed seed.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, save, setup

TOPIC = "multiple-testing-anova"
LIGHT = "#9FC3DC"
GROUPS = {"A": np.array([6, 8, 7]), "B": np.array([9, 11, 10]), "C": np.array([7, 9, 8])}
COLORS = (BLUE, ORANGE, CYAN)
P_VALUES = np.array([0.001, 0.012, 0.019, 0.041, 0.300])


def false_finding():
    m = np.arange(1, 101)
    fig, ax = plt.subplots(figsize=(4.7, 2.7))
    ax.plot(m, 1 - 0.95 ** m, color=RED, label="each test at 0.05")
    ax.plot(m, 1 - (1 - 0.05 / m) ** m, color=BLUE, label="each test at $0.05/m$")
    for k in (5, 20, 50):
        v = 1 - 0.95 ** k
        ax.plot(k, v, "o", color=RED, ms=4)
        ax.annotate(f"{v:.2f}", (k, v), (5, -10), textcoords="offset points", color=RED, fontsize=8)
    ax.set(xlabel="number of independent tests $m$", ylabel="P(at least one false finding)", ylim=(0, 1.03), xlim=(0, 100))
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.45))
    save(fig, TOPIC, "false_finding")


def twenty_nulls():
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    studies = 12
    p = stats.ttest_ind(rng.normal(size=(studies, 20, 15)), rng.normal(size=(studies, 20, 15)), axis=2).pvalue
    for k in range(studies):
        low = p[k] < 0.05
        ax.plot(np.full((~low).sum(), k + 1), p[k][~low], "o", color=LIGHT, ms=3.5)
        ax.plot(np.full(low.sum(), k + 1), p[k][low], "o", color=RED, ms=4.5)
    ax.axhline(0.05, color=RED, lw=1, ls="--")
    ax.set(xlabel="study (20 tests each, no real effect anywhere)", ylabel="$p$-value", ylim=(-0.03, 1.02))
    ax.set_xticks(range(1, studies + 1))
    save(fig, TOPIC, "twenty_nulls")
    print("studies with a false finding:", int((p < 0.05).any(axis=1).sum()), "of", studies, "| total", int((p < 0.05).sum()))


def benjamini_hochberg():
    k = np.arange(1, 6)
    fig, ax = plt.subplots(figsize=(4.7, 2.8))
    grid = np.linspace(0, 5.4, 10)
    ax.plot(grid, 0.05 * grid / 5, color=BLUE, label="Benjamini-Hochberg $0.05\\,k/m$")
    ax.step(np.arange(0.5, 6), [0.05 / (5 - i) for i in range(5)] + [0.05], where="post", color=GREEN, lw=1.2, label="Holm $0.05/(m-k+1)$")
    ax.axhline(0.01, color=ORANGE, lw=1.2, label="Bonferroni $0.05/m$")
    ax.plot(k[:3], P_VALUES[:3], "o", color=RED, ms=6)
    ax.plot(k[3:4], P_VALUES[3:4], "o", mfc="white", color=RED, ms=6)
    ax.annotate("0.300, off the scale", (5, 0.0595), (3.85, 0.0555), ha="center", fontsize=8, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    for i in range(4):
        shift = ((7, 3), (-4, 7), (-25, 6), (-27, 5))[i]
        ax.annotate(f"{P_VALUES[i]:.3f}", (k[i], P_VALUES[i]), shift, textcoords="offset points", fontsize=8, color=RED)
    ax.set(xlabel="rank $k$", ylabel="$p$-value", xlim=(0.5, 5.5), ylim=(0, 0.06))
    ax.set_xticks(k)
    ax.legend(loc="upper left", fontsize=7, bbox_to_anchor=(0, 1.03))
    save(fig, TOPIC, "benjamini_hochberg")


def three_groups():
    fig, ax = plt.subplots(figsize=(4.5, 2.7))
    start = 0
    for (name, x), c in zip(GROUPS.items(), COLORS):
        pos = np.arange(start, start + 3)
        ax.vlines(pos, x.mean(), x, color=c, lw=1.2)
        ax.plot(pos, x, "o", color=c, ms=6)
        ax.hlines(x.mean(), start - 0.4, start + 2.4, color=c, lw=2)
        ax.annotate("", (start + 2.65, x.mean()), (start + 2.65, 25 / 3), arrowprops=dict(arrowstyle="<->", color=GRAY, lw=1))
        start += 4
    ax.axhline(25 / 3, color=RED, ls="--", lw=1)
    ax.text(11.1, 25 / 3, "overall\nmean 8.33", color=RED, va="center", fontsize=8)
    ax.set_xticks([1, 5, 9], ["solution A", "solution B", "solution C"])
    ax.set(ylabel="growth (cm)", xlim=(-0.8, 11))
    save(fig, TOPIC, "three_groups")


def strong_and_weak():
    rng = np.random.default_rng(11)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
    means = (9, 10, 12)
    for ax, s, title in zip(axes, (0.5, 3), ("small spread within groups", "large spread within groups")):
        for k, (m, c) in enumerate(zip(means, COLORS)):
            x = rng.normal(0, 1, 12)
            x = m + s * (x - x.mean()) / x.std(ddof=1)
            ax.plot(k + np.linspace(-0.2, 0.2, 12), x, "o", color=c, ms=3.5)
            ax.plot([k - 0.3, k + 0.3], [m, m], color=c, lw=2)
        f = 12 * np.var(means, ddof=1) / s ** 2
        ax.set(title=f"{title}: $F = {f:.1f}$")
        ax.set_xticks(range(3), ["A", "B", "C"])
    axes[0].set_ylabel("response")
    fig.tight_layout()
    save(fig, TOPIC, "strong_and_weak")


def variation_split():
    fig, ax = plt.subplots(figsize=(5.6, 1.5))
    ax.barh(1, 20, color=GRAY, alpha=0.5)
    ax.barh(0, 14, color=BLUE)
    ax.barh(0, 6, left=14, color=ORANGE)
    ax.text(10, 1, "total 20", ha="center", va="center")
    ax.text(7, 0, "between groups 14", ha="center", va="center", color="white")
    ax.text(17, 0, "within 6", ha="center", va="center", color="white")
    ax.set(yticks=[], xlabel="sum of squares", xlim=(0, 20))
    ax.spines["left"].set_visible(False)
    save(fig, TOPIC, "variation_split")


def f_distribution():
    x = np.linspace(0, 10, 500)
    fig, ax = plt.subplots(figsize=(4.7, 2.6))
    ax.plot(x, stats.f.pdf(x, 2, 6), color=BLUE)
    tail = x[x >= 7]
    ax.fill_between(tail, stats.f.pdf(tail, 2, 6), color=RED)
    ax.axvline(stats.f.ppf(0.95, 2, 6), color=GRAY, ls="--", lw=1, ymax=0.45)
    ax.text(5.05, 0.47, "5% limit 5.14", color=GRAY, ha="center", fontsize=8)
    ax.annotate("observed $F = 7.0$\n$p = 0.027$", (7.15, 0.012), (7.4, 0.2), color=RED, fontsize=8, arrowprops=dict(arrowstyle="->", color=RED))
    ax.set(xlabel="$F$ with 2 and 6 degrees of freedom", ylabel="density", ylim=(0, 1.02), xlim=(0, 10))
    save(fig, TOPIC, "f_distribution")


def residual_patterns():
    rng = np.random.default_rng(5)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.3), sharey=True)
    fitted = np.array([5, 8, 11, 14])
    for ax, kind in zip(axes, ("no pattern", "spread grows with the mean", "one outlier")):
        for m in fitted:
            e = rng.normal(0, 1, 12)
            if kind.startswith("spread"):
                e *= m / 7
            if kind == "one outlier" and m == 8:
                e[3] = 5.2
            ax.plot(np.full(12, m), e, "o", color=BLUE, ms=3, alpha=0.7)
            if kind == "one outlier" and m == 8:
                ax.plot(m, 5.2, "o", color=RED, ms=5)
        ax.axhline(0, color=GRAY, lw=1)
        ax.set(title=kind, xlabel="group mean")
    axes[0].set_ylabel("residual")
    fig.tight_layout()
    save(fig, TOPIC, "residual_patterns")


def tukey_intervals():
    half = stats.studentized_range.ppf(0.95, 3, 6) * (1 / 3) ** 0.5
    plain = stats.t.ppf(0.975, 6) * (2 / 3) ** 0.5
    fig, ax = plt.subplots(figsize=(4.9, 2.3))
    for k, (name, d) in enumerate((("B - A", 3), ("C - A", 1), ("B - C", 2))):
        c = RED if d > half else BLUE
        ax.errorbar(d, -k, xerr=half, color=c, marker="o", ms=5, capsize=4)
        ax.errorbar(d, -k - 0.25, xerr=plain, color=GRAY, marker="o", ms=3, capsize=2, lw=1)
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.set_yticks([0, -1, -2], ["B $-$ A", "C $-$ A", "B $-$ C"])
    ax.set(xlabel="difference in mean growth (cm)", ylim=(-2.6, 0.5), xlim=(-2, 6))
    save(fig, TOPIC, "tukey_intervals")


def largest_gap():
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(4.7, 2.6))
    x = np.linspace(0, 6, 300)
    for k, c in ((2, GRAY), (3, BLUE), (6, ORANGE)):
        z = rng.normal(size=(40000, k, 10))
        m = z.mean(2)
        s = np.sqrt(z.var(2, ddof=1).mean(1))
        gap = (m.max(1) - m.min(1)) / (s * np.sqrt(2 / 10))
        ax.hist(gap, np.arange(0, 6, 0.1), density=True, histtype="step", color=c, lw=1.5, label=f"{k} groups")
        print(k, "groups: share above the single-pair limit", round((gap > stats.t.ppf(0.975, 9 * k)).mean(), 3))
    ax.axvline(2, color=RED, ls="--", lw=1)
    ax.text(2.05, 0.83, "about 2: limit for one pair", color=RED, fontsize=8)
    ax.set(xlabel="largest difference between two means, in standard errors", ylabel="density", xlim=(0, 6), ylim=(0, 0.9))
    ax.legend(loc="center right")
    save(fig, TOPIC, "largest_gap")


def trend_contrast():
    dose = np.array([0, 1, 2, 3])
    mean = np.array([20.0, 21.0, 22.5, 23.5])
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    ax.errorbar(dose, mean, yerr=stats.t.ppf(0.975, 16) * 2 / 5 ** 0.5, color=BLUE, marker="o", ls="none", capsize=4)
    slope = ((dose - 1.5) * mean).sum() / ((dose - 1.5) ** 2).sum()
    ax.plot(dose, mean.mean() + slope * (dose - 1.5), color=RED, lw=1.3)
    ax.set(xlabel="dose", ylabel="mean response, 95% interval")
    ax.set_xticks(dose)
    save(fig, TOPIC, "trend_contrast")
    ssb = 5 * ((mean - mean.mean()) ** 2).sum()
    c = np.array([-3, -1, 1, 3])
    l = (c * mean).sum()
    ssc = 5 * l ** 2 / (c ** 2).sum()
    print("trend: SSB", ssb, "F", ssb / 3 / 4, stats.f.sf(ssb / 12, 3, 16), "contrast", l, ssc, ssc / 4, stats.f.sf(ssc / 4, 1, 16), "slope", slope, "half", stats.t.ppf(0.975, 16) * 2 / (25) ** 0.5)


if __name__ == "__main__":
    setup()
    false_finding()
    twenty_nulls()
    benjamini_hochberg()
    three_groups()
    strong_and_weak()
    variation_split()
    f_distribution()
    residual_patterns()
    tukey_intervals()
    largest_gap()
    trend_contrast()
