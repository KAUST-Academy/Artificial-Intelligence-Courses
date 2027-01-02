"""Figures for the lecture on quantile plots and sampling variation.

Every data set is constructed or simulated with a fixed seed.
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, save, setup

TOPIC = "quantiles-sampling-variation"
FIVE = np.array([4.1, 4.6, 5.0, 5.3, 5.9])


def normal_scores(n):
    return stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)


def reference_line(z, x):
    """Line through the quartiles of the sample and of the standard normal curve."""
    q1, q3 = np.percentile(x, [25, 75])
    slope = (q3 - q1) / (2 * stats.norm.ppf(0.75))
    return slope, (q1 + q3) / 2


def quantile_lookup():
    x = np.sort([2, 3, 5, 6, 8, 9, 11, 14, 15, 20])
    share = np.arange(1, 11) / 10
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    ax.step(np.concatenate([[0], x, [22]]), np.concatenate([[0], share, [1]]), where="post", color=BLUE)
    for p, q in ((0.3, 5), (0.8, 14)):
        ax.annotate("", (q, p), (0, p), arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
        ax.annotate("", (q, 0), (q, p), arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
        ax.text(q + 0.3, 0.04, f"{q}", color=RED)
    ax.set(xlabel="value", ylabel="share of values $\\leq x$", xlim=(0, 22), ylim=(0, 1.05),
           yticks=np.arange(0, 1.01, 0.2))
    save(fig, TOPIC, "quantile_lookup")


def sample_vs_sample():
    a, b = np.array([12, 14, 15, 17, 22]), np.array([18, 21, 22.5, 25.5, 33])
    shift = a + 6
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharex=True, sharey=True)
    for ax, y, title, label in ((axes[0], shift, "a shift: server B adds 6 ms", "$y = x + 6$"),
                                (axes[1], b, "a stretch: server C takes 1.5 times as long", "$y = 1.5\\,x$")):
        ax.plot([8, 36], [8, 36], "--", color=GRAY, lw=1.1)
        line = np.array([10, 24])
        ax.plot(line, line + 6 if y is shift else 1.5 * line, color=RED, lw=1.2, label=label)
        ax.plot(a, y, "o", color=BLUE, ms=6)
        ax.set(title=title, xlabel="server A (ms)", xlim=(9, 25), ylim=(9, 36))
        ax.legend(loc="upper left")
    axes[0].text(20.2, 17.6, "$y = x$", color=GRAY)
    axes[0].set_ylabel("other server (ms)")
    fig.tight_layout()
    save(fig, TOPIC, "sample_vs_sample")


def building_plot():
    z = normal_scores(5)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), sharex=True, sharey=True)
    for ax, k, title in zip(axes, (1, 3, 5), ("first pair", "three pairs", "all five pairs")):
        ax.plot(z[:k], FIVE[:k], "o", color=BLUE, ms=6.5)
        for a, b in zip(z[:k], FIVE[:k]):
            ax.plot([a, a, -1.9], [3.6, b, b], ":", color=GRAY, lw=0.9)
        ax.set(title=title, xlabel="normal quantile", xlim=(-1.9, 1.9), ylim=(3.6, 6.3))
    axes[2].plot([-1.7, 1.7], [5 - 1.7 * 0.7, 5 + 1.7 * 0.7], color=RED, lw=1.3)
    axes[2].text(-1.75, 6.08, "line: $5 + 0.7\\,z$", color=RED)
    axes[0].set_ylabel("ordered value")
    fig.tight_layout()
    save(fig, TOPIC, "building_plot")


def four_shapes():
    rng = np.random.default_rng(17)
    n = 200
    p = (np.arange(1, n + 1) - 0.5) / n
    jitter = lambda x, s: np.sort(x + rng.normal(0, s, n))
    cases = [("close to normal", np.sort(rng.normal(0, 1, n))),
             ("long right tail", np.sort(rng.exponential(1, n))),
             ("both tails long", jitter(stats.t.ppf(p, 2.5), 0.05)),
             ("two groups", np.sort(np.concatenate([rng.normal(-2, 0.6, n // 2), rng.normal(2, 0.6, n // 2)])))]
    z = normal_scores(n)
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 3.3))
    for col, (name, x) in enumerate(cases):
        axes[0, col].hist(x, 24, color=CYAN, edgecolor="white", lw=0.3)
        axes[0, col].set(title=name, xticks=[], yticks=[])
        slope, middle = reference_line(z, x)
        axes[1, col].plot(z, middle + slope * z, color=RED, lw=1.2)
        axes[1, col].plot(z, x, "o", ms=2.2, color=BLUE, mew=0)
        axes[1, col].set(xticks=[-2, 0, 2], yticks=[], xlabel="normal quantile",
                         ylim=(x.min() - 0.08 * np.ptp(x), x.max() + 0.08 * np.ptp(x)))
    axes[0, 0].set_ylabel("count")
    axes[1, 0].set_ylabel("ordered values")
    fig.tight_layout(h_pad=0.5)
    save(fig, TOPIC, "four_shapes")


def normal_wobble():
    rng = np.random.default_rng(4)
    fig, axes = plt.subplots(2, 6, figsize=(7.4, 2.7), sharex="row", sharey="row")
    for row, n in enumerate((15, 150)):
        z = normal_scores(n)
        for ax in axes[row]:
            x = np.sort(rng.normal(0, 1, n))
            ax.plot([-3, 3], [-3, 3], color=RED, lw=1)
            ax.plot(z, x, "o", ms=2.6 if n == 15 else 1.7, color=BLUE, mew=0)
            ax.set(xlim=(-3, 3), ylim=(-3.3, 3.3), xticks=[], yticks=[])
        axes[row, 0].set_ylabel(f"$n = {n}$")
    fig.tight_layout(w_pad=0.3, h_pad=0.4)
    save(fig, TOPIC, "normal_wobble")


def ties():
    rng = np.random.default_rng(6)
    x = np.sort(rng.normal(70, 8, 120))
    z = normal_scores(120)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.4), sharey=True)
    for ax, y, title in zip(axes, (x, 5 * np.round(x / 5)), ("measured to 0.1 kg", "rounded to 5 kg")):
        slope, middle = reference_line(z, x)
        ax.plot(z, middle + slope * z, color=RED, lw=1.2)
        ax.plot(z, y, "o", ms=2.8, color=BLUE, mew=0)
        ax.set(title=title, xlabel="normal quantile", xticks=[-2, 0, 2])
    axes[0].set_ylabel("ordered weights (kg)")
    fig.tight_layout()
    save(fig, TOPIC, "ties")


def three_models():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    axes[0].bar([0, 1], [0.7, 0.3], color=BLUE, width=0.5)
    axes[0].set(title="Bernoulli, $p = 0.3$", xticks=[0, 1], xlim=(-0.7, 1.7))
    k = np.arange(0, 9)
    axes[1].bar(k, stats.binom.pmf(k, 20, 0.1), color=ORANGE, width=0.7)
    axes[1].set(title="binomial, $n = 20$, $p = 0.1$", xticks=k)
    k = np.arange(0, 11)
    axes[2].bar(k, stats.poisson.pmf(k, 3), color=CYAN, width=0.7)
    axes[2].set(title="Poisson, mean 3", xticks=k[::2])
    for ax in axes:
        ax.set_xlabel("number of events $k$")
    axes[0].set_ylabel("probability")
    fig.tight_layout()
    save(fig, TOPIC, "three_models")


def nine_samples():
    means = {}
    for pair in product((2, 4, 6), repeat=2):
        means[sum(pair) / 2] = means.get(sum(pair) / 2, 0) + 1
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.4), sharey=True)
    axes[0].bar([2, 4, 6], [1 / 3] * 3, color=GRAY, width=0.6)
    axes[0].set(title="one draw", xlabel="value", ylabel="probability", xlim=(1, 7), xticks=range(2, 7))
    axes[1].bar(list(means), [c / 9 for c in means.values()], color=BLUE, width=0.6)
    axes[1].set(title="mean of two draws", xlabel="sample mean", xlim=(1, 7), xticks=range(2, 7),
                yticks=[0, 1 / 9, 2 / 9, 3 / 9], yticklabels=["0", "1/9", "2/9", "3/9"])
    fig.tight_layout()
    save(fig, TOPIC, "nine_samples")


def sampling_distributions():
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.2))
    axes[0].hist(rng.exponential(4, 20000), np.arange(0, 21, 0.5), density=True, color=GRAY)
    axes[0].set(title="single waits", xlabel="minutes", xlim=(0, 20), yticks=[])
    for ax, n in zip(axes[1:], (2, 10, 50)):
        m = rng.exponential(4, (20000, n)).mean(axis=1)
        ax.hist(m, 50, range=(0, 12), density=True, color=BLUE)
        ax.axvline(4, color=RED, lw=1.2, ls="--")
        ax.set(title=f"means, $n = {n}$", xlabel="minutes", xlim=(0, 12), yticks=[])
        print(n, round(m.mean(), 3), round(m.std(), 3), round(4 / n ** 0.5, 3), round(stats.skew(m), 2))
    fig.tight_layout()
    save(fig, TOPIC, "sampling_distributions")


def tail_plots():
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    z = normal_scores(300)
    for ax, n in zip(axes, (2, 10, 50)):
        m = np.sort(rng.exponential(4, (300, n)).mean(axis=1))
        slope, middle = reference_line(z, m)
        ax.plot(z, middle + slope * z, color=RED, lw=1.2)
        ax.plot(z, m, "o", ms=2.3, color=BLUE, mew=0)
        ax.set(title=f"300 means, $n = {n}$", xlabel="normal quantile", xticks=[-2, 0, 2])
    axes[0].set_ylabel("ordered means (minutes)")
    fig.tight_layout()
    save(fig, TOPIC, "tail_plots")


def heavy_tail():
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
    steps = np.arange(1, 5001)
    for _ in range(5):
        axes[0].plot(steps, np.cumsum(rng.exponential(1, 5000)) / steps, lw=0.9, alpha=0.9)
        axes[1].plot(steps, np.cumsum(rng.pareto(1, 5000) ) / steps, lw=0.9, alpha=0.9)
    axes[0].axhline(1, color=RED, ls="--", lw=1)
    for ax, title in zip(axes, ("skewed waits, mean 1 minute", "share above $x$ equal to $1/(1+x)$")):
        ax.set(title=title, xscale="log", xlabel="number of values averaged", ylim=(0, 16))
    axes[0].set_ylabel("running mean")
    fig.tight_layout()
    save(fig, TOPIC, "heavy_tail")


def heavy_tail_means():
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    z = normal_scores(1000)
    for ax, n in zip(axes, (10, 100, 1000)):
        m = np.sort(rng.pareto(1, (1000, n)).mean(axis=1))
        ax.plot(z, m, "o", ms=2.2, color=ORANGE, mew=0)
        ax.set(title=f"1000 means, $n = {n}$", xlabel="normal quantile", xticks=[-2, 0, 2], yscale="log")
        print("heavy", n, np.percentile(m, [5, 50, 95]).round(1), m.max().round(0))
    axes[0].set_ylabel("ordered means (log scale)")
    fig.tight_layout()
    save(fig, TOPIC, "heavy_tail_means")


def other_statistics():
    rng = np.random.default_rng(42)
    x = rng.exponential(4, (20000, 10))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    for ax, name, s, colour in zip(axes, ("mean", "median", "maximum"),
                                   (x.mean(1), np.median(x, 1), x.max(1)), (BLUE, GREEN, ORANGE)):
        ax.hist(s, 60, range=(0, 30 if name == "maximum" else 12), density=True, color=colour)
        ax.set(title=f"{name} of 10 waits", xlabel="minutes", yticks=[])
        print(name, s.mean().round(2), s.std().round(2))
    fig.tight_layout()
    save(fig, TOPIC, "other_statistics")


def error_shrinks():
    n = np.arange(1, 201)
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    ax.plot(n, 1 / np.sqrt(n), color=BLUE)
    for k in (25, 100):
        ax.plot([k, k, 0], [0, k ** -0.5, k ** -0.5], ":", color=RED, lw=1.2)
        ax.plot(k, k ** -0.5, "o", color=RED, ms=5)
    ax.annotate("$n = 25$: $0.2\\,\\sigma$", (25, 0.2), (38, 0.34), color=RED)
    ax.annotate("$n = 100$: $0.1\\,\\sigma$", (100, 0.1), (108, 0.17), color=RED)
    ax.set(xlabel="sample size $n$", ylabel="standard deviation of $\\bar X$", ylim=(0, 1.02), xlim=(0, 200),
           yticks=[0, 0.5, 1], yticklabels=["0", "$0.5\\,\\sigma$", "$\\sigma$"])
    save(fig, TOPIC, "error_shrinks")


def clt_proportion():
    k = np.arange(15, 46)
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    pmf = stats.binom.pmf(k, 100, 0.3)
    ax.bar(k / 100, pmf, width=0.0085, color=["#B9C7D6" if v > 24 else BLUE for v in k])
    grid = np.linspace(0.15, 0.45, 300)
    ax.plot(grid, stats.norm.pdf(grid, 0.3, 0.3 ** 0.5 * 0.7 ** 0.5 / 10) / 100, color=RED, lw=1.5)
    ax.set(xlabel="sample proportion, $n = 100$, $p = 0.3$", ylabel="probability")
    save(fig, TOPIC, "clt_proportion")


if __name__ == "__main__":
    setup()
    for draw in (quantile_lookup, sample_vs_sample, building_plot, four_shapes, normal_wobble, ties, three_models,
                 nine_samples, sampling_distributions, tail_plots, heavy_tail, heavy_tail_means,
                 other_statistics, error_shrinks, clt_proportion):
        draw()
