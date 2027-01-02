"""Figures for the lecture on distributions for inference and likelihood.

Every data set is constructed or simulated with a fixed seed.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, save, setup

TOPIC = "inference-distributions-likelihood"
WAITS = np.array([2, 5, 1, 8, 4])
LIGHT = "#9FC3DC"


def bars_to_curve():
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.3), sharey=True)
    grid = np.linspace(0, 20, 300)
    for ax, n, width in zip(axes, (100, 2000, 100000), (2, 1, 0.25)):
        ax.hist(rng.exponential(4, n), np.arange(0, 20.1, width), weights=np.full(n, 1 / (n * width)),
                color=LIGHT, edgecolor="white", lw=0.3 if n < 10000 else 0)
        ax.set(title=f"{n:,} waits, width {width}", xlabel="wait (minutes)", xlim=(0, 20))
    axes[2].plot(grid, stats.expon.pdf(grid, scale=4), color=RED, lw=1.6)
    axes[0].set_ylabel("density per minute")
    fig.tight_layout()
    save(fig, TOPIC, "bars_to_curve")


def area_and_cdf():
    x = np.linspace(0, 20, 400)
    part = np.linspace(4, 8, 100)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    axes[0].plot(x, stats.expon.pdf(x, scale=4), color=BLUE)
    axes[0].fill_between(part, stats.expon.pdf(part, scale=4), color=LIGHT)
    axes[0].annotate("area 0.233", (5.5, 0.03), (9, 0.11), arrowprops=dict(arrowstyle="->", color=RED), color=RED)
    axes[0].set(xlabel="wait $x$ (minutes)", ylabel="density $f(x)$", xlim=(0, 20), ylim=(0, 0.27))
    axes[1].plot(x, stats.expon.cdf(x, scale=4), color=BLUE)
    for v in (4, 8):
        h = stats.expon.cdf(v, scale=4)
        axes[1].plot([v, v, 0], [0, h, h], ":", color=RED, lw=1.2)
        axes[1].text(0.2, h + 0.02, f"{h:.3f}", color=RED, fontsize=8)
    axes[1].annotate("", (13, stats.expon.cdf(8, scale=4)), (13, stats.expon.cdf(4, scale=4)),
                     arrowprops=dict(arrowstyle="<->", color=RED))
    axes[1].plot([8, 13.4], [stats.expon.cdf(8, scale=4)] * 2, ":", color=RED, lw=0.9)
    axes[1].plot([4, 13.4], [stats.expon.cdf(4, scale=4)] * 2, ":", color=RED, lw=0.9)
    axes[1].text(13.4, 0.72, "difference 0.233", color=RED, fontsize=8)
    axes[1].set(xlabel="wait $x$ (minutes)", ylabel="$F(x)$: share up to $x$", xlim=(0, 20), ylim=(0, 1.03))
    fig.tight_layout()
    save(fig, TOPIC, "area_and_cdf")


def normal_family():
    x = np.linspace(-6, 10, 500)
    fig, ax = plt.subplots(figsize=(4.9, 2.7))
    for m, s, c in ((0, 1, BLUE), (4, 1, ORANGE), (0, 2.5, CYAN)):
        ax.plot(x, stats.norm.pdf(x, m, s), color=c, label=f"$\\mu = {m}$, $\\sigma = {s}$")
    ax.set(xlabel="$x$", ylabel="density", ylim=(0, 0.47), xlim=(-6, 10))
    ax.legend(loc="upper right")
    save(fig, TOPIC, "normal_family")


def normal_heights():
    x = np.linspace(142, 198, 400)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.1), sharey=True)
    for ax, (a, b), text in zip(axes, ((182, 198), (160, 180)), ("0.067", "0.789")):
        part = np.linspace(a, b, 100)
        ax.plot(x, stats.norm.pdf(x, 170, 8), color=BLUE)
        ax.fill_between(part, stats.norm.pdf(part, 170, 8), color=LIGHT)
        ax.set(xlabel="height (cm)", yticks=[], ylim=(0, 0.056), xticks=[150, 160, 170, 180, 190])
        ax.text(0.03, 0.85, f"area {text}", transform=ax.transAxes, color=RED)
    fig.tight_layout()
    save(fig, TOPIC, "normal_heights")


def chi_square_build():
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.3))
    for ax, k, top in zip(axes, (1, 3, 8), (8, 14, 24)):
        q = (rng.standard_normal((50000, k)) ** 2).sum(axis=1)
        width = top / 40
        ax.hist(q, np.arange(0, top + width, width), weights=np.full(50000, 1 / (50000 * width)), color=LIGHT)
        x = np.linspace(0.03 if k == 1 else 0, top, 400)
        ax.plot(x, stats.chi2.pdf(x, k), color=RED, lw=1.6)
        ax.set(title=f"sum of {k} squares" if k > 1 else "one square", xlabel="value", xlim=(0, top),
               ylim=(0, 1.3 if k == 1 else None))
        print("chi", k, q.mean().round(2), q.var().round(2))
    axes[0].set_ylabel("density")
    fig.tight_layout()
    save(fig, TOPIC, "chi_square_build")


def f_build():
    rng = np.random.default_rng(42)
    num = (rng.standard_normal((50000, 2)) ** 2).sum(axis=1) / 2
    den = (rng.standard_normal((50000, 6)) ** 2).sum(axis=1) / 6
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.3))
    x = np.linspace(0, 8, 400)
    for ax, v, title, pdf in zip(axes, (num, den, num / den),
                                 ("$U/2$, with $U$ on 2 df", "$V/6$, with $V$ on 6 df", "ratio: $F$ on 2 and 6 df"),
                                 (2 * stats.chi2.pdf(2 * x, 2), 6 * stats.chi2.pdf(6 * x, 6), stats.f.pdf(x, 2, 6))):
        ax.hist(v, np.arange(0, 8.1, 0.2), weights=np.full(50000, 1 / (50000 * 0.2)), color=LIGHT)
        ax.plot(x, pdf, color=RED, lw=1.5)
        ax.set(title=title, xlabel="value", xlim=(0, 8), ylim=(0, 1.05))
    part = np.linspace(stats.f.ppf(0.95, 2, 6), 8, 60)
    axes[2].fill_between(part, stats.f.pdf(part, 2, 6) + 0.006, color=RED, alpha=0.5)
    axes[2].annotate("5% above 5.14", (5.4, 0.03), (3.4, 0.38), color=RED, fontsize=8,
                     arrowprops=dict(arrowstyle="->", color=RED))
    axes[0].set_ylabel("density")
    fig.tight_layout()
    save(fig, TOPIC, "f_build")
    print("F tail", (num / den > stats.f.ppf(0.95, 2, 6)).mean())


def t_and_normal():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, (a, b) in zip(axes, ((-4.5, 4.5), (1.8, 5))):
        x = np.linspace(a, b, 400)
        for df, c in ((2, ORANGE), (5, CYAN), (30, GREEN)):
            ax.plot(x, stats.t.pdf(x, df), color=c, lw=1.5, label=f"$t$, {df} df")
        ax.plot(x, stats.norm.pdf(x), color=BLUE, lw=1.5, ls="--", label="normal")
        ax.set(xlabel="value", xlim=(a, b), ylim=(0, None))
    axes[0].set(title="whole range", ylabel="density")
    axes[0].legend(loc="upper left", fontsize=7.5)
    axes[1].set_title("right tail, enlarged")
    fig.tight_layout()
    save(fig, TOPIC, "t_and_normal")


def estimated_sd():
    rng = np.random.default_rng(42)
    x = rng.normal(0, 1, (100000, 5))
    known = x.mean(1) * 5 ** 0.5
    est = known / x.std(1, ddof=1)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharex=True, sharey=True)
    grid = np.linspace(-6, 6, 400)
    for ax, v, title in ((axes[0], known, "divide by $\\sigma/\\sqrt{5}$"), (axes[1], est, "divide by $S/\\sqrt{5}$")):
        ax.hist(v, np.arange(-6, 6.1, 0.2), weights=np.full(len(v), 1 / (len(v) * 0.2)), color=LIGHT)
        ax.plot(grid, stats.norm.pdf(grid), color=BLUE, lw=1.4, ls="--", label="normal")
        ax.set(title=title, xlabel="standardised mean", xlim=(-6, 6))
        print(title, (np.abs(v) > 1.96).mean().round(4))
    axes[1].plot(grid, stats.t.pdf(grid, 4), color=RED, lw=1.5, label="$t$, 4 df")
    axes[1].legend()
    axes[0].set_ylabel("density")
    fig.tight_layout()
    save(fig, TOPIC, "estimated_sd")


def mean_and_sd():
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for ax, x, title in zip(axes, (rng.normal(4, 2, (1500, 10)), rng.exponential(4, (1500, 10))),
                            ("normal population", "right-skewed population")):
        m, s = x.mean(1), x.std(1, ddof=1)
        ax.plot(m, s, "o", ms=2, color=BLUE, alpha=0.35, mew=0)
        ax.set(title=title, xlabel="sample mean")
        print(title, np.corrcoef(m, s)[0, 1].round(2))
    axes[0].set_ylabel("sample standard deviation")
    fig.tight_layout()
    save(fig, TOPIC, "mean_and_sd")


def likelihood_share():
    p = np.linspace(0.005, 0.995, 400)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
    axes[0].plot(p, 1000 * p ** 7 * (1 - p) ** 3, color=BLUE)
    axes[1].plot(p, 7 * np.log(p) + 3 * np.log(1 - p), color=BLUE)
    axes[0].plot([0.7, 0.7], [0, 2.2236], ":", color=RED)
    axes[0].plot(0.7, 2.2236, "o", color=RED, ms=5)
    axes[1].plot([0.7, 0.7], [-22, -6.109], ":", color=RED)
    axes[1].plot(0.7, -6.109, "o", color=RED, ms=5)
    axes[0].set(xlabel="$p$", ylabel="$L(p) \\times 1000$", ylim=(0, 2.5), xlim=(0, 1), title="likelihood")
    axes[1].set(xlabel="$p$", ylabel="$\\ell(p)$", ylim=(-22, -4), xlim=(0, 1), title="log-likelihood")
    fig.tight_layout()
    save(fig, TOPIC, "likelihood_share")


def likelihood_rate():
    r = np.linspace(0.02, 0.8, 400)
    ll = 5 * np.log(r) - 20 * r
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    axes[0].plot(r, np.exp(ll) * 1e6, color=BLUE)
    axes[1].plot(r, ll, color=BLUE)
    for v, c in ((0.15, ORANGE), (0.25, RED), (0.40, ORANGE)):
        y = 5 * np.log(v) - 20 * v
        axes[0].plot([v, v], [0, np.exp(y) * 1e6], ":", color=c)
        axes[0].plot(v, np.exp(y) * 1e6, "o", color=c, ms=5)
        axes[1].plot([v, v], [-20, y], ":", color=c)
        axes[1].plot(v, y, "o", color=c, ms=5)
    axes[1].annotate("$-11.93$", (0.25, -11.93), (0.29, -11.2), color=RED, fontsize=8)
    axes[0].set(xlabel="rate $\\lambda$ per minute", ylabel="$L(\\lambda) \\times 10^6$", ylim=(0, 7.3), xlim=(0, 0.8),
                title="likelihood")
    axes[1].set(xlabel="rate $\\lambda$ per minute", ylabel="$\\ell(\\lambda)$", ylim=(-20, -10.5), xlim=(0, 0.8),
                title="log-likelihood")
    fig.tight_layout()
    save(fig, TOPIC, "likelihood_rate")


def normal_likelihood():
    x = np.array([4, 6, 8, 10.0])
    m, s = np.meshgrid(np.linspace(3, 11, 200), np.linspace(1.1, 5.5, 200))
    ll = -4 * np.log(s) - 2 * np.log(2 * np.pi) - ((x[:, None, None] - m) ** 2).sum(0) / (2 * s ** 2)
    print("normal max", (-4 * np.log(5 ** 0.5) - 2 * np.log(2 * np.pi) - 2).round(3))
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    levels = ll.max() - np.array([6, 4, 3, 2, 1, 0.5, 0.15])
    ax.contour(m, s, ll, levels=levels, colors=BLUE, linewidths=1, linestyles="solid")
    ax.plot(7, 5 ** 0.5, "o", color=RED, ms=6)
    ax.annotate("maximum\n$(7,\\ 2.24)$", (7, 5 ** 0.5), (9.2, 4.6), color=RED, fontsize=8,
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
                arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
    ax.set(xlabel="$\\mu$", ylabel="$\\sigma$")
    save(fig, TOPIC, "normal_likelihood")


def likelihood_boundary():
    data = np.array([3.1, 7.4, 5.2, 8.0, 1.9])
    theta = np.linspace(8, 14, 200)
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    ax.plot([0, 8], [0, 0], color=BLUE)
    ax.plot(theta, theta ** -5.0 * 1e5, color=BLUE)
    ax.plot([8, 8], [0, 8 ** -5.0 * 1e5], ":", color=GRAY, lw=1)
    ax.plot(8, 8 ** -5.0 * 1e5, "o", color=RED, ms=6)
    ax.plot(8, 0, "o", mfc="white", mec=BLUE, ms=5)
    ax.plot(data, np.full(5, -0.18), "|", color=ORANGE, ms=9, mew=2)
    ax.annotate("largest value 8.0:\nhighest point, slope not zero", (8, 3.05), (1.2, 2.3), color=RED, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.set(xlabel="upper limit $\\theta$ (orange marks: the data)", ylabel="$L(\\theta) \\times 10^5$",
           xlim=(0, 14), ylim=(-0.35, 3.5))
    save(fig, TOPIC, "likelihood_boundary")


def fitted_models():
    rng = np.random.default_rng(12)
    x = np.sort(np.round(rng.gamma(3, 4 / 3, 60), 1))
    grid = np.linspace(0, 14, 300)
    print("fit", x.mean().round(2), x.std().round(2), x.std(ddof=1).round(2), (x <= 1).sum(),
          stats.expon.cdf(1, scale=x.mean()).round(3))
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    ax.step(np.r_[0, x, 14], np.r_[0, np.arange(1, 61) / 60, 1], where="post", color=BLUE, lw=1.4, label="data, $n = 60$")
    ax.plot(grid, stats.expon.cdf(grid, scale=x.mean()), color=ORANGE, label="fitted exponential")
    ax.plot(grid, stats.norm.cdf(grid, x.mean(), x.std()), color=GREEN, ls="--", label="fitted normal")
    ax.set(xlabel="wait (minutes)", ylabel="share up to $x$", xlim=(0, 14), ylim=(0, 1.03))
    ax.legend(loc="lower right")
    save(fig, TOPIC, "fitted_models")


def curvature():
    r = np.linspace(0.1, 0.5, 400)
    fig, ax = plt.subplots(figsize=(4.7, 2.8))
    for n, c in ((5, ORANGE), (20, CYAN), (80, BLUE)):
        ll = n * (np.log(r) - 4 * r)
        ax.plot(r, ll - n * (np.log(0.25) - 1), color=c, label=f"$n = {n}$")
    ax.axvline(0.25, color=RED, ls=":", lw=1.2)
    ax.set(xlabel="rate $\\lambda$", ylabel="log-likelihood minus its maximum", ylim=(-6, 0.3), xlim=(0.1, 0.5))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, TOPIC, "curvature")


if __name__ == "__main__":
    setup()
    for draw in (bars_to_curve, area_and_cdf, normal_family, normal_heights, chi_square_build, f_build,
                 t_and_normal, estimated_sd, mean_and_sd, likelihood_share, likelihood_rate, normal_likelihood,
                 likelihood_boundary, curvature, fitted_models):
        draw()
