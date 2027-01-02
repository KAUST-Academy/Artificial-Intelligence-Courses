"""Figures for the lecture on logistic regression as a statistical model. All data are constructed or simulated."""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.optimize import brentq

from style import BLUE, CYAN, GRAY, ORANGE, RED, save, setup

TOPIC = "logistic-inference"
LIGHT = "#9FC3DC"


def expit(z):
    return 1 / (1 + np.exp(-z))


def logit_fit(columns, y, steps=30):
    """Maximum likelihood by Newton steps: coefficients, standard errors, deviance, and the path."""
    x = np.column_stack([np.ones(len(y)), *columns])
    b, path = np.zeros(x.shape[1]), []
    for _ in range(steps):
        p = expit(x @ b)
        path.append((b.copy(), deviance(y, p)))
        info = (x * (p * (1 - p))[:, None]).T @ x
        b = b + np.linalg.solve(info, x.T @ (y - p))
    p = expit(x @ b)
    info = (x * (p * (1 - p))[:, None]).T @ x
    return b, np.sqrt(np.diag(np.linalg.inv(info))), deviance(y, p), path


def deviance(y, p):
    return -2 * np.sum(np.where(y == 1, np.log(p), np.log(1 - p)))


def insects():
    """Ten doses with 20 insects each: dead or alive."""
    rng = np.random.default_rng(42)
    dose = np.repeat(np.arange(1, 11), 20).astype(float)
    return dose, (rng.random(200) < expit(-4 + 0.8 * dose)).astype(float)


def line_fails():
    dose, dead = insects()
    b, se, dev, _ = logit_fit((dose,), dead)
    print("insects", b.round(3), se.round(3), "dev", round(dev, 2), "null", round(logit_fit((), dead)[2], 2), "OR", np.exp(b[1]).round(2), np.exp(b[1] + np.array([-1, 1]) * 1.96 * se[1]).round(2), "ld50", (-b[0] / b[1]).round(2), "z", (b / se).round(2))
    shares = np.array([dead[dose == d].mean() for d in range(1, 11)])
    print(" shares", shares, "p at 3,5,7", expit(b[0] + b[1] * np.array([3, 5, 7])).round(3))
    line = np.polyfit(dose, dead, 1)
    print(" line", line.round(3), np.polyval(line, [0, 1, 10, 12]).round(2))
    rng = np.random.default_rng(0)
    grid = np.linspace(-0.5, 13, 200)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
    for ax in axes:
        ax.plot(dose + rng.uniform(-0.25, 0.25, 200), dead + rng.uniform(-0.025, 0.025, 200), "o", color=LIGHT, ms=2.2)
        ax.plot(range(1, 11), shares, "s", color=BLUE, ms=4.5, label="share dead per dose")
        ax.axhline(0, color=GRAY, lw=0.6)
        ax.axhline(1, color=GRAY, lw=0.6)
        ax.set(xlabel="dose", xlim=(-0.5, 13), ylim=(-0.3, 1.3))
    axes[0].plot(grid, np.polyval(line, grid), color=RED)
    axes[0].set(title="straight line", ylabel="dead (1) or alive (0)")
    axes[1].plot(grid, expit(b[0] + b[1] * grid), color=RED)
    axes[1].set(title="logistic curve")
    axes[1].legend(loc="lower right", bbox_to_anchor=(1, 0.14))
    fig.tight_layout()
    save(fig, TOPIC, "line_fails")


def three_scales():
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.4))
    z = np.linspace(-4, 4, 200)
    p = expit(z)
    for ax, v, name, mark in zip(axes, (p, p / (1 - p), z), ("probability", "odds", "log-odds"), (0.5, 1, 0)):
        ax.plot(z, v, color=BLUE)
        ax.axhline(mark, color=GRAY, lw=0.7, ls="--")
        for z0, color in ((-2, CYAN), (0, RED), (2, ORANGE)):
            q = expit(z0)
            ax.plot(z0, {"probability": q, "odds": q / (1 - q), "log-odds": z0}[name], "o", color=color)
        ax.set(title=name, xlabel=r"$\beta_0+\beta_1x$")
    axes[1].set_ylim(0, 20)
    fig.tight_layout()
    save(fig, TOPIC, "three_scales")


def log_likelihood():
    """Group coefficient in the table (30, 20; 15, 35), intercept profiled out."""
    grid = np.linspace(-0.6, 3.2, 300)

    def profile(b):
        best = brentq(lambda a: 45 - 50 * expit(a) - 50 * expit(a + b), -8, 8)
        return 15 * np.log(expit(best)) + 35 * np.log(1 - expit(best)) + 30 * np.log(expit(best + b)) + 20 * np.log(1 - expit(best + b))

    hat = np.log(3.5)
    values = np.array([profile(b) for b in grid])
    top, zero = profile(hat), profile(0)
    low = brentq(lambda b: top - profile(b) - 1.9207, -1, hat)
    high = brentq(lambda b: top - profile(b) - 1.9207, hat, 4)
    print("loglik", round(top, 3), round(zero, 3), "LR", round(2 * (top - zero), 3), stats.chi2.sf(2 * (top - zero), 1).round(4), "LR ci OR", np.exp([low, high]).round(2))
    fig, ax = plt.subplots(figsize=(4.7, 3.0))
    ax.plot(grid, values, color=BLUE)
    ax.axvline(hat, color=GRAY, lw=0.7, ls="--")
    ax.plot(hat, top, "o", color=RED)
    ax.plot(0, zero, "o", color=ORANGE)
    ax.axhline(top, xmin=0.0, color=GRAY, lw=0.5)
    ax.annotate("", (0, top), (0, zero), arrowprops=dict(arrowstyle="<->", color=ORANGE))
    ax.text(-0.08, (top + zero) / 2, f"{top - zero:.2f}", color=ORANGE, va="center", ha="right")
    ax.text(hat + 0.07, top - 9.3, "estimate 1.253", color=RED, fontsize=8)
    ax.set(xlabel=r"coefficient $\beta_1$", ylabel="log-likelihood", ylim=(top - 10, top + 0.8), xlim=(-0.6, 3.2))
    save(fig, TOPIC, "log_likelihood")


def table_numbers():
    group = np.repeat([1.0, 0.0], 50)
    y = np.concatenate([np.ones(30), np.zeros(20), np.ones(15), np.zeros(35)])
    b, se, dev, path = logit_fit((group,), y)
    null = logit_fit((), y)[2]
    print("table", b.round(4), se.round(4), "z", (b / se).round(3), "p", (2 * stats.norm.sf(abs(b / se))).round(4), "dev", round(null, 2), round(dev, 2), round(null - dev, 2),
          "OR", np.exp(b[1] + np.array([0, -1.96, 1.96]) * se[1]).round(2))
    for k, (c, d) in enumerate(path[:6]):
        print("  step", k, c.round(4), round(d, 3))
    small = np.concatenate([np.ones(9), np.zeros(1), np.ones(4), np.zeros(6)])
    g = np.repeat([1.0, 0.0], 10)
    b, se, dev, _ = logit_fit((g,), small)
    null = logit_fit((), small)[2]
    print("small 9/10 vs 4/10 OR", np.exp(b[1]).round(1), "Wald ci", np.exp(b[1] + np.array([-1, 1]) * 1.96 * se[1]).round(2), "z", (b[1] / se[1]).round(2), "p", 2 * stats.norm.sf(b[1] / se[1]),
          "LR", round(null - dev, 2), stats.chi2.sf(null - dev, 1))

    def prof(v):
        best = brentq(lambda a: 13 - 10 * expit(a) - 10 * expit(a + v), -12, 12)
        return 4 * np.log(expit(best)) + 6 * np.log(1 - expit(best)) + 9 * np.log(expit(best + v)) + np.log(1 - expit(best + v))
    print("   LR ci", np.exp([brentq(lambda v: prof(b[1]) - prof(v) - 1.9207, -3, b[1]), brentq(lambda v: prof(b[1]) - prof(v) - 1.9207, b[1], 9)]).round(2))


def seeds():
    """Germination of 240 seeds between 5 and 40 degrees: best in the middle."""
    rng = np.random.default_rng(42)
    temp = np.repeat(np.linspace(5, 40, 8), 30)
    return temp, (rng.random(240) < expit(1.6 - 0.013 * (temp - 23) ** 2)).astype(float)


def curved_log_odds():
    temp, grown = seeds()
    t = (temp - 20) / 10
    b1, s1, d1, _ = logit_fit((t,), grown)
    b2, s2, d2, _ = logit_fit((t, t ** 2), grown)
    print("seeds null", round(logit_fit((), grown)[2], 1), "line", b1.round(3), s1.round(3), round(d1, 1), "quad", b2.round(3), s2.round(3), round(d2, 1), "LR", round(d1 - d2, 1), stats.chi2.sf(d1 - d2, 1),
          "peak", 20 + 10 * (-b2[1] / 2 / b2[2]), "ci sq", (b2[2] + np.array([-1, 1]) * 1.96 * s2[2]).round(2), "z line", (b1 / s1).round(2), 2 * stats.norm.sf(abs(b1[1] / s1[1])))
    levels = np.unique(temp)
    share = np.array([grown[temp == v].mean() for v in levels])
    print(" shares", share.round(2), "p at 10,20,35", expit(np.array([1, 1, 1]) * b2[0] + b2[1] * np.array([-1, 0, 1.5]) + b2[2] * np.array([1, 0, 2.25])).round(2))
    grid = np.linspace(3, 42, 200)
    g = (grid - 20) / 10
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))
    axes[0].plot(levels, share, "s", color=BLUE, ms=4.5)
    axes[0].plot(grid, expit(b1[0] + b1[1] * g), color=GRAY, ls="--", label="$t$ only")
    axes[0].plot(grid, expit(b2[0] + b2[1] * g + b2[2] * g ** 2), color=RED, label="$t$ and $t^2$")
    axes[0].set(title="probability", xlabel="temperature (\u00b0C)", ylabel="share germinated", ylim=(-0.03, 1.03))
    axes[0].legend(loc="lower center")
    axes[1].plot(levels, np.log((share * 30 + 0.5) / (30.5 - share * 30)), "s", color=BLUE, ms=4.5)
    axes[1].plot(grid, b1[0] + b1[1] * g, color=GRAY, ls="--")
    axes[1].plot(grid, b2[0] + b2[1] * g + b2[2] * g ** 2, color=RED)
    axes[1].set(title="log-odds", xlabel="temperature (\u00b0C)", ylabel="log-odds")
    fig.tight_layout()
    save(fig, TOPIC, "curved_log_odds")


def pumps():
    """400 pumps: failure within a year, load, age and site. Visits are counted after the failure."""
    rng = np.random.default_rng(42)
    age = rng.uniform(0, 15, 400)
    site = rng.integers(0, 3, 400)
    load = 40 + 1.5 * age + rng.normal(0, 10, 400)
    eta = -7.2 + 0.075 * load + 0.12 * age + np.array([0, 0.5, 1.0])[site]
    failed = (rng.random(400) < expit(eta)).astype(float)
    visits = rng.poisson(1 + 2.5 * failed)
    return load, age, site, failed, visits


def odds_ratio_plot():
    load, age, site, failed, visits = pumps()
    dB, dC = (site == 1) * 1.0, (site == 2) * 1.0
    b, se, dev, _ = logit_fit((load / 10, age / 5, dB, dC), failed)
    _, _, dev_site, _ = logit_fit((load / 10, age / 5), failed)
    null = logit_fit((), failed)[2]
    alone, alone_se, _, _ = logit_fit((load / 10,), failed)
    print("pumps failures", failed.sum(), "b", b.round(3), se.round(3), "z", (b / se).round(2), "p", (2 * stats.norm.sf(abs(b / se))).round(4))
    print(" OR", np.exp(b).round(2), np.exp(b - 1.96 * se).round(2), np.exp(b + 1.96 * se).round(2), "dev", round(dev, 1), "site LR", round(dev_site - dev, 2), stats.chi2.sf(dev_site - dev, 2).round(4), "null", round(null, 1), "overall", round(null - dev, 1))
    print(" load alone", np.exp(alone[1]).round(2), np.exp(alone[1] + np.array([-1, 1]) * 1.96 * alone_se[1]).round(2), "corr", np.corrcoef(load, age)[0, 1].round(2))
    wv, wse, dv, _ = logit_fit((load / 10, age / 5, dB, dC, visits), failed)
    print(" with visits", np.exp(wv).round(2), (wv / wse).round(2), "se", wse.round(3), "dev", round(dv, 1))
    for who, v in (("young low", [4, 0.4, 0, 0]), ("same +10", [5, 0.4, 0, 0]), ("old high", [7, 2.4, 0, 1]), ("old +10", [8, 2.4, 0, 1])):
        print("  p", who, expit(b[0] + np.dot(b[1:], v)).round(3))
    names = ["load, per 10 kN", "age, per 5 years", "site B against A", "site C against A"]
    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    for k in range(4):
        m, lo, hi = np.exp(b[k + 1] + np.array([0, -1.96, 1.96]) * se[k + 1])
        ax.plot([lo, hi], [-k, -k], color=BLUE)
        ax.plot(m, -k, "s", color=BLUE, ms=5)
    ax.axvline(1, color=RED, ls="--", lw=1)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    ax.set_yticks([0, -1, -2, -3], names)
    ax.set(xlabel="odds ratio with 95% interval (log scale)", ylim=(-3.5, 0.5), xlim=(0.5, 8))
    save(fig, TOPIC, "odds_ratio_plot")


def ratio_by_baseline():
    base = np.linspace(0.001, 0.95, 300)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for ratio, color in ((3.5, BLUE), (2, CYAN), (0.5, ORANGE)):
        odds = base / (1 - base) * ratio
        ax.plot(base, odds / (1 + odds) / base, color=color)
        ax.axhline(ratio, color=color, lw=0.8, ls=":")
        ax.text(0.97, ratio, f"OR {ratio}", color=color, va="center", fontsize=8)
    p = 0.3
    ax.plot(p, 2.0, "o", color=RED)
    ax.axhline(1, color=GRAY, lw=0.7)
    ax.set(xlabel="probability in the reference group", ylabel="risk ratio", xlim=(0, 0.96), ylim=(0, 3.9))
    save(fig, TOPIC, "ratio_by_baseline")
    for p in (0.01, 0.1, 0.3, 0.6, 0.9):
        o = p / (1 - p) * 3.5
        print("base", p, "new", round(o / (1 + o), 3), "RR", round(o / (1 + o) / p, 2))


def effect_on_probability():
    z = np.linspace(-5, 5, 300)
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.plot(z, expit(z), color=BLUE)
    for start, color in ((-4, CYAN), (-0.5, RED), (2.5, ORANGE)):
        a, b = expit(start), expit(start + 1)
        ax.plot([start, start + 1, start + 1], [a, a, b], color=color, lw=1.4)
        ax.plot([start, start + 1], [a, b], "o", color=color, ms=4)
        ax.annotate(f"+{b - a:.2f}", (start + 1, (a + b) / 2), (7, -8), textcoords="offset points", color=color, fontsize=8)
    ax.set(xlabel="log-odds", ylabel="probability")
    save(fig, TOPIC, "effect_on_probability")


def variance_of_binary():
    p = np.linspace(0, 1, 100)
    fig, ax = plt.subplots(figsize=(3.8, 2.3))
    ax.plot(p, p * (1 - p), color=BLUE)
    ax.set(xlabel="probability $p$", ylabel="variance $p(1-p)$", ylim=(0, 0.28))
    save(fig, TOPIC, "variance_of_binary")


if __name__ == "__main__":
    setup()
    table_numbers()
    for figure in (line_fails, three_scales, effect_on_probability, variance_of_binary, log_likelihood, curved_log_odds,
                   odds_ratio_plot, ratio_by_baseline):
        figure()
