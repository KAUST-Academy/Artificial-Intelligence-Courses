"""Figures for the lecture on multiple linear regression. All data are constructed or simulated."""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, save, setup

TOPIC = "multiple-regression-inference"
LIGHT = "#9FC3DC"
CASES = np.array([[0, 0, 1], [1, 0, 4], [2, 0, 6], [0, 1, 3], [1, 1, 5], [2, 1, 9]], float)


def ols(columns, y):
    """Coefficients, standard errors, residual sum of squares and residual degrees of freedom."""
    x = np.column_stack([np.ones(len(y)), *columns])
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    rss = ((y - x @ b) ** 2).sum()
    df = len(y) - x.shape[1]
    return b, np.sqrt(np.diag(np.linalg.inv(x.T @ x)) * rss / df), rss, df


def plane():
    x1, x2, y = CASES.T
    b, _, _, _ = ols((x1, x2), y)
    fig = plt.figure(figsize=(4.2, 3.3))
    ax = fig.add_subplot(projection="3d")
    g1, g2 = np.meshgrid(np.linspace(-0.2, 2.2, 8), np.linspace(-0.15, 1.15, 8))
    ax.plot_surface(g1, g2, b[0] + b[1] * g1 + b[2] * g2, color=LIGHT, alpha=0.45, linewidth=0)
    for a, c, v in CASES:
        ax.plot([a, a], [c, c], [b[0] + b[1] * a + b[2] * c, v], color=RED, lw=1.6)
    ax.scatter(x1, x2, y, color=BLUE, s=18, depthshade=False)
    ax.set(xlabel="$x_1$", ylabel="$x_2$", zlabel="", xticks=[0, 1, 2], yticks=[0, 1])
    ax.view_init(18, -58)
    ax.set_box_aspect((1.15, 0.9, 0.85), zoom=0.88)
    ax.text2D(0.93, 0.54, "$y$", transform=ax.transAxes, va="center", ha="left")
    save(fig, TOPIC, "plane")


def two_lines():
    x1, x2, y = CASES.T
    b, _, _, _ = ols((x1, x2), y)
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    for level, color in ((0, BLUE), (1, ORANGE)):
        keep = x2 == level
        ax.plot(x1[keep], y[keep], "o", color=color)
        ax.plot([0, 2], b[0] + b[2] * level + b[1] * np.array([0, 2]), color=color)
        ax.text(2.06, b[0] + b[2] * level + 2 * b[1], f"$x_2={level}$", color=color, va="center")
    ax.set(xlabel="$x_1$", ylabel="$y$", xlim=(-0.1, 2.45), ylim=(0, 10), xticks=[0, 1, 2])
    save(fig, TOPIC, "two_lines")


def field_data():
    """Irrigation goes mainly to hot plots: simulated yields with a positive effect of water."""
    rng = np.random.default_rng(42)
    heat = rng.uniform(20, 40, 60)
    water = 10 + 1.5 * (heat - 20) + rng.normal(0, 4, 60)
    crop = 60 + 0.5 * water - 1.6 * (heat - 20) + rng.normal(0, 3, 60)
    return heat, water, crop


def sign_change():
    heat, water, crop = field_data()
    simple, simple_se, _, df1 = ols((water,), crop)
    both, both_se, _, df2 = ols((water, heat), crop)
    other = ols((water,), heat)[0]
    print("simple", simple.round(3), simple_se.round(3), "ci", (simple[1] + stats.t.ppf([0.025, 0.975], df1) * simple_se[1]).round(2))
    print("both", both.round(3), both_se.round(3), "ci water", (both[1] + stats.t.ppf([0.025, 0.975], df2) * both_se[1]).round(2),
          "ci heat", (both[2] + stats.t.ppf([0.025, 0.975], df2) * both_se[2]).round(2), "delta", other.round(3), "check", both[1] + both[2] * other[1])
    print("t", (simple / simple_se).round(2), (both / both_se).round(2), "corr", np.corrcoef(water, heat)[0, 1].round(3))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True, sharey=True)
    ends = np.array([water.min(), water.max()])
    axes[0].plot(water, crop, "o", color=BLUE, ms=3.5)
    axes[0].plot(ends, simple[0] + simple[1] * ends, color=RED)
    axes[0].set(title=f"all plots: slope {simple[1]:.2f}", xlabel="water (mm per week)", ylabel="yield")
    for (low, high), color in zip(((20, 25), (25, 30), (30, 35), (35, 40)), (CYAN, GREEN, ORANGE, RED)):
        keep = (heat >= low) & (heat < high)
        axes[1].plot(water[keep], crop[keep], "o", color=color, ms=3.5, label=f"{low}-{high} \u00b0C")
        edge = np.array([water[keep].min(), water[keep].max()])
        axes[1].plot(edge, both[0] + both[1] * edge + both[2] * heat[keep].mean(), color=color)
    axes[1].set(title=f"at equal temperature: slope {both[1]:.2f}", xlabel="water (mm per week)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5), title="temperature")
    fig.tight_layout()
    save(fig, TOPIC, "sign_change")


def added_variable():
    heat, water, crop = field_data()
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.6))
    a = ols((heat,), crop)[0]
    c = ols((heat,), water)[0]
    ends = np.array([20, 40])
    axes[0].plot(heat, crop, "o", color=BLUE, ms=3)
    axes[0].plot(ends, a[0] + a[1] * ends, color=RED)
    axes[0].set(title="1. yield on temperature", xlabel="temperature (\u00b0C)", ylabel="yield")
    axes[1].plot(heat, water, "o", color=BLUE, ms=3)
    axes[1].plot(ends, c[0] + c[1] * ends, color=RED)
    axes[1].set(title="2. water on temperature", xlabel="temperature (\u00b0C)", ylabel="water")
    ry, rx = crop - a[0] - a[1] * heat, water - c[0] - c[1] * heat
    slope = (rx * ry).sum() / (rx ** 2).sum()
    axes[2].plot(rx, ry, "o", color=BLUE, ms=3)
    axes[2].plot([rx.min(), rx.max()], slope * np.array([rx.min(), rx.max()]), color=RED)
    axes[2].set(title=f"3. residuals: slope {slope:.2f}", xlabel="water, temperature removed", ylabel="yield, temp. removed")
    fig.tight_layout()
    save(fig, TOPIC, "added_variable")


def shared_information():
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharex=True, sharey=True)
    for ax, rho in zip(axes, (0.0, 0.95)):
        b = np.empty((2000, 2))
        for k in range(2000):
            x1 = rng.normal(size=50)
            x2 = rho * x1 + np.sqrt(1 - rho ** 2) * rng.normal(size=50)
            b[k] = ols((x1, x2), x1 + x2 + rng.normal(0, 1, 50))[0][1:]
        ax.plot(*b[:500].T, "o", color=LIGHT, ms=2.2)
        ax.plot(1, 1, "+", color=RED, ms=11, mew=2)
        ax.set(title=f"correlation {rho:.2f}: SD {b[:, 0].std():.2f}", xlabel="coefficient of $x_1$", xlim=(-0.8, 2.8), ylim=(-0.8, 2.8))
        print("rho", rho, b.std(axis=0).round(3), "sum sd", b.sum(axis=1).std().round(3))
    axes[0].set_ylabel("coefficient of $x_2$")
    fig.tight_layout()
    save(fig, TOPIC, "shared_information")


def noise_columns():
    """R-squared and its adjusted version while columns of random numbers enter."""
    rng = np.random.default_rng(42)
    n, top = 30, 20
    x = rng.normal(size=n)
    y = x + rng.normal(0, 1.2, n)
    extra = rng.normal(size=(top, n))
    tss = ((y - y.mean()) ** 2).sum()
    plain, adjusted = [], []
    for k in range(top + 1):
        _, _, rss, df = ols((x, *extra[:k]), y)
        plain.append(1 - rss / tss)
        adjusted.append(1 - rss / df / (tss / (n - 1)))
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    ax.axhline(0, color=GRAY, lw=0.7, ls="--")
    ax.plot(range(top + 1), plain, "o-", color=RED, ms=3, label="$R^2$")
    ax.plot(range(top + 1), adjusted, "o-", color=BLUE, ms=3, label="adjusted $R^2$")
    ax.set(xlabel="columns of random numbers added", ylabel="", ylim=(-0.25, 1.0), xticks=range(0, 21, 5))
    ax.legend(loc="upper left")
    save(fig, TOPIC, "noise_columns")
    print("noise", np.round(plain, 2)[[0, 10, 20]], np.round(adjusted, 2)[[0, 10, 20]])


def overlap():
    """Two groups without and with a shared range of the numeric predictor."""
    rng = np.random.default_rng(6)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True, sharex=True)
    for ax, (low, high), name in zip(axes, ((45, 65), (25, 60)), ("no shared ages", "shared ages")):
        for start, stop, shift, color, label in ((20, 40 if low == 45 else 55, 0, BLUE, "method A"), (low, high, 4, ORANGE, "method B")):
            x = rng.uniform(start, stop, 25)
            y = 20 + 0.5 * x + shift + rng.normal(0, 2.5, 25)
            b = ols((x,), y)[0]
            ax.plot(x, y, "o", color=color, ms=3, label=label)
            ends = np.array([20, 65])
            ax.plot(ends, b[0] + b[1] * ends, color=color, ls=":", lw=1)
            inside = np.array([x.min(), x.max()])
            ax.plot(inside, b[0] + b[1] * inside, color=color)
        ax.set(title=name, xlabel="age (years)")
    axes[0].set_ylabel("recovery time (days)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, TOPIC, "overlap")


def f_regions():
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    grid = np.linspace(0.02, 12, 500)
    ax.plot(grid, stats.f.pdf(grid, 2, 26), color=BLUE)
    limit = stats.f.ppf(0.95, 2, 26)
    tail = grid[grid >= limit]
    ax.fill_between(tail, stats.f.pdf(tail, 2, 26), color=RED, alpha=0.4, lw=0)
    ax.annotate(f"5% limit {limit:.2f}", (limit, 0.03), (4.2, 0.35), color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    ax.set(xlabel="$F$ with 2 and 26 degrees of freedom", ylabel="density", xlim=(0, 9), ylim=(0, 1.02))
    save(fig, TOPIC, "f_regions")


def workshop():
    """Machining time against batch size for three machines, 10 batches each."""
    rng = np.random.default_rng(7)
    size = np.tile(np.linspace(5, 50, 10), 3)
    machine = np.repeat([0, 1, 2], 10)
    time = 20 + 1.0 * size + np.array([0, 6, 14])[machine] + rng.normal(0, 4, 30)
    return size, machine, time


def parallel_lines():
    size, machine, time = workshop()
    d1, d2 = (machine == 1) * 1.0, (machine == 2) * 1.0
    b, se, rss, df = ols((size, d1, d2), time)
    _, _, rss0, df0 = ols((size,), time)
    bi, sei, rssi, dfi = ols((size, d1, d2, size * d1, size * d2), time)
    f = ((rss0 - rss) / 2) / (rss / df)
    g = ((rss - rssi) / 2) / (rssi / dfi)
    q = stats.t.ppf(0.975, df)
    print("machines", b.round(3), se.round(3), "rss", rss.round(1), df, "rss0", rss0.round(1), df0, "F", f.round(2), stats.f.sf(f, 2, df), "s", np.sqrt(rss / df).round(3))
    print(" ci", np.column_stack([b - q * se, b + q * se]).round(2).tolist(), "t", (b / se).round(2), "p", (2 * stats.t.sf(abs(b / se), df)).round(4))
    print(" inter", bi.round(3), sei.round(3), rssi.round(1), dfi, "F", g.round(3), stats.f.sf(g, 2, dfi).round(3))
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for k, (name, color) in enumerate(zip("ABC", (BLUE, ORANGE, CYAN))):
        keep = machine == k
        ax.plot(size[keep], time[keep], "o", color=color, ms=3.5)
        shift = [0, b[2], b[3]][k]
        ax.plot([5, 50], b[0] + shift + b[1] * np.array([5, 50]), color=color)
        ax.text(51, b[0] + shift + b[1] * 50, name, color=color, va="center", weight="bold")
    ax.set(xlabel="batch size (parts)", ylabel="time (minutes)", xlim=(3, 54))
    save(fig, TOPIC, "parallel_lines")


def interaction_data():
    rng = np.random.default_rng(12)
    dose = np.tile(np.repeat(np.arange(0, 5), 4), 2).astype(float)
    water = np.repeat([0.0, 1.0], 20)
    crop = 20 + 1.0 * dose + 3 * water + 2.0 * dose * water + rng.normal(0, 2, 40)
    return dose, water, crop


def interaction_lines():
    dose, water, crop = interaction_data()
    b, se, rss, df = ols((dose, water, dose * water), crop)
    add, _, rss0, df0 = ols((dose, water), crop)
    q = stats.t.ppf(0.975, df)
    x = np.column_stack([np.ones(40), dose, water, dose * water])
    v = rss / df * np.linalg.inv(x.T @ x)
    c = np.array([0, 1, 0, 1])
    s1 = np.sqrt(c @ v @ c)
    print("inter", b.round(3), se.round(3), "ci", np.column_stack([b - q * se, b + q * se]).round(2).tolist(), "t", (b / se).round(2), "df", df, "p", 2 * stats.t.sf(abs(b / se), df))
    print(" wet slope", (b[1] + b[3]).round(3), (b[1] + b[3] + np.array([-1, 1]) * q * s1).round(2), "additive", add.round(3), "rss", rss0.round(1), rss.round(1))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True, sharey=True)
    for ax, name in zip(axes, ("without interaction", "with interaction")):
        for level, color, label in ((0, ORANGE, "dry"), (1, BLUE, "watered")):
            keep = water == level
            ax.plot(dose[keep], crop[keep], "o", color=color, ms=3.5, label=label)
            ends = np.array([0, 4])
            line = add[0] + add[1] * ends + add[2] * level if name.startswith("without") else b[0] + b[2] * level + (b[1] + b[3] * level) * ends
            ax.plot(ends, line, color=color)
        ax.set(title=name, xlabel="fertiliser dose")
    axes[0].set_ylabel("yield")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, TOPIC, "interaction_lines")


def quadratic():
    rng = np.random.default_rng(4)
    x = np.linspace(0, 10, 40)
    y = 10 + 4 * x - 0.3 * x ** 2 + rng.normal(0, 2, 40)
    line, _, rss0, df0 = ols((x,), y)
    b, se, rss, df = ols((x, x ** 2), y)
    f = (rss0 - rss) / (rss / df)
    print("quad", b.round(3), se.round(3), "t", (b / se).round(2), "F", f.round(1), stats.f.sf(f, 1, df), df, "rss", rss0.round(1), rss.round(1), "peak", -b[1] / 2 / b[2],
          "ci sq", (b[2] + stats.t.ppf([.025, .975], df) * se[2]).round(3))
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    ax.plot(x, y, "o", color=BLUE, ms=3.5)
    ax.plot(x, line[0] + line[1] * x, color=GRAY, ls="--", label="$x$ only")
    ax.plot(x, b[0] + b[1] * x + b[2] * x ** 2, color=RED, label="$x$ and $x^2$")
    ax.set(xlabel="$x$", ylabel="$y$")
    ax.legend(loc="lower right")
    save(fig, TOPIC, "quadratic")


def collider():
    """Two unrelated qualities; only cases with a high sum are admitted."""
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(2, 500))
    keep = a + b > 1
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6), sharex=True, sharey=True)
    for ax, k, name in zip(axes, (np.ones(500, bool), keep), ("all applicants", "admitted only")):
        ax.plot(a[k], b[k], "o", color=BLUE if name[0] == "a" and "all" in name else ORANGE, ms=2.5)
        c = ols((a[k],), b[k])[0]
        ends = np.array([a[k].min(), a[k].max()])
        ax.plot(ends, c[0] + c[1] * ends, color=RED)
        ax.set(title=f"{name}: slope {c[1]:.2f}", xlabel="maths score")
        print(name, k.sum(), c.round(3))
    axes[0].set_ylabel("essay score")
    fig.tight_layout()
    save(fig, TOPIC, "collider")


if __name__ == "__main__":
    setup()
    for figure in (plane, two_lines, sign_change, added_variable, shared_information, noise_columns, overlap, f_regions, parallel_lines,
                   interaction_lines, quadratic, collider):
        figure()
