"""Figures for the lecture on inference and diagnostics for a fitted line.

Data are constructed or simulated with fixed seeds, except Anscombe's four data sets (1973).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from style import BLUE, CYAN, GRAY, ORANGE, RED, save, setup

TOPIC = "line-inference-diagnostics"
LIGHT = "#9FC3DC"
X = np.array([1, 2, 3, 4, 5.0])
Y = np.array([2, 4, 5, 4, 5.0])


def fit(x, y):
    """Least squares intercept, slope, residual standard error and slope standard error."""
    sxx = ((x - x.mean()) ** 2).sum()
    b1 = ((x - x.mean()) * (y - y.mean())).sum() / sxx
    b0 = y.mean() - b1 * x.mean()
    s = np.sqrt(((y - b0 - b1 * x) ** 2).sum() / (len(x) - 2))
    return b0, b1, s, s / np.sqrt(sxx)


def model_picture():
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    grid = np.linspace(0, 10, 50)
    ax.plot(grid, 2 + 0.6 * grid, color=BLUE)
    for x0 in (2, 5, 8):
        mean = 2 + 0.6 * x0
        y = np.linspace(mean - 2.1, mean + 2.1, 100)
        ax.plot([x0, x0], [mean - 2.1, mean + 2.1], color=GRAY, lw=0.6)
        ax.fill_betweenx(y, x0, x0 + 1.5 * stats.norm.pdf(y, mean, 0.7) / stats.norm.pdf(0, 0, 0.7), color=LIGHT, alpha=0.7, lw=0)
        ax.plot(np.full(7, x0), rng.normal(mean, 0.7, 7), "o", color=ORANGE, ms=3.5)
    ax.annotate(r"mean $\beta_0+\beta_1x$", (3.4, 4.04), (0.4, 6.6), color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.set(xlabel="$x$", ylabel="$Y$", xlim=(0, 10.4), ylim=(0, 9.4))
    save(fig, TOPIC, "model_picture")


def repeated_lines():
    rng = np.random.default_rng(42)
    x = np.linspace(1, 10, 20)
    sigma, reps = 1.5, 10_000
    y = 2 + 0.5 * x + rng.normal(0, sigma, (reps, 20))
    centred = x - x.mean()
    sxx = (centred ** 2).sum()
    slope = y @ centred / sxx
    intercept = y.mean(axis=1) - slope * x.mean()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))
    for k in range(40):
        axes[0].plot([0, 11], intercept[k] + slope[k] * np.array([0, 11]), color=LIGHT, lw=0.8)
    axes[0].plot([0, 11], [2, 7.5], color=RED, label="true line")
    axes[0].plot(x, y[0], "o", color=BLUE, ms=3, label="one sample")
    axes[0].set(xlabel="$x$", ylabel="$y$", title="lines fitted to 40 samples")
    axes[0].legend(loc="upper left")
    se = sigma / np.sqrt(sxx)
    grid = np.linspace(0.5 - 4 * se, 0.5 + 4 * se, 200)
    axes[1].hist(slope, 50, density=True, color=LIGHT)
    axes[1].plot(grid, stats.norm.pdf(grid, 0.5, se), color=RED)
    axes[1].set(xlabel="fitted slope", ylabel="density", title="slopes of 10,000 samples")
    fig.tight_layout()
    save(fig, TOPIC, "repeated_lines")
    print("slopes", slope.mean().round(4), slope.std().round(4), "theory", se.round(4))


def spread_of_x():
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharex=True, sharey=True)
    for ax, (low, high), name in zip(axes, ((4, 7), (1, 10)), ("narrow range of $x$", "wide range of $x$")):
        x = np.linspace(low, high, 20)
        se = 1.5 / np.sqrt(((x - x.mean()) ** 2).sum())
        for _ in range(40):
            y = 2 + 0.5 * x + rng.normal(0, 1.5, 20)
            b0, b1, _, _ = fit(x, y)
            ax.plot([0, 11], [b0, b0 + 11 * b1], color=LIGHT, lw=0.8)
        ax.plot([0, 11], [2, 7.5], color=RED)
        ax.plot(x, np.full(20, -0.7), "|", color=BLUE, ms=7)
        ax.set(title=f"{name}: SE of slope {se:.2f}", xlabel="$x$", ylim=(-1.4, 10.5), xlim=(0, 11))
        print(name, se.round(3))
    axes[0].set_ylabel("$y$")
    fig.tight_layout()
    save(fig, TOPIC, "spread_of_x")


def bands():
    b0, b1, s, _ = fit(X, Y)
    grid = np.linspace(0, 8, 200)
    line = b0 + b1 * grid
    h = 1 / 5 + (grid - 3) ** 2 / 10
    t = stats.t.ppf(0.975, 3)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.fill_between(grid, line - t * s * np.sqrt(1 + h), line + t * s * np.sqrt(1 + h), color=LIGHT, alpha=0.45, lw=0, label="new case")
    ax.fill_between(grid, line - t * s * np.sqrt(h), line + t * s * np.sqrt(h), color=CYAN, alpha=0.5, lw=0, label="mean")
    ax.plot(grid, line, color=BLUE)
    ax.plot(X, Y, "o", color=RED)
    ax.axvspan(5, 8, color=GRAY, alpha=0.10, lw=0)
    ax.text(6.5, -4.3, "no data here", ha="center", fontsize=8, color=GRAY)
    ax.set(xlabel="$x$", ylabel="$y$", xlim=(0, 8), ylim=(-5, 15))
    ax.legend(loc="upper left")
    save(fig, TOPIC, "bands")


def anscombe():
    x = np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5.0])
    sets = [
        (x, np.array([8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68])),
        (x, np.array([9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74])),
        (x, np.array([7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73])),
        (np.array([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8.0]), np.array([6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89])),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.2), sharex=True, sharey=True)
    for k, (ax, (a, b)) in enumerate(zip(axes, sets)):
        b0, b1, s, se = fit(a, b)
        ax.plot(a, b, "o", color=BLUE, ms=3.5)
        ax.plot([3, 20], [b0 + 3 * b1, b0 + 20 * b1], color=RED, lw=1.3)
        ax.set(title=f"set {k + 1}", xlabel="$x$", xlim=(3, 20), ylim=(2, 14))
        print("anscombe", k + 1, round(b0, 2), round(b1, 3), round(se, 3), round(np.corrcoef(a, b)[0, 1] ** 2, 3))
    axes[0].set_ylabel("$y$")
    fig.tight_layout()
    save(fig, TOPIC, "anscombe")


def r2_range():
    rng = np.random.default_rng(11)
    x = rng.uniform(0, 10, 300)
    y = 2 + 0.5 * x + rng.normal(0, 1, 300)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharex=True, sharey=True)
    for ax, keep in zip(axes, (np.ones(300, bool), (x > 4) & (x < 6))):
        b0, b1, s, _ = fit(x[keep], y[keep])
        r2 = np.corrcoef(x[keep], y[keep])[0, 1] ** 2
        ax.plot(x[keep], y[keep], "o", color=BLUE, ms=2.5)
        ends = np.array([x[keep].min(), x[keep].max()])
        ax.plot(ends, b0 + b1 * ends, color=RED)
        ax.set(title=f"$R^2={r2:.2f}$, slope {b1:.2f}, $s={s:.2f}$", xlabel="$x$")
        print("range", keep.sum(), r2.round(3), b1.round(3), s.round(3))
    axes[0].set_ylabel("$y$")
    fig.tight_layout()
    save(fig, TOPIC, "r2_range")


def smooth(x, y, grid, width):
    """Local average with normal weights."""
    w = np.exp(-0.5 * ((grid[:, None] - x) / width) ** 2)
    return (w * y).sum(axis=1) / w.sum(axis=1)


def residual_patterns():
    rng = np.random.default_rng(5)
    x = np.sort(rng.uniform(0, 10, 80))
    noise = rng.normal(size=80)
    wave = np.zeros(80)
    wave[0] = noise[0]
    for i in range(1, 80):
        wave[i] = 0.85 * wave[i - 1] + 0.5 * noise[i]
    cases = (("no pattern", noise), ("curve", 0.13 * (x - 5) ** 2 + 0.6 * noise),
             ("growing spread", (0.15 + 0.28 * x) * noise), ("slow waves", wave))
    fig, axes = plt.subplots(1, 4, figsize=(8.8, 2.2))
    grid = np.linspace(0.2, 9.8, 80)
    for ax, (name, e) in zip(axes, cases):
        b0, b1, _, _ = fit(x, 2 + 0.5 * x + e)
        r = 2 + 0.5 * x + e - b0 - b1 * x
        ax.plot(x, r, "o", color=BLUE, ms=2.5)
        ax.axhline(0, color=GRAY, lw=0.8)
        if name == "curve":
            ax.plot(grid, smooth(x, r, grid, 0.8), color=RED)
        if name == "slow waves":
            ax.plot(x, r, color=BLUE, lw=0.5)
        ax.set(title=name, xlabel="time order" if name == "slow waves" else "fitted value", xticks=[], yticks=[0])
    axes[0].set_ylabel("residual")
    fig.tight_layout()
    save(fig, TOPIC, "residual_patterns")


def curvature():
    rng = np.random.default_rng(8)
    x = np.sort(rng.uniform(0, 10, 50))
    y = 1 + 0.9 * x + 0.06 * x ** 2 + rng.normal(0, 0.6, 50)
    b0, b1, s, _ = fit(x, y)
    r = y - b0 - b1 * x
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    axes[0].plot(x, y, "o", color=BLUE, ms=3)
    axes[0].plot([0, 10], [b0, b0 + 10 * b1], color=RED)
    axes[0].set(title=f"data and line, $R^2={np.corrcoef(x, y)[0, 1] ** 2:.2f}$", xlabel="$x$", ylabel="$y$")
    grid = np.linspace(0, 10, 100)
    axes[1].plot(b0 + b1 * x, r, "o", color=BLUE, ms=3)
    axes[1].plot(b0 + b1 * grid, smooth(x, r, grid, 1), color=RED)
    axes[1].axhline(0, color=GRAY, lw=0.8)
    axes[1].set(title="residuals and local average", xlabel="fitted value", ylabel="residual")
    fig.tight_layout()
    save(fig, TOPIC, "curvature")
    print("curvature r2", np.corrcoef(x, y)[0, 1] ** 2)


def scale_location():
    rng = np.random.default_rng(21)
    x = np.sort(rng.uniform(1, 10, 90))
    y = 2 + 0.8 * x + 0.16 * x * rng.normal(size=90)
    b0, b1, s, _ = fit(x, y)
    fitted = b0 + b1 * x
    h = 1 / 90 + (x - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum()
    z = (y - fitted) / (s * np.sqrt(1 - h))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    axes[0].plot(fitted, y - fitted, "o", color=BLUE, ms=3)
    axes[0].axhline(0, color=GRAY, lw=0.8)
    axes[0].set(title="residuals", xlabel="fitted value", ylabel="residual")
    root = np.sqrt(np.abs(z))
    grid = np.linspace(x.min(), x.max(), 100)
    axes[1].plot(fitted, root, "o", color=BLUE, ms=3)
    axes[1].plot(b0 + b1 * grid, smooth(x, root, grid, 1), color=RED)
    axes[1].set(title="scale-location plot", xlabel="fitted value", ylabel=r"$\sqrt{|\mathrm{standardised\ residual}|}$")
    fig.tight_layout()
    save(fig, TOPIC, "scale_location")


def influence():
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.4), sharex=True, sharey=True)
    for ax, point, name in zip(axes, ((3, 8.0), (10, 8.2), (10, 3.0)), ("outlier, low leverage", "high leverage, on the line", "high leverage, off the line")):
        b0, b1, _, _ = fit(X, Y)
        c0, c1, _, _ = fit(np.append(X, point[0]), np.append(Y, point[1]))
        ends = np.array([0, 11])
        ax.plot(ends, b0 + b1 * ends, color=GRAY, ls="--", lw=1.2, label="without")
        ax.plot(ends, c0 + c1 * ends, color=RED, label="with")
        ax.plot(X, Y, "o", color=BLUE, ms=4)
        ax.plot(*point, "s", color=RED, ms=6)
        ax.set(title=name, xlabel="$x$", xlim=(0, 11), ylim=(0, 10))
    axes[0].set_ylabel("$y$")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, TOPIC, "influence")


def decay():
    """Shared simulated data: activity of a sample measured at 40 times."""
    rng = np.random.default_rng(42)
    t = np.linspace(0.3, 12, 40)
    return t, 100 * np.exp(-0.25 * t + rng.normal(0, 0.2, 40))


def transformation():
    t, y = decay()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.7), sharex=True)
    for col, (v, name) in enumerate(((y, "activity"), (np.log(y), "log of activity"))):
        b0, b1, s, se = fit(t, v)
        q = stats.t.ppf(0.975, 38)
        print(name, b0.round(3), b1.round(4), "se", se.round(4), "ci", (b1 - q * se).round(4), (b1 + q * se).round(4), "s", s.round(3), "r2", (np.corrcoef(t, v)[0, 1] ** 2).round(3))
        axes[0, col].plot(t, v, "o", color=BLUE, ms=3)
        axes[0, col].plot(t, b0 + b1 * t, color=RED)
        axes[0, col].set(title=name)
        r = v - b0 - b1 * t
        grid = np.linspace(0.3, 12, 100)
        axes[1, col].plot(t, r, "o", color=BLUE, ms=3)
        axes[1, col].plot(grid, smooth(t, r, grid, 1.2), color=RED, lw=1)
        axes[1, col].axhline(0, color=GRAY, lw=0.8)
        axes[1, col].set(xlabel="time (hours)")
    axes[1, 0].set_ylabel("residual")
    fig.tight_layout()
    save(fig, TOPIC, "transformation")


def back_transformed():
    t, y = decay()
    b0, b1, s, _ = fit(t, np.log(y))
    grid = np.linspace(0.3, 12, 200)
    h = 1 / 40 + (grid - t.mean()) ** 2 / ((t - t.mean()) ** 2).sum()
    q = stats.t.ppf(0.975, 38)
    line = b0 + b1 * grid
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.fill_between(grid, np.exp(line - q * s * np.sqrt(1 + h)), np.exp(line + q * s * np.sqrt(1 + h)), color=LIGHT, alpha=0.6, lw=0, label="95% for a new case")
    ax.plot(grid, np.exp(line), color=RED, label="median")
    ax.plot(t, y, "o", color=BLUE, ms=3)
    ax.set(xlabel="time (hours)", ylabel="activity", ylim=(0, 170))
    ax.legend()
    save(fig, TOPIC, "back_transformed")
    for at in (2, 6):
        k = 1 / 40 + (at - t.mean()) ** 2 / ((t - t.mean()) ** 2).sum()
        mid, w = b0 + b1 * at, q * s
        print("at", at, np.exp([mid, mid - w * np.sqrt(k), mid + w * np.sqrt(k), mid - w * np.sqrt(1 + k), mid + w * np.sqrt(1 + k)]).round(1))


if __name__ == "__main__":
    setup()
    for figure in (model_picture, repeated_lines, spread_of_x, bands, anscombe, r2_range, residual_patterns, curvature,
                   scale_location, influence, transformation, back_transformed):
        figure()
