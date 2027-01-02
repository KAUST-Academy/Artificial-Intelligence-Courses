"""Generate vector PDF figures for Probability and Statistical Inference: Regression Diagnostics and Variable Selection."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "text.color": "#1A1A1A",
    "pdf.fonttype": 42,
})

OUT = Path(__file__).resolve().parent.parent / "regression-diagnostics-selection"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#003366"
TEAL = "#009DAC"
GOLD = "#E08A00"
RED = "#C8102E"
LIGHT = "#BFD8EA"
GRAY = "#6B7280"


def fig_leverage_cook():
    """Standardised residuals vs leverage with Cook's distance contours (p = 2)."""
    rng = np.random.default_rng(14)
    n = 30
    x = rng.normal(5.0, 1.2, n)
    y = 2.0 + 1.5 * x + rng.normal(0, 1.2, n)
    # Add two special points: high leverage on-line (tiny residual), high leverage off-line (influential)
    x = np.append(x, [10.8, 10.5])
    y = np.append(y, [2.0 + 1.5 * 10.8, 2.0 + 1.5 * 10.5 - 10.5])
    X = np.column_stack([np.ones(len(x)), x])
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    h = np.diag(H)
    # Place the teal high-leverage point right on the fitted line (so its residual is genuinely near zero)
    for _ in range(5):
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        y[-2] = b[0] + b[1] * x[-2] + 0.15
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    p = 2
    s2 = np.sum(e ** 2) / (len(x) - p)
    r_std = e / np.sqrt(s2 * (1 - h))
    cook = (r_std ** 2 / p) * (h / (1 - h))

    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    ax.axhline(0, color=GRAY, ls="--", lw=1.0)
    h_grid = np.linspace(0.02, 0.42, 300)
    for d_val, ls in [(0.5, ":"), (1.0, "--")]:
        r_curve = np.sqrt(d_val * p * (1 - h_grid) / h_grid)
        ax.plot(h_grid, r_curve, color=RED, ls=ls, lw=1.3, alpha=0.8)
        ax.plot(h_grid, -r_curve, color=RED, ls=ls, lw=1.3, alpha=0.8)

    ax.text(0.41, np.sqrt(0.5 * p * (1 - 0.41) / 0.41) + 0.12, "D = 0.5", color=RED, fontsize=8.0, ha="right")
    ax.text(0.41, np.sqrt(1.0 * p * (1 - 0.41) / 0.41) + 0.16, "D = 1.0", color=RED, fontsize=8.0, ha="right", fontweight="bold")
    ax.text(0.41, -np.sqrt(1.0 * p * (1 - 0.41) / 0.41) - 0.40, "D = 1.0", color=RED, fontsize=8.0, ha="right", fontweight="bold")

    ax.scatter(h[:-2], r_std[:-2], color=NAVY, s=36, alpha=0.85, label="Typical cases")
    ax.scatter([h[-2]], [r_std[-2]], color=TEAL, s=65, marker="s", zorder=5, label="High leverage, on-line")
    ax.scatter([h[-1]], [r_std[-1]], color=RED, s=75, marker="D", zorder=6, label=f"Influential (D = {cook[-1]:.2f})")

    ax.annotate("High h, tiny residual\n(low influence)", xy=(h[-2], r_std[-2]), xytext=(0.155, 0.72),
                fontsize=8.2, color=TEAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1))
    ax.annotate(f"High h + large residual\n(Cook's D = {cook[-1]:.2f})", xy=(h[-1], r_std[-1]), xytext=(0.275, -3.55),
                fontsize=8.2, color=RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))

    ax.set_xlim(0.0, 0.42)
    ax.set_ylim(-5.2, 4.4)
    ax.set_xlabel("Leverage h_i", fontsize=10)
    ax.set_ylabel("Standardised residual", fontsize=10)
    ax.set_title("Residuals vs Leverage With Cook's Distance Contours", fontsize=10.3, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_leverage_cook.pdf")
    plt.close(fig)
    print(f"Leverage check: h_teal={h[-2]:.3f}, r_teal={r_std[-2]:.2f}, D_teal={cook[-2]:.3f}, h_red={h[-1]:.3f}, r_red={r_std[-1]:.2f}, D_red={cook[-1]:.2f}")


def fig_influence_with_without():
    """Fits with and without one influential high-leverage case."""
    rng = np.random.default_rng(14)
    x0 = rng.normal(5.0, 1.2, 25)
    y0 = 2.0 + 1.5 * x0 + rng.normal(0, 1.0, 25)
    x_all = np.append(x0, 11.2)
    y_all = np.append(y0, 8.2)

    b_no = np.polyfit(x0, y0, 1)
    b_all = np.polyfit(x_all, y_all, 1)

    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    xg = np.linspace(2.0, 11.6, 100)
    ax.scatter(x0, y0, color=NAVY, s=38, alpha=0.85, label="25 typical observations")
    ax.scatter([11.2], [8.2], color=RED, s=80, marker="D", zorder=6, label="One influential case")
    ax.plot(xg, b_no[1] + b_no[0] * xg, color=TEAL, lw=2.2, label=f"Without case: slope = {b_no[0]:.2f}")
    ax.plot(xg, b_all[1] + b_all[0] * xg, color=RED, ls="--", lw=2.2, label=f"With case: slope = {b_all[0]:.2f}")

    ax.annotate("Pulls line down\n(high leverage)", xy=(11.2, 8.2), xytext=(8.2, 5.2),
                fontsize=8.8, color=RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax.set_xlabel("x", fontsize=10)
    ax.set_ylabel("y", fontsize=10)
    ax.set_title("One Influential Point Tilts the Entire Fitted Line", fontsize=10.3, fontweight="bold")
    ax.set_xlim(1.8, 12.0)
    ax.set_ylim(3.5, 20.5)
    ax.grid(True, alpha=0.22, ls="--")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.4)
    fig.tight_layout()
    fig.savefig(OUT / "fig_influence_with_without.pdf")
    plt.close(fig)
    print(f"Influence slopes: without={b_no[0]:.2f}, with={b_all[0]:.2f}")


def fig_collinearity_instability():
    """Sampling distribution of b1_hat under r = 0 vs r = 0.9 (VIF = 5.26)."""
    rng = np.random.default_rng(42)
    n, reps = 60, 1000
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharex=True, sharey=True)
    for ax, r, col, title in [
        (axes[0], 0.0, TEAL, "Uncorrelated predictors (r = 0, VIF = 1.0)"),
        (axes[1], 0.9, GOLD, "Collinear predictors (r = 0.9, VIF = 5.26)"),
    ]:
        z1 = rng.normal(size=n)
        z2 = r * z1 + np.sqrt(1 - r ** 2) * rng.normal(size=n)
        X = np.column_stack([np.ones(n), z1, z2])
        pinv = np.linalg.inv(X.T @ X) @ X.T
        b1s = []
        for _ in range(reps):
            y = 1.0 + 2.0 * z1 + 1.0 * z2 + rng.normal(0, 2.0, size=n)
            b1s.append((pinv @ y)[1])
        b1s = np.array(b1s)
        ax.hist(b1s, bins=np.linspace(-0.2, 4.2, 34), density=True, color=col, alpha=0.82, edgecolor="white")
        ax.axvline(2.0, color=RED, ls="--", lw=1.5, label="True slope = 2.0")
        ax.text(0.05, 0.88, f"SD of slope = {b1s.std():.2f}", transform=ax.transAxes,
                fontsize=9.0, fontweight="bold", color=NAVY)
        ax.set_title(title, fontsize=9.3, fontweight="bold")
        ax.set_xlabel("Estimated slope b1_hat", fontsize=9.5)
    axes[0].set_ylabel("Density", fontsize=9.5)
    axes[0].legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_collinearity_instability.pdf")
    plt.close(fig)


def fig_aic_bic_selection():
    """AIC and BIC vs model size p on a 3-signal + 5-noise problem (n = 100)."""
    rng = np.random.default_rng(7)
    n, p_max = 100, 8
    X = rng.normal(size=(n, p_max))
    y = 2.0 + 1.8 * X[:, 0] - 1.4 * X[:, 1] + 0.9 * X[:, 2] + rng.normal(0, 1.5, size=n)
    ks = np.arange(1, p_max + 1)
    aics, bics = [], []
    for k in ks:
        Xk = np.column_stack([np.ones(n), X[:, :k]])
        b = np.linalg.lstsq(Xk, y, rcond=None)[0]
        rss = np.sum((y - Xk @ b) ** 2)
        p_params = k + 1  # intercept + k slopes
        aics.append(n * np.log(rss / n) + 2 * p_params)
        bics.append(n * np.log(rss / n) + np.log(n) * p_params)
    aics, bics = np.array(aics), np.array(bics)

    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.plot(ks, aics, "o-", color=NAVY, lw=2.2, label="AIC (penalty 2k)")
    ax.plot(ks, bics, "s--", color=TEAL, lw=2.2, label="BIC (penalty k ln n)")
    ia, ib = int(np.argmin(aics)), int(np.argmin(bics))
    ax.scatter([ks[ia]], [aics[ia]], color=RED, s=70, zorder=6)
    ax.scatter([ks[ib]], [bics[ib]], color=GOLD, s=70, zorder=6)
    ax.annotate(f"AIC min (q={ks[ia]})", xy=(ks[ia], aics[ia]), xytext=(ks[ia] + 0.6, aics[ia] - 11),
                fontsize=8.6, color=RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))
    ax.annotate(f"BIC min (q={ks[ib]})", xy=(ks[ib], bics[ib]), xytext=(ks[ib] + 0.7, bics[ib] + 12),
                fontsize=8.6, color="#9A5B00", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#9A5B00", lw=1.1))

    ax.set_xticks(ks)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 14, ymax + 8)
    ax.set_xlabel("Number of predictors q (first 3 carry signal, 4 to 8 are pure noise)", fontsize=9.3)
    ax.set_ylabel("Information criterion (lower is better)", fontsize=9.5)
    ax.set_title("AIC vs BIC Against Model Size (n = 100)", fontsize=10.3, fontweight="bold")
    ax.grid(True, alpha=0.22, ls="--")
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_aic_bic_selection.pdf")
    plt.close(fig)
    print(f"AIC min k={ks[ia]}, BIC min k={ks[ib]}")


def fig_selection_bias_noise():
    """Smallest p-value after screening 20 pure-noise predictors (n = 60, 2,000 runs)."""
    rng = np.random.default_rng(42)
    n, p_noise, reps = 60, 20, 2000
    min_ps = np.empty(reps)
    for r in range(reps):
        X = rng.normal(size=(n, p_noise))
        y = rng.normal(size=n)
        # Correlation of each column with y
        Xc = X - X.mean(axis=0)
        yc = y - y.mean()
        corrs = (Xc.T @ yc) / np.sqrt(np.sum(Xc ** 2, axis=0) * np.sum(yc ** 2))
        r_max = np.max(np.abs(corrs))
        t_max = r_max * np.sqrt((n - 2) / (1 - r_max ** 2))
        min_ps[r] = 2 * stats.t.sf(t_max, df=n - 2)

    false_rate = 100 * np.mean(min_ps < 0.05)
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    bins = np.linspace(0, 0.5, 21)
    ax.hist(min_ps, bins=bins, color=LIGHT, edgecolor="white")
    ax.hist(min_ps[min_ps < 0.05], bins=bins, color=RED, edgecolor="white",
            label=f"Post-selection p < 0.05 ({false_rate:.0f}% of null runs!)")
    ax.axvline(0.05, color=NAVY, ls="--", lw=1.4)
    ax.set_xlabel("Nominal p-value of the single best predictor out of 20 noise variables", fontsize=9.2)
    ax.set_ylabel("Simulated null studies (out of 2,000)", fontsize=9.5)
    ax.set_title("Naive p-Values After Variable Selection From Pure Noise", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_selection_bias_noise.pdf")
    plt.close(fig)
    print(f"Post-selection false-positive rate (20 noise vars): {false_rate:.1f}%")


if __name__ == "__main__":
    fig_leverage_cook()
    fig_influence_with_without()
    fig_collinearity_instability()
    fig_aic_bic_selection()
    fig_selection_bias_noise()
    print("Regression diagnostics figures generated in:", OUT)
