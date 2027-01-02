"""Generate vector PDF figures for Probability and Statistical Inference: Logistic Diagnostics and Honest Reporting."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize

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

OUT = Path(__file__).resolve().parent.parent / "logistic-diagnostics-reporting"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#003366"
TEAL = "#009DAC"
GOLD = "#E08A00"
RED = "#C8102E"
LIGHT = "#BFD8EA"
GRAY = "#6B7280"


def _fit_logit(X, y):
    def nll(b):
        eta = X @ b
        return np.sum(np.logaddexp(0, eta) - y * eta)
    res = minimize(nll, np.zeros(X.shape[1]), method="BFGS")
    b = res.x
    p = 1 / (1 + np.exp(-(X @ b)))
    return b, p


def fig_raw_vs_binned_residuals():
    """Raw 0/1 residuals vs binned residuals on a well-specified logistic model."""
    rng = np.random.default_rng(15)
    n = 400
    x = rng.normal(0, 1.3, n)
    p_true = 1 / (1 + np.exp(-(-0.3 + 1.2 * x)))
    y = rng.binomial(1, p_true)
    X = np.column_stack([np.ones(n), x])
    _, p_hat = _fit_logit(X, y)
    r_raw = y - p_hat

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1))
    ax1.scatter(p_hat, r_raw, color=NAVY, s=14, alpha=0.45)
    ax1.axhline(0, color=RED, ls="--", lw=1.2)
    ax1.set_title("Raw Residuals (y - p_hat)", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Fitted probability p_hat", fontsize=9.2)
    ax1.set_ylabel("Residual", fontsize=9.2)
    ax1.text(0.50, 0.72, "y = 1 stripe", color=NAVY, fontsize=8.3, fontweight="bold")
    ax1.text(0.10, -0.78, "y = 0 stripe", color=NAVY, fontsize=8.3, fontweight="bold")

    # 20 equal-count bins
    order = np.argsort(p_hat)
    bins = np.array_split(order, 20)
    bp = np.array([p_hat[idx].mean() for idx in bins])
    br = np.array([r_raw[idx].mean() for idx in bins])
    bse = np.array([np.sqrt(np.mean(p_hat[idx] * (1 - p_hat[idx])) / len(idx)) for idx in bins])

    ax2.plot(bp, 2 * bse, color=GRAY, ls="--", lw=1.1, label="+/- 2 SE band")
    ax2.plot(bp, -2 * bse, color=GRAY, ls="--", lw=1.1)
    ax2.axhline(0, color=RED, ls="-", lw=1.1)
    ax2.scatter(bp, br, color=TEAL, s=36, zorder=5, label="Bin mean (20 obs/bin)")
    ax2.set_title("Binned Residuals (Correct Model)", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Mean fitted probability in bin", fontsize=9.2)
    ax2.set_ylabel("Mean residual in bin", fontsize=9.2)
    ax2.set_ylim(-0.32, 0.32)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_raw_vs_binned_residuals.pdf")
    plt.close(fig)


def fig_curved_logodds():
    """Curved true log-odds detected by binned residuals of a linear logistic fit."""
    rng = np.random.default_rng(22)
    n = 600
    x = rng.uniform(-2.5, 2.5, n)
    eta_true = 0.8 + 0.5 * x - 0.75 * (x ** 2)
    y = rng.binomial(1, 1 / (1 + np.exp(-eta_true)))
    X_lin = np.column_stack([np.ones(n), x])
    b_lin, p_lin = _fit_logit(X_lin, y)
    r_lin = y - p_lin

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1))
    xg = np.linspace(-2.5, 2.5, 200)
    ax1.plot(xg, 0.8 + 0.5 * xg - 0.75 * xg ** 2, color=NAVY, lw=2.2, label="True log-odds (curved)")
    ax1.plot(xg, b_lin[0] + b_lin[1] * xg, color=RED, ls="--", lw=2.0, label="Linear logistic fit")
    ax1.set_title("True vs Linear Log-Odds", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Predictor x", fontsize=9.2)
    ax1.set_ylabel("Log-odds logit(p)", fontsize=9.2)
    ax1.legend(loc="lower center", frameon=True, facecolor="white", fontsize=8.0)
    ax1.grid(True, alpha=0.22, ls="--")

    order = np.argsort(x)
    bins = np.array_split(order, 15)
    bx = np.array([x[idx].mean() for idx in bins])
    br = np.array([r_lin[idx].mean() for idx in bins])
    bse = np.array([np.sqrt(np.mean(p_lin[idx] * (1 - p_lin[idx])) / len(idx)) for idx in bins])
    ax2.plot(bx, 2 * bse, color=GRAY, ls="--", lw=1.1, label="+/- 2 SE band")
    ax2.plot(bx, -2 * bse, color=GRAY, ls="--", lw=1.1)
    ax2.axhline(0, color=RED, ls="-", lw=1.1)
    ax2.plot(bx, br, "o-", color=GOLD, lw=1.6, ms=5.5, label="Binned residual")
    ax2.set_title("Binned Residuals Reveal Curvature", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Predictor x (bin mean)", fontsize=9.2)
    ax2.set_ylabel("Mean residual in bin", fontsize=9.2)
    ax2.set_ylim(-0.48, 0.48)
    ax2.legend(loc="lower center", frameon=True, facecolor="white", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_curved_logodds.pdf")
    plt.close(fig)


def fig_grouped_gof_calibration():
    """Observed vs expected counts across 5 risk groups of 20 (worked example)."""
    groups = [f"Group {i}" for i in range(1, 6)]
    obs = np.array([2, 5, 8, 13, 18], dtype=float)
    exp = np.array([2.4, 4.8, 8.1, 12.6, 18.1], dtype=float)
    x = np.arange(len(groups))
    w = 0.36

    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    ax.bar(x - w / 2, obs, width=w, color=NAVY, label="Observed events")
    ax.bar(x + w / 2, exp, width=w, color=LIGHT, edgecolor=NAVY, lw=1.0, label="Expected events")
    for i in range(len(groups)):
        ax.text(x[i] - w / 2, obs[i] + 0.4, f"{int(obs[i])}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=NAVY)
        ax.text(x[i] + w / 2, exp[i] + 0.4, f"{exp[i]:.1f}", ha="center", va="bottom", fontsize=8.4, color="#374151")

    ax.set_xticks(x)
    ax.set_xticklabels([f"G{i}\n(n=20)" for i in range(1, 6)], fontsize=9.2)
    ax.set_ylabel("Event count", fontsize=9.8)
    ax.set_ylim(0, 22.5)
    ax.set_title("Grouped Goodness of Fit: Observed vs Expected (X2 = 0.13, df = 3, p = 0.99)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_grouped_gof_calibration.pdf")
    plt.close(fig)


def fig_separation_divergence():
    """Complete separation: step fit and monotonically rising log-likelihood."""
    x = np.array([-2.2, -1.6, -1.1, -0.6, -0.25, 0.25, 0.7, 1.2, 1.8, 2.3])
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    xg = np.linspace(-2.5, 2.5, 300)
    for b1, ls, col in [(2.0, ":", GRAY), (6.0, "--", TEAL), (25.0, "-", RED)]:
        ax1.plot(xg, 1 / (1 + np.exp(-b1 * xg)), ls=ls, color=col, lw=1.8, label=f"b1 = {b1:g}")
    ax1.scatter(x, y, color=NAVY, s=42, zorder=5)
    ax1.set_title("Complete Separation at x = 0", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Predictor x", fontsize=9.2)
    ax1.set_ylabel("Fitted probability", fontsize=9.2)
    ax1.legend(loc="center right", frameon=True, facecolor="white", fontsize=8.0)

    b_grid = np.linspace(0.5, 25.0, 200)
    ll = np.array([-np.sum(np.logaddexp(0, b * x) - y * (b * x)) for b in b_grid])
    ax2.plot(b_grid, ll, color=NAVY, lw=2.2)
    ax2.axhline(0, color=RED, ls="--", lw=1.2, label="Upper bound ll = 0")
    ax2.annotate("No finite peak:\nb1 -> +infinity", xy=(20, ll[-40]), xytext=(10.5, -1.8),
                 fontsize=8.6, color=RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))
    ax2.set_title("Log-Likelihood Never Reaches a Peak", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Slope b1", fontsize=9.2)
    ax2.set_ylabel("Log-likelihood l(b1)", fontsize=9.2)
    ax2.set_ylim(-3.6, 0.35)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_separation_divergence.pdf")
    plt.close(fig)


def fig_residual_scales():
    """Comparing Pearson vs deviance residuals for y = 0 across fitted p_hat."""
    p = np.linspace(0.02, 0.96, 300)
    r_p = -p / np.sqrt(p * (1 - p))
    r_d = -np.sqrt(-2 * np.log(1 - p))

    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    ax.plot(p, r_p, color=NAVY, lw=2.2, label="Pearson residual (y = 0)")
    ax.plot(p, r_d, color=TEAL, ls="--", lw=2.2, label="Deviance residual (y = 0)")
    ax.scatter([0.9], [-3.0], color=RED, s=55, zorder=5)
    ax.scatter([0.9], [-np.sqrt(-2 * np.log(0.1))], color=GOLD, s=55, zorder=5)
    ax.annotate("p_hat = 0.9, y = 0:\nPearson = -3.00", xy=(0.9, -3.0), xytext=(0.48, -3.8),
                fontsize=8.6, color=RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))
    ax.annotate("Deviance = -2.15", xy=(0.9, -2.146), xytext=(0.58, -0.58),
                fontsize=8.6, color="#9A5B00", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#9A5B00", lw=1.1))
    ax.axhline(-2.0, color=GRAY, ls=":", lw=1.1)
    ax.set_xlim(0.0, 0.98)
    ax.set_ylim(-5.0, 0.2)
    ax.set_xlabel("Fitted probability p_hat (for an observed non-event y = 0)", fontsize=9.4)
    ax.set_ylabel("Residual value", fontsize=9.5)
    ax.set_title("Pearson Residuals Explode Faster Than Deviance Residuals Near p_hat = 1", fontsize=9.8, fontweight="bold")
    ax.grid(True, alpha=0.22, ls="--")
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_residual_scales.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_raw_vs_binned_residuals()
    fig_curved_logodds()
    fig_grouped_gof_calibration()
    fig_separation_divergence()
    fig_residual_scales()
    print("Logistic diagnostics figures generated in:", OUT)
