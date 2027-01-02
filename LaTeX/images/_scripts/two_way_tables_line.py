"""Generate vector PDF figures for Probability and Statistical Inference: Two-Way Tables and the Least Squares Line."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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

OUT = Path(__file__).resolve().parent.parent / "two-way-tables-line"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#003366"
TEAL = "#009DAC"
GOLD = "#E08A00"
RED = "#C8102E"
LIGHT = "#BFD8EA"
GRAY = "#9CA3AF"


def fig_mosaic_plot():
    """Mosaic plot of the worked 2x2 table: (30, 20; 15, 35)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    gap = 0.03
    # Row 1: Group A (n=50, 30 pass=0.60, 20 fail=0.40)
    # Row 2: Group B (n=50, 15 pass=0.30, 35 fail=0.70)
    rects = [
        (0.0, 0.0, 0.485, 0.60, NAVY, "white", "A, Pass\n30 (60%)"),
        (0.0, 0.60, 0.485, 0.40, LIGHT, NAVY, "A, Fail\n20 (40%)"),
        (0.485 + gap, 0.0, 0.485, 0.30, TEAL, "white", "B, Pass\n15 (30%)"),
        (0.485 + gap, 0.30, 0.485, 0.70, "#D6ECEF", NAVY, "B, Fail\n35 (70%)"),
    ]
    for x0, y0, w, h, fc, tc, label in rects:
        ax.add_patch(Rectangle((x0, y0), w, h, facecolor=fc, edgecolor="white", lw=1.8))
        ax.text(x0 + w / 2, y0 + h / 2, label, ha="center", va="center", color=tc, fontsize=9.5, fontweight="bold")

    ax.axhline(0.45, color=RED, ls="--", lw=1.5, label="Overall pass rate (45%)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0.2425, 0.485 + gap + 0.2425])
    ax.set_xticklabels(["Group A (n = 50)", "Group B (n = 50)"], fontsize=10)
    ax.set_ylabel("Conditional share within group", fontsize=10)
    ax.set_title("Mosaic Plot: Area Is Proportional to Cell Count", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_mosaic_plot.pdf")
    plt.close(fig)


def fig_obs_vs_exp():
    """Observed vs expected counts under independence for (30, 20; 15, 35)."""
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    labels = ["A, Pass", "A, Fail", "B, Pass", "B, Fail"]
    obs = np.array([30, 20, 15, 35], dtype=float)
    exp = np.array([22.5, 27.5, 22.5, 27.5], dtype=float)
    res = (obs - exp) / np.sqrt(exp)

    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, obs, width=w, color=NAVY, label="Observed count")
    b2 = ax.bar(x + w / 2, exp, width=w, color=LIGHT, edgecolor=NAVY, lw=1.0, label="Expected under independence")

    for i in range(len(labels)):
        top = max(obs[i], exp[i])
        ax.text(x[i] - w / 2, obs[i] + 0.7, f"{int(obs[i])}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
        ax.text(x[i] + w / 2, exp[i] + 0.7, f"{exp[i]:.1f}", ha="center", va="bottom", fontsize=8.5, color="#374151")
        ax.text(x[i], top + 4.3, f"r = {res[i]:+.2f}", ha="center", va="bottom", fontsize=8.6, color=RED, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_ylim(0, 50)
    ax.set_title("Observed vs Expected Counts and Pearson Residuals (chi-square = 9.09)", fontsize=10.0, fontweight="bold")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=8.6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_obs_vs_exp.pdf")
    plt.close(fig)


def fig_simpson_kidney():
    """Charig et al. (1986) kidney-stone data: rates and unequal group mix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    cats = ["Small stones\n(< 2 cm)", "Large stones\n(>= 2 cm)", "Combined\n(all cases)"]
    rate_a = [81 / 87 * 100, 192 / 263 * 100, 273 / 350 * 100]
    rate_b = [234 / 270 * 100, 55 / 80 * 100, 289 / 350 * 100]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, rate_a, width=w, color=NAVY, label="Treatment A (open surgery)")
    b2 = ax1.bar(x + w / 2, rate_b, width=w, color=GOLD, label="Treatment B (percutaneous)")

    for b, val in zip(b1, rate_a):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=NAVY)
    for b, val in zip(b2, rate_b):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#9A5B00")

    ax1.axvline(1.5, color=RED, ls="--", lw=1.1)
    ax1.text(2.0, 94.5, "Direction\nreverses", ha="center", va="center", fontsize=8.6, color=RED, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.8)
    ax1.set_ylabel("Success rate (%)", fontsize=9.5)
    ax1.set_ylim(50, 112)
    ax1.set_title("Success Rates Within Strata vs Overall", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="upper right", bbox_to_anchor=(0.66, 1.0), frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)

    # Right panel: case mix stacked bars
    tx = np.array([0, 1])
    small_pct = [87 / 350 * 100, 270 / 350 * 100]
    large_pct = [263 / 350 * 100, 80 / 350 * 100]
    ax2.bar(tx, small_pct, width=0.52, color=TEAL, label="Small stones (easier)")
    ax2.bar(tx, large_pct, bottom=small_pct, width=0.52, color=RED, alpha=0.78, label="Large stones (harder)")
    ax2.text(0, small_pct[0] / 2, "87\n(25%)", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax2.text(0, small_pct[0] + large_pct[0] / 2, "263\n(75%)", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax2.text(1, small_pct[1] / 2, "270\n(77%)", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax2.text(1, small_pct[1] + large_pct[1] / 2, "80\n(23%)", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(tx)
    ax2.set_xticklabels(["Treatment A\n(n = 350)", "Treatment B\n(n = 350)"], fontsize=9)
    ax2.set_ylabel("Share of patients (%)", fontsize=9.5)
    ax2.set_ylim(0, 118)
    ax2.set_title("Why: Unequal Case Mix", fontsize=9.8, fontweight="bold")
    ax2.legend(loc="upper center", ncol=1, frameon=True, facecolor="white", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(OUT / "fig_simpson_kidney.pdf")
    plt.close(fig)


def fig_ols_residuals():
    """Five points (1,2), (2,4), (3,5), (4,4), (5,5) with OLS line and residuals."""
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([2, 4, 5, 4, 5], dtype=float)
    yhat = 2.2 + 0.6 * x
    e = y - yhat

    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    xg = np.linspace(0.5, 5.5, 100)
    ax.plot(xg, 2.2 + 0.6 * xg, color=NAVY, lw=2.2, label=r"Least squares line: $\hat{y} = 2.2 + 0.6x$")

    label_pos = [
        (1.12, 2.38),
        (1.38, 3.82),
        (3.12, 4.55),
        (4.12, 4.25),
        (4.62, 4.65),
    ]
    for (xi, yi, yhi, ei), (lx, ly) in zip(zip(x, y, yhat, e), label_pos):
        ax.plot([xi, xi], [yhi, yi], color=RED, lw=2.0, zorder=3)
        ax.text(lx, ly, f"e = {ei:+.1f}", color=RED, fontsize=8.8, fontweight="bold", va="center")

    ax.scatter(x, y, color=NAVY, s=55, zorder=5, label="Observed points")
    ax.scatter([3.0], [4.0], color=GOLD, marker="D", s=60, zorder=6, label=r"Mean point $(\bar{x}, \bar{y}) = (3, 4)$")

    ax.set_xlabel("x", fontsize=10)
    ax.set_ylabel("y", fontsize=10)
    ax.set_xlim(0.5, 5.6)
    ax.set_ylim(1.2, 6.0)
    ax.set_title("Residuals as Vertical Distances From the Fitted Line (RSS = 2.40)", fontsize=10.2, fontweight="bold")
    ax.grid(True, alpha=0.22, linestyle="--")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ols_residuals.pdf")
    plt.close(fig)


def fig_rss_curve():
    """Residual sum of squares as slope b1 varies (line passing through (3, 4))."""
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([2, 4, 5, 4, 5], dtype=float)
    b1_grid = np.linspace(0.0, 1.2, 200)
    rss = np.array([np.sum((y - (4.0 + b * (x - 3.0))) ** 2) for b in b1_grid])

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(b1_grid, rss, color=NAVY, lw=2.3, label=r"$\mathrm{RSS}(b_1)$ through $(\bar{x}, \bar{y})$")
    ax.scatter([0.6], [2.4], color=RED, s=65, zorder=5)
    ax.scatter([0.3, 0.9], [3.3, 3.3], color=GOLD, s=48, zorder=5)

    ax.annotate(
        "Minimum at b1 = 0.6\nRSS = 2.40",
        xy=(0.6, 2.4),
        xytext=(0.60, 4.15),
        ha="center",
        fontsize=9.0,
        color=RED,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
    )
    ax.annotate("b1 = 0.3\nRSS = 3.30", xy=(0.3, 3.3), xytext=(0.04, 2.55), fontsize=8.5, color="#9A5B00",
                arrowprops=dict(arrowstyle="->", color="#9A5B00", lw=1.0))
    ax.annotate("b1 = 0.9\nRSS = 3.30", xy=(0.9, 3.3), xytext=(0.96, 2.55), fontsize=8.5, color="#9A5B00",
                arrowprops=dict(arrowstyle="->", color="#9A5B00", lw=1.0))

    ax.set_xlabel("Candidate slope b1", fontsize=10)
    ax.set_ylabel("Residual sum of squares (RSS)", fontsize=10)
    ax.set_title("Least Squares Chooses the Unique Minimum of the Quadratic RSS Curve", fontsize=10.0, fontweight="bold")
    ax.set_xlim(-0.02, 1.24)
    ax.set_ylim(1.8, 6.4)
    ax.grid(True, alpha=0.22, linestyle="--")
    ax.legend(loc="upper center", frameon=True, facecolor="white", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_rss_curve.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_mosaic_plot()
    fig_obs_vs_exp()
    fig_simpson_kidney()
    fig_ols_residuals()
    fig_rss_curve()
    print("Two-way tables and line figures generated in:", OUT)
