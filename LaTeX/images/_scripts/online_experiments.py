"""Generate vector PDF figures for Probability and Statistical Inference: Controlled Online Experiments."""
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

OUT = Path(__file__).resolve().parent.parent / "online-experiments"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#003366"
TEAL = "#009DAC"
GOLD = "#E08A00"
RED = "#C8102E"
GRAY = "#6B7280"
LIGHT = "#D6E6F2"


def fig_mde_sample_size():
    """Sample size per arm vs smallest detectable absolute change (pp)."""
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    deltas = np.linspace(0.0025, 0.03, 200)
    z_a = stats.norm.ppf(0.975)
    z_b = stats.norm.ppf(0.80)
    configs = [
        (0.02, TEAL, "Baseline 2%"),
        (0.05, NAVY, "Baseline 5%"),
        (0.10, GOLD, "Baseline 10%"),
    ]
    for p1, col, label in configs:
        p2 = p1 + deltas
        pbar = 0.5 * (p1 + p2)
        n = ((z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) / deltas) ** 2
        ax.plot(deltas * 100, n, color=col, lw=2.2, label=label)

    # Mark worked example: 5% -> 6%, delta = 1.0 pp, n = 8,158
    p1, p2 = 0.05, 0.06
    pbar = 0.055
    n_star = int(np.ceil(((z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) / 0.01) ** 2))
    ax.scatter([1.0], [n_star], color=RED, s=55, zorder=5)
    ax.annotate(
        f"5% to 6% (+1.0 pp)\nn = {n_star:,} per arm",
        xy=(1.0, n_star),
        xytext=(1.35, n_star * 2.4),
        fontsize=9,
        color=RED,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
    )

    ax.set_yscale("log")
    ax.set_xlabel("Smallest detectable absolute change (percentage points)", fontsize=10)
    ax.set_ylabel("Users per arm (log scale)", fontsize=10)
    ax.set_title("Required Sample Size per Arm (80% Power, Two-Sided alpha = 0.05)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0.2, 3.05)
    ax.set_ylim(500, 300_000)
    ax.grid(True, which="major", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_mde_sample_size.pdf")
    plt.close(fig)


def fig_peeking_trajectory():
    """Running p-value of a simulated A/A test checked daily over 28 days."""
    days = np.arange(1, 29)
    per_day = 500
    p0 = 0.05

    # Find a realistic A/A trajectory that crosses 0.05 in the middle then returns above 0.20
    chosen = None
    for seed in range(500):
        r = np.random.default_rng(seed)
        c_a = np.cumsum(r.binomial(per_day, p0, size=len(days)))
        c_b = np.cumsum(r.binomial(per_day, p0, size=len(days)))
        n = days * per_day
        pvals = []
        for i in range(len(days)):
            p_pool = (c_a[i] + c_b[i]) / (2 * n[i])
            se = np.sqrt(2 * p_pool * (1 - p_pool) / n[i])
            z = (c_b[i] / n[i] - c_a[i] / n[i]) / se
            pvals.append(2 * stats.norm.sf(abs(z)))
        pvals = np.array(pvals)
        if np.any(pvals[4:16] < 0.03) and pvals[-1] > 0.25 and pvals[0] > 0.15:
            chosen = pvals
            break

    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ax.plot(days, chosen, color=NAVY, lw=2.0, marker="o", ms=4.5, label="Daily two-sided p-value (true A/A)")
    ax.axhline(0.05, color=RED, ls="--", lw=1.4, label="Fixed-horizon cutoff (0.05)")
    ax.fill_between(days, 0, 0.05, color=RED, alpha=0.08)

    cross_idx = int(np.argmin(chosen))
    ax.scatter([days[cross_idx]], [chosen[cross_idx]], color=RED, s=65, zorder=5)
    ax.annotate(
        f"Day {days[cross_idx]}: p = {chosen[cross_idx]:.3f}\n(false alarm if stopped)",
        xy=(days[cross_idx], chosen[cross_idx]),
        xytext=(days[cross_idx] + 2.5, 0.17),
        fontsize=8.8,
        color=RED,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
    )
    ax.annotate(
        f"Day 28: p = {chosen[-1]:.2f}\n(no real effect)",
        xy=(28, chosen[-1]),
        xytext=(19.2, 0.44),
        fontsize=8.8,
        color=NAVY,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
    )

    ax.set_xlabel("Day of experiment (500 users per arm per day)", fontsize=10)
    ax.set_ylabel("Running p-value", fontsize=10)
    ax.set_title("Peeking During a True A/A Experiment (Identical 5% Arms)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0.5, 29.0)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.22, linestyle="--")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_peeking_trajectory.pdf")
    plt.close(fig)


def fig_peeking_fpr():
    """Empirical false-positive rate vs number of equally spaced looks."""
    rng = np.random.default_rng(42)
    looks_list = [1, 2, 5, 10, 20, 50]
    n_sim = 15_000
    max_k = 100
    # Normal Z-increment Brownian motion equivalent for large-n A/A test
    inc = rng.normal(0.0, 1.0, size=(n_sim, max_k))
    cum = np.cumsum(inc, axis=1)
    t_idx = np.arange(1, max_k + 1)
    z_all = np.abs(cum) / np.sqrt(t_idx)

    fprs = []
    for k in looks_list:
        step = max_k // k
        check_cols = np.arange(step - 1, max_k, step)
        rejected = (z_all[:, check_cols] > stats.norm.ppf(0.975)).any(axis=1)
        fprs.append(rejected.mean() * 100)

    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    x_pos = np.arange(len(looks_list))
    bars = ax.bar(x_pos, fprs, width=0.58, color=[NAVY if k == 1 else TEAL for k in looks_list], edgecolor="white")
    ax.axhline(5.0, color=RED, ls="--", lw=1.3, label="Nominal 5% error rate")
    for b, val in zip(bars, fprs):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.9, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(k) for k in looks_list])
    ax.set_xlabel("Number of equally spaced looks (stopping as soon as p < 0.05)", fontsize=9.8)
    ax.set_ylabel("False-positive rate (%)", fontsize=10)
    ax.set_title("False-Positive Rate by Number of Looks (15,000 A/A Runs)", fontsize=10.2, fontweight="bold")
    ax.set_ylim(0, max(fprs) + 6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_peeking_fpr.pdf")
    plt.close(fig)
    print("Peeking FPRs (%):", dict(zip(looks_list, [round(v, 1) for v in fprs])))


def fig_srm_split():
    """Expected vs observed counts for two SRM checks (N = 10,000, 50/50)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
    cases = [
        ("Mild imbalance: 5,100 vs 4,900", [5100, 4900], 4.0, "p = 0.046", GOLD),
        ("Severe SRM: 5,200 vs 4,800", [5200, 4800], 16.0, "p < 0.0001", RED),
    ]
    for ax, (title, obs, chi2, pstr, col) in zip(axes, cases):
        x = np.array([0, 1])
        ax.axhspan(5000 - 100, 5000 + 100, color=LIGHT, alpha=0.7, label="5,000 +/- 2 SE (+/-100)")
        ax.axhline(5000, color=NAVY, ls="--", lw=1.3, label="Expected (5,000)")
        bars = ax.bar(x, obs, width=0.48, color=[col, GRAY], edgecolor="white", zorder=3)
        for b, val in zip(bars, obs):
            ax.text(b.get_x() + b.get_width() / 2, val + 25, f"{val:,}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["Control", "Treatment"], fontsize=9.5)
        ax.set_title(f"{title}\nchi-square = {chi2:.1f}, {pstr}", fontsize=9.5, fontweight="bold")
        ax.set_ylim(4500, 5580)
    axes[0].set_ylabel("Assigned users", fontsize=10)
    axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_srm_split.pdf")
    plt.close(fig)


def fig_two_prop_ci():
    """Worked two-proportion example: 200/4,000 vs 248/4,000."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Left: arm rates with 95% CIs
    rates = np.array([200 / 4000, 248 / 4000]) * 100
    ses = np.sqrt((rates / 100) * (1 - rates / 100) / 4000) * 100
    y = np.array([0, 1])
    ax1.errorbar(rates, y, xerr=1.96 * ses, fmt="o", color=NAVY, ecolor=NAVY, elinewidth=2.0, capsize=5, ms=7)
    for yi, r in zip(y, rates):
        ax1.text(r, yi + 0.16, f"{r:.1f}%", ha="center", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(["Control\n(200 / 4,000)", "Treatment\n(248 / 4,000)"], fontsize=9)
    ax1.set_xlabel("Conversion rate (%)", fontsize=9.5)
    ax1.set_title("Arm Rates (95% CIs)", fontsize=10, fontweight="bold")
    ax1.set_xlim(3.8, 7.6)
    ax1.set_ylim(-0.5, 1.55)
    ax1.grid(True, axis="x", alpha=0.22, linestyle="--")

    # Right: difference with 95% CI
    diff = 1.2
    se_diff = np.sqrt(0.05 * 0.95 / 4000 + 0.062 * 0.938 / 4000) * 100
    lo, hi = diff - 1.96 * se_diff, diff + 1.96 * se_diff
    ax2.axvline(0, color=RED, ls="--", lw=1.3, label="No difference (0)")
    ax2.errorbar([diff], [0], xerr=[[diff - lo], [hi - diff]], fmt="s", color=TEAL, ecolor=TEAL, elinewidth=2.4, capsize=6, ms=8)
    ax2.text(diff, 0.22, f"+1.2 pp\n95% CI: ({lo:.2f}, {hi:.2f}) pp", ha="center", fontsize=9.2, fontweight="bold", color=TEAL)
    ax2.set_yticks([])
    ax2.set_xlabel("Difference: Treatment minus Control (pp)", fontsize=9.5)
    ax2.set_title("Absolute Lift (z = 2.33, p = 0.020)", fontsize=10, fontweight="bold")
    ax2.set_xlim(-0.5, 2.8)
    ax2.set_ylim(-0.6, 0.85)
    ax2.grid(True, axis="x", alpha=0.22, linestyle="--")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig_two_prop_ci.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_mde_sample_size()
    fig_peeking_trajectory()
    fig_peeking_fpr()
    fig_srm_split()
    fig_two_prop_ci()
    print("Online experiments figures generated in:", OUT)
