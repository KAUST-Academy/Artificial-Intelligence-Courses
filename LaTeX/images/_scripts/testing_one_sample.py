"""Generate original vector figures and verify all numbers for Probability and Statistical Inference."""
import numpy as np
from scipy import stats
from style import setup, save, plt, BLUE, RED, CYAN, ORANGE, GREEN, GRAY

TOPIC = "testing-one-sample"


def verify_numbers():
    # 1. Nine readings from W04 tested against mu0 = 5.0
    x9 = np.array([4.7, 4.9, 5.0, 5.1, 5.2, 5.2, 5.3, 5.5, 5.6])
    res = stats.ttest_1samp(x9, popmean=5.0)
    print(f"One-sample t on x9 vs 5.0: t={res.statistic:.4f}, df={res.df}, p={res.pvalue:.4f}")
    assert abs(res.statistic - 1.7678) < 0.002
    assert abs(res.pvalue - 0.1151) < 0.002

    # 2. One-sided test of mu0 = 50, sigma = 10, n = 25, alpha = 0.05
    mu0, sigma, n, alpha = 50.0, 10.0, 25, 0.05
    se = sigma / np.sqrt(n)
    z_a = stats.norm.ppf(1 - alpha)
    cutoff = mu0 + z_a * se
    power_54 = 1 - stats.norm.cdf((cutoff - 54.0) / se)
    z_b = stats.norm.ppf(0.80)
    n_80 = ((z_a + z_b) * sigma / (54.0 - mu0)) ** 2
    print(f"Power example: cutoff={cutoff:.3f}, power(54)={power_54:.4f}, n_80={n_80:.2f} -> ceil={int(np.ceil(n_80))}")
    assert abs(cutoff - 53.29) < 0.01
    assert abs(power_54 - 0.6388) < 0.005
    assert int(np.ceil(n_80)) == 39

    # 3. One-sample proportion test: 42/120 vs p0 = 0.25
    k, n_p, p0 = 42, 120, 0.25
    phat = k / n_p
    z_prop = (phat - p0) / np.sqrt(p0 * (1 - p0) / n_p)
    p_z = 2 * (1 - stats.norm.cdf(abs(z_prop)))
    p_exact = stats.binomtest(k, n_p, p0).pvalue
    print(f"Prop test 42/120 vs 0.25: z={z_prop:.3f}, p_z={p_z:.4f}, p_exact={p_exact:.4f}")

    # 4. Bootstrap example on x9
    rng = np.random.default_rng(22205)
    boot_means = rng.choice(x9, size=(10_000, len(x9)), replace=True).mean(axis=1)
    b_se = boot_means.std(ddof=1)
    b_ci = np.percentile(boot_means, [2.5, 97.5])
    print(f"Bootstrap on x9 (B=10000): se={b_se:.4f}, pct CI=({b_ci[0]:.3f}, {b_ci[1]:.3f})")

    # 5. Dependent / AR(1) sample inflation of Type I error
    rng2 = np.random.default_rng(222059)
    reps, n_ar, rho = 5000, 30, 0.5
    e = rng2.normal(size=(reps, n_ar))
    y = np.zeros_like(e)
    y[:, 0] = e[:, 0] / np.sqrt(1 - rho**2)
    for t in range(1, n_ar):
        y[:, t] = rho * y[:, t - 1] + e[:, t]
    t_vals = y.mean(axis=1) / (y.std(axis=1, ddof=1) / np.sqrt(n_ar))
    fp_rate = np.mean(np.abs(t_vals) > stats.t.ppf(0.975, df=n_ar - 1))
    print(f"AR(1) rho=0.5 Type I error at nominal 5% (n=30): {100*fp_rate:.1f}%")


def fig_bootstrap_resampling():
    rng = np.random.default_rng(22205)
    x9 = np.array([4.7, 4.9, 5.0, 5.1, 5.2, 5.2, 5.3, 5.5, 5.6])
    boot_means = rng.choice(x9, size=(10_000, len(x9)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.55), layout="constrained", gridspec_kw={"width_ratios": [1.08, 1.32]})
    ax0, ax1 = axes
    ax0.scatter(x9, np.zeros_like(x9) + 0.5, color=BLUE, s=36, zorder=4)
    ax0.axvline(x9.mean(), color=RED, lw=1.6, label=rf"Observed $\bar{{x}} = {x9.mean():.3f}$")
    for b in range(3):
        draw = rng.choice(x9, size=len(x9), replace=True)
        y_pos = -0.3 - 0.55 * b
        ax0.scatter(draw, np.full_like(draw, y_pos), color=CYAN, s=22, alpha=0.8)
        ax0.plot(draw.mean(), y_pos, "D", color=ORANGE, ms=4.5, zorder=5)
        ax0.text(4.62, y_pos, f"Resample {b+1}", fontsize=7.5, va="center", ha="right", color=GRAY)
    ax0.text(4.62, 0.5, "Original", fontsize=7.5, va="center", ha="right", color=BLUE, weight="bold")
    ax0.set(xlim=(4.26, 5.72), ylim=(-1.75, 1.10), xlabel="Value", title="Resampling with replacement ($n = 9$)")
    ax0.set_yticks([])
    ax0.legend(loc="upper right", fontsize=7.4)

    counts, _, _ = ax1.hist(boot_means, bins=36, density=True, color=BLUE, alpha=0.45, edgecolor="white", lw=0.4)
    ymax = float(counts.max())
    ax1.vlines([lo, hi], 0, ymax * 1.04, colors=RED, lw=1.5, linestyles="--", label=f"95% percentile CI: [{lo:.2f}, {hi:.2f}]")
    ax1.vlines(x9.mean(), 0, ymax * 1.04, colors="black", lw=1.2, linestyles=":", label=rf"$\bar{{x}} = {x9.mean():.2f}$")
    ax1.set(xlabel=r"Bootstrap sample mean $\bar{x}^*$", ylabel="Density", ylim=(0, ymax * 1.28),
            title=r"Bootstrap distribution ($B = 10{,}000$ resamples)")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.1)
    save(fig, TOPIC, "bootstrap_resampling")


def fig_null_tail_area():
    df, t_obs = 8, 1.7678
    xs = np.linspace(-4.2, 4.2, 500)
    ys = stats.t.pdf(xs, df=df)
    fig, ax = plt.subplots(figsize=(6.4, 2.45), layout="constrained")
    ax.plot(xs, ys, color=BLUE, lw=1.9, label=r"Null distribution $t_8$")
    right = xs >= t_obs
    left = xs <= -t_obs
    ax.fill_between(xs[right], 0, ys[right], color=RED, alpha=0.38, label=r"Two-sided $p = 0.115$ ($0.058$ each tail)")
    ax.fill_between(xs[left], 0, ys[left], color=RED, alpha=0.38)
    ax.vlines(t_obs, 0, 0.34, colors=RED, lw=1.4, linestyles="--")
    ax.vlines(-t_obs, 0, 0.34, colors=RED, lw=1.2, linestyles=":")
    ax.annotate(r"$t_{\mathrm{obs}} = 1.77$", xy=(t_obs, stats.t.pdf(t_obs, df)),
                xytext=(2.35, 0.22), fontsize=8.2, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))
    ax.set(xlabel=r"Test statistic $t$", ylabel="Density", xlim=(-4.2, 4.2), ylim=(0, 0.49),
           title=r"Two-sided $p$-value for $H_0: \mu = 5.0$ on the nine readings ($t_8$)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.6)
    save(fig, TOPIC, "null_tail_area")


def fig_errors_and_power():
    mu0, mu1, se = 50.0, 54.0, 2.0
    cutoff = mu0 + stats.norm.ppf(0.95) * se  # 53.29
    xs = np.linspace(43.5, 61.0, 600)
    y0 = stats.norm.pdf(xs, mu0, se)
    y1 = stats.norm.pdf(xs, mu1, se)

    fig, ax = plt.subplots(figsize=(6.8, 2.6), layout="constrained")
    ax.plot(xs, y0, color=BLUE, lw=1.9, label=r"$H_0: \mu = 50$ ($\mathrm{SE} = 2$)")
    ax.plot(xs, y1, color=CYAN, lw=1.9, label=r"$H_1: \mu = 54$ ($\mathrm{SE} = 2$)")
    ax.vlines(cutoff, 0, 0.215, colors="black", lw=1.3, linestyles="--", label=r"Cut-off $c = 53.29$")
    ax.fill_between(xs[xs >= cutoff], 0, y0[xs >= cutoff], color=RED, alpha=0.45, label=r"Type I error $\alpha = 0.05$")
    ax.fill_between(xs[xs <= cutoff], 0, y1[xs <= cutoff], color=ORANGE, alpha=0.35, label=r"Type II error $\beta = 0.36$")
    ax.fill_between(xs[xs >= cutoff], 0, y1[xs >= cutoff], color=GREEN, alpha=0.22, label=r"Power $1 - \beta = 0.64$")
    ax.set(xlabel=r"Sample mean $\bar{x}$", ylabel="Density", xlim=(43.5, 61.0), ylim=(0, 0.275),
           title=r"Type I error, Type II error and power ($n = 25$, $\sigma = 10$, one-sided $\alpha = 0.05$)")
    ax.legend(loc="upper center", fontsize=7.3, ncol=3)
    save(fig, TOPIC, "errors_and_power")


def fig_power_curves():
    mu0, sigma, alpha = 50.0, 10.0, 0.05
    z_a = stats.norm.ppf(1 - alpha)
    mus = np.linspace(50.0, 58.0, 300)
    fig, ax = plt.subplots(figsize=(6.4, 2.5), layout="constrained")
    for n, col in [(15, ORANGE), (25, BLUE), (39, RED), (60, GREEN)]:
        se = sigma / np.sqrt(n)
        cutoff = mu0 + z_a * se
        pwr = 1 - stats.norm.cdf((cutoff - mus) / se)
        ax.plot(mus, pwr, color=col, lw=1.8, label=f"$n = {n}$")
    ax.axhline(0.80, color="black", lw=1.0, ls="--", label="Target power 0.80")
    ax.axvline(54.0, color=GRAY, lw=0.9, ls=":")
    ax.plot(54.0, 0.6388, "o", color=BLUE, ms=4.5)
    ax.plot(54.0, 0.803, "o", color=RED, ms=4.5)
    ax.set(xlabel=r"True mean $\mu$", ylabel=r"Power $\mathbb{P}(\mathrm{reject}\ H_0 \mid \mu)$",
           xlim=(50, 58), ylim=(0, 1.03),
           title=r"Power curves for one-sided test of $\mu_0 = 50$ ($\sigma = 10$, $\alpha = 0.05$)")
    ax.legend(loc="lower right", ncol=2, fontsize=7.8)
    save(fig, TOPIC, "power_curves")


def fig_null_pvalues():
    rng = np.random.default_rng(222052)
    reps, n = 1000, 25
    x = rng.normal(50.0, 10.0, size=(reps, n))
    t_vals = (x.mean(axis=1) - 50.0) / (x.std(axis=1, ddof=1) / np.sqrt(n))
    pvals = 2 * (1 - stats.t.cdf(np.abs(t_vals), df=n - 1))
    n_sig = int((pvals < 0.05).sum())

    fig, ax = plt.subplots(figsize=(6.4, 2.45), layout="constrained")
    bins = np.linspace(0, 1, 21)
    counts, edges, patches = ax.hist(pvals, bins=bins, color=BLUE, alpha=0.55, edgecolor="white", lw=0.6)
    patches[0].set_facecolor(RED)
    patches[0].set_alpha(0.75)
    ax.axhline(reps / 20, color="black", lw=1.2, ls="--", label="Expected uniform count (50 per bin)")
    ax.annotate(f"{n_sig}/1,000 below 0.05\n(false positives)", xy=(0.025, counts[0]),
                xytext=(0.18, counts[0] + 10), fontsize=7.8, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))
    ax.set(xlabel=r"Two-sided $p$-value", ylabel="Count (out of 1,000)",
           xlim=(0, 1), ylim=(0, max(counts) + 18),
           title=r"$p$-values from 1,000 true-null $t$-tests are Uniform$(0, 1)$")
    ax.legend(loc="upper right", fontsize=7.8)
    save(fig, TOPIC, "null_pvalues")


if __name__ == "__main__":
    setup()
    verify_numbers()
    fig_bootstrap_resampling()
    fig_null_tail_area()
    fig_errors_and_power()
    fig_power_curves()
    fig_null_pvalues()
