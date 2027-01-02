"""Generate original vector figures and verify all numbers for Probability and Statistical Inference."""
import numpy as np
from scipy import stats
from style import setup, save, plt, BLUE, RED, CYAN, ORANGE, GREEN, GRAY

TOPIC = "estimators-confidence-intervals"


def verify_numbers():
    # 1. {4, 6, 8, 10} MLE vs unbiased variance
    x4 = np.array([4.0, 6.0, 8.0, 10.0])
    v_mle = np.var(x4, ddof=0)
    v_unb = np.var(x4, ddof=1)
    assert np.isclose(v_mle, 5.0), v_mle
    assert np.isclose(v_unb, 20.0 / 3.0), v_unb

    # 2. Nine readings: mean=5.167, sd=0.283
    x9 = np.array([4.7, 4.9, 5.0, 5.1, 5.2, 5.2, 5.3, 5.5, 5.6])
    m9 = x9.mean()
    s9 = x9.std(ddof=1)
    se9 = s9 / np.sqrt(len(x9))
    tcrit = stats.t.ppf(0.975, df=8)
    ci_m = (m9 - tcrit * se9, m9 + tcrit * se9)
    chi_lo = stats.chi2.ppf(0.025, df=8)
    chi_hi = stats.chi2.ppf(0.975, df=8)
    ci_v = (8 * s9**2 / chi_hi, 8 * s9**2 / chi_lo)
    print(f"x9: mean={m9:.4f}, s={s9:.4f}, s^2={s9**2:.5f}, se={se9:.4f}, tcrit={tcrit:.4f}")
    print(f"CI mean: ({ci_m[0]:.4f}, {ci_m[1]:.4f})")
    print(f"CI var:  ({ci_v[0]:.4f}, {ci_v[1]:.4f}), CI sd: ({np.sqrt(ci_v[0]):.4f}, {np.sqrt(ci_v[1]):.4f})")
    assert abs(m9 - 5.1667) < 0.001
    assert abs(s9 - 0.2828) < 0.001
    assert abs(ci_m[0] - 4.95) < 0.01 and abs(ci_m[1] - 5.38) < 0.01
    assert abs(ci_v[0] - 0.0365) < 0.0005 and abs(ci_v[1] - 0.2936) < 0.0005

    # 3. 42 successes in 120 trials: Wald vs Wilson
    k, n = 42, 120
    phat = k / n
    z = stats.norm.ppf(0.975)
    se_p = np.sqrt(phat * (1 - phat) / n)
    wald = (phat - z * se_p, phat + z * se_p)
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))
    wilson = (center - half, center + half)
    print(f"Prop 42/120: Wald=({wald[0]:.4f}, {wald[1]:.4f}), Wilson=({wilson[0]:.4f}, {wilson[1]:.4f})")
    assert abs(wald[0] - 0.265) < 0.002 and abs(wald[1] - 0.435) < 0.002
    assert abs(wilson[0] - 0.271) < 0.002 and abs(wilson[1] - 0.439) < 0.002

    # 4. Exponential waiting times {2, 5, 1, 8, 4}, n=5, mean=4.0
    n_e, xbar_e = 5, 4.0
    ci_exp = (2 * n_e * xbar_e / stats.chi2.ppf(0.975, df=2 * n_e),
              2 * n_e * xbar_e / stats.chi2.ppf(0.025, df=2 * n_e))
    print(f"Exp mean=4 (n=5): 95% CI=({ci_exp[0]:.3f}, {ci_exp[1]:.3f})")

    # 5. MSE comparison for variance estimators of N(0, 1) with n=5
    # Var(s^2) = 2 sigma^4 / (n-1); for c * sum(x_i - xbar)^2:
    # E = c(n-1) sigma^2, Bias = (c(n-1)-1) sigma^2, Var = 2 c^2 (n-1) sigma^4
    n_v = 5
    for label, c in [("s^2 (n-1)", 1 / (n_v - 1)), ("MLE (n)", 1 / n_v), ("Min-MSE (n+1)", 1 / (n_v + 1))]:
        bias = c * (n_v - 1) - 1
        var = 2 * c**2 * (n_v - 1)
        mse = bias**2 + var
        print(f"n=5 {label:14s}: bias={bias:+.3f}, var={var:.3f}, MSE={mse:.3f}")


def fig_target_patterns():
    rng = np.random.default_rng(22204)
    fig, axes = plt.subplots(1, 4, figsize=(8.2, 2.2), layout="constrained")
    specs = [
        ("Low bias,\nlow variance", (0.0, 0.0), 0.16, GREEN),
        ("Low bias,\nhigh variance", (0.0, 0.0), 0.42, BLUE),
        ("High bias,\nlow variance", (0.48, 0.36), 0.15, ORANGE),
        ("High bias,\nhigh variance", (0.45, -0.38), 0.40, RED),
    ]
    theta = np.linspace(0, 2 * np.pi, 200)
    for ax, (title, (bx, by), sd, col) in zip(axes, specs):
        for r in [0.28, 0.56, 0.84]:
            ax.plot(r * np.cos(theta), r * np.sin(theta), color="#d0d4d8", lw=0.9)
        ax.plot(0, 0, "+", color="black", ms=7, mew=1.4, zorder=4)
        pts = rng.normal(loc=[bx, by], scale=sd, size=(16, 2))
        ax.scatter(pts[:, 0], pts[:, 1], s=22, color=col, alpha=0.85, edgecolors="white", lw=0.4, zorder=5)
        ax.set_title(title, fontsize=8.5, pad=4)
        ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), aspect="equal")
        ax.axis("off")
    save(fig, TOPIC, "target_patterns")


def fig_variance_estimators():
    rng = np.random.default_rng(222041)
    n, reps = 6, 40_000
    samples = rng.normal(0.0, 1.0, size=(reps, n))
    v_mle = samples.var(axis=1, ddof=0)
    v_unb = samples.var(axis=1, ddof=1)
    fig, ax = plt.subplots(figsize=(6.4, 2.55), layout="constrained")
    bins = np.linspace(0, 3.6, 55)
    ax.hist(v_mle, bins=bins, density=True, alpha=0.45, color=RED, label=r"$\hat{\sigma}^2_{\mathrm{MLE}}$ (mean = %.2f, MSE = %.2f)" % (v_mle.mean(), np.mean((v_mle - 1)**2)))
    ax.hist(v_unb, bins=bins, density=True, alpha=0.45, color=BLUE, label=r"$s^2$ unbiased (mean = %.2f, MSE = %.2f)" % (v_unb.mean(), np.mean((v_unb - 1)**2)))
    ax.axvline(1.0, color="black", lw=1.4, ls="--", label=r"True $\sigma^2 = 1$")
    ax.axvline(v_mle.mean(), color=RED, lw=1.3, ls=":")
    ax.axvline(v_unb.mean(), color=BLUE, lw=1.3, ls=":")
    ax.set(xlabel="Variance estimate", ylabel="Density", xlim=(0, 3.6),
           title=r"Sampling distributions of $\hat{\sigma}^2_{\mathrm{MLE}}$ and $s^2$ ($n = 6$, $\sigma^2 = 1$, 40,000 draws)")
    ax.legend(loc="upper right", fontsize=7.8)
    save(fig, TOPIC, "variance_estimators")


def fig_simulated_intervals():
    rng = np.random.default_rng(222042)
    mu, sigma, n, reps = 5.0, 0.3, 9, 100
    tcrit = stats.t.ppf(0.975, df=n - 1)
    x = rng.normal(mu, sigma, size=(reps, n))
    means = x.mean(axis=1)
    ses = x.std(axis=1, ddof=1) / np.sqrt(n)
    los = means - tcrit * ses
    his = means + tcrit * ses
    hits = (los <= mu) & (mu <= his)
    n_miss = int((~hits).sum())
    fig, ax = plt.subplots(figsize=(7.6, 2.75), layout="constrained")
    for i in range(reps):
        col = BLUE if hits[i] else RED
        lw = 1.0 if hits[i] else 1.8
        ax.plot([i + 1, i + 1], [los[i], his[i]], color=col, lw=lw, alpha=0.85)
        ax.plot(i + 1, means[i], "o", color=col, ms=1.8 if hits[i] else 3.0)
    ax.axhline(mu, color="black", lw=1.2, ls="--", label=r"True mean $\mu = 5.0$")
    ax.plot([], [], color=BLUE, lw=1.5, label=f"Covers true mean ({100 - n_miss}/100)")
    ax.plot([], [], color=RED, lw=1.8, label=f"Misses true mean ({n_miss}/100)")
    ax.set(xlabel="Independent sample index (1 to 100)", ylabel="95% t-interval",
           xlim=(0, 101), ylim=(4.35, 5.72),
           title=r"100 simulated 95% t-intervals ($n = 9$, $\mu = 5.0$, $\sigma = 0.3$)")
    ax.legend(loc="upper center", ncol=3, fontsize=7.6)
    save(fig, TOPIC, "simulated_intervals")


def fig_proportion_coverage():
    n = 30
    z = stats.norm.ppf(0.975)
    ks = np.arange(0, n + 1)
    ph = ks / n
    # Wald bounds for each k
    se = np.sqrt(ph * (1 - ph) / n)
    w_lo, w_hi = ph - z * se, ph + z * se
    # Wilson bounds for each k
    denom = 1 + z**2 / n
    ctr = (ph + z**2 / (2 * n)) / denom
    hlf = (z / denom) * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2))
    wi_lo, wi_hi = ctr - hlf, ctr + hlf

    ps = np.linspace(0.01, 0.99, 300)
    cov_wald = np.empty_like(ps)
    cov_wilson = np.empty_like(ps)
    for idx, p in enumerate(ps):
        pmf = stats.binom.pmf(ks, n, p)
        cov_wald[idx] = pmf[(w_lo <= p) & (p <= w_hi)].sum()
        cov_wilson[idx] = pmf[(wi_lo <= p) & (p <= wi_hi)].sum()

    fig, ax = plt.subplots(figsize=(6.4, 2.55), layout="constrained")
    ax.plot(ps, cov_wald, color=RED, lw=1.4, label="Wald (simple) interval")
    ax.plot(ps, cov_wilson, color=BLUE, lw=1.6, label="Wilson score interval")
    ax.axhline(0.95, color="black", lw=1.1, ls="--", label="Nominal 0.95")
    ax.set(xlabel="True proportion $p$", ylabel="Exact coverage probability",
           xlim=(0, 1), ylim=(0.65, 1.0),
           title=f"Exact coverage of 95% intervals for a proportion ($n = {n}$)")
    ax.legend(loc="lower center", ncol=3, fontsize=7.8)
    save(fig, TOPIC, "proportion_coverage")


def fig_margin_vs_n():
    ns = np.linspace(10, 1000, 400)
    z = stats.norm.ppf(0.975)
    e_prop = z * np.sqrt(0.25 / ns)
    fig, ax = plt.subplots(figsize=(6.2, 2.45), layout="constrained")
    ax.plot(ns, 100 * e_prop, color=BLUE, lw=1.9, label=r"Worst-case proportion ($p = 0.5$)")
    for n_mark, lbl_e in [(97, "10.0 pp"), (385, "5.0 pp"), (865, "3.33 pp")]:
        e_mark = 100 * z * np.sqrt(0.25 / n_mark)
        ax.plot(n_mark, e_mark, "o", color=RED, ms=4.5, zorder=5)
        ax.annotate(f"n={n_mark}\n({lbl_e})", xy=(n_mark, e_mark),
                    xytext=(n_mark + 35, e_mark + 2.4), fontsize=7.6, color=RED,
                    arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax.set(xlabel="Sample size $n$", ylabel="95% margin of error (pp)",
           xlim=(0, 1020), ylim=(0, 32),
           title=r"Halving the margin of error requires $4\times$ the sample size ($E \propto 1/\sqrt{n}$)")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, TOPIC, "margin_vs_n")


if __name__ == "__main__":
    setup()
    verify_numbers()
    fig_target_patterns()
    fig_variance_estimators()
    fig_simulated_intervals()
    fig_proportion_coverage()
    fig_margin_vs_n()
