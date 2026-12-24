"""Confidence intervals, normality, regression, and H4 Poisson test (Task 5: Abdelwahab Abulnasr).

Outputs:
    results/tables/ci_by_period.csv          95% CIs (means and proportions) by period
    results/tables/normality_outliers.csv    skewness, kurtosis, Shapiro/D'Agostino, IQR outliers
    results/tables/regression_results.csv    OLS (GoalDiff) and Logit (HomeWin) on Period
    results/tables/h4_poisson.csv            H4 chi-square goodness-of-fit summary
    results/tables/h4_poisson_bins.csv       H4 observed vs expected counts per bin
    results/figures/05_qq_goaldiff.png       Q-Q plots of goal difference

Run from the repository root:  python src/05_statistical_analysis.py
"""
import re

import matplotlib

matplotlib.use("Agg")  # no display needed, we only save files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from common import load, TAB, FIG, PERIODS, ALPHA
from plot_style import PALETTE, apply_style, finalize_layout, save_chart, signed_tick_formatter

CONF = 1 - ALPHA
SEED = 105          # fixed seed so the bootstrap CIs are reproducible
N_BOOT = 2000
MIN_EXPECTED = 5    # classic rule of thumb for chi-square goodness-of-fit

MEAN_METRICS = {
    "FTHG": "Home goals",
    "FTAG": "Away goals",
    "GoalDiff": "Goal difference (home - away)",
    "TotalGoals": "Total goals per match",
    "TotalYellow": "Yellow cards per match",
    "TotalRed": "Red cards per match",
    "TotalFouls": "Fouls per match",
}
PROP_METRICS = {
    "HomeWin": "Home-win proportion",
    "Draw": "Draw proportion",
    "AwayWin": "Away-win proportion",
}
NORMALITY_VARS = ["GoalDiff", "TotalGoals", "TotalYellow", "TotalFouls"]
POISSON_VARS = ["TotalGoals", "FTHG", "FTAG"]


def subsets(df):
    """Yield ('All', whole data) and then one subset per period."""
    yield "All", df
    for p in PERIODS:
        yield p, df[df["Period"] == p]


# --------------------------------------------------------------------------
# 1. Confidence intervals
# --------------------------------------------------------------------------
def ci_table(df):
    rows = []
    for col, label in MEAN_METRICS.items():
        for group, sub in subsets(df):
            x = sub[col].astype(float)
            n = len(x)
            mean, sd = x.mean(), x.std(ddof=1)
            se = sd / np.sqrt(n)
            lo, hi = stats.t.interval(CONF, n - 1, loc=mean, scale=se)
            rows.append(dict(Metric=col, Description=label, Type="mean", Group=group,
                             n=n, Estimate=mean, SD=sd, SE=se, CI_low=lo, CI_high=hi))
    for col, label in PROP_METRICS.items():
        for group, sub in subsets(df):
            n = len(sub)
            k = int(sub[col].sum())
            p = k / n
            lo, hi = proportion_confint(k, n, alpha=ALPHA, method="wilson")
            rows.append(dict(Metric=col, Description=label, Type="proportion (Wilson)", Group=group,
                             n=n, Estimate=p, SD=np.sqrt(p * (1 - p)), SE=np.sqrt(p * (1 - p) / n),
                             CI_low=lo, CI_high=hi))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. Normality and outliers
# --------------------------------------------------------------------------
def normality_table(df):
    rows = []
    for var in NORMALITY_VARS:
        for group, sub in subsets(df):
            x = sub[var].astype(float).to_numpy()
            q1, q3 = np.percentile(x, [25, 75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_out = int(((x < lower) | (x > upper)).sum())
            w, p_sw = stats.shapiro(x)
            _, p_dag = stats.normaltest(x)
            rows.append(dict(
                Variable=var, Group=group, n=len(x), Mean=x.mean(), SD=x.std(ddof=1),
                Skewness=stats.skew(x), Excess_kurtosis=stats.kurtosis(x),
                Shapiro_W=w, Shapiro_p=p_sw, DAgostino_p=p_dag,
                Normal_at_alpha="yes" if p_sw >= ALPHA else "no",
                IQR_lower=lower, IQR_upper=upper,
                Outliers=n_out, Outlier_pct=100 * n_out / len(x),
            ))
    return pd.DataFrame(rows)


def qq_plot(df):
    """Q-Q plot of goal difference (2x2 slide-friendly grid at 300 DPI)."""
    apply_style()
    groups = list(subsets(df))
    gd_abs = int(max(abs(df["GoalDiff"].min()), abs(df["GoalDiff"].max())))
    tick_cap = int(np.ceil(gd_abs / 2) * 2)

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.1), sharex=True, sharey=True)
    for ax, (group, sub) in zip(axes.flat, groups):
        vals = sub["GoalDiff"].astype(float).to_numpy()
        (osm, osr), (slope, intercept, r) = stats.probplot(vals, dist="norm", fit=True)
        _, p_sw = stats.shapiro(vals)
        p_txt = "p < 0.001" if p_sw < 0.001 else f"p = {p_sw:.3f}"

        ax.axhline(0, color=PALETTE["slate"], linestyle=":", linewidth=0.85, alpha=0.55, zorder=2)
        ax.scatter(
            osm, osr, s=16, alpha=0.52,
            color=PALETTE["navy"], edgecolors="none", zorder=3,
        )
        x_line = np.array([osm.min(), osm.max()])
        ax.plot(
            x_line, slope * x_line + intercept,
            color=PALETTE["crimson"], linewidth=1.9, label="Normal reference", zorder=4,
        )
        ax.text(
            0.04, 0.94, f"$R^2$ = {r ** 2:.4f}\nShapiro {p_txt}",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=8.9, fontweight="bold", color=PALETTE["text"],
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=PALETTE["grid"], alpha=0.95),
        )
        ax.set_title(f"{group}  (n = {len(sub):,})", fontsize=11.0, fontweight="bold", pad=8, color=PALETTE["text"])
        ax.grid(True, linestyle="--", linewidth=0.65, color=PALETTE["grid"], alpha=0.9)
        ax.set_axisbelow(True)

    axes[0, 0].set_xlim(-4.15, 4.15)
    axes[0, 0].set_xticks([-3, -2, -1, 0, 1, 2, 3])
    axes[0, 0].set_ylim(-gd_abs - 1.0, gd_abs + 1.0)
    axes[0, 0].set_yticks(np.arange(-tick_cap, tick_cap + 1, 2))
    axes[0, 0].yaxis.set_major_formatter(signed_tick_formatter(0))
    for ax in axes[1, :]:
        ax.set_xlabel("Theoretical normal quantiles", fontsize=10.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Goal difference (Home \u2212 Away)", fontsize=10.2)
    axes[0, 0].legend(
        loc="lower right", frameon=True,
        facecolor="white", edgecolor=PALETTE["grid"], fontsize=8.8,
    )
    finalize_layout(
        fig,
        "Normal Q-Q Plots of Goal Difference",
        "Discrete integer steps reject normality (Shapiro p < 0.001)  \u00b7  + Home win, 0 Draw, \u2212 Away win",
        f"Normality check  |  n = {len(df):,} matches",
        extra_top=0.06,
    )
    path = FIG / "05_qq_goaldiff.png"
    save_chart(fig, path)
    return path


# --------------------------------------------------------------------------
# 3. Regression
# --------------------------------------------------------------------------
def regression_table(df):
    ref = PERIODS[0]
    period = f"C(Period, Treatment(reference='{ref}'))"
    models = {
        "OLS: GoalDiff ~ Period": smf.ols(f"GoalDiff ~ {period}", df).fit(cov_type="HC3"),
        "Logit: HomeWin ~ Period": smf.logit(f"HomeWin ~ {period}", df).fit(disp=0),
    }
    rows = []
    for name, res in models.items():
        is_logit = name.startswith("Logit")
        ci = res.conf_int(alpha=ALPHA)
        fit_label, fit_value = ("Pseudo_R2", res.prsquared) if is_logit else ("R2", res.rsquared)
        for term in res.params.index:
            if term == "Intercept":
                label = f"Intercept ({ref})"
                meaning = "odds of a home win" if is_logit else "mean goal difference"
            else:
                level = re.search(r"\[T\.(.+)\]", term).group(1)
                label = f"{level} vs {ref}"
                meaning = "odds ratio" if is_logit else "difference in mean goal difference"
            coef, lo, hi = res.params[term], ci.loc[term, 0], ci.loc[term, 1]
            row = dict(Model=name, Term=label, Meaning=meaning, n=int(res.nobs),
                       Coef=coef, SE=res.bse[term], CI_low=lo, CI_high=hi,
                       p_value=res.pvalues[term], Significant="yes" if res.pvalues[term] < ALPHA else "no",
                       Fit_stat=fit_label, Fit_value=fit_value)
            if is_logit:  # also report on the odds scale
                row.update(Exp_coef=np.exp(coef), Exp_CI_low=np.exp(lo), Exp_CI_high=np.exp(hi))
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 4. H4: Poisson goodness-of-fit
# --------------------------------------------------------------------------
def _expected(n, lam, m):
    """Expected counts for goals 0..m-1 and the pooled tail '>= m'."""
    probs = np.append(stats.poisson.pmf(np.arange(m), lam), stats.poisson.sf(m - 1, lam))
    return n * probs


def poisson_gof(x, rng):
    x = np.asarray(x, dtype=int)
    n = len(x)
    lam = x.mean()

    # Pool the upper tail until every expected count is >= 5.
    m = int(x.max())
    while m > 1 and _expected(n, lam, m).min() < MIN_EXPECTED:
        m -= 1
    obs = np.bincount(np.minimum(x, m), minlength=m + 1)
    exp = _expected(n, lam, m)

    chi2 = ((obs - exp) ** 2 / exp).sum()
    dof = len(obs) - 1 - 1                      # one parameter (lambda) estimated
    p = stats.chi2.sf(chi2, dof)
    w = np.sqrt(chi2 / n)                       # Cohen's w (Cramer's w for GOF)

    # Percentile bootstrap CI for w (same bins, lambda re-estimated each time).
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        b = rng.choice(x, size=n, replace=True)
        ob = np.bincount(np.minimum(b, m), minlength=m + 1)
        eb = _expected(n, b.mean(), m)
        boot[i] = np.sqrt(((ob - eb) ** 2 / eb).sum() / n)
    w_lo, w_hi = np.percentile(boot, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])

    se = x.std(ddof=1) / np.sqrt(n)
    lam_lo, lam_hi = stats.t.interval(CONF, n - 1, loc=lam, scale=se)

    labels = [str(k) for k in range(m)] + [f">={m}"]
    bins = pd.DataFrame(dict(Goals=labels, Observed=obs, Expected=exp,
                             Std_residual=(obs - exp) / np.sqrt(exp)))
    summary = dict(n=n, Lambda_hat=lam, Lambda_CI_low=lam_lo, Lambda_CI_high=lam_hi,
                   Variance=x.var(ddof=1), Dispersion_var_over_mean=x.var(ddof=1) / lam,
                   Bins=len(obs), Chi2=chi2, df=dof, p_value=p,
                   Cramers_w=w, w_CI_low=w_lo, w_CI_high=w_hi,
                   Decision="Reject H0 (not Poisson)" if p < ALPHA else "Fail to reject H0")
    return summary, bins


def h4_tables(df):
    rng = np.random.default_rng(SEED)
    summaries, bin_tables = [], []
    for var in POISSON_VARS:
        for group, sub in subsets(df):
            summary, bins = poisson_gof(sub[var], rng)
            summaries.append(dict(Variable=var, Group=group, **summary))
            bins.insert(0, "Group", group)
            bins.insert(0, "Variable", var)
            bin_tables.append(bins)
    return pd.DataFrame(summaries), pd.concat(bin_tables, ignore_index=True)


# --------------------------------------------------------------------------
def save(table, name):
    path = TAB / name
    table.round(4).to_csv(path, index=False)
    print(f"saved {path.relative_to(TAB.parents[1])}")


def main():
    df = load()
    print(f"Loaded {len(df)} matches\n")

    ci = ci_table(df)
    save(ci, "ci_by_period.csv")
    show = ci[ci["Metric"].isin(["GoalDiff", "TotalGoals", "HomeWin"])]
    print(show[["Metric", "Group", "n", "Estimate", "CI_low", "CI_high"]].round(3).to_string(index=False), "\n")

    norm = normality_table(df)
    save(norm, "normality_outliers.csv")
    print(norm[norm["Variable"] == "GoalDiff"][
        ["Group", "Skewness", "Excess_kurtosis", "Shapiro_p", "Outliers", "Outlier_pct"]
    ].round(3).to_string(index=False), "\n")
    print("Saved", qq_plot(df).relative_to(FIG.parents[1]), "\n")

    reg = regression_table(df)
    save(reg, "regression_results.csv")
    print(reg[["Model", "Term", "Coef", "CI_low", "CI_high", "p_value"]].round(4).to_string(index=False), "\n")

    h4, h4_bins = h4_tables(df)
    save(h4, "h4_poisson.csv")
    save(h4_bins, "h4_poisson_bins.csv")
    print(h4[["Variable", "Group", "Lambda_hat", "Chi2", "df", "p_value", "Cramers_w", "Decision"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
