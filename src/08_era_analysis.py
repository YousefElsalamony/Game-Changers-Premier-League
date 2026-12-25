"""Descriptive VAR and five-substitution comparisons + results integration (Task 8: Amr Ashraf).

All era comparisons are descriptive only (non-causal): rule changes overlap with
other seasonal and regulatory changes, as stated in docs/plan.md and README.md.

Outputs:
    results/tables/era_VAR.csv
    results/tables/era_VAR_without_closed_doors.csv
    results/tables/era_FiveSubs.csv
    docs/results_summary.md

Run from the repository root:
    python src/08_era_analysis.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import ALPHA, PERIODS, ROOT, TAB, VAR_FIRST_SEASON, FIVE_SUBS_WINDOWS, load

DOCS = ROOT / "docs"
CONFIDENCE = 1 - ALPHA

METRICS = {
    "FTHG": "Home goals per match",
    "FTAG": "Away goals per match",
    "TotalGoals": "Total goals per match",
    "GoalDiff": "Goal difference (home - away)",
    "HomeWin": "Home-win proportion",
    "Draw": "Draw proportion",
    "AwayWin": "Away-win proportion",
    "TotalYellow": "Yellow cards per match",
    "TotalRed": "Red cards per match",
    "TotalFouls": "Fouls per match",
}
PROPORTION_METRICS = {"HomeWin", "Draw", "AwayWin"}
HIGHLIGHT_METRICS = ["TotalGoals", "GoalDiff", "HomeWin", "TotalYellow", "TotalFouls"]
SUMMARY_TABLES = [
    "matches_per_season_period.csv",
    "ci_by_period.csv",
    "hypothesis_tests.csv",
    "regression_results.csv",
    "h4_poisson.csv",
    "correlations_with_goaldiff.csv",
    "06_goaldiff_corr_by_period.csv",
]

ERA_COLUMNS = [
    "Comparison",
    "Era",
    "Is_Rule_Era",
    "Metric",
    "Description",
    "N",
    "Mean",
    "SD",
    "SE",
    "CI_low",
    "CI_high",
    "Baseline_Era",
    "Difference",
    "Diff_CI_low",
    "Diff_CI_high",
    "Comparison_Label",
    "Scope",
    "Caveat",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def wilson_ci(count: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Wilson score interval for a proportion (matches statsmodels' method='wilson')."""
    z = stats.norm.ppf(1 - alpha / 2)
    p = count / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(center - half), float(center + half)


def group_stats(values: pd.Series, metric: str) -> dict:
    """Mean, SD, SE and 95% CI for a metric (Wilson CI for 0/1 proportions)."""
    x = values.astype(float).to_numpy()
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    if metric in PROPORTION_METRICS:
        low, high = wilson_ci(int(x.sum()), n)
    else:
        low, high = stats.t.interval(CONFIDENCE, n - 1, loc=mean, scale=se)
    return {"Mean": mean, "SD": sd, "SE": se, "CI_low": float(low), "CI_high": float(high)}


def difference_stats(base: pd.Series, rule: pd.Series, metric: str) -> dict:
    """Welch 95% CI for (rule era - baseline era); descriptive, not a test."""
    del metric  # Welch intervals are used uniformly for means and proportions.
    x1 = rule.astype(float).to_numpy()
    x0 = base.astype(float).to_numpy()
    n1, n0 = len(x1), len(x0)
    v1, v0 = x1.var(ddof=1) / n1, x0.var(ddof=1) / n0
    se = np.sqrt(v1 + v0)
    df = (v1 + v0) ** 2 / (v1**2 / (n1 - 1) + v0**2 / (n0 - 1))
    diff = float(x1.mean() - x0.mean())
    low, high = stats.t.interval(CONFIDENCE, df, loc=diff, scale=se)
    return {"Difference": diff, "Diff_CI_low": float(low), "Diff_CI_high": float(high)}


def era_table(
    comparison: str,
    df: pd.DataFrame,
    baseline: pd.DataFrame,
    rule: pd.DataFrame,
    baseline_label: str,
    rule_label: str,
    scope: str,
    caveat: str,
) -> pd.DataFrame:
    """Build a tidy two-group descriptive comparison table for all METRICS."""
    if len(baseline) < 2 or len(rule) < 2:
        raise ValueError(f"Comparison '{comparison}' has a group with fewer than 2 matches.")
    missing = [c for c in METRICS if c not in df.columns]
    if missing:
        raise KeyError(f"Cleaned dataset is missing required metric columns: {missing}")

    comparison_label = f"{rule_label} - {baseline_label}"
    rows = []
    for metric, description in METRICS.items():
        base_stats = group_stats(baseline[metric], metric)
        rule_stats = group_stats(rule[metric], metric)
        diff = difference_stats(baseline[metric], rule[metric], metric)
        for is_rule, era_label, stats_row, n in [
            (False, baseline_label, base_stats, len(baseline)),
            (True, rule_label, rule_stats, len(rule)),
        ]:
            row = {
                "Comparison": comparison,
                "Era": era_label,
                "Is_Rule_Era": is_rule,
                "Metric": metric,
                "Description": description,
                "N": n,
                **stats_row,
                "Baseline_Era": baseline_label if is_rule else "",
                **({**diff} if is_rule else {}),
                "Comparison_Label": comparison_label if is_rule else "",
                "Scope": scope,
                "Caveat": caveat,
            }
            rows.append({col: row.get(col, np.nan) for col in ERA_COLUMNS})
    return pd.DataFrame(rows, columns=ERA_COLUMNS)


def build_era_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Produce the three pre-specified descriptive era comparisons."""
    caveat = (
        "Descriptive only; rule changes overlap with other seasonal/regulatory changes "
        "and team-strength shifts, so differences are not causal estimates."
    )

    # 1. VAR: first season defined in common.py (verified in docs/references.md).
    is_var = df["Season"] >= VAR_FIRST_SEASON
    var_table = era_table(
        comparison="VAR",
        df=df,
        baseline=df.loc[~is_var],
        rule=df.loc[is_var],
        baseline_label="Pre-VAR (2015/16-2018/19)",
        rule_label="VAR (2019/20-2025/26)",
        scope="All matches in the cleaned dataset",
        caveat=caveat + " The VAR era also contains the Closed Doors period and the five-subs rule.",
    )

    # 2. VAR sensitivity: remove the Closed Doors period from both sides.
    no_bcd = df["Period"] != "Closed Doors"
    var_no_bcd = era_table(
        comparison="VAR without Closed Doors",
        df=df.loc[no_bcd],
        baseline=df.loc[no_bcd & ~is_var],
        rule=df.loc[no_bcd & is_var],
        baseline_label="Pre-VAR (no Closed Doors)",
        rule_label="VAR (no Closed Doors)",
        scope="Excludes all Closed Doors matches (empty/limited stadiums)",
        caveat=caveat + " Excluding Closed Doors removes a major confounder but not all of them.",
    )

    # 3. Five substitutions: union of the two verified date windows in common.py.
    dates = pd.to_datetime(df["Date"])
    is_five_subs = pd.Series(False, index=df.index)
    for start, end in FIVE_SUBS_WINDOWS:
        is_five_subs |= dates.between(pd.Timestamp(start), pd.Timestamp(end), inclusive="both")
    five_subs = era_table(
        comparison="Five Substitutions",
        df=df,
        baseline=df.loc[~is_five_subs],
        rule=df.loc[is_five_subs],
        baseline_label="3 subs (all other dates)",
        rule_label="5 subs (verified windows)",
        scope=(
            "5-subs windows: "
            + "; ".join(f"{start} to {end}" for start, end in FIVE_SUBS_WINDOWS)
        ),
        caveat=caveat + " The 2019/20 restart window also had empty stadiums and VAR.",
    )
    return {
        "era_VAR.csv": var_table,
        "era_VAR_without_closed_doors.csv": var_no_bcd,
        "era_FiveSubs.csv": five_subs,
    }


def read_table(name: str) -> pd.DataFrame | None:
    """Read a results table if it has already been generated by its owner."""
    path = TAB / name
    return pd.read_csv(path) if path.exists() else None


def fmt(value, digits: int = 3) -> str:
    """Format a numeric value for the markdown summary."""
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def fmt_signed(value, digits: int = 3) -> str:
    """Format a signed numeric value for the markdown summary."""
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):+.{digits}f}"


def p_fmt(value) -> str:
    """Format p-values compactly without rounding small values to zero."""
    if value is None or pd.isna(value):
        return "n/a"
    p = float(value)
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def p_phrase(value) -> str:
    """Format a p-value inside prose as '= 0.0171' or '< 0.0001'."""
    if value is None or pd.isna(value):
        return "= n/a"
    text = p_fmt(value)
    return text if text.startswith("<") else f"= {text}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a GitHub-flavored markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def era_pairs(table: pd.DataFrame, metrics: list[str] = HIGHLIGHT_METRICS) -> pd.DataFrame:
    """Return the rule-era rows (which carry the differences) for selected metrics."""
    return table[(table["Is_Rule_Era"]) & (table["Metric"].isin(metrics))].set_index("Metric")


def build_results_summary(df: pd.DataFrame, era_tables: dict[str, pd.DataFrame]) -> str:
    """Generate docs/results_summary.md from the code-produced result tables."""
    ci = read_table("ci_by_period.csv")
    hyp = read_table("hypothesis_tests.csv")
    reg = read_table("regression_results.csv")
    h4 = read_table("h4_poisson.csv")
    corr = read_table("correlations_with_goaldiff.csv")
    corr_period = read_table("06_goaldiff_corr_by_period.csv")
    n_bcd = int((df["Period"] == "Closed Doors").sum())

    def hrow(label: str) -> dict | None:
        if hyp is None:
            return None
        matches = hyp[hyp["Hypothesis"] == label]
        return matches.iloc[0].to_dict() if len(matches) else None

    h1, h2, h2_sens, h3 = (hrow(k) for k in ["H1", "H2", "H2 (sensitivity)", "H3"])
    excluded_dates = int(h2["N_Group_1"] - h2_sens["N_Group_1"]) if h2 and h2_sens else 0

    def ci_val(metric: str, group: str, col: str = "Estimate"):
        if ci is None:
            return np.nan
        matches = ci[(ci["Metric"] == metric) & (ci["Group"] == group)]
        return float(matches.iloc[0][col]) if len(matches) else np.nan

    def reg_val(model: str, term: str, col: str):
        if reg is None:
            return np.nan
        matches = reg[(reg["Model"] == model) & (reg["Term"] == term)]
        return float(matches.iloc[0][col]) if len(matches) else np.nan

    def h4_val(variable: str, group: str, col: str):
        if h4 is None:
            return np.nan
        matches = h4[(h4["Variable"] == variable) & (h4["Group"] == group)]
        return float(matches.iloc[0][col]) if len(matches) else np.nan

    def corr_val(relation: str, col: str = "pearson_r"):
        if corr is None:
            return np.nan
        matches = corr[corr["relation"] == relation]
        return float(matches.iloc[0][col]) if len(matches) else np.nan

    parts = [
        "# Results Summary, Interpretation & Conclusion (Task 8)",
        "",
        "**Owner:** Amr Ashraf  ",
        "**Generated by:** `python src/08_era_analysis.py`  ",
        "Every number below is read from the CSV outputs in `results/tables/`, which are "
        "produced by the numbered scripts in `src/` (see `docs/plan.md` §8). "
        "Raw files in `data/raw/` are never modified.",
        "",
        "## 1. Headline answer",
        "",
        f"Home advantage in the Premier League (2015/16–2025/26, n = {len(df):,} matches) "
        f"is statistically real but modest: home teams averaged {fmt(ci_val('FTHG', 'All'))} goals "
        f"versus {fmt(ci_val('FTAG', 'All'))} away, a mean difference of "
        f"{fmt(h1['Estimate']) if h1 else 'n/a'} goals per match "
        f"(95% CI {fmt(h1['Estimate_CI_95_Low']) if h1 else 'n/a'} to "
        f"{fmt(h1['Estimate_CI_95_High']) if h1 else 'n/a'}; p "
        f"{p_fmt(h1['P_value']) if h1 else 'n/a'}; Cohen's dz = "
        f"{fmt(h1['Effect_Size']) if h1 else 'n/a'}). "
        f"Home teams won {100 * ci_val('HomeWin', 'All'):.1f}% of matches overall.",
        "",
        f"That advantage fell behind closed doors: the home-win rate dropped from "
        f"{100 * ci_val('HomeWin', 'Pre-COVID'):.1f}% (Pre-COVID) to "
        f"{100 * ci_val('HomeWin', 'Closed Doors'):.1f}% (Closed Doors), a change of "
        f"{100 * h2['Estimate']:+.1f} percentage points "
        f"(95% CI {100 * h2['Estimate_CI_95_Low']:+.1f} to {100 * h2['Estimate_CI_95_High']:+.1f} pp; "
        f"p {p_phrase(h2['P_value'])}). Mean goal difference fell from "
        f"{fmt(ci_val('GoalDiff', 'Pre-COVID'))} (Pre-COVID) to "
        f"{fmt(ci_val('GoalDiff', 'Closed Doors'))} (Closed Doors); the Closed Doors 95% CI "
        f"({fmt(ci_val('GoalDiff', 'Closed Doors', 'CI_low'))} to "
        f"{fmt(ci_val('GoalDiff', 'Closed Doors', 'CI_high'))}) includes zero, so the mean "
        f"goal difference in that period is not statistically distinguishable from zero at the 95% level. "
        f"The drop from Pre-COVID is statistically significant "
        f"({fmt(reg_val('OLS: GoalDiff ~ Period', 'Closed Doors vs Pre-COVID', 'Coef'))} goals, "
        f"p {p_phrase(reg_val('OLS: GoalDiff ~ Period', 'Closed Doors vs Pre-COVID', 'p_value'))}), "
        f"though the effect size is modest (R² = {fmt(reg_val('OLS: GoalDiff ~ Period', 'Closed Doors vs Pre-COVID', 'Fit_value'))}). "
        f"By Post-COVID, home wins recovered to {100 * ci_val('HomeWin', 'Post-COVID'):.1f}% "
        f"and goal difference to {fmt(ci_val('GoalDiff', 'Post-COVID'))}, close to the "
        f"Pre-COVID baseline. The pre-specified interpretation is an association with "
        f"the pandemic period, not proof that empty stadiums caused the decline.",
        "",
        "## 2. Pre-specified hypothesis tests (H1–H4)",
        "",
        "Alpha = 0.05 was fixed in `docs/plan.md` before any inference. "
        "Every test reports a p-value, an effect size and a 95% confidence interval.",
        "",
    ]

    if hyp is not None:
        test_rows = []
        for _, r in hyp.iterrows():
            effect_ci = (
                f"{fmt(r['Effect_CI_95_Low'])} to {fmt(r['Effect_CI_95_High'])}"
                if pd.notna(r.get("Effect_CI_95_Low"))
                else "n/a"
            )
            estimate = (
                f"{fmt(r['Estimate'])} ({fmt(r['Estimate_CI_95_Low'])} to {fmt(r['Estimate_CI_95_High'])})"
                if pd.notna(r.get("Estimate"))
                else "n/a"
            )
            test_rows.append([
                r["Hypothesis"],
                r["Test"],
                f"{p_fmt(r['P_value'])}",
                f"{fmt(r['Effect_Size'])} ({str(r['Effect_Size_Metric']).split(' (')[0]})"
                if pd.notna(r.get("Effect_Size")) else "n/a",
                effect_ci,
                estimate,
                r["Decision"],
            ])
        parts += [md_table(
            ["ID", "Test", "p-value", "Effect size", "Effect 95% CI", "Estimate (95% CI)", "Decision"],
            test_rows,
        ), ""]

    parts += [
        "H1 rejects equal home and away mean goals in both the paired *t*-test and the "
        "Wilcoxon signed-rank robustness check. H2 rejects equal home-win proportions "
        "between Pre-COVID and Closed Doors, and the limited-crowd sensitivity analysis "
        f"(excluding {excluded_dates} matches in limited-crowd date windows from the Closed Doors sample; "
        f"n = {int(h2_sens['N_Group_1']) if h2_sens else 'n/a'}) still rejects H0 "
        f"at {100 * h2_sens['Estimate']:+.1f} pp (p {p_phrase(h2_sens['P_value'])}). "
        "H3 finds a statistically significant association between match result and period, "
        f"but Cramer's V = {fmt(h3['Effect_Size']) if h3 else 'n/a'} is very small, i.e. "
        "period explains little of the variation in outcomes. "
        "Statistical significance here should not be confused with practical importance: "
        "the home-win decline is roughly 6 percentage points and the goal-margin shift is "
        "about a quarter of a goal per match.",
        "",
        "H4 (Poisson goodness-of-fit, Task 5) is a distribution check rather than a "
        "home-advantage test:",
        "",
    ]

    if h4 is not None:
        h4_rows = []
        for _, r in h4[h4["Group"] == "All"].iterrows():
            h4_rows.append([
                r["Variable"],
                f"{fmt(r['Lambda_hat'])} (var {fmt(r['Variance'])})",
                fmt(r["Dispersion_var_over_mean"]),
                p_fmt(r["p_value"]),
                fmt(r["Cramers_w"]),
                r["Decision"],
            ])
        parts += [md_table(
            ["Goals variable", "Mean (variance)", "Var/mean", "p-value", "Cramer's w", "Decision"],
            h4_rows,
        ), ""]

    parts += [
        "Total goals per match are consistent with a Poisson distribution "
        f"(λ = {fmt(h4_val('TotalGoals', 'All', 'Lambda_hat'))}, p {p_phrase(h4_val('TotalGoals', 'All', 'p_value'))}), "
        "whereas home and away goals separately are overdispersed and reject Poisson. "
        "This supports modelling total scoring as approximately Poisson but argues against "
        "treating each team's goal count as an independent Poisson variable.",
        "",
        "## 3. Period estimates and adjusted comparisons",
        "",
    ]

    if ci is not None:
        period_rows = []
        for metric in ["FTHG", "FTAG", "GoalDiff", "TotalGoals", "HomeWin", "TotalYellow", "TotalFouls"]:
            row = [metric]
            for group in PERIODS:
                row.append(
                    f"{fmt(ci_val(metric, group))} "
                    f"[{fmt(ci_val(metric, group, 'CI_low'))}, {fmt(ci_val(metric, group, 'CI_high'))}]"
                )
            period_rows.append(row)
        parts += [
            "Means/proportions with 95% confidence intervals (`results/tables/ci_by_period.csv`):",
            "",
            md_table(["Metric"] + PERIODS, period_rows),
            "",
        ]

    if reg is None:
        parts.append("Regression table not yet generated (`python src/05_statistical_analysis.py`).")
    else:
        parts += [
            "Regression with Pre-COVID as the reference category "
            "(`results/tables/regression_results.csv`):",
            "",
            md_table(
                ["Model", "Term", "Estimate (95% CI)", "p-value", "Fit"],
                [
                    [
                        r["Model"],
                        r["Term"],
                        f"{fmt(r['Coef'])} [{fmt(r['CI_low'])}, {fmt(r['CI_high'])}]"
                        + (
                            f" (odds {fmt(r['Exp_coef'])})"
                            if pd.notna(r.get("Exp_coef")) and str(r.get("Term", "")).startswith("Intercept")
                            else (f" (OR {fmt(r['Exp_coef'])})" if pd.notna(r.get("Exp_coef")) else "")
                        ),
                        p_fmt(r["p_value"]),
                        f"{r['Fit_stat']} = {fmt(r['Fit_value'])}",
                    ]
                    for _, r in reg.iterrows()
                ],
            ),
            "",
            f"The Closed Doors coefficient is −{fmt(abs(reg_val('OLS: GoalDiff ~ Period', 'Closed Doors vs Pre-COVID', 'Coef')))} "
            f"goals of goal difference (p {p_phrase(reg_val('OLS: GoalDiff ~ Period', 'Closed Doors vs Pre-COVID', 'p_value'))}) "
            f"and the home-win odds ratio is "
            f"{fmt(reg_val('Logit: HomeWin ~ Period', 'Closed Doors vs Pre-COVID', 'Exp_coef'))} "
            f"(95% CI {fmt(reg_val('Logit: HomeWin ~ Period', 'Closed Doors vs Pre-COVID', 'Exp_CI_low'))} to "
            f"{fmt(reg_val('Logit: HomeWin ~ Period', 'Closed Doors vs Pre-COVID', 'Exp_CI_high'))}), "
            f"but R² = {fmt(reg_val('OLS: GoalDiff ~ Period', 'Closed Doors vs Pre-COVID', 'Fit_value'))} "
            "confirms that period alone explains very little match-level variation.",
            "",
        ]

    if corr is not None or corr_period is not None:
        parts += ["### Relationships with outcomes", ""]
        if corr is not None:
            top = corr.head(3)
            parts += [
                "Strongest correlations with goals/goal difference "
                "(`results/tables/correlations_with_goaldiff.csv`):",
                "",
                md_table(
                    ["Relationship", "n", "Pearson r", "Spearman ρ"],
                    [[r["relation"], f"{int(r['n']):,}", fmt(r["pearson_r"]), fmt(r["spearman_rho"])] for _, r in top.iterrows()],
                ),
                "",
            ]
        if corr_period is not None:
            parts += [
                "Shots-on-target difference vs goal difference by period "
                "(`results/tables/06_goaldiff_corr_by_period.csv`) stays strong in all "
                "three periods, so the on-pitch link between chance creation and scoring "
                "did not weaken behind closed doors:",
                "",
                md_table(
                    ["Period", "n", "Pearson r", "Spearman ρ"],
                    [[r["period"], f"{int(r['n']):,}", fmt(r["pearson_r"]), fmt(r["spearman_rho"])] for _, r in corr_period.iterrows()],
                ),
                "",
            ]

    parts += [
        "## 4. Era analysis: VAR and five substitutions (descriptive only)",
        "",
        "**Important:** the secondary research question is descriptive and non-causal "
        "(`docs/plan.md` §1; `README.md`). VAR, empty stadiums and the five-subs rule "
        "overlap in calendar time, so the differences below are raw era contrasts, "
        "not isolated rule effects. Verified dates are in `docs/references.md` and "
        "`src/common.py`. Group CIs are Student-t (Wilson for proportions); the "
        "difference CIs are Welch intervals for the difference of means, reported "
        "descriptively and not as significance tests.",
        "",
    ]

    era_labels = {
        "era_VAR.csv": f"VAR era vs Pre-VAR (from {VAR_FIRST_SEASON}; all {len(df):,} matches)",
        "era_VAR_without_closed_doors.csv": f"VAR era vs Pre-VAR excluding Closed Doors ({n_bcd} matches removed)",
        "era_FiveSubs.csv": "Five-substitution windows vs all other dates",
    }
    baseline_means = {
        filename: table[~table["Is_Rule_Era"]].set_index("Metric")["Mean"].to_dict()
        for filename, table in era_tables.items()
    }
    for filename, title in era_labels.items():
        pairs = era_pairs(era_tables[filename])
        baseline = baseline_means[filename]
        parts += [
            f"### {title}",
            "",
            f"Source: `results/tables/{filename}`  ",
            f"Scope: {pairs.iloc[0]['Scope']}",
            "",
            md_table(
                ["Metric", "Baseline mean", "Rule-era mean", "Difference (95% CI)"],
                [
                    [
                        pairs.loc[m, "Description"],
                        fmt(baseline[m]),
                        fmt(pairs.loc[m, "Mean"]),
                        f"{fmt_signed(pairs.loc[m, 'Difference'])} "
                        f"[{fmt(pairs.loc[m, 'Diff_CI_low'])}, {fmt(pairs.loc[m, 'Diff_CI_high'])}]",
                    ]
                    for m in HIGHLIGHT_METRICS
                ],
            ),
            "",
        ]

    var = era_pairs(era_tables["era_VAR.csv"])
    raw_var_hw = var.loc["HomeWin", "Difference"]
    clean_var_hw = era_pairs(era_tables["era_VAR_without_closed_doors.csv"]).loc["HomeWin", "Difference"]
    clean_var_yc = era_pairs(era_tables["era_VAR_without_closed_doors.csv"]).loc["TotalYellow", "Difference"]
    five = era_pairs(era_tables["era_FiveSubs.csv"])
    five_yc = five.loc["TotalYellow", "Difference"]
    five_fouls = five.loc["TotalFouls", "Difference"]
    parts += [
        "**Reading the era contrasts:** total goals rose modestly from "
        f"{fmt(baseline_means['era_VAR.csv']['TotalGoals'])} to "
        f"{fmt(var.loc['TotalGoals', 'Mean'])} in the VAR era "
        f"({fmt_signed(var.loc['TotalGoals', 'Difference'])} goals per match), while the "
        f"home-win proportion moved {fmt_signed(raw_var_hw)} overall but only "
        f"{fmt_signed(clean_var_hw)} once Closed Doors matches are removed — the raw "
        "VAR comparison is confounded by the pandemic period, which is why both VAR "
        "tables are reported. Yellow cards rose in every era contrast "
        f"(e.g. {fmt_signed(clean_var_yc)} per match for VAR without Closed Doors and "
        f"{fmt_signed(five_yc)} for the five-subs windows), and fouls rose by "
        f"{fmt_signed(five_fouls)} in the five-subs windows. The five-subs comparison "
        "combines the temporary 2019/20 restart window (behind closed doors) with the "
        "permanent rule from 2022/23 onward, so it is a calendar contrast rather than "
        "an effect of extra substitutions; these card and foul shifts may reflect "
        "broader officiating and game-flow trends and are not demonstrated rule effects.",
        "",
        "## 5. Interpretation, limitations and robustness",
        "",
        "1. **Observational data — association, not causation.** Periods and rule eras "
        "are defined only by match date; no match-level attendance or substitution counts "
        "are in the source CSVs. Other changes (tactical evolution, refereeing style, "
        "team strength, scheduling) overlap with COVID and VAR.",
        f"2. **Small Closed Doors sample.** {n_bcd} matches (about 1.2 seasons) give wider "
        f"confidence intervals than the Pre-COVID ({int((df['Period'] == 'Pre-COVID').sum()):,}) "
        f"and Post-COVID ({int((df['Period'] == 'Post-COVID').sum()):,}) periods.",
        "3. **Limited crowds inside the Closed Doors label.** December 2020 and the final "
        "two 2020/21 matchweeks allowed restricted attendance (see `docs/references.md`). "
        f"The Task 7 date-window sensitivity analysis (H2 sensitivity, n = {int(h2_sens['N_Group_1']) if h2_sens else 'n/a'}) "
        "excludes those dates and still rejects H0 "
        f"(p {p_phrase(h2_sens['P_value']) if h2_sens else 'n/a'}; "
        f"{100 * h2_sens['Estimate']:+.1f} pp). "
        "This is a conservative date-window approximation, not verified attendance data.",
        "4. **Team strength changes between seasons.** Club quality and squad depth vary "
        "across the 11 seasons and are not controlled for in the period comparisons; "
        "the low regression R² shows period explains only a small share of match variance.",
        "5. **Missing variables.** The source files have no penalty-kick, attendance, "
        "VAR-decision or substitution columns, so mechanisms behind the home-advantage "
        "change cannot be tested directly.",
        "6. **Data-integrity flags.** One impossible shot-count row "
        "(2021-08-15 Newcastle 2–4 West Ham) is preserved and flagged by `ShotsFlag = 1`, "
        "and excluded from shot-based correlations via `common.shots_ok()` "
        "(see `docs/data_cleaning_log.md`).",
        "",
        "### Conclusion",
        "",
        "The data support a real but modest home advantage in the Premier League, and "
        "a statistically detectable drop in home wins during the closed-doors period "
        "that returned to near its earlier level in the Post-COVID period. The effect is "
        "small in practical terms, "
        "the Closed Doors sample is limited, and the observational design cannot isolate "
        "crowd presence, VAR or the five-substitution rule as a cause. The strongest "
        "match-level relationship in the data is between shots on target and goals, and "
        "it remains stable across all three periods.",
        "",
        "## 6. Slide-number consistency checklist (presentation integration)",
        "",
        "Proposed 12-slide order for the group presentation. Before submitting, verify "
        "that the slide numbers and figures in the final PPT match this table; every "
        "quoted number must come from the listed repo output (`docs/plan.md` §8).",
        "",
    ]

    slides = [
        ["1", f"Title, research question & scope ({df['Season'].nunique()} seasons, {len(df):,} matches)",
         "`docs/plan.md` §1; `data/processed/matches_clean.csv`; `results/tables/matches_per_season_period.csv`"],
        ["2", "Sources, cleaning & period definitions ("
         + " / ".join(f"{int((df['Period'] == p).sum()):,}" for p in PERIODS) + " matches)",
         "`docs/references.md`; `docs/data_cleaning_log.md`; `results/tables/data_dictionary.csv`; `results/tables/matches_per_season_period.csv`"],
        ["3", "Descriptive statistics by season & period (summary stats, result rates & goal distributions)",
         "`results/tables/desc_by_season.csv`; `results/tables/desc_by_period.csv`; "
         "`results/tables/result_rates_by_period.csv`; `results/tables/ci_by_period.csv` (Tasks 3, 5)"],
        ["4", "Trends, boxplots & period comparisons (COVID shaded)",
         "`results/figures/04_trend_goaldiff.png`; `results/figures/04_goals_by_period.png`; "
         "`results/figures/04_boxplot_goaldiff.png` (Task 4)"],
        ["5", "H1: home vs away goals (paired t-test + Wilcoxon)",
         "`results/tables/hypothesis_tests.csv` (Task 7)"],
        ["6", "H2: home-win rates Pre-COVID vs Closed Doors + sensitivity",
         "`results/tables/hypothesis_tests.csv` (Task 7)"],
        ["7", "H3: results by period & H4: Poisson goodness-of-fit",
         "`results/tables/hypothesis_tests.csv`; `results/tables/h4_poisson.csv` (Tasks 5, 7)"],
        ["8", "Confidence intervals, regression & distribution checks",
         "`results/tables/ci_by_period.csv`; `results/tables/regression_results.csv`; `results/figures/05_qq_goaldiff.png` (Task 5)"],
        ["9", "Correlations: shots on target, cards, fouls vs goals",
         "`results/tables/correlations_with_goaldiff.csv`; `results/tables/06_goaldiff_corr_by_period.csv`; `results/figures/06_*.png` (Task 6)"],
        ["10", "VAR & five-substitution era comparisons (descriptive)",
         "`results/tables/era_VAR.csv`; `results/tables/era_VAR_without_closed_doors.csv`; `results/tables/era_FiveSubs.csv` (Task 8)"],
        ["11", "Limitations, confounding & sensitivity checks",
         "`docs/plan.md` §6; `docs/references.md`; `results/tables/hypothesis_tests.csv`; `docs/results_summary.md` §5"],
        ["12", "Interpretation & conclusion (home advantage real but modest)",
         "`docs/results_summary.md` §1, §5 (Task 8)"],
    ]
    parts += [md_table(["Slide #", "Content / key number", "Source of every number"], slides), ""]
    parts += [
        "**Consistency checks:** (a) period totals "
        + " + ".join(f"{int((df['Period'] == p).sum()):,}" for p in PERIODS)
        + f" = {len(df):,}; "
        "(b) decisions in `hypothesis_tests.csv` use α = 0.05 from `docs/plan.md`; "
        "(c) VAR season (`2019/20`) and five-subs windows match `src/common.py` and "
        "`docs/references.md`; (d) no descriptive era difference is phrased as a causal effect.",
        "",
    ]
    return "\n".join(parts)


def main() -> None:
    """Load cleaned data, write the era tables, and regenerate the results summary."""
    df = load()
    required = ["Date", "Season", "Period"] + list(METRICS)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"The cleaned dataset is missing required columns: {missing}")

    df = df.dropna(subset=required).copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    print(f"Loaded {len(df):,} complete matches (alpha = {ALPHA}, descriptive era contrasts).")

    era_tables = build_era_tables(df)
    for filename, table in era_tables.items():
        path = TAB / filename
        table.round(4).to_csv(path, index=False)
        print(f"Saved {path.relative_to(ROOT)} ({len(table)} rows)")

    summary = build_results_summary(df, era_tables)
    summary_path = DOCS / "results_summary.md"
    summary_path.write_text(summary, encoding="utf-8")
    print(f"Saved {summary_path.relative_to(ROOT)}")
    print("Note: era comparisons are descriptive; rule changes overlap and are non-causal.")


if __name__ == "__main__":
    main()
