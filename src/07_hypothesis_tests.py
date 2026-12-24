"""Pre-planned hypothesis tests H1, H2 and H3 (Task 7: Abdelrahman Mohamed).

The hypotheses and alpha level are taken from docs/plan.md.

Tests
-----
H1: Paired t-test comparing home and away goals, with a Wilcoxon signed-rank
    test as a robustness check.
H2: Two-proportion z-test comparing home-win rates before COVID and during
    the Closed Doors period. A date-window sensitivity analysis is also run
    to account for the limited-crowd dates documented in docs/references.md.
H3: Chi-square test of independence between match result (H/D/A) and period.

Output
------
results/tables/hypothesis_tests.csv

Run from the repository root:
    python src/07_hypothesis_tests.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from common import ALPHA, PERIODS, TAB, load


# Fixed seed makes bootstrap confidence intervals reproducible.
SEED = 105
N_BOOT = 2_000
CONFIDENCE = 1 - ALPHA
RESULT_ORDER = ["H", "D", "A"]

# Conservative date-window sensitivity analysis based on docs/references.md.
# We exclude these dates from the Closed Doors sample only. This is a date-
# window approximation, not match-by-match stadium-tier/attendance data.
LIMITED_CROWD_WINDOWS = [
    ("2020-12-02", "2020-12-16"),  # December 2020 limited-crowd return window
    ("2021-05-18", "2021-05-23"),  # final two 2020/21 matchweeks
]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def decision(p_value: float) -> str:
    """Return the pre-specified decision at alpha = 0.05."""
    return "Reject H0" if p_value < ALPHA else "Fail to reject H0"


def mean_confidence_interval(values: np.ndarray) -> tuple[float, float]:
    """Two-sided Student-t confidence interval for a sample mean."""
    n = len(values)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    se = sd / np.sqrt(n)
    critical = stats.t.ppf(1 - ALPHA / 2, df=n - 1)
    return mean - critical * se, mean + critical * se


def bootstrap_percentile_ci(
    values: np.ndarray,
    statistic,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> tuple[float, float]:
    """Percentile bootstrap CI for a statistic of one sample."""
    values = np.asarray(values)
    estimates = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=len(values), replace=True)
        estimate = statistic(sample)
        if np.isfinite(estimate):
            estimates.append(float(estimate))

    if len(estimates) < n_boot * 0.9:
        raise RuntimeError("Too many invalid bootstrap samples; CI was not computed.")

    low, high = np.percentile(estimates, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(low), float(high)


def rank_biserial_correlation(differences: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation for Wilcoxon signed ranks.

    Positive values mean home goals tend to be higher; negative values mean
    away goals tend to be higher. Zero differences are omitted, as in the
    Wilcoxon zero_method='wilcox' test below.
    """
    differences = np.asarray(differences, dtype=float)
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0

    ranks = stats.rankdata(np.abs(nonzero), method="average")
    positive_rank_sum = float(ranks[nonzero > 0].sum())
    negative_rank_sum = float(ranks[nonzero < 0].sum())
    total_rank_sum = positive_rank_sum + negative_rank_sum
    if total_rank_sum == 0:
        return 0.0
    return (positive_rank_sum - negative_rank_sum) / total_rank_sum


def newcombe_difference_ci(
    count_1: int,
    n_1: int,
    count_2: int,
    n_2: int,
) -> tuple[float, float]:
    """Newcombe-Wilson CI for p1 - p2 (difference in two proportions)."""
    p1 = count_1 / n_1
    p2 = count_2 / n_2
    low1, high1 = statsmodels_wilson(count_1, n_1)
    low2, high2 = statsmodels_wilson(count_2, n_2)
    difference = p1 - p2

    low = difference - np.sqrt((p1 - low1) ** 2 + (high2 - p2) ** 2)
    high = difference + np.sqrt((high1 - p1) ** 2 + (p2 - low2) ** 2)
    return float(low), float(high)


def statsmodels_wilson(count: int, nobs: int) -> tuple[float, float]:
    """Wilson score interval for a single proportion."""
    from statsmodels.stats.proportion import proportion_confint

    low, high = proportion_confint(count, nobs, alpha=ALPHA, method="wilson")
    return float(low), float(high)


def make_result_row(**kwargs) -> dict:
    """Create a row with the same columns for every test."""
    columns = [
        "Hypothesis",
        "Test",
        "Comparison",
        "N",
        "N_Group_1",
        "N_Group_2",
        "Group_1_Estimate",
        "Group_2_Estimate",
        "Statistic",
        "Degrees_of_Freedom",
        "P_value",
        "Alpha",
        "Estimate",
        "Estimate_Metric",
        "Estimate_CI_95_Low",
        "Estimate_CI_95_High",
        "Effect_Size",
        "Effect_Size_Metric",
        "Effect_CI_95_Low",
        "Effect_CI_95_High",
        "Decision",
        "Interpretation",
        "Notes",
    ]
    row = {column: np.nan for column in columns}
    row.update(kwargs)
    return row


# ---------------------------------------------------------------------------
# H1: Paired t-test + Wilcoxon signed-rank check
# ---------------------------------------------------------------------------
def run_h1(df: pd.DataFrame, rng: np.random.Generator) -> list[dict]:
    """Test whether mean home goals differ from mean away goals."""
    home_goals = df["FTHG"].astype(float).to_numpy()
    away_goals = df["FTAG"].astype(float).to_numpy()
    differences = home_goals - away_goals

    if len(differences) < 2:
        raise ValueError("H1 requires at least two complete matches.")

    # Paired t-test: each home score is paired with the away score in the same match.
    t_stat, p_value = stats.ttest_rel(home_goals, away_goals, alternative="two-sided")
    mean_diff = float(np.mean(differences))
    mean_ci_low, mean_ci_high = mean_confidence_interval(differences)

    sd_diff = float(np.std(differences, ddof=1))
    cohen_dz = mean_diff / sd_diff if sd_diff > 0 else np.nan

    def dz_stat(sample: np.ndarray) -> float:
        sample_sd = np.std(sample, ddof=1)
        if sample_sd == 0:
            return np.nan
        return float(np.mean(sample) / sample_sd)

    dz_ci_low, dz_ci_high = bootstrap_percentile_ci(differences, dz_stat, rng)

    if p_value < ALPHA:
        direction = "higher" if mean_diff > 0 else "lower"
        interpretation = (
            f"Home teams scored significantly {direction} numbers of goals than away teams "
            "on average."
        )
    else:
        interpretation = "There is not enough evidence of a difference in mean home and away goals."

    t_row = make_result_row(
        Hypothesis="H1",
        Test="Paired t-test",
        Comparison="Home goals (FTHG) minus away goals (FTAG), same matches",
        N=len(differences),
        Group_1_Estimate=float(np.mean(home_goals)),
        Group_2_Estimate=float(np.mean(away_goals)),
        Statistic=float(t_stat),
        Degrees_of_Freedom=len(differences) - 1,
        P_value=float(p_value),
        Alpha=ALPHA,
        Estimate=mean_diff,
        Estimate_Metric="Mean difference in goals (home - away)",
        Estimate_CI_95_Low=mean_ci_low,
        Estimate_CI_95_High=mean_ci_high,
        Effect_Size=float(cohen_dz),
        Effect_Size_Metric="Cohen's dz (paired standardized mean difference)",
        Effect_CI_95_Low=dz_ci_low,
        Effect_CI_95_High=dz_ci_high,
        Decision=decision(float(p_value)),
        Interpretation=interpretation,
        Notes="Two-sided test; alpha was specified in docs/plan.md before analysis.",
    )

    # Wilcoxon signed-rank is the planned non-parametric robustness check.
    wilcoxon_stat, wilcoxon_p = stats.wilcoxon(
        differences,
        zero_method="wilcox",
        alternative="two-sided",
        method="auto",
    )
    rank_biserial = rank_biserial_correlation(differences)
    rbc_ci_low, rbc_ci_high = bootstrap_percentile_ci(
        differences, rank_biserial_correlation, rng
    )

    if wilcoxon_p < ALPHA:
        direction = "higher" if rank_biserial > 0 else "lower"
        wilcoxon_interpretation = (
            f"The Wilcoxon check also finds a statistically significant difference; "
            f"the paired rank effect points toward {direction} home-goal values."
        )
    else:
        wilcoxon_interpretation = "The Wilcoxon robustness check does not find a significant difference."

    wilcoxon_row = make_result_row(
        Hypothesis="H1 (robustness check)",
        Test="Wilcoxon signed-rank test",
        Comparison="Home goals (FTHG) versus away goals (FTAG), paired by match",
        N=len(differences),
        Group_1_Estimate=float(np.mean(home_goals)),
        Group_2_Estimate=float(np.mean(away_goals)),
        Statistic=float(wilcoxon_stat),
        P_value=float(wilcoxon_p),
        Alpha=ALPHA,
        Effect_Size=float(rank_biserial),
        Effect_Size_Metric="Matched-pairs rank-biserial correlation",
        Effect_CI_95_Low=rbc_ci_low,
        Effect_CI_95_High=rbc_ci_high,
        Decision=decision(float(wilcoxon_p)),
        Interpretation=wilcoxon_interpretation,
        Notes="Robustness check for H1; zero paired differences are omitted by the Wilcoxon test.",
    )

    return [t_row, wilcoxon_row]


# ---------------------------------------------------------------------------
# H2: Two-proportion z-test + limited-crowd sensitivity analysis
# ---------------------------------------------------------------------------
def run_two_proportion_test(
    pre_covid: pd.DataFrame,
    closed_doors: pd.DataFrame,
    label: str,
    notes: str,
) -> dict:
    """Compare home-win proportions; effect is Closed Doors minus Pre-COVID."""
    n_pre = len(pre_covid)
    n_closed = len(closed_doors)
    if n_pre == 0 or n_closed == 0:
        raise ValueError(f"H2 has an empty comparison group: {label}")

    wins_pre = int(pre_covid["HomeWin"].sum())
    wins_closed = int(closed_doors["HomeWin"].sum())
    rate_pre = wins_pre / n_pre
    rate_closed = wins_closed / n_closed

    # Order is Closed Doors first so the z statistic and difference use
    # Closed Doors - Pre-COVID consistently.
    z_stat, p_value = proportions_ztest(
        count=[wins_closed, wins_pre],
        nobs=[n_closed, n_pre],
        alternative="two-sided",
    )
    difference = rate_closed - rate_pre
    ci_low, ci_high = newcombe_difference_ci(
        wins_closed, n_closed, wins_pre, n_pre
    )

    if p_value < ALPHA:
        if difference < 0:
            interpretation = (
                "The home-win proportion was significantly lower during Closed Doors "
                "than before COVID."
            )
        else:
            interpretation = (
                "The home-win proportion was significantly higher during Closed Doors "
                "than before COVID."
            )
    else:
        interpretation = (
            "There is not enough evidence that the home-win proportion differed "
            "between Closed Doors and Pre-COVID."
        )

    return make_result_row(
        Hypothesis="H2" if "sensitivity" not in label.lower() else "H2 (sensitivity)",
        Test="Two-proportion z-test",
        Comparison=label,
        N=n_pre + n_closed,
        N_Group_1=n_closed,
        N_Group_2=n_pre,
        Group_1_Estimate=rate_closed,
        Group_2_Estimate=rate_pre,
        Statistic=float(z_stat),
        P_value=float(p_value),
        Alpha=ALPHA,
        Estimate=float(difference),
        Estimate_Metric="Difference in home-win proportions (Closed Doors - Pre-COVID)",
        Estimate_CI_95_Low=ci_low,
        Estimate_CI_95_High=ci_high,
        Effect_Size=float(difference),
        Effect_Size_Metric="Risk difference in home-win proportions",
        Effect_CI_95_Low=ci_low,
        Effect_CI_95_High=ci_high,
        Decision=decision(float(p_value)),
        Interpretation=interpretation,
        Notes=notes,
    )


def run_h2(df: pd.DataFrame) -> list[dict]:
    """Run the planned H2 comparison and a limited-crowd sensitivity check."""
    pre_covid = df[df["Period"] == "Pre-COVID"].copy()
    closed_doors = df[df["Period"] == "Closed Doors"].copy()

    primary = run_two_proportion_test(
        pre_covid,
        closed_doors,
        label="Pre-COVID vs Closed Doors (all matches assigned to these periods)",
        notes=(
            "Primary, pre-planned H2 comparison. The Closed Doors period includes some "
            "matches with limited attendance; see docs/references.md."
        ),
    )

    # Exclude the known limited-crowd date windows from the Closed Doors sample.
    dates = pd.to_datetime(closed_doors["Date"])
    excluded = pd.Series(False, index=closed_doors.index)
    window_labels = []
    for start, end in LIMITED_CROWD_WINDOWS:
        start_date = pd.Timestamp(start)
        end_date = pd.Timestamp(end)
        excluded |= dates.between(start_date, end_date, inclusive="both")
        window_labels.append(f"{start} to {end}")

    closed_strict = closed_doors.loc[~excluded].copy()
    sensitivity = run_two_proportion_test(
        pre_covid,
        closed_strict,
        label="Sensitivity: Pre-COVID vs Closed Doors excluding limited-crowd date windows",
        notes=(
            "Sensitivity analysis only. Excluded Closed Doors matches dated "
            + "; ".join(window_labels)
            + ". This is a conservative date-window exclusion based on docs/references.md, "
            "not match-by-match attendance or stadium-tier verification."
        ),
    )
    return [primary, sensitivity]


# ---------------------------------------------------------------------------
# H3: Chi-square test of independence
# ---------------------------------------------------------------------------
def cramers_v(table: np.ndarray) -> float:
    """Calculate Cramer's V from a contingency table."""
    table = np.asarray(table, dtype=float)
    total = table.sum()
    if total == 0:
        return np.nan

    row_totals = table.sum(axis=1, keepdims=True)
    column_totals = table.sum(axis=0, keepdims=True)
    expected = row_totals @ column_totals / total
    valid = expected > 0
    chi2 = float(np.sum(((table - expected) ** 2)[valid] / expected[valid]))
    denominator = total * min(table.shape[0] - 1, table.shape[1] - 1)
    return float(np.sqrt(chi2 / denominator)) if denominator > 0 else np.nan


def bootstrap_cramers_v_ci(
    table: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Stratified multinomial bootstrap CI for Cramer's V.

    The observed number of matches in each Period is held fixed; within each
    period, H/D/A outcomes are resampled from that period's observed outcome
    proportions.
    """
    probabilities = []
    sample_sizes = []
    for period in PERIODS:
        counts = table.loc[period, RESULT_ORDER].to_numpy(dtype=int)
        n_period = int(counts.sum())
        if n_period == 0:
            raise ValueError(f"No matches found for period: {period}")
        probabilities.append(counts / n_period)
        sample_sizes.append(n_period)

    estimates = np.empty(N_BOOT, dtype=float)
    for i in range(N_BOOT):
        sampled_rows = [
            rng.multinomial(n_period, probs)
            for n_period, probs in zip(sample_sizes, probabilities)
        ]
        estimates[i] = cramers_v(np.asarray(sampled_rows))

    low, high = np.percentile(
        estimates, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)]
    )
    return float(low), float(high)


def run_h3(df: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Test whether H/D/A match result is independent of match period."""
    observed = pd.crosstab(df["Period"], df["FTR"])
    observed = observed.reindex(index=PERIODS, columns=RESULT_ORDER, fill_value=0)

    chi2, p_value, dof, expected = stats.chi2_contingency(
        observed.to_numpy(), correction=False
    )
    v = cramers_v(observed.to_numpy())
    v_ci_low, v_ci_high = bootstrap_cramers_v_ci(observed, rng)

    if p_value < ALPHA:
        interpretation = (
            "Match result (home win, draw, away win) is statistically associated "
            "with the period. This is an association, not evidence of causation."
        )
    else:
        interpretation = "There is not enough evidence of an association between match result and period."

    return make_result_row(
        Hypothesis="H3",
        Test="Chi-square test of independence",
        Comparison="Match result (H/D/A) by period (Pre-COVID / Closed Doors / Post-COVID)",
        N=int(observed.to_numpy().sum()),
        Statistic=float(chi2),
        Degrees_of_Freedom=int(dof),
        P_value=float(p_value),
        Alpha=ALPHA,
        Effect_Size=float(v),
        Effect_Size_Metric="Cramer's V",
        Effect_CI_95_Low=v_ci_low,
        Effect_CI_95_High=v_ci_high,
        Decision=decision(float(p_value)),
        Interpretation=interpretation,
        Notes=(
            f"Observed 3x3 table order: periods={PERIODS}; results={RESULT_ORDER}. "
            f"Minimum expected cell count={float(expected.min()):.3f}. "
            "Cramer's V CI uses a stratified multinomial bootstrap."
        ),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Load the cleaned dataset, run all planned tests, and save the results."""
    df = load()
    required_columns = ["Date", "FTHG", "FTAG", "FTR", "Period", "HomeWin"]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise KeyError(f"The cleaned dataset is missing required columns: {missing_columns}")

    df = df.dropna(subset=required_columns).copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="raise")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="raise")
    df["HomeWin"] = pd.to_numeric(df["HomeWin"], errors="raise").astype(int)

    if not set(df["Period"].unique()).issubset(set(PERIODS)):
        unknown = sorted(set(df["Period"].unique()) - set(PERIODS))
        raise ValueError(f"Unexpected Period values in cleaned data: {unknown}")
    if not set(df["FTR"].unique()).issubset(set(RESULT_ORDER)):
        unknown = sorted(set(df["FTR"].unique()) - set(RESULT_ORDER))
        raise ValueError(f"Unexpected FTR values in cleaned data: {unknown}")

    rng = np.random.default_rng(SEED)
    print(f"Loaded {len(df):,} complete matches.")
    print(f"Period counts: {df['Period'].value_counts().reindex(PERIODS).to_dict()}")
    print(f"Significance level: alpha = {ALPHA}")

    results = []
    results.extend(run_h1(df, rng))
    results.extend(run_h2(df))
    results.append(run_h3(df, rng))

    output = pd.DataFrame(results)
    output_path = TAB / "hypothesis_tests.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, float_format="%.10g")

    print("\nHypothesis test summary")
    print("-" * 100)
    display_columns = [
        "Hypothesis",
        "Test",
        "Statistic",
        "P_value",
        "Effect_Size",
        "Decision",
    ]
    print(output[display_columns].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"\nSaved results -> {output_path.relative_to(output_path.parents[2])}")
    print("\nNote: statistical significance does not automatically mean a large practical effect.")


if __name__ == "__main__":
    main()
