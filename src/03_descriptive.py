
"""
Descriptive statistics by season and period (Task 3: Mohamed Allam).

Outputs:
    results/tables/desc_by_season.csv
    results/tables/desc_by_period.csv
    results/tables/result_rates_by_period.csv
    results/tables/goal_distribution_by_season.csv
    results/tables/goal_distribution_by_period.csv
"""

import pandas as pd
from common import load, shots_ok, TAB, PERIODS


# ==========================================
# 1. LOAD DATA
# ==========================================

df = load()

print("Dataset loaded successfully.")
print("Number of matches:", len(df))


# ==========================================
# 2. SELECT NUMERICAL VARIABLES
# ==========================================

numeric_columns = [
    "FTHG", "FTAG", "TotalGoals", "GoalDiff",
    "HTHG", "HTAG",
    "HS", "AS", "HST", "AST",
    "HF", "AF", "HC", "AC",
    "HY", "AY", "HR", "AR",
    "TotalShots",
    "TotalFouls", "TotalCorners",
    "TotalYellow", "TotalRed",
    "HomePoints", "AwayPoints"
]

# Keep only columns available in the dataset
numeric_columns = [
    col for col in numeric_columns if col in df.columns
]


# ==========================================
# 3. DESCRIPTIVE STATISTICS FUNCTION
# ==========================================

SHOT_COLUMNS = {"HS", "AS", "HST", "AST", "TotalShots"}

def calculate_descriptive_stats(data, group_column):

    results = []

    for group_name, group in data.groupby(group_column, observed=True):
        valid_shots = shots_ok(group)

        for column in numeric_columns:
            source = valid_shots if column in SHOT_COLUMNS else group
            values = source[column].dropna()

            if values.empty:
                continue

            results.append({
                group_column: group_name,
                "Variable": column,
                "Count": values.count(),
                "Mean": values.mean(),
                "Median": values.median(),
                "Standard Deviation": values.std(),
                "Variance": values.var(),
                "Minimum": values.min(),
                "Maximum": values.max()
            })

    return pd.DataFrame(results)


# ==========================================
# 4. DESCRIPTIVE STATISTICS BY SEASON
# ==========================================

desc_by_season = calculate_descriptive_stats(
    df,
    "Season"
)

TAB.mkdir(parents=True, exist_ok=True)
desc_by_season.round(4).to_csv(
    TAB / "desc_by_season.csv",
    index=False
)

print("\nDescriptive statistics by season saved.")


# ==========================================
# 5. DESCRIPTIVE STATISTICS BY PERIOD
# ==========================================

# Preserve the project's predefined period order
df["Period"] = pd.Categorical(
    df["Period"],
    categories=PERIODS,
    ordered=True
)

desc_by_period = calculate_descriptive_stats(
    df,
    "Period"
)

desc_by_period.round(4).to_csv(
    TAB / "desc_by_period.csv",
    index=False
)

print("Descriptive statistics by period saved.")


# ==========================================
# 6. MATCH RESULT RATES BY PERIOD
# ==========================================

result_counts = pd.crosstab(
    df["Period"],
    df["FTR"]
).reindex(
    index=PERIODS,
    columns=["H", "D", "A"],
    fill_value=0
)

result_rates = (
    result_counts
    .div(result_counts.sum(axis=1), axis=0)
    * 100
)

result_rates = result_rates.rename(columns={
    "H": "Home Win (%)",
    "D": "Draw (%)",
    "A": "Away Win (%)"
})

result_rates["Total Matches"] = result_counts.sum(axis=1)

result_rates = result_rates.reset_index()

result_rates.round(4).to_csv(
    TAB / "result_rates_by_period.csv",
    index=False
)

print("Match result rates by period saved.")


# ==========================================
# 7. GOAL DISTRIBUTION BY SEASON
# ==========================================

goal_distribution_season = (
    df.groupby(["Season", "TotalGoals"], observed=True)
    .size()
    .reset_index(name="Frequency")
)

goal_distribution_season["Percentage"] = (
    goal_distribution_season["Frequency"]
    / goal_distribution_season.groupby("Season")["Frequency"].transform("sum")
    * 100
)

goal_distribution_season.round(4).to_csv(
    TAB / "goal_distribution_by_season.csv",
    index=False
)

print("Goal distribution by season saved.")


# ==========================================
# 8. GOAL DISTRIBUTION BY PERIOD
# ==========================================

goal_distribution_period = (
    df.groupby(["Period", "TotalGoals"], observed=True)
    .size()
    .reset_index(name="Frequency")
)

goal_distribution_period["Percentage"] = (
    goal_distribution_period["Frequency"]
    / goal_distribution_period.groupby("Period", observed=True)["Frequency"].transform("sum")
    * 100
)

goal_distribution_period.round(4).to_csv(
    TAB / "goal_distribution_by_period.csv",
    index=False
)

print("Goal distribution by period saved.")


# ==========================================
# 9. COMPLETION MESSAGE
# ==========================================

print("\n" + "=" * 45)
print("TASK 3 COMPLETED SUCCESSFULLY!")
print("=" * 45)

print("\nGenerated files:")

for file in [
    "desc_by_season.csv",
    "desc_by_period.csv",
    "result_rates_by_period.csv",
    "goal_distribution_by_season.csv",
    "goal_distribution_by_period.csv"
]:
    print(TAB / file)
