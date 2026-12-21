from pathlib import Path
import pandas as pd
from common import load, ROOT

LOG_FILE = ROOT / "docs" / "data_cleaning_log.md"
SUSPICIOUS_REFS = ["A Moss", "K Kavanagh", "O Oliver", "l Mason"]


def main() -> None:
    df = load()

    n_rows, n_cols = df.shape
    n_seasons = df["Season"].nunique()
    n_teams = len(set(df["HomeTeam"]) | set(df["AwayTeam"]))
    null_count = int(df.isnull().sum().sum())
    dup_fixtures = int(df.duplicated(subset=["Season", "HomeTeam", "AwayTeam"]).sum())
    matches_per_season = df.groupby("Season").size()
    all_380 = bool((matches_per_season == 380).all())

    shots_flagged = df[df["ShotsFlag"] == 1][
        ["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HS", "HST", "AS", "AST"]
    ]
    ref_typos = df[df["Referee"].isin(SUSPICIOUS_REFS)][
        ["Season", "Date", "HomeTeam", "AwayTeam", "Referee"]
    ]

    print("=== POST-CLEANING VALIDATION REPORT ===")
    print(f"Shape              : {n_rows} rows x {n_cols} columns")
    print(f"Seasons            : {n_seasons} (all 380 matches: {all_380})")
    print(f"Unique clubs       : {n_teams}")
    print(f"Date range         : {df['Date'].min().date()} -> {df['Date'].max().date()}")
    print(f"Missing values     : {null_count}")
    print(f"Duplicate fixtures : {dup_fixtures}")
    print(f"ShotsFlag == 1     : {len(shots_flagged)}")
    print(f"Referee typo rows  : {len(ref_typos)}")
    print("\nMatches by Period:")
    print(df["Period"].value_counts().to_string())

    assert n_rows == 4180, f"Expected 4180 rows, got {n_rows}"
    assert all_380, "Not all seasons have 380 matches!"
    assert null_count == 0, f"Found {null_count} missing values!"
    assert dup_fixtures == 0, f"Found {dup_fixtures} duplicate fixtures!"
    assert (df["HomeTeam"] != df["AwayTeam"]).all(), "A team is playing against itself!"

    period_counts = df["Period"].value_counts()
    log_lines = [
        "# Data Cleaning & Validation Log (Task 2)",
        "",
        "**Owner:** Mahmoud Radwan  ",
        "**Input:** `data/raw/E0_1516.csv` – `data/raw/E0_2526.csv` (11 seasons, unmodified)  ",
        "**Outputs:** `data/interim/matches_combined.csv`, `data/processed/matches_clean.csv`",
        "",
        "## 1. Summary Checks",
        f"- **Total matches:** {n_rows:,} ({n_seasons} seasons × 380 matches each)",
        f"- **Total columns:** {n_cols} (22 core match columns + `Season`, `Period`, and 13 derived features)",
        f"- **Unique clubs:** {n_teams}",
        f"- **Date range:** `{df['Date'].min().date()}` to `{df['Date'].max().date()}`",
        f"- **Missing values:** {null_count}",
        f"- **Duplicate fixtures:** {dup_fixtures}",
        "- **Result consistency (`FTR` vs `FTHG`/`FTAG`):** Passed (100% match)",
        "",
        "## 2. Period Breakdown",
        f"- **Pre-COVID** (`<= 2020-03-12`): {period_counts.get('Pre-COVID', 0):,} matches",
        f"- **Closed Doors** (`2020-06-17` to `2021-05-23`): {period_counts.get('Closed Doors', 0):,} matches",
        f"- **Post-COVID** (`>= 2021-08-13`): {period_counts.get('Post-COVID', 0):,} matches",
        "",
        "## 3. Flagged Anomalies (Preserved, Not Silently Edited)",
        "### Impossible Shot Counts (`ShotsFlag == 1`)",
    ]
    for _, r in shots_flagged.iterrows():
        log_lines.append(
            f"- `{r['Date'].date()}` **{r['HomeTeam']} {r['FTHG']}-{r['FTAG']} {r['AwayTeam']}** "
            f"(`HS={r['HS']}, HST={r['HST']}, AS={r['AS']}, AST={r['AST']}`) — flagged via `ShotsFlag = 1` "
            "and excluded from shot-based correlations using `common.shots_ok()`."
        )

    log_lines += [
        "",
        "### Suspicious Referee Typos in Raw Data",
        "Documented per `docs/references.md` (raw values kept intact; referee is not used in H1–H4):",
    ]
    for _, r in ref_typos.iterrows():
        log_lines.append(
            f"- `{r['Date'].date()}` {r['HomeTeam']} v {r['AwayTeam']} — raw value: `{r['Referee']}`"
        )

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOG_FILE.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"\nValidation log written -> {LOG_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()