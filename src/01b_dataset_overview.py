"""Dataset overview and data dictionary (Task 1: Yousef Elsalamony).

Outputs:
    results/tables/data_dictionary.csv
    results/tables/matches_per_season_period.csv
"""
import pandas as pd
from common import load, TAB

df = load()
print("Rows x columns :", df.shape)
print("Seasons        :", df.Season.nunique())
print("Teams          :", len(set(df.HomeTeam) | set(df.AwayTeam)))
print("Date range     :", df.Date.min().date(), "->", df.Date.max().date())

DICT = {
    "Season": "Season label, e.g. 2015/16 (added by us)",
    "Date": "Match date (parsed to ISO format by us)",
    "HomeTeam": "Home team", "AwayTeam": "Away team",
    "FTHG": "Full-time home goals", "FTAG": "Full-time away goals",
    "FTR": "Full-time result: H = home win, D = draw, A = away win",
    "HTHG": "Half-time home goals", "HTAG": "Half-time away goals", "HTR": "Half-time result",
    "Referee": "Match referee",
    "HS": "Home shots", "AS": "Away shots",
    "HST": "Home shots on target", "AST": "Away shots on target",
    "HF": "Home fouls committed", "AF": "Away fouls committed",
    "HC": "Home corners", "AC": "Away corners",
    "HY": "Home yellow cards", "AY": "Away yellow cards",
    "HR": "Home red cards", "AR": "Away red cards",
    "Period": "Pre-COVID / Closed Doors / Post-COVID (defined by match date, added by us)",
    "TotalGoals": "FTHG + FTAG", "GoalDiff": "FTHG - FTAG (home minus away)",
    "HomeWin": "1 if FTR = H", "Draw": "1 if FTR = D", "AwayWin": "1 if FTR = A",
    "HomePoints": "Points won by home team (3/1/0)", "AwayPoints": "Points won by away team (3/1/0)",
    "TotalYellow": "HY + AY", "TotalRed": "HR + AR", "TotalFouls": "HF + AF",
    "TotalCorners": "HC + AC", "TotalShots": "HS + AS",
    "ShotsFlag": "1 if shots on target > shots (impossible; 1 row, Newcastle v West Ham 2021-08-15)",
}
print("Columns missing from dictionary / unknown:", set(df.columns) ^ set(DICT) or "none")
pd.Series(DICT, name="description").rename_axis("column").to_csv(TAB / "data_dictionary.csv")

tab = pd.crosstab(df.Season, df.Period)
tab["Total"] = tab.sum(axis=1)
print("\nMatches per season and period:")
print(tab.to_string())
tab.to_csv(TAB / "matches_per_season_period.csv")
