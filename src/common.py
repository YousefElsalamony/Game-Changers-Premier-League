"""Shared project paths, constants, and data loaders."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "matches_clean.csv"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
PERIODS = ["Pre-COVID", "Closed Doors", "Post-COVID"]
ALPHA = 0.05

# Verified rule-change dates (sources in docs/references.md)
VAR_FIRST_SEASON = "2019/20"
FIVE_SUBS_WINDOWS = [
    ("2020-06-17", "2020-07-26"),  # 2019/20 restart
    ("2022-08-05", "2026-05-24"),  # 2022/23 onward
]


def load():
    """Load the cleaned matches table and ensure output directories exist."""
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    return pd.read_csv(DATA, parse_dates=["Date"])


def shots_ok(df):
    """Filter out rows with impossible shot counts (shots on target > shots)."""
    return df[df["ShotsFlag"] == 0]
