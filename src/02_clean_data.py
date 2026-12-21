from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_FILE = ROOT / "data" / "interim" / "matches_combined.csv"
OUT_DIR = ROOT / "data" / "processed"
OUT_FILE = OUT_DIR / "matches_clean.csv"

INT_COLS = [
    "FTHG", "FTAG", "HTHG", "HTAG",
    "HS", "AS", "HST", "AST",
    "HF", "AF", "HC", "AC",
    "HY", "AY", "HR", "AR",
]

STR_COLS = ["Season", "HomeTeam", "AwayTeam", "FTR", "HTR", "Referee", "Period"]


def main() -> None:
    df = pd.read_csv(IN_FILE)

    
    for col in STR_COLS:
        df[col] = df[col].astype(str).str.strip()

    
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dropped_dups = before - len(df)

    
    for col in INT_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)

   
    expected_ftr = np.where(df["FTHG"] > df["FTAG"], "H",
                   np.where(df["FTHG"] < df["FTAG"], "A", "D"))
    assert (df["FTR"] == expected_ftr).all(), "Mismatch found between FTR and FTHG/FTAG!"

    
    df["TotalGoals"] = df["FTHG"] + df["FTAG"]
    df["GoalDiff"] = df["FTHG"] - df["FTAG"]

    df["HomeWin"] = (df["FTR"] == "H").astype(int)
    df["Draw"] = (df["FTR"] == "D").astype(int)
    df["AwayWin"] = (df["FTR"] == "A").astype(int)

    df["HomePoints"] = df["HomeWin"] * 3 + df["Draw"]
    df["AwayPoints"] = df["AwayWin"] * 3 + df["Draw"]

    df["TotalYellow"] = df["HY"] + df["AY"]
    df["TotalRed"] = df["HR"] + df["AR"]
    df["TotalFouls"] = df["HF"] + df["AF"]
    df["TotalCorners"] = df["HC"] + df["AC"]
    df["TotalShots"] = df["HS"] + df["AS"]

    
    df["ShotsFlag"] = ((df["HST"] > df["HS"]) | (df["AST"] > df["AS"])).astype(int)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)

    print(f"Cleaned dataset saved -> {OUT_FILE.relative_to(ROOT)}")
    print(f"Rows: {len(df)} | Columns: {df.shape[1]} | Duplicates dropped: {dropped_dups}")
    print(f"ShotsFlag == 1 rows: {df['ShotsFlag'].sum()}")


if __name__ == "__main__":
    main()