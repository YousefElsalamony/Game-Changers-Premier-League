from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
OUT_FILE = INTERIM_DIR / "matches_combined.csv"

KEEP_COLS = [
    "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
    "HTHG", "HTAG", "HTR", "Referee", "HS", "AS", "HST", "AST",
    "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR",
]


def season_from_filename(path: Path) -> str:
    """Convert E0_1516.csv -> '2015/16'."""
    code = path.stem.replace("E0_", "")
    return f"20{code[:2]}/{code[2:]}"


def assign_period(dt: pd.Timestamp) -> str:
    """Assign COVID period based on verified match dates in docs/plan.md."""
    if dt <= pd.Timestamp("2020-03-12"):
        return "Pre-COVID"
    if dt <= pd.Timestamp("2021-05-23"):
        return "Closed Doors"
    return "Post-COVID"


def main() -> None:
    files = sorted(RAW_DIR.glob("E0_*.csv"))
    if not files:
        raise FileNotFoundError(f"No raw E0_*.csv files found in {RAW_DIR}")

    frames = []
    for path in files:
        df = pd.read_csv(path, encoding="utf-8-sig").dropna(how="all")
        df = df[KEEP_COLS].copy()
        df.insert(0, "Season", season_from_filename(path))
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

   
    combined["Date"] = pd.to_datetime(combined["Date"], dayfirst=True, format="mixed")
    combined["Period"] = combined["Date"].apply(assign_period)

    
    combined = combined.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
    combined["Date"] = combined["Date"].dt.strftime("%Y-%m-%d")

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT_FILE, index=False)

    print(f"Merged {len(files)} season files -> {OUT_FILE.relative_to(ROOT)}")
    print(f"Shape: {combined.shape}")
    print("Period counts:\n", combined["Period"].value_counts().to_string())


if __name__ == "__main__":
    main()