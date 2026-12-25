"""Run the full Game Changers analytical pipeline (Tasks 1-8) in order.

Usage:
    python src/run_all.py
    python src/run_all.py --verify
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

PIPELINE = [
    "src/01_merge_data.py",
    "src/02_clean_data.py",
    "src/02b_validate.py",
    "src/01b_dataset_overview.py",
    "src/03_descriptive.py",
    "src/04_visualization.py",
    "src/05_statistical_analysis.py",
    "src/06_correlation.py",
    "src/07_hypothesis_tests.py",
    "src/08_era_analysis.py",
]


def run_pipeline() -> None:
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    timings: list[tuple[str, float]] = []
    total_start = time.perf_counter()

    for idx, script in enumerate(PIPELINE, start=1):
        script_path = ROOT / script
        if not script_path.exists():
            raise FileNotFoundError(f"Missing pipeline script: {script}")

        print(f"\n[{idx}/{len(PIPELINE)}] Running {script} ...", flush=True)
        step_start = time.perf_counter()
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(ROOT),
            env=env,
            check=False,
        )
        elapsed = time.perf_counter() - step_start

        if result.returncode != 0:
            print(f"FAILED: {script} exited with code {result.returncode}", file=sys.stderr)
            sys.exit(result.returncode)

        timings.append((script, elapsed))
        print(f"OK: {script} ({elapsed:.2f}s)", flush=True)

    total_elapsed = time.perf_counter() - total_start
    print("\n=== PIPELINE SUMMARY ===")
    for script, elapsed in timings:
        print(f"  {script:<32} {elapsed:6.2f}s")
    print(f"  {'TOTAL':<32} {total_elapsed:6.2f}s")


def verify_outputs() -> None:
    clean_csv = ROOT / "data" / "processed" / "matches_clean.csv"
    if not clean_csv.exists():
        raise AssertionError("Missing data/processed/matches_clean.csv")

    df = pd.read_csv(clean_csv)
    if df.shape != (4180, 37):
        raise AssertionError(f"Expected matches_clean.csv shape (4180, 37), got {df.shape}")
    if int(df.isna().sum().sum()) != 0:
        raise AssertionError("Unexpected missing values in matches_clean.csv")

    tables = sorted((ROOT / "results" / "tables").glob("*.csv"))
    figures = sorted((ROOT / "results" / "figures").glob("*.png"))
    if len(tables) != 18:
        raise AssertionError(f"Expected 18 CSV tables in results/tables/, found {len(tables)}")
    if len(figures) != 16:
        raise AssertionError(f"Expected 16 PNG figures in results/figures/, found {len(figures)}")

    empty = [p.relative_to(ROOT).as_posix() for p in tables + figures if p.stat().st_size == 0]
    if empty:
        raise AssertionError(f"Empty output file(s): {empty}")

    for doc in ("docs/data_cleaning_log.md", "docs/results_summary.md"):
        doc_path = ROOT / doc
        if not doc_path.exists() or doc_path.stat().st_size == 0:
            raise AssertionError(f"Missing or empty report: {doc}")

    print(
        f"\nVERIFICATION PASSED: {df.shape[0]} rows x {df.shape[1]} cols, "
        f"{len(tables)} CSV tables, {len(figures)} PNG figures, reports intact."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full Game Changers pipeline.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify dataset dimensions and all generated tables, figures, and reports after running.",
    )
    args = parser.parse_args()

    run_pipeline()
    if args.verify:
        verify_outputs()


if __name__ == "__main__":
    main()
