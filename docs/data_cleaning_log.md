# Data Cleaning & Validation Log (Task 2)

**Owner:** Mahmoud Radwan  
**Input:** `data/raw/E0_1516.csv` – `data/raw/E0_2526.csv` (11 seasons, unmodified)  
**Outputs:** `data/interim/matches_combined.csv`, `data/processed/matches_clean.csv`

## 1. Summary Checks
- **Total matches:** 4,180 (11 seasons × 380 matches each)
- **Total columns:** 37 (22 core match columns + `Season`, `Period`, and 13 derived features)
- **Unique clubs:** 34
- **Date range:** `2015-08-08` to `2026-05-24`
- **Missing values:** 0
- **Duplicate fixtures:** 0
- **Result consistency (`FTR` vs `FTHG`/`FTAG`):** Passed (100% match)

## 2. Period Breakdown
- **Pre-COVID** (`<= 2020-03-12`): 1,808 matches
- **Closed Doors** (`2020-06-17` to `2021-05-23`): 472 matches
- **Post-COVID** (`>= 2021-08-13`): 1,900 matches

## 3. Flagged Anomalies (Preserved, Not Silently Edited)
### Impossible Shot Counts (`ShotsFlag == 1`)
- `2021-08-15` **Newcastle 2-4 West Ham** (`HS=17, HST=3, AS=8, AST=9`) — flagged via `ShotsFlag = 1` and excluded from shot-based correlations using `common.shots_ok()`.

### Suspicious Referee Typos in Raw Data
Documented per `docs/references.md` (raw values kept intact; referee is not used in H1–H4):
- `2017-05-21` Leicester v Bournemouth — raw value: `l Mason`
- `2021-05-16` Everton v Sheffield United — raw value: `A Moss`
- `2025-02-14` Brighton v Chelsea — raw value: `K Kavanagh`
- `2025-04-14` Bournemouth v Fulham — raw value: `O Oliver`
