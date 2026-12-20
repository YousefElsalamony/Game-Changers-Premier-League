# Project Plan: Game Changers
**How Empty Stadiums, VAR and Five Substitutions Changed the Premier League (2015/16 - 2025/26)**

Course: Math 105, Statistics & Probability (Fall 2026). Category: Data Analysis. Tool: Python only.

> This plan is fixed BEFORE running any analysis. Hypotheses, alpha and tests must not be changed after seeing the results.

## 1. Main Research Question
Is home advantage statistically real in the Premier League (2015/16 - 2025/26), and did it decline in matches played behind closed doors during COVID-19?

Secondary (descriptive only): how did VAR and the 5-substitution rule relate to changes in goals, cards and fouls?

## 2. Data
- Source: football-data.co.uk, England Premier League, file E0.csv for each season. https://football-data.co.uk/englandm.php
- 11 seasons x 380 matches = 4,180 matches. Downloaded manually on 20 Dec 2026.
- Columns used: Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, HTHG, HTAG, HTR, Referee, HS, AS, HST, AST, HF, AF, HC, AC, HY, AY, HR, AR.
- Betting-odds columns are dropped (not needed for this question).
## 3. Periods (defined by match date)
| Period | Dates | Note |
|---|---|---|
| Pre-COVID | 2015/16 start -> 12 Mar 2020 | normal crowds |
| Closed Doors | 17 Jun 2020 -> 23 May 2021 | mostly empty stadiums |
| Post-COVID | 2021/22 -> 2025/26 | crowds back |

- All dates must be verified from a cited source before the slides are final.
- Caveat: some 2020/21 matches had limited crowds (Dec 2020 and May 2021). Run a sensitivity analysis excluding those dates.
- VAR era and the 5-substitution era are defined by date. The exact dates must be confirmed from official sources before we state them.

## 4. Hypotheses (alpha = 0.05)
| ID | H0 | Test | Owner |
|---|---|---|---|
| H1 | mean home goals = mean away goals | paired t-test (+ Wilcoxon signed-rank as a check) | Task 7 |
| H2 | home-win proportion Pre-COVID = Closed Doors | two-proportion z-test | Task 7 |
| H3 | result (H/D/A) is independent of Period | chi-square test of independence | Task 7 |
| H4 (optional) | goals per match follow a Poisson distribution | chi-square goodness-of-fit | Task 5 or 7 |

Rules: report p-value + effect size + confidence interval for every test. Statistical significance is not the same as practical importance.

## 5. Task split (all Python, all 8 members analyse AND present)
| # | Member | Task | Main outputs |
|---|---|---|---|
| 1 | Yousef Elsalamony | Research Question + Introduction + Dataset | background, cited sources, dataset description |
| 2 | Mahmoud Radwan | Data Cleaning + Preparation | data/processed/matches_clean.csv |
| 3 | Mohamed Allam | Descriptive Statistics | mean / median / SD / variance by season and period |
| 4 | Hassan Nezar | Data Visualization + Charts | trend lines (COVID shaded), boxplots, bar charts |
| 5 | Abdelwahab Abulnasr | Statistical Analysis | confidence intervals, regression, normality / outliers, H4 |
| 6 | Yousef Mohamed | Correlation & Relationships | Pearson / Spearman, correlation matrix, heatmap, scatter plots |
| 7 | Abdelrahman Mohamed | Hypothesis Testing | H1, H2, H3 (chi-square, t-test, z-test) |
| 8 | Amr Ashraf | Interpretation + Conclusion + Presentation Integration | discussion, limitations, slide-number consistency |
## 6. Limitations to discuss
- Team strength changes between seasons.
- Association, not causation.
- Crowd is not the only factor behind the change in home advantage.
- VAR and substitution rules are defined only by date, so other changes overlap.
- No penalties column in the data.
- Small sample in the Closed Doors period (about 1 season).

## 7. Repo structure
- data/raw : original CSVs (never edited)
- data/interim : merged file
- data/processed : clean file used by everyone
- src : numbered Python scripts
- notebooks : exploration
- results/figures and results/tables : outputs
- docs : plan.md, references.md

## 8. Rules
- Raw data is never edited.
- Each member works in their own script/notebook and commits under their real name.
- Every number on a slide must come from code in this repo.
- Every external fact needs a source in docs/references.md.

## 9. Timeline
| Date | Goal |
|---|---|
| 21 Dec | Merge + clean data, plan confirmed |
| 22-23 Dec | Each member finishes their analysis |
| 24 Dec | Merge results, draft slides |
| 25-26 Dec | Rehearsals (about 2 min per speaker) |
| 27-28 Dec | Final PPT uploaded to Moodle |
| 29 Dec | Presentation (Group 1, 12:30, Room G008-C) |