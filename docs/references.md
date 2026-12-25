# References

## Data (verified)
1. football-data.co.uk. England Football Results, Premier League (E0.csv, seasons 2015/16 - 2025/26). https://football-data.co.uk/englandm.php . Downloaded manually on 20 Dec 2026.
2. football-data.co.uk. Notes on the data columns: https://www.football-data.co.uk/notes.txt

## Facts verified with sources (Task 1)
- [x] Date the 2019/20 season was suspended: **13 March 2020** (last match played in dataset: 9 March 2020).
- [x] Date the 2019/20 season restarted behind closed doors: **17 June 2020** (Aston Villa v Sheffield United, Man City v Arsenal).
- [x] 2020/21 limited-crowd matches: (a) **December 2020** Tier 1/2 return from 2 Dec 2020 (up to 2,000 fans in Tier 2, e.g. Chelsea v Leeds on 5 Dec, Everton v Chelsea on 12 Dec; London moved back to Tier 3 on 16 Dec 2020); (b) **Final two Matchweeks** — MW37 (**18–19 May 2021**) and MW38 (**23 May 2021**), home fans only (max 10,000). Verify exact match-by-match attendance on SofaScore/365Scores if running a full match-level sensitivity test.
- [x] First Premier League season with VAR: **2019/20** (clubs voted unanimously in November 2018).
- [x] Five-substitution rule dates in Premier League:
  - **2020-06-17 to 2020-07-26**: temporary rule for the remainder of 2019/20 (bench increased from 7 to 9).
  - **2020/21 and 2021/22**: reverted to 3 substitutions (bench of 7).
  - **2022-08-05 to 2026-05-24** (end of dataset): permanently reintroduced from 2022/23 onward (three opportunities + half-time; bench of 9).

## Verified sources for the facts above
1. *How has the COVID-19 pandemic affected Premier League matches?* — Premier League (15 Jun 2020). https://www.premierleague.com/en/news/1682374 (accessed 20 Dec 2026). Supports: 13 March 2020 suspension & 17 June 2020 BCD restart.
2. *Statement on provisional season restart date* — Premier League (28 May 2020). https://www.premierleague.com/en/news/1674011 (accessed 20 Dec 2026). Supports: 17 June 2020 BCD restart fixtures.
3. *PL statement on the return of fans to matches* — Premier League (5 May 2021). https://www.premierleague.com/en/news/2129514 (accessed 20 Dec 2026). Supports: final two Matchweeks of 2020/21 limited to home fans.
4. *2020–21 Premier League* — Wikipedia. https://en.wikipedia.org/wiki/2020%E2%80%9321_Premier_League (accessed 20 Dec 2026). Supports: MW37 (18–19 May 2021) & MW38 (23 May 2021) dates and limited-attendance counts (max 10,000, min 2,000, total 180,601).
5. *'Limited number' of fans allowed back at sport venues in December* — SportsPro (Nov 2020). https://www.sportspro.com/news/premier-league-championship-fans-stadia-covid-tier-december-2020/ (accessed 20 Dec 2026). Supports: Tier 1 (4,000) / Tier 2 (2,000) fans allowed from 2 Dec 2020.
6. *Chelsea v Leeds United (5 Dec 2020)* — Chelsea FC Official. https://www.chelseafc.com/en/match/chelsea-vs-leeds-united-english-premier-league-2020-12-05 (accessed 20 Dec 2026). Supports: 2,000 fans example in Dec 2020.
7. *2020–21 EFL Championship* — Wikipedia. https://en.wikipedia.org/wiki/2020%E2%80%9321_EFL_Championship (accessed 20 Dec 2026). Supports: London, parts of Essex and Hertfordshire moving to Tier 3 from 16 Dec 2020.
8. *Video Assistant Referees Explained | VAR* — Premier League. https://www.premierleague.com/en/VAR (accessed 20 Dec 2026). Supports: VAR introduced in 2019/20.
9. *Clubs agree to introduce VAR from 2019/20 season* — Premier League (15 Nov 2018). https://www.premierleague.com/ar/news/912537 (accessed 20 Dec 2026). Supports: November 2018 club vote.
10. *Premier League statement on substitutes - 4 June* — Premier League (4 Jun 2020). https://www.premierleague.com/en/news/1676920 (accessed 20 Dec 2026). Supports: temporary 5 subs for rest of 2019/20.
11. *Statement on VAR and substitute players* — Premier League (6 Aug 2020). https://www.premierleague.com/en/news/1749286 (accessed 20 Dec 2026). Supports: reversion to 3 subs (bench 7) for 2020/21.
12. *What's new in 2022/23: Five substitutes* — Premier League (22 Jul 2022). https://www.premierleague.com/en/news/2669074 (accessed 20 Dec 2026). Supports: 5 subs from 2022/23 starting 5 Aug 2022 (bench up from 7 to 9).
13. *How the Laws of the Game are changing in 2026/27 Premier League* — Premier League (23 Aug 2026). https://www.premierleague.com/en/news/4688755/whats-new-in-202627-laws-of-the-game (accessed 20 Dec 2026). Supports: 5 subs remained in force through 2025/26 (2026/27 only adds a 10-second leave limit).

## Data-quality anomalies cross-checked in Task 2
Documented in `docs/data_cleaning_log.md` (raw CSVs preserved without silent edits):
- Suspicious referee typos in raw CSVs (verified via official PL match pages; referee is not used in H1–H4):
  - `2021-05-16` Everton v Sheffield United (`A Moss` -> Jonathan Moss): https://www.premierleague.com/en/match/2128638/everton-vs-sheffield-united
  - `2025-02-14` Brighton v Chelsea (`K Kavanagh` -> Chris Kavanagh): https://www.premierleague.com/en/match/2444711/brighton-and-hove-albion-vs-chelsea/info
  - `2025-04-14` Bournemouth v Fulham (`O Oliver` -> Michael Oliver): https://www.premierleague.com/en/match/2444780/bournemouth-vs-fulham/info
  - `2017-05-21` Leicester v Bournemouth (`l Mason` -> Lee Mason)
- Flagged match `ShotsFlag == 1`: `2021-08-15` Newcastle 2-4 West Ham (`AS=8, AST=9`) — excluded from shot-based summaries and correlations via `common.shots_ok()`.