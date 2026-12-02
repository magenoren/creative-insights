# Data v2: one year of UA for Pilot Rush

Simulated data for one game (Pilot Rush: hypercasual flight, ads-only), 52 weeks
(2025-12-01 to the week of 2026-11-23), iOS and Android, 21 countries, 5 networks.
Generated once by `generator_v2/simulate.py` (seed in `generator_v2/config.yaml`).
`ground_truth_v2/` holds the hidden truth: analysis code and agents must not read it.

## Files

| file | grain | what |
|---|---|---|
| `ua_performance.parquet` | week x platform x country x network x campaign x creative x source app | the main table (about 1.7M rows) |
| `ua_performance_sample.csv` | same | 20,000 random rows, to look at in Excel |
| `creatives.csv` | creative | attributes, launch week, parent creative, description |
| `countries.csv` | country | tier (T1/T2/T3) and region |
| `ua_changelog.csv` | event | what the UA manager did: launches, tests, winners, creatives added/removed, target and budget changes |
| `source_apps.csv` | network x source app | every app each network (AppLovin, Mintegral, Unity) can deliver on, incl. apps never used so far: genre, category, platforms, available weekly impressions, top countries |

## ua_performance columns

| column | meaning |
|---|---|
| date_week | Monday of the week |
| platform | ios / android |
| country | ISO code; `Other` = rest of world |
| network | applovin, mintegral, unity, meta, google |
| campaign | `platform_geo_network_optimization_startdate`, e.g. `ios_us_mintegral_roas_20251201`; tests use `cpi`, e.g. `android_in_applovin_cpi_20260105` |
| is_test | true for creative-test campaigns |
| target_type / target_value | `roas_d7` (target in %) for ROAS campaigns; `cpi` (USD guardrail) for tests |
| creative | `PR_0001` ... same name in every network |
| source_app | app where the ad was shown (AppLovin, Mintegral, Unity only); `other` = long tail; empty for Meta and Google |
| impressions, clicks, installs | counts |
| spend | USD |
| revenue_d7 | D7 ad revenue of the week's installs (USD) |
| revenue_d7_complete | false for the last 2 weeks: those cohorts have not finished their first 7 days |

## How the year was run (the simulated UA manager)

- **ROAS campaigns**: 4-6 per network and platform (US, BR, T1 excl. US, LATAM, SEA, WW). Max 6 creatives;
  the network concentrates spend on the creative it predicts best (the leader typically gets 50-70%) and gives
  new creatives a 5-10% trial share.
- **Targets**: start at 45% (US) / 40% (T1) / 35% (others) D7 ROAS, +5 points on iOS. Every week: if realized
  ROAS is more than 10% off target two weeks in a row, the target moves 5 points (range 25-60%). If a campaign is
  budget-capped while beating its target, its budget rises 20% instead. If the last target cut bought no extra
  volume, the target is held. No changes during a campaign's first 2 weeks.
- **Creative tests**: one per week, rotating across AppLovin, Mintegral, Unity and Meta and both platforms.
  4 creatives (current leader + 3 new), CPM-bought with an even split, about $100 per creative, mostly in
  IN, PH, MX, BR, ID and sometimes in US/UK/CA. Winner: IPM at least 1.1 x the leader's. Winners go into all ROAS
  campaigns the next week; when a campaign is full, its lowest-spend creative is removed.
- **Creatives**: 5 at the start, 3 new per test (60% are variants of the leader). Creatives under 3% of a
  campaign's spend for 3 weeks are removed.
- **Calendar**: Q4 holidays, January dip, Carnival, Ramadan, Golden Week, Diwali, Black Friday; a game update
  on 2026-06-01 raises revenue per install for every creative.
- **Three campaign relaunches** (old campaign stopped, a new one with a new start date takes over).

## Simplifications

All creatives are videos (not true for Meta and Google). iOS data has full granularity (in reality SKAN /
AdAttributionKit hides much of it). One game, ads-only revenue.
