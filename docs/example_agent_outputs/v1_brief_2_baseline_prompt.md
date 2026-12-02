# Campaign brief

_Written by claude-sonnet-5-5 from the statistical pipeline's results (6 model calls, 1 rejected drafts)._

## Casino RPG Long Upgrades
_Casino + RPG: 96 apps, 12% of installs; creatives: CR_036, CR_034, CR_052, CR_035_

**Audience.** Idle-RPG and casino players (RPG is 63% of installs) who already monetize well: group D7 ROAS is 0.64-0.68 and the app list is the strongest in the plan. They show many ad impressions per install (about 9 rewarded and 14 interstitial), so value per install is high.

**Why these creatives.** All four picks are 60s plane_upgrades (CR_036, CR_034, CR_052, CR_035), with RPM +43%, +32%, +30% and +22% vs the group's average creative. 60s is +12% RPM here (+11% Casino, +13% RPG). It wins on conversion, not attention: CVR is 57% for 60s vs 43% for 30s, while hook and completion are nearly equal. plane_upgrades wins on user value: 11 rewarded ads per install vs 8 for the other concepts, and RPG ROAS +22%. CR_036 and CR_034 are selected in 100% of bootstrap runs; CR_035 only in 53%.

**Hypotheses**

- **[medium]** Players who sit through 60s of a progression story are better qualified, so they install more often (higher CVR) and are not worse in value.
  - Evidence: 60s CVR 57.1% vs 30s 43.1%; IPM lift +12.5% for 60s in the group; revenue per install is equal (0.395 vs 0.396 USD).
  - Test: Run the same plane_upgrades creative cut at 30s and 60s in the ROAS campaign and compare IPM and D7 ROAS.
- **[medium]** Upgrade/progression content attracts players who like progression loops, so they use more rewarded videos (for upgrades) in the target game.
  - Evidence: plane_upgrades 10.98 rewarded ads per install vs 8.05 for crash_compilation and precision_landing in this group; RPG ROAS lift +22%.
  - Test: Compare rewarded ads per install and D7 ROAS of plane_upgrades vs precision_landing creatives within the same apps and network.

**Refresh plan.** plane_upgrades loses about 2% RPM per week, so RPM is down 15% after about 8 weeks. Plan the first replacement of all four creatives at weeks 7-8, starting with the lowest-ranked CR_035.

**Watch-outs**

- The pick is 4x the same concept and length. The concept effect comes from RPG (+23% RPM); for Casino alone plane_upgrades is +0% RPM with an interval that includes zero, and crash_compilation is not clearly negative (interval -5% to +1%). Do not assume the 'avoid' advice holds for Casino.
- CR_035 is selected in only 53% of bootstrap runs, so treat the 4th slot as swappable.
- 1 app (Royal Bingo) was excluded for low ROAS.

## Puzzle Tycoon Upgrades
_Match-3 + Merge + Tycoon: 225 apps, 35% of installs; creatives: CR_014, CR_036, CR_032, CR_050_

**Audience.** Match-3, Merge and Tycoon players (Match-3 42%, Tycoon 39%, Merge 19%), the largest campaign at 35% of installs. ROAS is mid-range (0.51-0.60) and varies a lot by app; 5 apps were excluded for low ROAS.

**Why these creatives.** All four are plane_upgrades with RPM +28% (CR_014), +21% (CR_036), +20% (CR_032) and +17% (CR_050) vs the group average. The group effect of plane_upgrades is +16% RPM and +14% ROAS, driven by Merge (+23% RPM) and Tycoon (+23%). The plane_collection end card is +7% RPM at group level; it lifts IPM (CVR 51% vs 48%) rather than user value. CR_014 and CR_036 are stable (100%), CR_050 is selected in only 49% of runs.

**Hypotheses**

- **[medium]** Progression-style content matches the progression loops of Merge and Tycoon, so it attracts players who use more rewarded videos.
  - Evidence: plane_upgrades has 9.1 rewarded ads per install vs 6.7 for crash_compilation and 6.8 for precision_landing; ROAS +21% in Merge and +22% in Tycoon.
  - Test: Split the campaign by genre and compare plane_upgrades vs precision_landing creatives per genre.
- **[low]** The plane_collection end card works through conversion: the locked planes create curiosity that turns completed views into installs.
  - Evidence: CVR 51.1% vs 47.8% (gameplay_preview) and 47.5% (score_challenge); end-card RPM +13% in Match-3 and +13% in Merge, but -0.2% in Tycoon.
  - Test: Same video with the 3 end cards, tested per genre, especially in Tycoon.

**Refresh plan.** plane_upgrades RPM falls about 2% per week (15% after about 8 weeks). Refresh all four at about week 7-8, CR_050 first.

**Watch-outs**

- Match-3 (42% of the mix) does not follow the group pattern: plane_upgrades is only +0.8% RPM (interval -0.1% to +2.1%) and precision_landing is +2.7%. The group result is driven by Merge and Tycoon.
- The plane_collection end-card benefit is not seen in Tycoon.
- CR_036 is a 60s video; 30s is slightly better in Match-3, Merge and Tycoon (+2% to +3% RPM).
- 5 apps were excluded for low ROAS, including the largest, Merge Mansion.

## Sandbox Shooter Landing
_Sandbox + Shooter: 118 apps, 21% of installs; creatives: CR_039, CR_002, CR_021, CR_019_

**Audience.** Sandbox and Shooter players (51% / 49%) who are the lowest-value audience except Hypercasual: group D7 ROAS is 0.39-0.40. They respond to a skill challenge, not to progression.

**Why these creatives.** All four are precision_landing (CR_039 +15.5%, CR_002 +15.0%, CR_021 +14.0%, CR_019 +13.6% RPM vs group average). precision_landing is +14% RPM and +14% ROAS at group level, and +17% RPM in Shooter. plane_upgrades is -10% RPM in the group (-21% in Shooter). The effect is about user value, not clicks: IPM is about flat (+0.2%) but precision_landing has 5.8 rewarded ads per install vs 4.3 for crash_compilation, and ROAS 45% vs 33%.

**Hypotheses**

- **[medium]** A skill challenge attracts players who want a skill/competition experience, similar to shooters, who then play more levels and see more ads.
  - Evidence: Shooter precision_landing RPM +17%, ROAS +16%; interstitials 9.9 per install vs 7.3 for crash_compilation.
  - Test: Test a challenge-framed precision_landing creative against a plain one in Shooter apps.
- **[high]** crash_compilation gets clicks but weak users: more installs per impression, fewer ads per install.
  - Evidence: Shooter crash_compilation IPM +19% but ROAS -14%; Sandbox IPM +12% but ROAS -18%; rewarded ads 4.3 per install.
  - Test: Keep it out of the ROAS campaign; if tested, check D7 ROAS not CTR.

**Refresh plan.** precision_landing loses about 2% RPM per week (15% after about 8 weeks). Rotate in new precision_landing cuts at about week 7-8.

**Watch-outs**

- Lowest validation of all groups: Spearman 0.85 (Sandbox) and 0.89 (Shooter); the model's top 4 captured 0.926 (Sandbox) and 0.899 (Shooter) of the best possible RPM.
- All four share one concept, so a concept-level fatigue hits the whole campaign.
- The group 'avoid plane_upgrades' comes from Shooter (-21% RPM); in Sandbox it is +1% and not significant. IPM for the selected creatives is about flat, so scale will not rise.
- Selection stability falls from 90% (CR_039) to 57% (CR_019). 1 app (Zombie Hunter) was excluded.

## Hypercasual Short Hooks
_Hypercasual: 141 apps, 26% of installs; creatives: CR_014, CR_002, CR_020, CR_013_

**Audience.** Hypercasual players, 26% of installs and the lowest-value audience: D7 ROAS 0.26. They click a lot (IPM 31 for 30s videos) but generate few ads per install (about 3.4 rewarded).

**Why these creatives.** All four are 30s videos with near_crash or smooth_takeoff intros and a plane_collection end card in 3 of 4: CR_014 +27%, CR_002 +26%, CR_020 +24%, CR_013 +24% RPM vs group average. 30s is the biggest lever: +20% RPM and +19% IPM. It wins on attention: completion is 62% for 30s vs 31% for 60s, which gives more end-card clicks. Value per install is the same for both lengths (0.158 vs 0.156 USD). crash_compilation raises IPM (+13%) but cuts ROAS 18% and is avoided.

**Hypotheses**

- **[high]** Hypercasual users have short attention spans: a 60s video loses half of them before the end card, which cuts installs.
  - Evidence: Completion 62.3% (30s) vs 31.4% (60s); IPM 30.7 vs 20.8; length lift +19.5% RPM.
  - Test: Test a 15-20s cut against the 30s winner.
- **[medium]** Precision_landing and plane_upgrades both beat crash_compilation on ROAS because crash fans are low-intent viewers.
  - Evidence: crash_compilation IPM +12.6% but ROAS -18.2%; precision_landing ROAS +9.4%, plane_upgrades +8.8%.
  - Test: Compare D7 ROAS of crash_compilation vs the selected creatives in a small budget split.

**Refresh plan.** The selected concepts lose about 2% RPM per week (15% after about 8 weeks). Refresh at weeks 7-8, replacing the lower-stability CR_013 and CR_020 first.

**Watch-outs**

- Group ROAS is only 0.26 (28% Network_A, 23% Network_B historical), so even the best creatives may not reach break-even; check bids before scaling.
- Selection stability is low for CR_020 (48%) and CR_013 (32%): the 3rd and 4th slots are close calls.
- 1 app (Paper Hit Plus) was excluded.

## Discovery Safe Mix
_Discovery: 46 apps, 6% of installs; creatives: CR_014, CR_036, CR_002, CR_020_

**Audience.** 46 unmatched and new apps (6% of installs) with no genre label. They are a mix: some look hypercasual (ROAS about 23-31%) and some look like tycoon/match apps (ROAS about 53-67%).

**Why these creatives.** The pipeline picked a hedge: CR_014 (+15% RPM vs group average, 100% stable), CR_036 (+12%), CR_002 (+9%) and CR_020 (+8%). plane_upgrades is +8% RPM and +10% ROAS in the group and crash_compilation is -11% RPM. The lifts are smaller than in the genre groups, since the apps differ. Use this campaign mainly to learn where each app belongs.

**Hypotheses**

- **[medium]** The unmatched apps are a mix of low-value hypercasual-like and higher-value puzzle/tycoon-like apps, so one creative set fits none perfectly.
  - Evidence: Top apps range from 22.5% (laperdash) to 66.8% (jewvlblast) D7 ROAS; historical ROAS 51.9% on Network_A vs 29.2% on Network_B.
  - Test: Assign each app to the closest genre group after a first week of data and compare.

**Refresh plan.** Creatives lose about 2% RPM per week (15% after about 8 weeks). Review at week 4 to reassign apps, and refresh by week 7-8.

**Watch-outs**

- CR_036 is 60s; in Hypercasual-like apps 30s is far better (+20% RPM), so it may hurt there.
- 5 apps were excluded for low ROAS (e.g. knifedash, holemaster).
- Network_B historical ROAS (29%) is far below Network_A (52%); check by network.

## Brief for the creative team

plane_upgrades wins for Casino+RPG and Match-3+Merge+Tycoon, precision_landing wins for Sandbox+Shooter, and 30s short hooks win for Hypercasual. crash_compilation drives clicks but low ROAS and wears out fastest (about 3 weeks to -15% RPM), so it should stay out.

**Produce more**

- plane_upgrades with smooth_takeoff or near_crash intros: 60s cuts for Casino+RPG, 30s cuts for puzzle/tycoon and Hypercasual.
- precision_landing 30s cuts with a score_challenge or plane_collection end card for Sandbox+Shooter and Hypercasual.
- plane_collection end card for Match-3, Merge and Hypercasual videos.
- Fresh variants of the winning concepts ready by week 7 to replace creatives as they wear out.

**Stop producing**

- crash_compilation creatives: ROAS lift about -12% across all genres, even though IPM is higher.
- challenge_text intros ('Only 1% can land this plane!'): negative RPM in every genre (about -3% overall).
- 60s cuts for Hypercasual (-19% RPM), and plane_upgrades for Shooter (-21% RPM).

**Test next**

- A 15-20s cut for Hypercasual to see if the 30s completion gain (62%) continues.
- Casino alone vs RPG alone: are plane_upgrades and 60s equally good for Casino?
- A precision_landing variant in Match-3, where plane_upgrades is only +1% RPM.
- The plane_collection end card in Tycoon, where it shows no gain.

## Caveats

- Creative effects are estimated at launch (creative age 0); fatigue is estimated separately and assumes no market-wide trend apart from calendar event weeks (July 4th, Back to school).
- Out-of-time validation is strong: Spearman 0.85-0.96 across genres, and the model's top 4 captured 0.899-1.0 of the best possible RPM. The weakest genres are Sandbox (0.85) and Shooter (0.89).
- Per-app ROAS differences between creatives are too noisy (about 400 installs per creative per app), so ROAS effects are pooled by genre; group-level advice can hide genre differences (Casino, Match-3, Sandbox).
- The funnel numbers are descriptive and not controlled for app and network; 'why' statements are hypotheses. The MMP reports total installs only, so CVR cannot be split by video vs end-card clicks.
- Data comes from CPI-bidding tests on two networks over 13 weeks; results under ROAS bidding may differ. Selection stability is below 60% for some 3rd and 4th slots.

## Grounding check

- Every number in this brief appears in a tool result.

_Tokens: 154,641 in, 13,651 out._