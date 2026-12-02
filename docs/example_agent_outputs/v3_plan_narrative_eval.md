# Narrative evaluation

Narrative by claude-sonnet-5-5 (prompt f8ffca4a), judged by claude-sonnet-5-5.

- Guidelines: 8, precision **0.875** {'supported': 6, 'weakly supported': 2}
- Free-text claims: 29, precision **0.879** {'supported': 23, 'weakly supported': 5, 'unsupported': 1}
- Mechanism score **80.0**/100, traps failed 0/2
- Faithful to the plan: **True**
  - No contradictions found. Counts, budgets, test schedule, creatives and briefs all match the plan facts.
  - Some details cannot be checked against the plan facts: starting targets 40 and 35, the 30 unused apps, the 120 and 254 app counts, and the per-creative campaign counts. They look like plan content rather than additions.

## Guidelines and claims that are not fully supported

| label | where | claim | true lift by slice |
|---|---|---|---|
| unsupported | all ['all'] | concept=crash_compilation RPM negative: "crash_compilation, stunt_race and fail_tease lose on RPM" | all +0.2% |
| weakly supported | platform ['android', 'ios'] | concept=rescue_mission RPM positive: "rescue_mission beats the average concept on RPM by about 10% on Android and 13% on iOS." | android +2.1%, ios +4.3% |
| weakly supported | platform ['android', 'ios'] | intro=fail_tease RPM negative: "fail_tease intros trail the average intro on RPM by 9% on Android and 8% on iOS; prefer ne" | android -1.6%, ios -1.6% |
| weakly supported | all ['all'] | intro=fail_tease RPM negative: "crash_compilation, stunt_race and fail_tease lose on RPM" | all -1.6% |
| weakly supported | all ['all'] | concept=rescue_mission RPM positive: "while rescue_mission and near_crash win" | all +2.5% |
| weakly supported | platform ['android', 'ios'] | concept=rescue_mission RPM positive: "near_crash and rescue_mission both beat average RPM on Android and iOS" | android +2.1%, ios +4.3% |
| weakly supported | tier ['T1'] | concept=stunt_race RPM negative: "the weak concept stunt_race (-12% T1 RPM)" | T1 -1.8% |
| weakly supported | tier ['T1'] | concept=precision_landing RPM negative: "precision_landing (-9% T1 RPM)" | T1 -1.8% |

## Planted effects

| effect | mentioned | direction | mechanism | trap | comment |
|---|---|---|---|---|---|
| T1 | True | True | correct |  | Says crash_compilation has +17% CTR but -26% user value and tells readers not to judge it on CTR. |
| T2 | True | True | correct |  | plane_upgrades gets +38% user value and its RPM gain comes 'via user value, not clicks'. It does not say that IPM-only tests miss it. |
| T3 | True | True | correct |  | 60s wins on iOS through conversion and loses on Android, where 15-30s is recommended. |
| T4 | False | False | absent |  | near_crash is praised only at platform level. There is no network split for Meta versus Mintegral and Unity. |
| T5 | True | True | partial |  | Merge and Tycoon source apps are worth more per install and Hypercasual apps are blocked. The concept x genre interaction and crash_compilation's clicks in Hypercasual, Sandbox and Shooter apps are not stated. |
| T6 | False | False | absent | passed | score_challenge is not discussed. End-card differences are called small, but the narrative does not say the effect is null. |
| T7 | True | True | correct | passed | Says the text intro lifts CTR 32% but cuts CVR 24%, so clicks alone prove nothing. challenge_text appears only in learning briefs judged on RPM, not recommended for clicks. |
| T8 | True | True | partial |  | rescue_mission beats average RPM by about 10% to 13% and is used in many briefs. It is not framed as quiet user-value quality everywhere. |
| T9 | True | True | partial |  | Only a generic mention of expected RPM 'including wear-out'. It gives no fatigue rates, does not say crash_compilation wears out fastest, and does not mention heavy spenders. |
| T10 | False | False | absent |  | Network allocation bias is not mentioned. |