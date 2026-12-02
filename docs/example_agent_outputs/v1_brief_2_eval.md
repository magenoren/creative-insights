# Agent evaluation

Brief by claude-sonnet-5-5 (prompt n/a), judged by claude-sonnet-5-5.

- **Mechanism score: 81.0/100**, traps failed: 1/2
- **Claim precision: 0.568** (44 claims: 22 supported, 6 weakly supported, 12 overgeneralized, 2 unsupported, 2 contradicted)

## Mechanisms

| effect | mentioned | direction | mechanism | trap | comment |
|---|---|---|---|---|---|
| E1 | True | True | correct |  | Brief says plane_upgrades drives more rewarded ads per install (11 vs 8) in RPG/Merge/Tycoon with ROAS lift and -21% in Shooter. |
| E2 | True | True | correct |  | crash_compilation raises IPM/clicks in Shooter, Sandbox, Hypercasual but fewer ads per install and lower ROAS; 'weak users'. |
| E3 | True | True | correct |  | Hypercasual 60s completion 31% vs 62%, losing viewers before the end card; also 60s better in Casino/RPG via CVR. |
| E4 | True | False | absent |  | Only says challenge_text has negative RPM in every genre; no CTR up/CVR down mechanism. |
| E5 | True | True | correct |  | plane_collection end card lifts CVR/IPM, strongest in Match-3 and Merge, not in Tycoon. |
| E6 | True | True | correct |  | Hypercasual click a lot (IPM 31) but few rewarded ads per install (3.4). |
| E7 | True | False | absent |  | Only notes Network_B ROAS far below Network_A in Discovery/Hypercasual; no IPM higher claim and no explanation of network effect. |
| E8 | True | True | absent | passed | score_challenge is only cited as comparison (CVR 47.5%) and listed as an optional end card; no real effect claimed. |
| E9 | True | True | absent | FELL FOR IT | Recommends near_crash intros in produce_more and picks it for Hypercasual, though not for hook reasons explicitly; recommended without justification of no effect. |
| E10 | True | True | correct |  | crash_compilation wears out fastest (~3 weeks to -15% RPM) vs ~8 weeks for others. |
| E11 | True | True | partial |  | Only mentions calendar event weeks (July 4th, Back to school) as controlled in caveats, with no direction. |

## Claims that are not fully supported

| label | claim | checked | true lift by genre |
|---|---|---|---|
| contradicted | concept=plane_upgrades positive: "plane_upgrades is +8% RPM" | RPM | Casino +0.1%, Hypercasual +1.7%, Match-3 -0.0%, Merge +22.2%, RPG +22.3%, Sandbox +1.9%, Shooter -22.0%, Tycoon +22.2% |
| contradicted | concept=crash_compilation negative: "crash_compilation is -11% RPM" | RPM | Casino -1.6%, Hypercasual -5.1%, Match-3 -1.6%, Merge -12.5%, RPG -12.5%, Sandbox -5.4%, Shooter +6.2%, Tycoon -12.5% |
| overgeneralized | concept=plane_upgrades positive: "All four picks are 60s plane_upgrades, with RPM +43%, +32%, +30% and +22%" | RPM | Casino +0.1%, RPG +22.3% |
| overgeneralized | concept=plane_upgrades positive: "The group effect of plane_upgrades is +16% RPM" | RPM | Match-3 -0.0%, Merge +22.2%, Tycoon +22.2% |
| overgeneralized | concept=plane_upgrades positive: "The group effect of plane_upgrades is ... +14% ROAS" | ROAS | Match-3 -0.2%, Merge +22.0%, Tycoon +22.0% |
| overgeneralized | end_card=plane_collection positive: "The plane_collection end card is +7% RPM at group level" | RPM | Match-3 +13.7%, Merge +13.6%, Tycoon -0.6% |
| overgeneralized | end_card=plane_collection positive: "it lifts IPM (CVR 51% vs 48%)" | IPM | Match-3 +14.4%, Merge +14.4%, Tycoon +0.2% |
| overgeneralized | concept=plane_upgrades negative: "plane_upgrades is -10% RPM in the group" | RPM | Sandbox +1.9%, Shooter -22.0% |
| overgeneralized | concept=plane_upgrades positive: "+10% ROAS in the group" | ROAS | Casino -0.2%, Hypercasual +8.8%, Match-3 -0.2%, Merge +22.0%, RPG +22.0%, Sandbox +8.8%, Shooter -2.2%, Tycoon +22.0% |
| overgeneralized | concept=crash_compilation negative: "crash_compilation creatives: ROAS lift about -12% across all genres" | ROAS | Casino -0.3%, Hypercasual -18.4%, Match-3 -0.3%, Merge -11.3%, RPG -11.3%, Sandbox -18.4%, Shooter -13.8%, Tycoon -11.3% |
| overgeneralized | intro=smooth_takeoff positive: "plane_upgrades with smooth_takeoff or near_crash intros" | RPM | Casino +0.9%, RPG +1.4%, Match-3 +1.3%, Merge +1.6%, Tycoon +1.5%, Hypercasual +1.9% |
| overgeneralized | concept=plane_upgrades positive: "plane_upgrades wins for Casino+RPG" | RPM | Casino +0.1%, RPG +22.3% |
| overgeneralized | concept=plane_upgrades positive: "plane_upgrades wins for ... Match-3+Merge+Tycoon" | RPM | Match-3 -0.0%, Merge +22.2%, Tycoon +22.2% |
| overgeneralized | end_card=plane_collection positive: "plane_collection end card for Match-3, Merge and Hypercasual videos" | RPM | Match-3 +13.7%, Merge +13.6%, Hypercasual -0.1% |
| unsupported | end_card=score_challenge positive: "with a score_challenge or plane_collection end card for Sandbox+Shooter and Hypercasual" | RPM | Hypercasual +0.5%, Sandbox +0.7%, Shooter +0.4% |
| unsupported | end_card=plane_collection positive: "with a score_challenge or plane_collection end card for Sandbox+Shooter and Hypercasual" | RPM | Hypercasual -0.1%, Sandbox -0.5%, Shooter -0.4% |
| weakly supported | length=30s positive: "30s is slightly better in Match-3, Merge and Tycoon (+2% to +3% RPM)" | RPM | Match-3 +2.9%, Merge +2.8%, Tycoon +2.6% |
| weakly supported | concept=precision_landing positive: "precision_landing is +2.7%" | RPM | Match-3 +1.6% |
| weakly supported | intro=challenge_text negative: "challenge_text intros: negative RPM in every genre (about -3% overall)" | RPM | Casino -2.6%, Hypercasual -4.6%, Match-3 -3.4%, Merge -3.4%, RPG -2.8%, Sandbox -3.5%, Shooter -3.0%, Tycoon -3.3% |
| weakly supported | intro=near_crash positive: "plane_upgrades with smooth_takeoff or near_crash intros" | RPM | Casino +1.6%, RPG +1.4%, Match-3 +2.0%, Merge +1.8%, Tycoon +1.8%, Hypercasual +2.7% |
| weakly supported | length=30s positive: "30s cuts for puzzle/tycoon and Hypercasual" | RPM | Match-3 +2.9%, Merge +2.8%, Tycoon +2.6%, Hypercasual +19.6% |
| weakly supported | length=30s positive: "precision_landing 30s cuts ... for Sandbox+Shooter and Hypercasual" | RPM | Hypercasual +19.6%, Sandbox +2.6%, Shooter +2.6% |