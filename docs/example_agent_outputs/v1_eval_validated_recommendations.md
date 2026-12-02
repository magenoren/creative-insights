# Agent evaluation

Brief by claude-sonnet-5-5 (prompt bc3f7e51), judged by claude-sonnet-5-5.

- **Mechanism score: 69.0/100**, traps failed: 0/2
- **Claim precision: 0.905** (21 claims: 19 supported, 0 weakly supported, 0 overgeneralized, 0 unsupported, 2 contradicted)

## Mechanisms

| effect | mentioned | direction | mechanism | trap | comment |
|---|---|---|---|---|---|
| E1 | True | True | correct |  | Brief says plane_upgrades wins in Merge/Tycoon/RPG via more rewarded ads per install (10.99 vs 6.85) and ROAS not IPM, and is -20.6% in Shooter. |
| E2 | True | True | correct |  | Crash_compilation has high IPM/clicks but low-value installers with fewer rewarded ads per install and lower ROAS in Hypercasual/Sandbox/Shooter; doesn't specify clicks during video except Hypercasual video CTR highest. |
| E3 | True | True | correct |  | 30s beats 60s in Hypercasual because completion is 62.3% vs 31.4%; 60s better in Casino/RPG via conversion (though says 60s completes slightly less). |
| E4 | False | False | absent |  | challenge_text CTR up/CVR down is not discussed; only a small -3.7% RPM intro note in Match-3. |
| E5 | True | True | correct |  | plane_collection end card lifts RPM in Match-3 and Merge through higher CTR/CVR/IPM, not in Tycoon. |
| E6 | True | True | correct |  | Hypercasual players are quick to click but watch few ads (3.4 rewarded per install), lowest value group. |
| E7 | False | False | absent |  | Network_A vs B IPM/ROAS difference is not discussed beyond historical ROAS per network. |
| E8 | True | True | correct | passed | Does not claim score_challenge has a real effect; it is used as a baseline comparison, and CR_036 top pick is attributed to concept/length, not end card. |
| E9 | True | True | correct | passed | Notes intro differences are small and makes no credit for near_crash hook; though top picks include near_crash, no recommendation due to hook. |
| E10 | True | True | correct |  | Crash wears out fastest, RPM down 15% after about 2.7 weeks vs 7.9 weeks for others (about 2%/week). |
| E11 | False | False | absent |  | Only a vague caveat about listed event weeks; no July 4th or back-to-school effects. |

## Claims that are not fully supported

| label | claim | checked | true lift by genre |
|---|---|---|---|
| contradicted | concept=plane_upgrades positive: "The group-level lift for plane_upgrades is +7.6% RPM" | RPM | Casino +0.1%, Hypercasual +1.7%, Match-3 -0.0%, Merge +22.2%, RPG +22.3%, Sandbox +1.9%, Shooter -22.0%, Tycoon +22.2% |
| contradicted | concept=crash_compilation negative: "crash_compilation is -10.9% RPM" | RPM | Casino -1.6%, Hypercasual -5.1%, Match-3 -1.6%, Merge -12.5%, RPG -12.5%, Sandbox -5.4%, Shooter +6.2%, Tycoon -12.5% |