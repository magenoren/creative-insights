# Creative Insights Agent

**Turning UA judgment into a system that finds what works in ad creatives, plans the next month of creative
work, explains it with an AI agent - and then checks whether the plan worked.**

One year of mobile-game UA data (5 ad networks, iOS + Android, 21 countries, creative tests and ROAS campaigns)
is analysed to answer: *which creative elements work, where, and why?* A rule-based planner turns the findings into
a 4-week creative plan (campaign changes, new whitelist campaigns, tests, new creative briefs). A Claude agent
explains the plan to UA managers and creative producers under code-enforced guardrails. The plan is then run
forward and its predictions are checked against what happened.

The data is **simulated, on purpose**: with a known ground truth, every step - the analysis, the plan and the
AI agent - can be *graded*, not just demonstrated. Everything that would also work on real data (out-of-sample
checks, the close-the-loop analysis) is built to run without the truth.

**Start here:**
[insights report](outputs_v3/insights_report.md) ·
[4-week creative plan (Excel)](outputs_v3/plan/creative_plan.xlsx) ·
[closing the loop](outputs_v3/close_the_loop.md) ·
[example agent outputs](docs/example_agent_outputs/) ·
[one-page summary](docs/sett_one_pager.md)

---

## What this demonstrates

| UA lead skill | Where in the project |
|---|---|
| Creative testing strategy, and its failure modes | Year 1 (naive IPM-only tests) vs. year 2 (two-stage screen + T1 validation built from year 1's findings) |
| Funnels and the ROAS / IPM trade-off | Every effect is split into clicks (CTR), conversion (CVR) and user value (revenue per install); creatives are ranked by RPM, what ROAS campaigns pay for |
| Network, platform, geo and source-app strategy | Effects by tier, platform, network and app genre; source-app whitelists and blocklists |
| Defining how to judge an AI system's output | Ground-truth evaluations of the analysis, the plan and the agent's narrative |
| Turning judgment into rules a system follows | `src_v2/plan.py`: explicit, documented decision rules |
| Building a working POC with AI tools | Python pipeline + Claude API agent with tools and guardrails |

---

## The story in four acts

**1. A first prototype (v1).** One factorial creative test across source apps. Established the core method (each
creative compared with its app's average; pooled Poisson model with partial pooling), a campaign plan by app
group, and an agent with grounding checks. Its claim precision against the truth went from 0.57 to 0.95 over
three prompt versions - mostly by moving rules from the prompt into code-checked guardrails
([briefs and grades](docs/example_agent_outputs/)).

**2. A naive year (data v2).** A simulated year in which the UA team picks test winners on IPM in cheap geos.
The analysis showed the tests picked the wrong creatives: a creative's test IPM and its revenue per impression in
T1 (two thirds of spend) point in **opposite directions** (rank correlation -0.23 on the spend mix, -0.28 in T1).
The click-heavy `crash_compilation` concept won 24 of 40 tests; its T1 users are worth 30% less. The high-value
`plane_upgrades` concept won 9% of its tests.

**3. A rational year (data v3).** The same market, but the team plays a playbook built from year 1's *estimates*:
cheap T3/T2 **screens** gated on RPM and CVR (no click-bait), then **US validation** before anything enters T1
campaigns; separate leaders per tier; production weighted by last year's element findings. The validation stage's
results now predict T1 performance (rank correlation **+0.57**) and it blocked every crash_compilation creative.

**4. Plan, explain, close the loop.** From year 2's analysis, a rule-based 4-week creative plan; a Claude agent
writes the plan summary and the producers' creative brief; the plan is run forward 4 weeks and graded.

---

## Key findings (year 2, `outputs_v3/insights_report.md`)

- **The same concept can win or lose by tier.** crash_compilation: +20% RPM in T3, **-16% in T1** (clicks up, user value down).
- **Value without clicks.** plane_upgrades in T1: CTR -6%, user value **+39%**, RPM **+26%** - exactly what IPM-only tests throw away.
- **Platform decides length.** 60s: **+18%** RPM on iOS, **-17%** on Android. One length rule for both would be wrong.
- **Network decides the hook.** near_crash intro: **+26%** RPM on Meta, none (or slightly negative) on Mintegral and Unity.
- **Click-bait is measurable.** challenge_text intro: clicks +25%, conversion -19%, no net gain.
- **Where users are worth more.** Merge (+24% RPM) and Tycoon (+15%) source apps; Hypercasual and Casino below average.
- **Fatigue differs 3x by concept.** crash_compilation loses 15% of its RPM in ~3 weeks; other concepts in 5-10.

---

## How it is measured (and the catches along the way)

- **Fair comparisons in observational data.** ROAS campaigns are not experiments: the network gives most traffic to
  the creative it likes. Creatives are only compared with the other creatives in the same *cell* (week x campaign x
  country x source app), where they face the same audience, auction and target.
- **Leave-one-out.** The network gives the leader ~64% of a cell's traffic, so a cell average that includes the
  creative itself mostly *is* the creative. Comparing with the *other* creatives restored effects that had shrunk to less than half.
- **Wear-out vs. launch date (age-period-cohort).** Creative age = week - launch week, so a common wear-out rate
  cannot be separated from launch timing without an assumption. Assumption made explicit: the market only shifts in
  known calendar weeks (`context/calendar_v2.yaml`); then a two-step model.
- **Two views of every element.** *Element* (other attributes held fixed: what to brief) vs. *creatives with it*
  (what actually happened). New creatives are correlated (60% are variants of a leader), so the two differ - in
  year 1, stunt_race creatives did 25% worse, the concept itself only ~6%.
- **Pooling tests with campaigns - checked, not assumed.** Two checks (separate estimates; an explicit
  "x test traffic" term). On data where tests and campaigns truly behave the same they still flag 10-20% of
  elements, so a flag is a prompt to investigate, not a verdict.
- **Two bugs found by validating, not by reading code**: non-converging model fits and an index misalignment.

### Validated against the hidden truth (`evaluation_v2/`, saved to `outputs_v3/evaluation_*.json`)

| | findings that are real | true effects found | mean lift error |
|---|---|---|---|
| "Creatives with X" | **88%** | 85% | ~3 points |
| Element effects | **76%** (**85%** when both views agree) | 83% | ~3 points |

The 90% intervals are too narrow (they contain the truth 25-82% of the time). This is stated in the report;
borderline findings are treated as hypotheses.

---

## The plan (`src_v2/plan.py` -> `outputs_v3/plan/creative_plan.xlsx`)

Creative strategy only (ROAS targets and budgets of existing campaigns stay with the team's weekly rule):

1. **Existing campaigns**: remove creatives whose expected 4-week RPM *including wear-out* is < 0.85x the campaign's best; add validated creatives (T1) or screen passers (T2/T3); block source apps with RPM index < 0.70.
2. **New whitelist ROAS campaigns** on the best app genres, sized to the inventory the networks actually offer.
3. **Tests** within a $12k budget: US validations sized from the data's revenue noise (they detect ~25% RPM differences - stated per test), screens, whitelist screens, and **8 new creative briefs** (best bets with no weak element; learning briefs that each test one open question).

## The agent (`src_v2/agent.py`)

Claude writes the plan summary and the creative brief ([example](docs/example_agent_outputs/v3_plan_narrative.md)).
The rules decide; Claude explains. Read-only tools return
the numbers; guardrails reject a draft that invents a number, leaves a brief uncovered, or states a guideline the
data does not support (each guideline is code-checked against the element effects). A dry-run mode tests the loop
without API calls.

**Graded against the truth** (`evaluation_v2/eval_narrative.py`): guideline precision 0.88, free-text claim
precision 0.88, 0 contradicted claims, both traps avoided, faithful to the plan. Its remaining errors are inherited
from the analysis - **guardrails guarantee faithfulness to the analysis, not truth**, which is why the analysis
has its own evaluation.

---

## Closing the loop (`generator_v3/follow_plan.py`, `src_v2/close_the_loop.py`)

The plan was carried out for 4 weeks, as a team would run it; predictions vs. outcomes:

| Decision | What a team would see | Hidden truth |
|---|---|---|
| Creative swaps | added creatives beat the others in their cells 65% of the time (median index 1.11) | improved **81%** of campaigns, median **+17%** |
| New briefs | best bets passed 5/5 screens, learning briefs 2/3 | predicted vs. true T1 ranking **+0.62**; 7 of 8 truly above average |
| Whitelist campaigns | D7 ROAS **80-110%** vs. predicted 44-61%, at full budget | predictions very conservative: scale them |
| App blocks | **-7% ROAS** vs. networks without blocks; CPM **+15%** vs. +4% | all 41 blocked apps were truly poor |

The block result is the kind of lesson only a closed loop teaches: **the blocks were right about app quality and
still lowered ROAS**, because removing cheap supply made campaigns buy pricier impressions. Its size is uncertain:
the same plan run under slightly older package versions gave -18% instead of -7% - one 4-week loop is one noisy
draw. Blocks should be tested with a holdout and CPM watched. Running the plan also exposed two bugs no review had caught (a whitelist screen
scheduled where its apps have no inventory; the simulator not serving long-tail apps), and showed that my own first
truth check was biased (it ignored wear-out; in that run, 44% "improved" became 78% once wear-out was included).

---

## Limits

- **Simulated data.** The model's form partly matches how the data was generated; real data is messier.
  What transfers: the methods, the checks that need no truth, and the close-the-loop design.
- **Simplifications.** All creatives are videos; iOS has full granularity (in reality SKAN / AdAttributionKit hides
  much of it); one ads-only game; test and campaign audiences behave the same.
- **Too-narrow intervals.** A known weakness, measured and reported rather than hidden.

## With real data, I would

Check test-vs-campaign agreement before pooling; run blocks and new playbook rules as holdouts; replace the
known-calendar assumption with network benchmarks; tag creatives further (the largest "execution quality"
effects point to attributes worth tagging); and use the close-the-loop report as the monthly learning step.

---

## Repository layout

| Folder | Contents |
|---|---|
| `generator_v3/` | the simulated year with the rational playbook (`simulate.py`, `config.yaml` = the hidden truth) and `follow_plan.py` (runs the plan forward) |
| `data_v3/`, `data_v3_followup/` | the year and the 4 plan weeks (Parquet + CSVs, documented in `data_v3/README.md`) |
| `src_v2/` | the analysis, the plan, the agent, close the loop (runs on v2 or v3 via `UA_VERSION`) |
| `evaluation_v2/` | grading against the hidden truth (`ground_truth_v3*/`) |
| `outputs_v3/` | **results**: `insights_report.md`, `plan/creative_plan.xlsx`, `close_the_loop.md`, CSVs |
| `context/` | team-written context: game profile, calendar events |
| `generator_v2/`, `data_v2/`, `outputs_v2/` | the naive year (act 2) |
| `generator/`, `src/`, `evaluation/` | v1, the first prototype (act 1) |
| `docs/` | one-page summary; `example_agent_outputs/` (agent briefs and their grades, readable without an API key) |

## How to run

```bash
git clone <this repo> && cd creative-insights-agent
python -m venv .venv                       # then activate it (Windows: .venv\Scripts\Activate.ps1)
pip install -r requirements.txt            # exact tested versions; Python 3.11+ (tested on 3.13)
# results are included in outputs_v3/; to regenerate everything (~7 minutes):
.\run_v3.ps1                               # Windows PowerShell
bash run_v3.sh                             # Mac / Linux
# the agent (needs ANTHROPIC_API_KEY in .env; see .env.example):
$env:UA_VERSION = "v3"                     # bash: export UA_VERSION=v3
python -m src_v2.agent --dry-run           # free plumbing test
python -m src_v2.agent                     # writes outputs_v3/plan/plan_narrative.md
python -m evaluation_v2.eval_narrative     # grades the narrative against the truth
```

---

MIT licensed (see `LICENSE`).

*Built with Claude (Anthropic) as a coding and analysis partner. The UA judgment, playbook rules, scoping
decisions and the choice of what to validate are mine.*
