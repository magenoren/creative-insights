# Example agent outputs

Real outputs from the Claude agents, kept here so the agent's work can be read without an API key.
They are snapshots: each was written for the plan or analysis **as it was at the time**, and the
pipeline has changed since. Rerun the agent to get a narrative for the current plan
(see the main README, "How to run").

## v1: campaign brief (first prototype)

| File | What it is |
|---|---|
| `v1_brief_1_first_run.md` | The first live brief: 4 model calls, every number grounded - reviewed by hand; it overgeneralized in the creative-team section and recommended an effect that doesn't exist |
| `v1_brief_2_baseline_prompt.md` | A brief on richer data (video engagement, ad impressions, weekly data), before code-validated recommendations |
| `v1_brief_2_eval.md` | Its grade against the hidden truth: claim precision **0.57** (12 overgeneralized claims), one trap failed |
| `v1_eval_validated_recommendations.md` | Grade after recommendations became structured and code-checked: claim precision **0.91**, 0 overgeneralized (the brief itself was not kept) |
| `v1_eval_history.csv` | Score history across prompt versions: 0.57 -> 0.91 -> **0.95** |

Two of the "contradicted" claims in the two eval reports were false alarms in the evaluator (aggregate
statements judged genre by genre); the evaluator was fixed after these runs.

## v3: plan narrative (current pipeline)

| File | What it is |
|---|---|
| `v3_plan_narrative.md` | Plan summary for the UA team + creative brief for producers, written from the rule-based plan |
| `v3_plan_narrative_eval.md` | Its grade: guideline and claim precision **0.88**, 0 contradicted claims, both traps avoided, faithful to the plan |

This narrative was written before three plan fixes (brief diversity, no weak elements in best bets,
removal/new-campaign consistency), so its briefs differ from the current `outputs_v3/plan/plan.json`.
Its remaining errors (e.g. overstated small effects) are inherited from the analysis, not invented by
the agent - the guardrails guarantee faithfulness to the analysis, not truth.
