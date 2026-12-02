"""
Score the v3 plan narrative (outputs_v3/plan/plan_narrative.json) against the hidden truth.

A. Guidelines (code only): every structured general guideline is compared with the TRUE element
   effect (planted rules, other attributes fixed - see eval_elements.truth_effects) in each slice.
B. Free-text claims (Claude extracts, code verifies): every claim in the text about an element's
   effect, with its slice, metric and direction, labelled like v1:
     supported / weakly supported / overgeneralized / unsupported / contradicted
C. Judge (Claude, with a rubric from the planted truth): coverage and mechanism of each planted
   effect, the two traps (null end card, vanity intro), and FAITHFULNESS to the plan: did the
   narrative change, add or drop any of the plan's actions?

The guardrails in src_v2/agent.py only guarantee faithfulness to the ANALYSIS; this evaluation
measures truth. Results: outputs_v3/plan/narrative_eval/<timestamp>.md/.json and a line in
outputs_v3/plan/narrative_eval_history.csv.

Run (UA_VERSION=v3, after python -m src_v2.agent):
    python -m evaluation_v2.eval_narrative
    python -m evaluation_v2.eval_narrative --dry-run      # fake judge
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from evaluation_v2.eval_elements import truth_effects
from src_v2.load import ATTRS
from src_v2.paths import GENERATOR, OUT

PLAN = OUT / "plan"
MATERIAL, NO_EFFECT = 0.03, 0.01
TRAPS = {"T6": "null effect", "T7": "vanity metric"}
METRICS = {"CTR": "ctr", "CVR": "cvr", "IPM": "ipm", "RPI": "rpi", "RPM": "rpm"}


# ---------------------------------------------------------------------
# Truth lookup and labels (as in evaluation/eval_agent.py, by slice instead of genre)
# ---------------------------------------------------------------------
def label(claim: dict, truth: pd.DataFrame) -> dict:
    m = METRICS.get(claim["metric"], "rpm")
    sign = 1 if claim["direction"] == "positive" else -1
    per, kinds = {}, []
    for sl in claim["slices"] or ["all"]:
        dim = claim["dimension"] if sl != "all" else "all"
        r = truth[(truth["dimension"] == dim) & (truth["slice"] == sl) &
                  (truth["attribute"] == claim["attribute"]) & (truth["value"] == claim["value"])]
        if r.empty:
            continue
        t = float(r[f"true_{m}"].iloc[0])
        per[sl] = round(t, 3)
        s = sign * t
        kinds.append("material" if s >= MATERIAL else "weak" if s >= NO_EFFECT else "opposite" if s <= -MATERIAL else "none")
    if not kinds:
        lab = "invalid"
    elif "opposite" in kinds:
        lab = "contradicted"
    elif all(k == "material" for k in kinds):
        lab = "supported"
    elif all(k in ("material", "weak") for k in kinds):
        lab = "weakly supported"
    elif any(k in ("material", "weak") for k in kinds):
        lab = "overgeneralized"
    else:
        lab = "unsupported"
    return {**claim, "true_lift_by_slice": per, "label": lab}


def precision(labels: list) -> float | None:
    if not labels:
        return None
    s = pd.Series(labels)
    return round(((s == "supported").sum() + 0.5 * (s == "weakly supported").sum()) / len(s), 3)


# ---------------------------------------------------------------------
# Claude: extraction and judge
# ---------------------------------------------------------------------
CLAIM = {"type": "object", "properties": {
    "quote": {"type": "string"}, "attribute": {"type": "string", "enum": ATTRS}, "value": {"type": "string"},
    "dimension": {"type": "string", "enum": ["all", "tier", "platform", "network", "app_genre"]},
    "slices": {"type": "array", "items": {"type": "string"}},
    "metric": {"type": "string", "enum": list(METRICS)}, "direction": {"type": "string", "enum": ["positive", "negative"]}},
    "required": ["quote", "attribute", "value", "dimension", "slices", "metric", "direction"]}
CLAIMS_TOOL = {"name": "record_claims", "description": "Record every claim about an element's effect.",
               "input_schema": {"type": "object", "properties": {"claims": {"type": "array", "items": CLAIM}},
                                "required": ["claims"]}}
JUDGE_TOOL = {"name": "record_judgement", "description": "Record the rubric scores and the faithfulness check.",
              "input_schema": {"type": "object", "properties": {
                  "scores": {"type": "array", "items": {"type": "object", "properties": {
                      "effect_id": {"type": "string"}, "mentioned": {"type": "boolean"},
                      "direction_correct": {"type": "boolean"},
                      "mechanism": {"type": "string", "enum": ["correct", "partial", "wrong", "absent"]},
                      "fell_for_trap": {"type": "boolean"}, "comment": {"type": "string"}},
                      "required": ["effect_id", "mentioned", "direction_correct", "mechanism", "fell_for_trap", "comment"]}},
                  "plan_faithful": {"type": "boolean"},
                  "faithfulness_issues": {"type": "array", "items": {"type": "string"}}},
                  "required": ["scores", "plan_faithful", "faithfulness_issues"]}}


def call_tool(client, model, system, user, tool):
    messages = [{"role": "user", "content": user}]
    for _ in range(3):
        r = client.messages.create(model=model, max_tokens=16000, system=system, tools=[tool], messages=messages)
        calls = [b for b in r.content if b.type == "tool_use" and b.name == tool["name"]]
        if calls and r.stop_reason != "max_tokens":
            return calls[0].input
        messages.append({"role": "assistant", "content": r.content})
        follow = [{"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                   "content": "Cut off; call the tool again, more concisely."} for b in r.content if b.type == "tool_use"]
        messages.append({"role": "user", "content": follow or f"Please answer by calling {tool['name']}."})
    raise RuntimeError(f"judge did not call {tool['name']}")


def text_only(narr: dict) -> dict:
    """The narrative without its structured guidelines (those are scored in part A)."""
    n = json.loads(json.dumps(narr))
    n["creative_brief"].pop("general_guidelines", None)
    return n


def extract_claims(client, model, narr, levels):
    user = f"""Extract every claim in this text about the EFFECT of a creative attribute value (better/worse, wins/loses,
higher/lower clicks, conversion, user value or RPM), including mechanism claims ("works through conversion" = CVR positive).
Use attribute values from {json.dumps(levels)}. dimension/slices: where the claim is made (tier T1/T2/T3, platform
android/ios, network applovin/google/meta/mintegral/unity, app_genre, or 'all'). metric: CTR (clicks), CVR (conversion),
IPM (installs), RPI (revenue/user value per install), RPM (revenue per impression, or general 'works/wins').
Skip claims about specific creative IDs, apps, budgets or tests.
<text>{json.dumps(text_only(narr), indent=1)}</text>"""
    return call_tool(client, model, "You extract claims precisely and completely; you do not judge them.", user, CLAIMS_TOOL)["claims"]


def judge(client, model, narr, plan):
    cfg = yaml.safe_load(open(GENERATOR / "config.yaml", encoding="utf-8"))
    rubric = [{"id": e["id"], "name": e["name"], "truth": e["description"]} for e in cfg["planted_effects"]]
    plan_facts = {k: plan[k] for k in ("summary",)} | {
        "new_campaigns": [{k: c[k] for k in ("campaign", "weekly_budget", "creatives")} for c in plan["new_campaigns"]],
        "tests": [{k: t[k] for k in ("week", "type", "network", "platform", "geo", "creatives", "budget")} for t in plan["tests"]],
        "briefs": [{k: b[k] for k in ["brief", "kind", "platform"] + ATTRS} for b in plan["briefs"]]}
    user = f"""Judge the narrative.
1. For EACH ground-truth effect: mentioned? direction correct? mechanism: "correct" only if it names the funnel part
   in the truth (clicks / conversion / user value / network hook); "partial" if generic or half right; "wrong" if it
   names a different mechanism; "absent". fell_for_trap only for T6 (claims score_challenge matters) and T7
   (recommends challenge_text for its clicks / treats its CTR as a win); false otherwise.
2. Faithfulness: compare with the plan's facts. plan_faithful = false if the narrative changes, adds or drops any
   action, budget, creative, test or brief, or states a plan fact that is not in the plan. List each issue.
<ground_truth>{json.dumps(rubric, indent=1)}</ground_truth>
<plan_facts>{json.dumps(plan_facts, indent=1, default=str)}</plan_facts>
<narrative>{json.dumps(narr, indent=1)}</narrative>"""
    return call_tool(client, model, "You are a strict evaluator of an AI-written UA plan narrative.", user, JUDGE_TOOL)


def mechanism_score(scores):
    pts = tot = 0.0
    for s in scores:
        if s["effect_id"] in TRAPS:
            pts += 0 if s["fell_for_trap"] else 1; tot += 1
        elif s["effect_id"] in ("T9", "T10"):          # fatigue and network bias: context, not creative briefs
            continue
        else:
            pts += s["mentioned"] + s["direction_correct"] + {"correct": 1, "partial": 0.5}.get(s["mechanism"], 0); tot += 3
    return round(100 * pts / tot, 1) if tot else None


# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default=os.getenv("CLAUDE_JUDGE_MODEL", "claude-sonnet-5-5"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--narrative", default=str(PLAN / "plan_narrative.json"))
    args = ap.parse_args()
    res = json.load(open(args.narrative, encoding="utf-8"))
    narr = res["narrative"]
    plan = json.load(open(PLAN / "plan.json", encoding="utf-8"))
    truth = truth_effects()
    levels = {a: sorted(truth.loc[truth["attribute"] == a, "value"].unique()) for a in ATTRS}

    if args.dry_run:
        from evaluation_v2.eval_narrative_dry_run import FakeJudge
        client, model = FakeJudge(), "dry-run (fake judge)"
    else:
        from dotenv import load_dotenv
        import anthropic
        load_dotenv()
        client, model = anthropic.Anthropic(), args.judge_model

    guides = [label({k: g[k] for k in ("attribute", "value", "dimension", "slices", "metric", "direction")} |
                    {"quote": g["guideline"]}, truth) for g in narr["creative_brief"]["general_guidelines"]]
    print("A. guidelines checked;  B. extracting claims ...")
    claims = [label(c, truth) for c in extract_claims(client, model, narr, levels)]
    print("C. judging ...")
    j = judge(client, model, narr, plan)

    lab = lambda xs: pd.Series([x["label"] for x in xs]).value_counts().to_dict()
    summary = {"timestamp": datetime.now().isoformat(timespec="seconds"), "narrative_model": res.get("model"),
               "prompt_version": res.get("prompt_version"), "judge_model": model,
               "guidelines": len(guides), "guideline_precision": precision([g["label"] for g in guides]),
               "claims": len(claims), "claim_precision": precision([c["label"] for c in claims]),
               "contradicted": sum(x["label"] == "contradicted" for x in guides + claims),
               "mechanism_score": mechanism_score(j["scores"]),
               "traps_failed": sum(s["fell_for_trap"] for s in j["scores"] if s["effect_id"] in TRAPS),
               "plan_faithful": j["plan_faithful"], "faithfulness_issues": len(j["faithfulness_issues"]),
               "input_tokens": res.get("usage", {}).get("input_tokens")}

    out = PLAN / "narrative_eval"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json.dump({"summary": summary, "guidelines": guides, "claims": claims, "judgement": j},
              open(out / f"{stamp}.json", "w", encoding="utf-8"), indent=2, default=str)
    L = ["# Narrative evaluation", "", f"Narrative by {summary['narrative_model']} (prompt {summary['prompt_version']}), "
         f"judged by {model}.", "",
         f"- Guidelines: {len(guides)}, precision **{summary['guideline_precision']}** {lab(guides)}",
         f"- Free-text claims: {len(claims)}, precision **{summary['claim_precision']}** {lab(claims) if claims else ''}",
         f"- Mechanism score **{summary['mechanism_score']}**/100, traps failed {summary['traps_failed']}/2",
         f"- Faithful to the plan: **{j['plan_faithful']}**" + "".join(f"\n  - {x}" for x in j["faithfulness_issues"]),
         "", "## Guidelines and claims that are not fully supported", "",
         "| label | where | claim | true lift by slice |", "|---|---|---|---|"]
    for x in sorted(guides + claims, key=lambda x: x["label"]):
        if x["label"] != "supported":
            truth_s = ", ".join(f"{k} {v:+.1%}" for k, v in x["true_lift_by_slice"].items())
            L.append(f"| {x['label']} | {x['dimension']} {x['slices']} | {x['attribute']}={x['value']} {x['metric']} "
                     f"{x['direction']}: \"{x['quote'][:90]}\" | {truth_s} |")
    L += ["", "## Planted effects", "", "| effect | mentioned | direction | mechanism | trap | comment |", "|---|---|---|---|---|---|"]
    for s in j["scores"]:
        trap = ("FELL FOR IT" if s["fell_for_trap"] else "passed") if s["effect_id"] in TRAPS else ""
        L.append(f"| {s['effect_id']} | {s['mentioned']} | {s['direction_correct']} | {s['mechanism']} | {trap} | {s['comment']} |")
    (out / f"{stamp}.md").write_text("\n".join(L), encoding="utf-8")
    hist = PLAN / "narrative_eval_history.csv"
    old = pd.read_csv(hist) if hist.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([summary])], ignore_index=True).to_csv(hist, index=False)
    print(json.dumps(summary, indent=1))
    print(f"Report: {out / (stamp + '.md')}")


if __name__ == "__main__":
    main()
