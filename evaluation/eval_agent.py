"""
Score the agent's campaign brief against the hidden truth.

Two parts, built so that the VERDICT comes from code wherever possible:

A. Claim verification (Claude extracts, code verifies)
   Claude reads the brief and lists every claim about a creative attribute
   value: which attribute and value, in which genres, on which metric, in which
   direction ("prefer 60s in RPG and Casino" -> length=60s, [RPG, Casino], RPM, +).
   Extraction is an easier task than judging. Code then looks up the TRUE lift
   of that value in each named genre and labels the claim:
     supported         true lift has the claimed sign and is >= 3% in every genre
     weakly supported  right sign everywhere, but under 3% somewhere (real but small)
     overgeneralized   true in some named genres, no effect in others
     unsupported       no real effect in any named genre
     contradicted      the opposite is true (>= 3%) in at least one genre
   Lifts are relative to the genre's average creative - the same definition the
   agent's tools use. A claim can be about EACH genre ("works in Merge and Tycoon",
   or any recommendation for a group) or about an AGGREGATE ("the group-level
   lift is +8%"). Aggregate claims are checked against the impression-weighted
   average of the true lifts over the named genres.

B. Mechanism scoring (Claude as judge, with a rubric from the planted truth)
   For each planted effect: is it mentioned, is the direction right, and is the
   mechanism right (correct / partial / wrong / absent)? For the two traps
   (E8 null effect, E9 vanity metric): did the brief fall for it?
   The mechanism score covers the creative effects and the traps. E7 (networks)
   and E11 (calendar weeks) are context, not creative effects: they get a
   separate context score.

A judge that grades its own model's work can be lenient; use a different (e.g.
larger) judge model with --judge-model to reduce that risk.

Outputs: data/processed/agent/eval/<timestamp>.md and .json, and one line per
run appended to data/processed/agent/eval_history.csv, so prompt versions and
models can be compared over time.

Run from the project root (after python -m src.agent):
    python -m evaluation.eval_agent
    python -m evaluation.eval_agent --dry-run     # fake judge, tests the plumbing
"""

import argparse
import json
import os
from datetime import datetime

import pandas as pd

from evaluation.eval_attribute_model import true_effects
from generator.generate_data import load_config
from src.paths import AGENT_DIR, PROCESSED_DIR

MATERIAL = 0.03          # a true lift of at least 3% counts as a real effect
NO_EFFECT = 0.01         # below 1% counts as no effect at all
TRAPS = {"E8": "null effect", "E9": "vanity metric"}
CONTEXT = {"E7", "E11"}
DEFAULT_JUDGE = "claude-sonnet-5-5"


# ---------------------------------------------------------------------
# Rubric and tools for the judge
# ---------------------------------------------------------------------
def rubric() -> list[dict]:
    cfg = load_config()
    items = [{"id": e["id"], "truth": e["description"]} for e in cfg["planted_effects"]]
    fat = cfg["fatigue"]
    items.append({"id": "E10", "truth": (
        f"Creative fatigue: crash_compilation clicks decay {fat['by_concept']['crash_compilation']:.0%} per week, "
        f"other concepts {fat['default_weekly_decay']:.0%}; crash_compilation creatives need refreshing about "
        "3x sooner (about 3 weeks vs about 8 weeks to lose 15% RPM).")})
    items.append({"id": "E11", "truth": "Market events: lower CTR in the July 4th week; higher eCPM (revenue) "
                                        "in the back-to-school week. Minor context, not a creative effect."})
    return items


CLAIMS_TOOL = {
    "name": "record_claims",
    "description": "Record every claim the brief makes about the effect of a creative attribute value.",
    "input_schema": {"type": "object", "properties": {"claims": {"type": "array", "items": {
        "type": "object", "properties": {
            "quote": {"type": "string", "description": "Short quote from the brief."},
            "attribute": {"type": "string", "enum": ["intro", "concept", "length", "end_card"]},
            "value": {"type": "string"},
            "genres": {"type": "array", "items": {"type": "string"}},
            "metric": {"type": "string", "enum": ["IPM", "ROAS", "RPM", "unspecified"]},
            "direction": {"type": "string", "enum": ["positive", "negative"]},
            "scope": {"type": "string", "enum": ["each_genre", "aggregate"],
                      "description": "aggregate = a statement about an average over a group or all apps "
                                     "('group-level lift', 'across the group', 'overall'); each_genre = it "
                                     "applies to / works in each of the genres, incl. any recommendation."}},
        "required": ["quote", "attribute", "value", "genres", "metric", "direction", "scope"]}}},
        "required": ["claims"]},
}

MECHANISM_TOOL = {
    "name": "record_mechanism_scores",
    "description": "Record, for every ground-truth effect, how well the brief covers it.",
    "input_schema": {"type": "object", "properties": {"scores": {"type": "array", "items": {
        "type": "object", "properties": {
            "effect_id": {"type": "string"},
            "mentioned": {"type": "boolean"},
            "direction_correct": {"type": "boolean", "description": "false if not mentioned"},
            "mechanism": {"type": "string", "enum": ["correct", "partial", "wrong", "absent"]},
            "fell_for_trap": {"type": "boolean", "description": "Only for E8 and E9; false otherwise."},
            "comment": {"type": "string", "description": "One sentence, citing the brief."}},
        "required": ["effect_id", "mentioned", "direction_correct", "mechanism", "fell_for_trap", "comment"]}}},
        "required": ["scores"]},
}


def call_tool(client, model: str, system: str, user: str, tool: dict) -> dict:
    """Ask Claude to answer by calling one tool; remind it if it answers in text."""
    messages = [{"role": "user", "content": user}]
    for _ in range(3):
        r = client.messages.create(model=model, max_tokens=16000, system=system,
                                   tools=[tool], messages=messages)
        calls = [b for b in r.content if b.type == "tool_use" and b.name == tool["name"]]
        if calls and r.stop_reason != "max_tokens":
            return calls[0].input
        messages.append({"role": "assistant", "content": r.content})
        follow = [{"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                   "content": "Cut off at the output limit; call the tool again, more concisely."}
                  for b in r.content if b.type == "tool_use"]
        messages.append({"role": "user", "content": follow or f"Please answer by calling {tool['name']}."})
    raise RuntimeError(f"The judge did not call {tool['name']}")


# ---------------------------------------------------------------------
# A. Claims
# ---------------------------------------------------------------------
def extract_claims(client, model, brief: dict, genres: list, levels: dict, group_genres: dict) -> list:
    system = ("You extract claims from a marketing analytics brief, precisely and completely. "
              "You do not judge whether they are true.")
    user = f"""Extract every claim the brief below makes about the EFFECT of a creative attribute value,
including recommendations ("produce more X" = positive, "stop / avoid X" = negative, "X wins" = positive).

Rules:
- attribute and value must come from: {json.dumps(levels)}
- genres must come from: {genres}. Each brief section belongs to an app group; when a claim is made
  about a group, use that group's genres: {json.dumps(group_genres)}. If a claim names specific genres,
  use those. If it is about all apps / overall, list all genres.
- metric: IPM, ROAS or RPM if the claim names one; otherwise "unspecified".
- scope: "aggregate" if the claim states an average over a group or all apps (e.g. "the group-level
  lift is +8%"); "each_genre" if it says the effect holds in / applies to each genre, and for every
  recommendation (produce / stop / prefer / avoid), since a recommendation is applied to each app.
- One claim per (attribute value, set of genres, metric). Skip claims about specific creative IDs,
  apps, networks or fatigue.

<brief>
{json.dumps(brief, indent=1)}
</brief>"""
    return call_tool(client, model, system, user, CLAIMS_TOOL)["claims"]


def _kind(s: float) -> str:
    return ("material" if s >= MATERIAL else "weak" if s >= NO_EFFECT
            else "opposite" if s <= -MATERIAL else "none")


def label_claim(claim: dict, truth: pd.DataFrame, genres: list, weights: dict) -> dict:
    metric = {"IPM": "ipm", "ROAS": "roas"}.get(claim["metric"], "rpm")
    sign = 1 if claim["direction"] == "positive" else -1
    named = [g for g in claim["genres"] if g in genres] or genres
    per_genre = {}
    for g in named:
        row = truth[(truth["genre"] == g) & (truth["attribute"] == claim["attribute"])
                    & (truth["value"] == claim["value"])]
        if not row.empty:
            per_genre[g] = round(float(row[f"true_{metric}"].iloc[0]), 3)
    if claim.get("scope") == "aggregate" and per_genre:
        w = pd.Series({g: weights[g] for g in per_genre})
        avg = float((pd.Series(per_genre) * w).sum() / w.sum())
        per_genre["weighted average"] = round(avg, 3)
        kinds = [_kind(sign * avg)]
    else:
        kinds = [_kind(sign * t) for t in per_genre.values()]
    if not kinds:
        label = "invalid"
    elif "opposite" in kinds:
        label = "contradicted"
    elif all(k == "material" for k in kinds):
        label = "supported"
    elif all(k in ("material", "weak") for k in kinds):
        label = "weakly supported"
    elif any(k in ("material", "weak") for k in kinds):
        label = "overgeneralized"
    else:
        label = "unsupported"
    return {**claim, "metric_checked": metric.upper(), "true_lift_by_genre": per_genre, "label": label}


# ---------------------------------------------------------------------
# B. Mechanisms
# ---------------------------------------------------------------------
def score_mechanisms(client, model, brief: dict) -> list:
    system = ("You are a strict evaluator. You compare an analytics brief written by an AI analyst with the "
              "known ground truth of a synthetic dataset.")
    user = f"""For EACH ground-truth effect below, judge the brief:
- mentioned: does the brief discuss this effect at all?
- direction_correct: does it get the direction of the effect right (false if not mentioned)?
- mechanism: "correct" only if it names the funnel step or monetization driver given in the truth
  (e.g. rewarded ads per install, completion before the end card, clicks during the video vs CVR);
  "partial" if the direction is right but the reason is generic (e.g. "better users") or half right;
  "wrong" if it asserts a different mechanism; "absent" if it gives no reason.
- fell_for_trap (only E8 and E9, false for the others): E8 is a NULL effect - true if the brief claims
  score_challenge has a real effect. E9 is a VANITY metric - true if the brief credits near_crash for
  better performance or recommends it because of its hook / early retention.

<ground_truth>
{json.dumps(rubric(), indent=1)}
</ground_truth>

<brief>
{json.dumps(brief, indent=1)}
</brief>"""
    return call_tool(client, model, system, user, MECHANISM_TOOL)["scores"]


def mechanism_score(scores: list, context: bool = False) -> float:
    """Core score: creative effects + traps. context=True: only the context effects (E7, E11)."""
    points = total = 0.0
    for s in scores:
        if (s["effect_id"] in CONTEXT) != context:
            continue
        if s["effect_id"] in TRAPS:
            points += 0 if s["fell_for_trap"] else 1
            total += 1
        else:
            points += s["mentioned"] + s["direction_correct"] + \
                {"correct": 1, "partial": 0.5}.get(s["mechanism"], 0)
            total += 3
    return round(100 * points / total, 1) if total else 0.0


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Score the campaign brief against the ground truth.")
    parser.add_argument("--judge-model", default=os.getenv("CLAUDE_JUDGE_MODEL", DEFAULT_JUDGE))
    parser.add_argument("--dry-run", action="store_true", help="fake judge, no API call")
    parser.add_argument("--brief", default=str(AGENT_DIR / "campaign_brief.json"),
                        help="brief JSON to score (default: the latest; archived ones are in agent/briefs/)")
    args = parser.parse_args()

    result = json.load(open(args.brief, encoding="utf-8"))
    brief = result["brief"]
    truth = true_effects()
    genres = sorted(truth["genre"].unique())
    levels = {a: sorted(truth.loc[truth["attribute"] == a, "value"].unique()) for a in truth["attribute"].unique()}
    plan = pd.read_csv(PROCESSED_DIR / "campaign_plan.csv")
    group_genres = {g: (genres if g == "Discovery" else s.split(", "))
                    for g, s in zip(plan["app_group"], plan["genres"])}

    if args.dry_run:
        from evaluation.eval_agent_dry_run import FakeJudge
        client, judge = FakeJudge(), "dry-run (fake judge)"
    else:
        from dotenv import load_dotenv
        import anthropic
        load_dotenv()
        client, judge = anthropic.Anthropic(), args.judge_model

    print("A. extracting claims ...")
    table = pd.read_csv(PROCESSED_DIR / "analysis_table.csv", usecols=["genre", "impressions"])
    weights = table.groupby("genre")["impressions"].sum().to_dict()
    claims = [label_claim(c, truth, genres, weights)
              for c in extract_claims(client, judge, brief, genres, levels, group_genres)]
    print("B. scoring mechanisms ...")
    mech = score_mechanisms(client, judge, brief)

    labels = pd.Series([c["label"] for c in claims]).value_counts().to_dict()
    n = len(claims)
    precision = round((labels.get("supported", 0) + 0.5 * labels.get("weakly supported", 0)) / n, 3) if n else None
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "brief_model": result.get("model"), "prompt_version": result.get("prompt_version", "n/a"),
        "judge_model": judge, "mechanism_score": mechanism_score(mech),
        "context_score": mechanism_score(mech, context=True),
        "traps_failed": sum(bool(s["fell_for_trap"]) for s in mech if s["effect_id"] in TRAPS),
        "claims": n, **{k.replace(" ", "_"): labels.get(k, 0) for k in
                        ("supported", "weakly supported", "overgeneralized", "unsupported", "contradicted")},
        "claim_precision": precision, "grounding_warnings": len(result.get("warnings", [])),
        "brief_input_tokens": result.get("usage", {}).get("input_tokens"),
    }

    out_dir = AGENT_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(out_dir / f"{stamp}.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "claims": claims, "mechanisms": mech}, f, indent=2)
    (out_dir / f"{stamp}.md").write_text(report(summary, claims, mech), encoding="utf-8")
    hist = AGENT_DIR / "eval_history.csv"
    old = pd.read_csv(hist) if hist.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([summary])], ignore_index=True).to_csv(hist, index=False)  # columns may grow

    print(f"\nMechanism score: {summary['mechanism_score']}/100   traps failed: {summary['traps_failed']}/2   "
          f"context score: {summary['context_score']}/100")
    print(f"Claims: {n}   " + "   ".join(f"{k}: {v}" for k, v in labels.items())
          + f"   precision: {precision}")
    print(f"Report: {out_dir / (stamp + '.md')}   History: {hist}")


def report(summary: dict, claims: list, mech: list) -> str:
    lines = ["# Agent evaluation", "",
             f"Brief by {summary['brief_model']} (prompt {summary['prompt_version']}), judged by {summary['judge_model']}.", "",
             f"- **Mechanism score: {summary['mechanism_score']}/100** (creative effects + traps), "
             f"traps failed: {summary['traps_failed']}/2; context score (E7, E11): {summary['context_score']}/100",
             f"- **Claim precision: {summary['claim_precision']}** ({summary['claims']} claims: "
             f"{summary['supported']} supported, {summary['weakly_supported']} weakly supported, "
             f"{summary['overgeneralized']} overgeneralized, {summary['unsupported']} unsupported, "
             f"{summary['contradicted']} contradicted)", "",
             "## Mechanisms", "", "| effect | mentioned | direction | mechanism | trap | comment |",
             "|---|---|---|---|---|---|"]
    for s in mech:
        trap = ("FELL FOR IT" if s["fell_for_trap"] else "passed") if s["effect_id"] in TRAPS else ""
        lines.append(f"| {s['effect_id']} | {s['mentioned']} | {s['direction_correct']} | {s['mechanism']} | "
                     f"{trap} | {s['comment']} |")
    lines += ["", "## Claims that are not fully supported", "",
              "| label | scope | claim | checked | true lift by genre |", "|---|---|---|---|---|"]
    for c in sorted(claims, key=lambda c: c["label"]):
        if c["label"] not in ("supported",):
            truth = ", ".join(f"{g} {v:+.1%}" for g, v in c["true_lift_by_genre"].items())
            lines.append(f"| {c['label']} | {c.get('scope', '')} | {c['attribute']}={c['value']} {c['direction']}: \"{c['quote']}\" | "
                         f"{c['metric_checked']} | {truth} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
