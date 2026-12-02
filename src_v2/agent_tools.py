"""
Tools for the v3 plan agent. All READ-ONLY and DETERMINISTIC: they return numbers from the
analysis (outputs_v3) and the rule-based plan (outputs_v3/plan/plan.json). Claude chooses what
to look at and writes the narrative; it never computes or decides.

Percentages are returned already x100 (14.6 = +14.6%), indices as numbers (1.25 = 25% above average).
"""

import json
from functools import lru_cache

import pandas as pd

from src_v2.load import ATTRS
from src_v2.paths import DATA, OUT

MIN_LIFT = 0.05


@lru_cache
def _plan() -> dict:
    return json.load(open(OUT / "plan" / "plan.json", encoding="utf-8"))


@lru_cache
def _csv(path: str) -> pd.DataFrame:
    return pd.read_csv(OUT / path if not path.startswith("data:") else DATA / path[5:])


def _pct(x, nd=1):
    return None if pd.isna(x) else round(float(x) * 100, nd)


def _err(msg):
    return {"error": msg}


# ---------------------------------------------------------------------
def get_plan_overview() -> dict:
    p = _plan()
    r = p["rules"]
    return {"summary": p["summary"],
            "rules": {
                "remove": f"expected 4-week RPM (incl. wear-out) < {r['remove_below']}x the campaign's best, "
                          f"running >= {r['min_weeks_running']} weeks, >= {r['min_spend_share']:.0%} of the campaign's spend",
                "add": f"T1 campaigns only creatives validated in a US test; T2/T3 also screen passers; "
                       f"max {r['max_adds']} per campaign, max {r['max_creatives']} creatives",
                "block": f"source apps with RPM index < {r['block_rpm']} and >= {r['block_min_installs']:,} installs",
                "new_campaigns": f"worldwide whitelists of the best app genres; max {r['max_new_campaigns']}, "
                                 f"max {r['max_extra_spend_share']:.0%} extra weekly spend, >= ${r['min_campaign_budget']:,}/week",
                "tests": f"${r['test_budget']:,} per 4 weeks; US validations ${r['validation_usd']['android']:,} (Android) / "
                         f"${r['validation_usd']['ios']:,} (iOS) per creative; screens ${r['screen_usd']} per creative",
                "out_of_scope": "ROAS targets and budgets of existing campaigns (the team's weekly rule)"},
            "notes": ["RPM = D7 revenue per 1,000 impressions = IPM x revenue per install; it is what ROAS campaigns pay for.",
                      "RPM indices compare a creative with the average creative in the same contexts (1.00 = average).",
                      "Decisions in the plan come from fixed rules; the narrative explains them and must not change them."]}


def get_campaign_changes(action: str | None = None) -> dict:
    ch = pd.DataFrame(_plan()["campaign_changes"])
    if ch.empty:
        return {"changes": []}
    if action:
        if action not in ("add", "remove"):
            return _err("action must be 'add' or 'remove'")
        ch = ch[ch["action"] == action]
    by = (ch.groupby(["action", "creative"]).agg(campaigns=("campaign", "count"),
                                                  tiers=("tier", lambda x: ", ".join(sorted(set(x)))),
                                                  mean_expected_rpm_4w=("expected_rpm_4w", "mean"))
          .reset_index().sort_values("campaigns", ascending=False))
    cr = _csv("data:creatives.csv").set_index("creative")
    by["attributes"] = [", ".join(cr.loc[c, a] for a in ATTRS) for c in by["creative"]]
    by["mean_expected_rpm_4w"] = by["mean_expected_rpm_4w"].round(2)
    return {"note": "Grouped by creative across campaigns. expected_rpm_4w = expected RPM index over the next 4 weeks, "
                    "incl. wear-out.", "by_creative": by.head(20).to_dict("records"),
            "examples": ch.head(6)[["campaign", "action", "creative", "reason"]].to_dict("records"),
            "totals": ch.groupby(["action", "tier"]).size().rename("n").reset_index().to_dict("records")}


def get_app_blocks_and_genres() -> dict:
    g = _csv("genre_summary.csv")
    b = pd.DataFrame(_plan()["app_blocks"])
    return {"genres": [{"genre": r["app_genre"], "apps": int(r["apps"]), "ipm_index": round(r["ipm_index"], 2),
                        "revenue_per_install_index": round(r["rpi_index"], 2), "rpm_index": round(r["rpm_index"], 2),
                        "rpm_ci90": [round(r["rpm_lo"], 2), round(r["rpm_hi"], 2)]} for _, r in g.iterrows()],
            "blocks": {"count": len(b),
                       "by_genre": b.groupby("app_genre").size().to_dict() if len(b) else {},
                       "worst": b.head(5)[["network", "source_app", "app_genre", "rpm_index", "reason"]].round(2).to_dict("records") if len(b) else []}}


def get_new_campaigns() -> dict:
    p = _plan()
    return {"proposed": p["new_campaigns"], "all_candidates": p["new_campaign_candidates"],
            "note": "Candidates not proposed failed the rules (predicted ROAS below the starting target, or less than "
                    "$1,500/week of inventory). excluded_creatives: not used because part 1 removes them from existing "
                    "campaigns on the same platform."}


def get_tests() -> dict:
    return {"tests": _plan()["tests"],
            "note": "detectable_rpm_difference = smallest RPM difference a test detects with 80% power, "
                    "from this year's revenue noise."}


def get_briefs() -> dict:
    b = pd.DataFrame(_plan()["briefs"])
    b["pred_t1_rpm_vs_average_pct"] = ((b["pred_t1_rpm"] - 1) * 100).round(1)
    tax = _csv("data:creatives.csv")
    desc = {}
    for a in ATTRS:
        for v in tax[a].unique():
            row = tax[tax[a] == v].iloc[0]["description"]
            desc[f"{a}={v}"] = row
    return {"briefs": b[["brief", "kind", "platform"] + ATTRS + ["pred_t1_rpm_vs_average_pct", "weak_elements", "why"]].to_dict("records"),
            "example_descriptions": {k: v for k, v in list(desc.items())[:20]},
            "note": "Predictions combine this year's element effects for T1 and the platform (an approximation)."}


def get_element_effects(dimension: str = "all", slice: str = "all", attribute: str | None = None) -> dict:
    e = _csv("element_effects.csv")
    e = e[(e["dimension"] == dimension) & (e["slice"] == slice)]
    if attribute:
        e = e[e["attribute"] == attribute]
    if e.empty:
        dims = _csv("element_effects.csv")[["dimension", "slice"]].drop_duplicates()
        return _err(f"No rows. Valid (dimension, slice) pairs: {dims.values.tolist()}")
    rows = [{"attribute": r["attribute"], "value": r["value"],
             **{f"{m}_lift_pct": _pct(r[f"{m}_lift"]) for m in ("ctr", "cvr", "ipm", "rpi", "rpm")},
             "rpm_ci90_pct": [_pct(r["rpm_lo"]), _pct(r["rpm_hi"])]} for _, r in e.iterrows()]
    return {"note": "Element effects (other attributes fixed), vs. the average value of the same attribute. "
                    "ctr=clicks, cvr=conversion, rpi=user value, rpm=revenue per impression.", "effects": rows}


def get_test_funnel() -> dict:
    t = _csv("tests_vs_reality.csv")
    out = []
    for stage, g in t.groupby("stage"):
        p, f = g[g["passed"]], g[~g["passed"]]
        out.append({"stage": stage, "decides_for": "T1 campaigns" if stage == "validation" else "T2/T3 campaigns",
                    "tested": len(g), "passed": len(p),
                    "passed_and_better_in_campaigns_pct": _pct(p["better_in_campaigns"].mean(), 0),
                    "rejected_but_better_in_campaigns_pct": _pct(f["better_in_campaigns"].mean(), 0)})
    conc = (t.groupby(["stage", "concept"]).agg(n=("creative", "count"), pass_rate=("passed", "mean"),
                                                 t1_rpm_est=("t1_rpm_est", "median")).reset_index().round(2))
    return {"stages": out, "by_concept": conc.to_dict("records"),
            "note": "'really better' compares the test verdict with the creative's performance in ROAS campaigns "
                    "(measured, or estimated for creatives that never ran there)."}


def get_creative_info(creative_ids: list) -> dict:
    cr = _csv("data:creatives.csv").set_index("creative")
    ts = _csv("creative_tier_scores.csv")
    fat = _csv("fatigue.csv").set_index("concept")
    out = []
    for c in creative_ids[:10]:
        if c not in cr.index:
            out.append({"creative": c, "error": "unknown creative"}); continue
        s = ts[ts["creative"] == c].set_index("tier")
        out.append({"creative": c, **{a: cr.loc[c, a] for a in ATTRS}, "launch_week": cr.loc[c, "launch_week"],
                    "description": cr.loc[c, "description"],
                    "rpm_index_by_tier": {t: round(float(s.loc[t, "rpm"]), 2) for t in s.index},
                    "measured_in_tier": {t: bool(s.loc[t, "ran_there"]) for t in s.index},
                    "concept_weekly_rpm_change_pct": _pct(fat.loc[cr.loc[c, "concept"], "rpm_weekly"], 1)})
    return {"creatives": out}


def check_claim(attribute: str, value: str, dimension: str, slices: list, metric: str = "RPM",
                direction: str = "positive") -> dict:
    """Does an element effect hold (>= 5% in the claimed direction, 90% interval excluding 0) in EACH slice?"""
    e = _csv("element_effects.csv")
    m = metric.lower()
    if m not in ("ctr", "cvr", "ipm", "rpi", "rpm"):
        return _err("metric must be CTR, CVR, IPM, RPI or RPM")
    sign = 1 if direction == "positive" else -1
    res, ok = {}, True
    for sl in slices:
        r = e[(e["dimension"] == dimension) & (e["slice"] == sl) & (e["attribute"] == attribute) & (e["value"] == value)]
        if r.empty:
            return _err(f"No estimate for {attribute}={value} in {dimension}={sl}")
        lift, lo, hi = (float(r[f"{m}_{k}"].iloc[0]) for k in ("lift", "lo", "hi"))
        holds = sign * lift >= MIN_LIFT and (lo > 0 if sign > 0 else hi < 0)
        ok &= holds
        res[sl] = {"lift_pct": _pct(lift), "ci90_pct": [_pct(lo), _pct(hi)], "holds": holds}
    return {"claim": f"{attribute}={value} {direction} on {metric} in {dimension} {slices}",
            "overall": "holds in every slice" if ok else "does not hold everywhere", "by_slice": res}


TOOL_FUNCTIONS = {f.__name__: f for f in (get_plan_overview, get_campaign_changes, get_app_blocks_and_genres,
                                          get_new_campaigns, get_tests, get_briefs, get_element_effects,
                                          get_test_funnel, get_creative_info, check_claim)}

_S = lambda props=None, req=None: {"type": "object", "properties": props or {}, **({"required": req} if req else {})}
TOOL_SCHEMAS = [
    {"name": "get_plan_overview", "input_schema": _S(),
     "description": "The plan's summary counts, the rules that produced it, and what is out of scope. Call this first."},
    {"name": "get_campaign_changes", "input_schema": _S({"action": {"type": "string", "enum": ["add", "remove"]}}),
     "description": "Part 1: creatives to remove from / add to existing ROAS campaigns, grouped by creative (how many "
                    "campaigns, which tiers, expected 4-week RPM), with example reasons."},
    {"name": "get_app_blocks_and_genres", "input_schema": _S(),
     "description": "Source-app genres (IPM, user value and RPM indices with 90% intervals) and the apps to block."},
    {"name": "get_new_campaigns", "input_schema": _S(),
     "description": "Part 2: proposed worldwide whitelist campaigns, and all candidates with why the others failed."},
    {"name": "get_tests", "input_schema": _S(),
     "description": "Part 3: every test of the next 4 weeks: type, network, platform, geo, creatives, budget, the "
                    "smallest RPM difference it can detect, hypothesis and decision rule."},
    {"name": "get_briefs", "input_schema": _S(),
     "description": "Part 3: the new creative briefs (best bets and learning), with attributes, predicted T1 RPM and "
                    "the reason; plus descriptions of what attribute values look like."},
    {"name": "get_element_effects", "input_schema": _S({
        "dimension": {"type": "string", "enum": ["all", "tier", "platform", "network", "app_genre"]},
        "slice": {"type": "string", "description": "e.g. 'all', 'T1', 'android', 'meta', 'Merge'"},
        "attribute": {"type": "string", "enum": ATTRS}}),
     "description": "This year's element effects (other attributes fixed) on CTR, CVR, IPM, user value (RPI) and "
                    "RPM for one slice, with RPM intervals. Use it to explain WHY a brief or a change makes sense."},
    {"name": "get_test_funnel", "input_schema": _S(),
     "description": "How well this year's screens and US validations picked creatives, overall and by concept."},
    {"name": "get_creative_info", "input_schema": _S({"creative_ids": {"type": "array", "items": {"type": "string"}}}, ["creative_ids"]),
     "description": "Attributes, description, RPM index per tier (measured or predicted) and wear-out of up to 10 creatives."},
    {"name": "check_claim", "input_schema": _S({
        "attribute": {"type": "string", "enum": ATTRS}, "value": {"type": "string"},
        "dimension": {"type": "string", "enum": ["all", "tier", "platform", "network", "app_genre"]},
        "slices": {"type": "array", "items": {"type": "string"}},
        "metric": {"type": "string", "enum": ["CTR", "CVR", "IPM", "RPI", "RPM"]},
        "direction": {"type": "string", "enum": ["positive", "negative"]}},
        ["attribute", "value", "dimension", "slices", "metric", "direction"]),
     "description": "Checks whether an element effect holds (>= 5% in the claimed direction, 90% interval excluding "
                    "0) in EACH listed slice. Every general guideline you submit is validated with exactly this check."},
]

GUIDELINE = {"type": "object", "properties": {
    "attribute": {"type": "string", "enum": ATTRS}, "value": {"type": "string"},
    "dimension": {"type": "string", "enum": ["all", "tier", "platform", "network", "app_genre"]},
    "slices": {"type": "array", "items": {"type": "string"}},
    "metric": {"type": "string", "enum": ["CTR", "CVR", "IPM", "RPI", "RPM"]},
    "direction": {"type": "string", "enum": ["positive", "negative"]},
    "guideline": {"type": "string", "description": "One sentence for creative producers, with the numbers."}},
    "required": ["attribute", "value", "dimension", "slices", "metric", "direction", "guideline"]}

SUBMIT_SCHEMA = {
    "name": "submit_plan_narrative",
    "description": "Submit the plan narrative. It is validated (all briefs covered, guidelines checked, every number "
                   "must come from a tool result); if rejected, fix the listed problems and submit again.",
    "input_schema": {"type": "object", "properties": {
        "plan_summary": {"type": "object", "properties": {
            "headline": {"type": "string", "description": "One sentence: what this plan does and why."},
            "key_actions": {"type": "array", "items": {"type": "string"}, "description": "3-6 bullet points"},
            "why_now": {"type": "string", "description": "3-5 sentences linking the plan to this year's findings."},
            "risks": {"type": "array", "items": {"type": "string"}}},
            "required": ["headline", "key_actions", "why_now", "risks"]},
        "sections": {"type": "object", "properties": {
            "campaign_changes": {"type": "string"}, "new_campaigns": {"type": "string"}, "tests": {"type": "string"}},
            "required": ["campaign_changes", "new_campaigns", "tests"]},
        "creative_brief": {"type": "object", "properties": {
            "intro": {"type": "string"},
            "briefs": {"type": "array", "items": {"type": "object", "properties": {
                "brief": {"type": "string", "description": "NEW_01 ..."},
                "title": {"type": "string"},
                "what_to_make": {"type": "string", "description": "2-4 sentences a producer can act on."},
                "why": {"type": "string", "description": "The evidence, with numbers; hypotheses labelled as such."}},
                "required": ["brief", "title", "what_to_make", "why"]}},
            "general_guidelines": {"type": "array", "items": GUIDELINE}},
            "required": ["intro", "briefs", "general_guidelines"]},
        "caveats": {"type": "array", "items": {"type": "string"}}},
        "required": ["plan_summary", "sections", "creative_brief", "caveats"]},
}
