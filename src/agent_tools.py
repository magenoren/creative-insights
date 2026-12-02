"""
Tools the agent can call. Every tool is READ-ONLY and DETERMINISTIC: it returns
numbers computed by the statistical pipeline, never anything the model made up.

The agent decides WHICH tools to call and WHAT to ask (e.g. "show me the funnel
for intro in Hypercasual"); the numbers always come from here.

Percentages are returned already multiplied by 100 (14.6 means +14.6%), so the
model never has to convert fractions - a common source of LLM arithmetic slips.
"""

import re
from functools import lru_cache

import pandas as pd

from src.paths import PROCESSED_DIR, RAW_DIR

ATTRS = ["intro", "concept", "length", "end_card"]

METHOD_NOTES = [
    "An index compares a creative with the average creative in the same app and network; "
    "lifts are relative to the average creative of the group or genre.",
    "RPM = D7 revenue per 1,000 impressions = IPM x revenue per install. It is the ranking metric "
    "because ROAS campaigns bid per impression on predicted revenue: it combines scale and user quality.",
    "Per-app ROAS differences between creatives were too noisy to identify (about 400 installs per "
    "creative per app); ROAS effects are measured by pooling all apps of a genre.",
    "Data: creative-testing campaigns with CPI bidding, US Android, two networks, 13 weeks. "
    "90% intervals come from a bootstrap over apps.",
    "Creative effects are estimated at launch (creative age 0). Fatigue (weekly change by concept) is "
    "estimated separately, assuming no market-wide trend except the listed calendar event weeks.",
    "Out-of-time validation: the model was refit on the first 9 weeks and asked to rank creatives in the "
    "last 4 weeks (see get_model_validation).",
    "The funnel: impression -> watched 25% (hook rate) -> completed (completion rate) -> clicks during the "
    "video (video CTR, per impression) or on the end card (end-card CTR, per completed view) -> install. "
    "The MMP reports total installs only, so CVR cannot be split by click type. D7 revenue = rewarded + "
    "interstitial ad impressions x eCPM.",
    "The 4 creatives per group were selected by the statistical pipeline (top group RPM, with a soft "
    "rule of max 2 per concept unless diversifying costs more than 5% RPM).",
]


# ---------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------
@lru_cache
def _csv(name: str, folder: str = "processed") -> pd.DataFrame:
    return pd.read_csv((PROCESSED_DIR if folder == "processed" else RAW_DIR) / name)


def _pct(x, nd: int = 1):
    return None if pd.isna(x) else round(float(x) * 100, nd)


def _index_ci_to_pct(ci: str) -> list:
    """'[1.34, 1.40]' (index) -> [34.0, 40.0] (% vs. average)."""
    lo, hi = (float(v) for v in re.findall(r"-?\d+\.\d+", ci))
    return [round((lo - 1) * 100, 1), round((hi - 1) * 100, 1)]


def _groups() -> list:
    return _csv("campaign_plan.csv")["app_group"].tolist()


def _group_genres(app_group: str) -> list:
    row = _csv("campaign_plan.csv").set_index("app_group").loc[app_group]
    if app_group == "Discovery":
        return sorted(_csv("analysis_table.csv")["genre"].dropna().unique())
    return row["genres"].split(", ")


def _error(msg: str) -> dict:
    return {"error": msg}


# ---------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------
def get_overview() -> dict:
    plan = _csv("campaign_plan.csv")
    apps = _csv("campaign_plan_apps.csv")
    table = _csv("analysis_table.csv").merge(apps[["app_id", "app_group"]], on="app_id")
    hist = table.groupby(["app_group", "network"]).apply(
        lambda d: d["revenue_d7"].sum() / d["cost"].sum(), include_groups=False)
    groups = []
    for _, p in plan.iterrows():
        g = p["app_group"]
        groups.append({
            "app_group": g,
            "genres": _group_genres(g) if g != "Discovery" else "unmatched and new apps",
            "n_apps": int(p["n_apps"]),
            "install_share_pct": _pct(p["install_share"]),
            "genre_roas_d7_range": p["genre_roas_range"] if isinstance(p["genre_roas_range"], str) else None,
            "historical_roas_d7_pct_by_network": {n: _pct(v) for n, v in hist.loc[g].items()},
            "creatives_in_order": [p[f"creative_{i}"] for i in range(1, 5)],
            "selection_rpm_vs_avg_creative_pct": round((p["rpm_of_selection"] - 1) * 100, 1),
        })
    return {"groups": groups, "method_notes": METHOD_NOTES}


def get_group_details(app_group: str) -> dict:
    if app_group not in _groups():
        return _error(f"Unknown app_group. Valid values: {_groups()}")
    desc = _csv("creatives.csv", "raw").set_index("creative_id")["description"]
    cr = _csv("campaign_plan_creatives.csv")
    cr = cr[cr["app_group"] == app_group]
    creatives = [{
        "rank": int(c["rank"]), "creative_id": c["creative_id"],
        **{a: c[a] for a in ATTRS},
        "description": desc[c["creative_id"]],
        "rpm_vs_group_avg_pct": round((c["rpm_index"] - 1) * 100, 1),
        "rpm_ci90_pct": _index_ci_to_pct(c["rpm_ci90"]),
        "ipm_vs_group_avg_pct": round((c["ipm_index"] - 1) * 100, 1),
        "roas_vs_group_avg_pct": round((c["roas_index"] - 1) * 100, 1),
        "selection_stability_pct": _pct(c["selection_stability"], 0),
        "rpm_weekly_change_from_fatigue_pct": _pct(c["rpm_weekly_change"]),
        "refresh_after_weeks": None if pd.isna(c["refresh_after_weeks"]) else float(c["refresh_after_weeks"]),
    } for _, c in cr.iterrows()]

    rec = _csv("campaign_recommendations.csv")
    rec = rec[rec["app_group"] == app_group]
    recommendations = [{
        "action": r["action"], "attribute": r["attribute"], "value": r["value"],
        "rpm_lift_pct": _pct(r["rpm_lift"]), "rpm_ci90": r["rpm_ci90"],
        "ipm_lift_pct": _pct(r["ipm_lift"]), "roas_lift_pct": _pct(r["roas_lift"]),
    } for _, r in rec.iterrows()]

    apps = _csv("campaign_plan_apps.csv")
    apps = apps[apps["app_group"] == app_group]
    genre_mix = (apps.groupby("genre")["installs"].sum() / apps["installs"].sum()).sort_values(ascending=False)
    flagged = apps[apps["flag"] == "low_roas"]
    return {
        "app_group": app_group,
        "genre_install_mix_pct": {g: _pct(v) for g, v in genre_mix.items()},
        "creatives": creatives,
        "recommendations": recommendations,
        "top_apps_by_installs": [{"app": a["app_id"], "genre": None if pd.isna(a["genre"]) else a["genre"],
                                  "installs": int(a["installs"]), "roas_d7_pct": _pct(a["roas_d7"]),
                                  "excluded_low_roas": a["flag"] == "low_roas"}
                                 for _, a in apps.head(10).iterrows()],
        "apps_excluded_low_roas": {"count": len(flagged),
                                   "examples": flagged["app_id"].head(5).tolist()},
    }


def get_attribute_effects(genre: str | None = None, attribute: str | None = None) -> dict:
    eff = _csv("attribute_effects.csv")
    if genre:
        if genre not in set(eff["genre"]):
            return _error(f"Unknown genre. Valid values: {sorted(eff['genre'].unique())}")
        eff = eff[eff["genre"] == genre]
    if attribute:
        if attribute not in ATTRS:
            return _error(f"Unknown attribute. Valid values: {ATTRS}")
        eff = eff[eff["attribute"] == attribute]
    rows = [{
        "genre": r["genre"], "attribute": r["attribute"], "value": r["value"],
        **{f"{m}_lift_pct": _pct(r[f"{m}_lift"]) for m in ("ipm", "roas", "rpm")},
        **{f"{m}_ci90_pct": [_pct(r[f"{m}_lo"]), _pct(r[f"{m}_hi"])] for m in ("ipm", "roas", "rpm")},
    } for _, r in eff.iterrows()]
    return {"note": "Lift vs. the genre's average creative; genre 'ALL' = install-weighted average.",
            "effects": rows}


def get_funnel_metrics(attribute: str, genre: str | None = None, app_group: str | None = None) -> dict:
    if attribute not in ATTRS:
        return _error(f"Unknown attribute. Valid values: {ATTRS}")
    t = _csv("analysis_table.csv")
    t = t[t["is_matched"]]
    if app_group:
        if app_group not in _groups():
            return _error(f"Unknown app_group. Valid values: {_groups()}")
        t = t[t["genre"].isin(_group_genres(app_group))]
    if genre:
        if genre not in set(t["genre"]):
            return _error(f"Unknown genre. Valid values: {sorted(t['genre'].unique())}")
        t = t[t["genre"] == genre]
    sums = ["impressions", "video_q25", "video_completions", "clicks_video", "clicks_endcard", "clicks",
            "installs", "cost", "revenue_d7", "rewarded_ad_impressions_d7", "interstitial_ad_impressions_d7"]
    g = t.groupby(attribute)[sums].sum()
    rows = [{
        "value": v,
        "installs": int(r["installs"]),
        "hook_rate_pct": round(r["video_q25"] / r["impressions"] * 100, 1),
        "completion_rate_pct": round(r["video_completions"] / r["impressions"] * 100, 1),
        "video_ctr_pct": round(r["clicks_video"] / r["impressions"] * 100, 2),
        "endcard_ctr_per_completion_pct": round(r["clicks_endcard"] / r["video_completions"] * 100, 2),
        "ctr_pct": round(r["clicks"] / r["impressions"] * 100, 2),
        "cvr_pct": round(r["installs"] / r["clicks"] * 100, 1),
        "ipm": round(r["installs"] / r["impressions"] * 1000, 1),
        "rewarded_ads_per_install_d7": round(r["rewarded_ad_impressions_d7"] / r["installs"], 2),
        "interstitial_ads_per_install_d7": round(r["interstitial_ad_impressions_d7"] / r["installs"], 2),
        "revenue_per_install_usd": round(r["revenue_d7"] / r["installs"], 3),
        "roas_d7_pct": round(r["revenue_d7"] / r["cost"] * 100, 1),
    } for v, r in g.iterrows()]
    return {"note": "Descriptive totals (all apps of the selection, both networks). Use for the funnel "
                    "story (CTR vs CVR); use attribute effects for controlled comparisons.",
            "filter": {"genre": genre, "app_group": app_group}, "by_value": rows}


def get_creative_taxonomy() -> dict:
    """Readable description of every attribute value, parsed from the creatives table."""
    cr = _csv("creatives.csv", "raw")
    pattern = re.compile(r"Intro: (.*?) Concept: (.*?) Length: (.*?) End card: (.*)")
    out = {a: {} for a in ATTRS}
    for _, c in cr.iterrows():
        m = pattern.match(c["description"])
        if m:
            for a, text in zip(ATTRS, m.groups()):
                out[a][c[a]] = text.strip()
    return out


def get_fatigue() -> dict:
    fat = _csv("fatigue.csv")
    rows = [{
        "concept": r["concept"],
        **{f"{m}_weekly_change_pct": _pct(r[f"{m}_weekly_change"], 2) for m in ("ipm", "roas", "rpm")},
        "rpm_weekly_change_ci90_pct": [_pct(r["rpm_lo"], 2), _pct(r["rpm_hi"], 2)],
        "weeks_until_rpm_down_15pct": None if pd.isna(r["weeks_to_minus_15pct_rpm"])
        else float(r["weeks_to_minus_15pct_rpm"]),
    } for _, r in fat.iterrows()]
    return {"note": "Weekly change of a creative's performance as it ages, by concept. Assumes no "
                    "market-wide trend apart from the calendar event weeks.", "by_concept": rows}


def get_weekly_trend() -> dict:
    t = _csv("analysis_table.csv")
    g = t.groupby("week_start")[["impressions", "clicks", "installs", "cost", "revenue_d7"]].sum()
    import yaml
    from src.paths import CONTEXT_DIR
    events = yaml.safe_load(open(CONTEXT_DIR / "calendar_events.yaml", encoding="utf-8"))["events"]
    return {"note": "All apps and creatives. Overall trends mix fatigue, creative launches and market "
                    "events; use get_fatigue for creative wear-out.",
            "calendar_events": events,
            "by_week": [{"week_start": w, "installs": int(r["installs"]),
                         "ctr_pct": round(r["clicks"] / r["impressions"] * 100, 2),
                         "ipm": round(r["installs"] / r["impressions"] * 1000, 1),
                         "roas_d7_pct": round(r["revenue_d7"] / r["cost"] * 100, 1)}
                        for w, r in g.iterrows()]}


def get_model_validation() -> dict:
    v = _csv("out_of_time_validation.csv")
    return {"note": "Model refit on the first 9 weeks, then asked to rank creatives in the last 4 weeks. "
                    "top4_vs_best4 = observed RPM of the model's top 4 / observed RPM of the true best 4 "
                    "(1.0 = perfect); observed values are themselves noisy.",
            "by_genre": v.to_dict(orient="records")}


MIN_LIFT = 0.05      # same bar as the attribute model's findings


def check_claim(attribute: str, value: str, genres: list, metric: str = "RPM",
                direction: str = "positive") -> dict:
    """Does an attribute effect hold in EACH of the given genres? Uses the model's estimates."""
    eff = _csv("attribute_effects.csv")
    m = metric.lower()
    if m not in ("ipm", "roas", "rpm"):
        return _error("metric must be IPM, ROAS or RPM")
    sign = 1 if direction == "positive" else -1
    per_genre, verdicts = {}, []
    for g in genres:
        row = eff[(eff["genre"] == g) & (eff["attribute"] == attribute) & (eff["value"] == value)]
        if row.empty:
            return _error(f"No estimate for {attribute}={value} in genre '{g}'. Use exact genre names "
                          f"({sorted(set(eff['genre']) - {'ALL'})}) and attribute values from get_creative_taxonomy.")
        lift, lo, hi = (float(row[f"{m}_{k}"].iloc[0]) for k in ("lift", "lo", "hi"))
        holds = sign * lift >= MIN_LIFT and (lo > 0 if sign > 0 else hi < 0)
        opposite = sign * lift <= -MIN_LIFT and (hi < 0 if sign > 0 else lo > 0)
        verdict = "holds" if holds else "opposite" if opposite else "small or uncertain"
        verdicts.append(verdict)
        per_genre[g] = {"lift_pct": _pct(lift), "ci90_pct": [_pct(lo), _pct(hi)], "verdict": verdict}
    overall = "holds in every genre" if all(v == "holds" for v in verdicts) else \
        "does not hold in: " + ", ".join(g for g, d in per_genre.items() if d["verdict"] != "holds")
    return {"claim": f"{attribute}={value} {direction} on {metric}", "rule": "holds = lift of at least 5% "
            "in the claimed direction with a 90% interval that excludes 0", "overall": overall,
            "by_genre": per_genre}


TOOL_FUNCTIONS = {
    "get_overview": get_overview,
    "get_group_details": get_group_details,
    "get_attribute_effects": get_attribute_effects,
    "get_funnel_metrics": get_funnel_metrics,
    "get_creative_taxonomy": get_creative_taxonomy,
    "get_fatigue": get_fatigue,
    "get_weekly_trend": get_weekly_trend,
    "get_model_validation": get_model_validation,
    "check_claim": check_claim,
}

# ---------------------------------------------------------------------
# Schemas shown to Claude (descriptions matter: they are how the model
# decides when and how to use each tool)
# ---------------------------------------------------------------------
TOOL_SCHEMAS = [
    {
        "name": "get_overview",
        "description": (
            "Returns the campaign plan produced by the statistical pipeline: every app group (one ROAS "
            "campaign each) with its genres, number of apps, share of installs, ROAS levels, the 4 selected "
            "creatives in priority order and how much better they are than the average creative. Also "
            "returns method notes explaining how the numbers were produced. Call this first."),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_group_details",
        "description": (
            "Returns full details for one app group: the genre mix, each selected creative with its "
            "description and its RPM / IPM / ROAS vs. the group's average creative (with 90% interval and "
            "selection stability), the attribute recommendations (prefer / avoid) with lifts, the largest "
            "apps, and how many apps were excluded for low ROAS. Use the exact app_group string from "
            "get_overview."),
        "input_schema": {"type": "object", "properties": {
            "app_group": {"type": "string", "description": "Exact app_group name from get_overview."}},
            "required": ["app_group"]},
    },
    {
        "name": "get_attribute_effects",
        "description": (
            "Returns model-estimated lifts of creative attribute values (intro, concept, length, end_card) "
            "on IPM, ROAS and RPM, per genre, with 90% intervals. Lifts are vs. the genre's average creative "
            "and are controlled for app and network. Filter by genre and/or attribute; genre 'ALL' gives the "
            "all-genre average. Use it to check whether a pattern holds in every genre of a group."),
        "input_schema": {"type": "object", "properties": {
            "genre": {"type": "string", "description": "Optional genre, e.g. 'Merge', or 'ALL'."},
            "attribute": {"type": "string", "enum": ATTRS, "description": "Optional attribute."}}},
    },
    {
        "name": "get_funnel_metrics",
        "description": (
            "Returns descriptive funnel and monetization totals per value of one attribute: hook rate (watched "
            "25%), completion rate, video CTR (clicks during the video), end-card CTR (per completed view), "
            "total CTR, CVR, IPM, D7 rewarded and interstitial ad impressions per install, revenue per install "
            "and ROAS. Optionally restricted to a genre or an app group. Use it to explain WHY an attribute "
            "works: attention (hook, completion), clicks (video vs end card), conversion, or user value "
            "(ad impressions per install). Beware: a better hook rate alone does not mean more installs."),
        "input_schema": {"type": "object", "properties": {
            "attribute": {"type": "string", "enum": ATTRS},
            "genre": {"type": "string", "description": "Optional genre."},
            "app_group": {"type": "string", "description": "Optional exact app_group name."}},
            "required": ["attribute"]},
    },
    {
        "name": "get_creative_taxonomy",
        "description": (
            "Returns the human-readable description of every attribute value, e.g. what the "
            "'near_crash' intro or the 'plane_collection' end card shows. Use it before explaining "
            "why a creative element might appeal to a given audience."),
        "input_schema": {"type": "object", "properties": {}},
    },
]

TOOL_SCHEMAS += [
    {
        "name": "get_fatigue",
        "description": (
            "Returns how fast creatives wear out, by concept: weekly % change of IPM, ROAS and RPM as a "
            "creative ages, with a 90% interval, and the number of weeks until RPM is down 15%. Use it to "
            "recommend how often each group's creatives should be refreshed."),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_weekly_trend",
        "description": (
            "Returns total CTR, IPM and ROAS per week across all apps, plus the known calendar event weeks "
            "(e.g. holidays). Use it for context on seasonality; it is descriptive and mixes several causes."),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_model_validation",
        "description": (
            "Returns the out-of-time validation of the creative model per genre: rank agreement (Spearman) "
            "between predicted and observed creative performance in 4 unseen weeks, and how much of the best "
            "possible RPM the model's top 4 would have captured. Use it to state how much to trust the plan."),
        "input_schema": {"type": "object", "properties": {}},
    },
]

TOOL_SCHEMAS += [{
    "name": "check_claim",
    "description": (
        "Checks whether a creative attribute effect holds in EACH of the given genres, using the model's "
        "estimates: e.g. 'does concept=plane_upgrades raise RPM in Merge, Tycoon and Match-3?'. A claim holds "
        "in a genre if the lift is at least 5% in the claimed direction and its 90% interval excludes 0. "
        "Use it before making any recommendation that spans several genres or a whole group; every "
        "recommendation in submit_brief is validated with exactly this check."),
    "input_schema": {"type": "object", "properties": {
        "attribute": {"type": "string", "enum": ATTRS},
        "value": {"type": "string"},
        "genres": {"type": "array", "items": {"type": "string"}},
        "metric": {"type": "string", "enum": ["IPM", "ROAS", "RPM"]},
        "direction": {"type": "string", "enum": ["positive", "negative"]}},
        "required": ["attribute", "value", "genres", "metric", "direction"]},
}]

RECOMMENDATION = {"type": "object", "properties": {
    "attribute": {"type": "string", "enum": ATTRS},
    "value": {"type": "string"},
    "genres": {"type": "array", "items": {"type": "string"},
               "description": "Exact genres where it applies - only genres where check_claim says it holds."},
    "metric": {"type": "string", "enum": ["IPM", "ROAS", "RPM"]},
    "reason": {"type": "string", "description": "One sentence with the mechanism and tool numbers."}},
    "required": ["attribute", "value", "genres", "metric", "reason"]}

SUBMIT_SCHEMA = {
    "name": "submit_brief",
    "description": (
        "Submit the final campaign brief. Call it exactly once, after investigating every group. "
        "Every number you write must come from a tool result. The brief is validated; if it is rejected, "
        "fix the listed problems and call submit_brief again."),
    "input_schema": {
        "type": "object",
        "properties": {
            "groups": {"type": "array", "items": {"type": "object", "properties": {
                "app_group": {"type": "string", "description": "Exact app_group from get_overview."},
                "name": {"type": "string", "description": "Short, descriptive campaign name (2-4 words)."},
                "audience_summary": {"type": "string", "description": "Who the players in these apps are, 1-2 sentences."},
                "why_these_creatives": {"type": "string", "description": "3-5 sentences grounded in tool numbers."},
                "hypotheses": {"type": "array", "items": {"type": "object", "properties": {
                    "statement": {"type": "string"},
                    "evidence": {"type": "string", "description": "Tool numbers that support it."},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "how_to_test": {"type": "string"}},
                    "required": ["statement", "evidence", "confidence", "how_to_test"]}},
                "refresh_plan": {"type": "string", "description": "When to replace which creatives, from get_fatigue."},
                "watch_outs": {"type": "array", "items": {"type": "string"}}},
                "required": ["app_group", "name", "audience_summary", "why_these_creatives", "hypotheses",
                             "refresh_plan", "watch_outs"]}},
            "creative_team_brief": {"type": "object", "properties": {
                "summary": {"type": "string"},
                "produce_more": {"type": "array", "items": RECOMMENDATION},
                "stop_producing": {"type": "array", "items": RECOMMENDATION},
                "test_next": {"type": "array", "items": {"type": "string"}}},
                "required": ["summary", "produce_more", "stop_producing", "test_next"]},
            "caveats": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["groups", "creative_team_brief", "caveats"],
    },
}
