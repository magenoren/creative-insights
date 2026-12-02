"""
Close the loop: did the 4-week creative plan do what it predicted?

Uses only what a real team would see after running the plan: the 4 new weeks of data
(data_v3_followup/), the plan (outputs_v3/plan/plan.json) and the year before (data_v3/).

1. Execution: what was actually done (from the changelog).
2. New whitelist campaigns: predicted D7 ROAS and budget vs. realized ROAS and spend.
3. Creatives added to campaigns: how they performed against the other creatives in the same
   cells (week, campaign, country, app) - the same fair comparison as the creative model.
4. Blocked apps: change in D7 ROAS on the networks with blocks vs. Meta/Google (no blocks),
   before vs. after (difference-in-differences: the season hits both groups alike).
5. Tests: outcomes; did the briefs' predicted ranking match their screen results?
6. Same weeks last year: spend, D7 ROAS.
D7 revenue is complete only for the first 2 plan weeks (the last 2 cohorts are still maturing);
revenue-based results use complete weeks only.

Output: outputs_v3/close_the_loop.md (+ .json).  Run:  python -m src_v2.close_the_loop  (UA_VERSION=v3)
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src_v2.load import with_cell_baselines
from src_v2.paths import OUT, ROOT

FOLLOW = ROOT / "data_v3_followup"
PLAN_START = "2026-11-30"


def table(df, cols, heads):
    return ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)] + \
           ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]


def main():
    plan = json.load(open(OUT / "plan" / "plan.json", encoding="utf-8"))
    f = pd.read_parquet(FOLLOW / "ua_performance.parquet")
    y = pd.read_parquet(ROOT / "data_v3" / "ua_performance.parquet")
    for d in (f, y):
        for c in ("campaign", "creative", "source_app", "network", "platform", "country"):
            d[c] = d[c].astype(str)
        d["date_week"] = d["date_week"].astype(str)
    log = pd.read_csv(FOLLOW / "ua_changelog.csv")
    cr = pd.read_csv(FOLLOW / "creatives.csv")
    complete = sorted(f.loc[f["revenue_d7_complete"], "date_week"].unique())
    res, L = {}, ["# Closing the loop: the creative plan, 4 weeks later", "",
                  f"_Plan weeks {PLAN_START} to {f['date_week'].max()}. D7 revenue is complete for {len(complete)} of the "
                  f"4 weeks ({', '.join(complete)}); revenue results use those weeks only._", ""]

    # 1. execution
    plan_log = log[log["detail"].fillna("").str.startswith("plan")]
    ex = {"creatives removed (plan)": int((plan_log["action"] == "creative_removed").sum()),
          "creatives added (plan)": int((plan_log["action"] == "creative_added").sum()),
          "networks with app blocks": int((log["action"] == "apps_blocked").sum()),
          "whitelist campaigns launched": int((log["action"] == "whitelist_campaign_launched").sum()),
          "tests run": int((log["action"] == "test_run").sum()),
          "briefs produced": int((log["action"] == "creative_produced").sum())}
    res["execution"] = ex
    L += ["## 1. What was done", ""] + [f"- {k}: **{v}**" for k, v in ex.items()]
    planned = (plan["summary"]["creative_removals"], plan["summary"]["creative_additions"])
    done = (ex["creatives removed (plan)"], ex["creatives added (plan)"])
    L += ["", f"Planned: {planned[0]} removals and {planned[1]} additions; " +
          ("all were applied." if done == planned else
           "fewer were applied where a campaign would have dropped below 2 creatives or above 6."), ""]

    # 2. whitelist campaigns
    rows = []
    for nc in plan["new_campaigns"]:
        g = f[f["campaign"] == nc["campaign"]]
        gc = g[g["date_week"].isin(complete)]
        rows.append({"campaign": nc["campaign"], "pred_roas": f"{nc['predicted_d7_roas']:.0f}%",
                     "real_roas": f"{gc['revenue_d7'].sum() / gc['spend'].sum():.0%}" if gc["spend"].sum() else "n/a",
                     "budget": f"${nc['weekly_budget']:,.0f}", "spend": f"${g['spend'].sum() / 4:,.0f}",
                     "target": f"{nc['starting_target']}%"})
    w = pd.DataFrame(rows)
    res["whitelist_campaigns"] = rows
    L += ["## 2. New whitelist campaigns: predicted vs. realized", ""] + table(
        w, ["campaign", "target", "pred_roas", "real_roas", "budget", "spend"],
        ["campaign", "starting target", "predicted D7 ROAS", "realized D7 ROAS", "weekly budget", "avg weekly spend"])
    L += ["", "If realized ROAS is well above target while spend sits at the budget, the campaign is budget-capped: the "
          "next plan should raise its budget (the team's weekly rule does this in +20% steps).", ""]

    # 3. added creatives vs. the others in the same cells
    adds = pd.DataFrame(plan["campaign_changes"])
    adds = adds[adds["action"] == "add"]
    fc = f[~f["is_test"] & f["date_week"].isin(complete)].copy()
    fc["age"] = 0
    fc = with_cell_baselines(fc)
    fc = fc[fc["n_creatives"] > 1]
    pairs = set(zip(adds["campaign"], adds["creative"]))
    a = fc[[(c, x) in pairs for c, x in zip(fc["campaign"], fc["creative"])]]
    g = a.groupby(["campaign", "creative"])[["installs", "exp_installs", "revenue_d7", "exp_revenue", "spend"]].sum()
    g = g[g["exp_installs"] > 0]
    g["rpm_index"] = (g["installs"] / g["exp_installs"]) * (g["revenue_d7"] / g["exp_revenue"].where(g["exp_revenue"] > 0))
    camp_spend = fc.groupby("campaign")["spend"].sum()
    g["spend_share"] = g["spend"] / camp_spend.reindex(g.index.get_level_values(0)).to_numpy()
    res["added"] = {"n": int(len(g)), "median_rpm_index": round(float(g["rpm_index"].median()), 3),
                    "share_beating_others": round(float((g["rpm_index"] > 1).mean()), 3),
                    "median_spend_share": round(float(g["spend_share"].median()), 3)}
    L += ["## 3. Creatives added to existing campaigns", "",
          f"{len(g)} added creatives got measurable traffic. Against the other creatives in the same cells (same week, "
          f"campaign, country, app), their median RPM index is **{res['added']['median_rpm_index']:.2f}**, and "
          f"**{res['added']['share_beating_others']:.0%}** beat the others. Median share of their campaign's spend: "
          f"{res['added']['median_spend_share']:.0%} (new creatives start with a small trial share).", ""]

    # 4. blocks: difference-in-differences
    blocked_nets = sorted({b["network"] for b in plan["app_blocks"]})
    pre_weeks = sorted(y["date_week"].unique())[-6:-2]            # last 4 complete weeks of the year
    def roas(d):
        return d["revenue_d7"].sum() / d["spend"].sum()
    yr = y[~y["is_test"] & y["date_week"].isin(pre_weeks)]
    fr = f[~f["is_test"] & f["date_week"].isin(complete) & ~f["campaign"].str.contains("ww-merge")]
    did = {}
    for grp, nets in (("with blocks", blocked_nets), ("no blocks (Meta, Google)", ["meta", "google"])):
        did[grp] = (roas(yr[yr["network"].isin(nets)]), roas(fr[fr["network"].isin(nets)]))
    change = {k: v[1] / v[0] - 1 for k, v in did.items()}
    blocked_share = y[~y["is_test"] & y["date_week"].isin(pre_weeks) &
                      y["source_app"].isin({b["source_app"] for b in plan["app_blocks"]})]["spend"].sum() / \
                    y[~y["is_test"] & y["date_week"].isin(pre_weeks) & y["network"].isin(blocked_nets)]["spend"].sum()
    res["blocks"] = {"pre_roas": {k: round(v[0], 3) for k, v in did.items()},
                     "post_roas": {k: round(v[1], 3) for k, v in did.items()},
                     "did_points": round(change["with blocks"] - change["no blocks (Meta, Google)"], 3),
                     "blocked_spend_share_before": round(float(blocked_share), 3)}
    L += ["## 4. Blocked apps (difference-in-differences)", "",
          f"The {len(plan['app_blocks'])} blocked apps took {blocked_share:.1%} of spend on their networks in the 4 weeks before.", "",
          "| networks | D7 ROAS before | D7 ROAS after | change |", "|---|---|---|---|"]
    L += [f"| {k} | {v[0]:.1%} | {v[1]:.1%} | {change[k]:+.1%} |" for k, v in did.items()]
    def parts(d):
        return {"cpm": d["spend"].sum() / d["impressions"].sum() * 1000, "ipm": d["installs"].sum() / d["impressions"].sum() * 1000,
                "rpi": d["revenue_d7"].sum() / d["installs"].sum()}
    L += ["", "Where the change came from:", "", "| networks | CPM change | IPM change | revenue/install change |", "|---|---|---|---|"]
    for grp, nets in (("with blocks", blocked_nets), ("no blocks (Meta, Google)", ["meta", "google"])):
        a, b = parts(yr[yr["network"].isin(nets)]), parts(fr[fr["network"].isin(nets)])
        res["blocks"][f"parts_{grp}"] = {k: round(b[k] / a[k] - 1, 3) for k in a}
        L.append(f"| {grp} | {b['cpm'] / a['cpm'] - 1:+.0%} | {b['ipm'] / a['ipm'] - 1:+.0%} | {b['rpi'] / a['rpi'] - 1:+.0%} |")
    L += ["", f"Difference-in-differences: **{res['blocks']['did_points']:+.1%}** D7 ROAS for the networks with blocks. "
          "If CPM rose there but not elsewhere, removing cheap (if poor) inventory made campaigns buy pricier impressions, "
          "and better users did not make up for it. The season and part 1's creative changes affect both groups, so this "
          "is indicative; the clean way to judge blocks is a holdout (block in half the campaigns).", ""]

    # 5. tests and briefs
    tl = log[log["action"].isin(["screen_pass", "screen_fail", "validation_win", "validation_fail"])]
    brief_of = cr.set_index("creative")["brief"].dropna().to_dict()
    pred = {b["brief"]: b for b in plan["briefs"]}
    br = []
    for _, r in tl[tl["creative"].isin(brief_of)].iterrows():
        b = pred[brief_of[r["creative"]]]
        ratio = float(r["detail"].split("RPM ")[1].split("x")[0])
        br.append({"brief": brief_of[r["creative"]], "creative": r["creative"], "kind": b["kind"], "platform": b["platform"],
                   "pred": round(b["pred_t1_rpm"], 2), "screen_rpm_vs_control": ratio,
                   "result": "pass" if r["action"] == "screen_pass" else "fail"})
    br = pd.DataFrame(br).sort_values("brief")
    rho = spearmanr(br["pred"], br["screen_rpm_vs_control"]).statistic if len(br) > 2 else np.nan
    res["briefs"] = {"screened": int(len(br)), "passed": int((br["result"] == "pass").sum()),
                     "best_bet_pass_rate": round(float((br[br["kind"] == "best bet"]["result"] == "pass").mean()), 2),
                     "learning_pass_rate": round(float((br[br["kind"] == "learning"]["result"] == "pass").mean()), 2),
                     "rank_agreement_pred_vs_screen": round(float(rho), 2)}
    vt = tl[tl["action"].str.startswith("validation")]
    L += ["## 5. Tests and new briefs", "",
          f"US validations: " + "; ".join(f"{r['creative']} {r['action'].replace('validation_', '')} ({r['detail']})"
                                           for _, r in vt.iterrows()) + ".", "",
          "New briefs, produced and screened in T3/T2 (RPM vs. the control):", ""] + table(
        br, ["brief", "creative", "kind", "platform", "pred", "screen_rpm_vs_control", "result"],
        ["brief", "creative", "kind", "platform", "predicted T1 RPM", "screen RPM vs control", "screen"])
    L += ["", f"Best bets passed {res['briefs']['best_bet_pass_rate']:.0%} of screens, learning briefs "
          f"{res['briefs']['learning_pass_rate']:.0%}. Rank agreement between predicted T1 RPM and screen result: "
          f"{rho:+.2f} - but the screen measures T3/T2 traffic while the prediction is for T1, so a weak link is expected; "
          "the briefs' T1 value is only known after their US validations (next plan).", ""]

    # 6. same weeks last year
    ly_weeks = sorted(y["date_week"].unique())[:4]
    ly = y[~y["is_test"] & y["date_week"].isin(ly_weeks[:len(complete)])]
    ty = f[~f["is_test"] & f["date_week"].isin(complete)]
    res["year_over_year"] = {"spend_last_year": round(float(ly["spend"].sum())), "spend_now": round(float(ty["spend"].sum())),
                             "roas_last_year": round(roas(ly), 3), "roas_now": round(roas(ty), 3)}
    L += ["## 6. Same weeks last year", "",
          f"First {len(complete)} plan weeks vs. the same weeks of December 2025: spend ${ly['spend'].sum():,.0f} -> "
          f"${ty['spend'].sum():,.0f}; D7 ROAS {roas(ly):.1%} -> {roas(ty):.1%}. Many things changed in a year (creatives, "
          "targets, budgets), so this is context, not proof of the plan's effect.", ""]

    (OUT / "close_the_loop.md").write_text("\n".join(L), encoding="utf-8")
    json.dump(res, open(OUT / "close_the_loop.json", "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
