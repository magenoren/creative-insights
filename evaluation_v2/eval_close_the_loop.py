"""
Were the plan's decisions right? Checked against the hidden truth (simulation only).

1. Briefs: the true T1 RPM of each produced creative (planted rules + its hidden execution
   quality, averaged over T1 contexts) vs. the plan's prediction.
2. App blocks: the true quality of each blocked app (its hidden CTR and user-value effects).
3. Creative swaps: in each campaign with both removals and additions, were the added creatives
   truly better than the removed ones over the plan's 4 weeks (true RPM in the campaign's tier,
   platform and network, incl. each creative's true wear-out at its age)?

Run (UA_VERSION=v3, after generator_v3/follow_plan.py):  python -m evaluation_v2.eval_close_the_loop
"""

import json

import yaml

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evaluation_v2.eval_creative_model import planted
from src_v2.load import ATTRS
from src_v2.paths import GENERATOR, OUT, ROOT

FAT = yaml.safe_load(open(GENERATOR / "config.yaml", encoding="utf-8"))["fatigue"]["weekly"]

TRUTH = ROOT / "ground_truth_v3_followup"
FOLLOW = ROOT / "data_v3_followup"
TIER_OF = {"us": "T1", "t1x": "T1", "br": "T2", "latam": "T2", "sea": "T3", "ww": "T3"}
NETWORKS = ["applovin", "google", "meta", "mintegral", "unity"]


def true_rpm(cr_row, re_row, tier, platform, network) -> float:
    m = planted({**{a: cr_row[a] for a in ATTRS}, "tier": tier, "platform": platform, "network": network, "app_genre": None})
    return float(m["ctr"] * m["cvr"] * m["value"] * np.exp(re_row["re_ctr"] + re_row["re_cvr"] + re_row["re_value"]))


def main():
    plan = json.load(open(OUT / "plan" / "plan.json", encoding="utf-8"))
    cr = pd.read_csv(FOLLOW / "creatives.csv").set_index("creative")
    re = pd.read_csv(TRUTH / "creative_effects.csv").set_index("creative")
    apps = pd.read_csv(TRUTH / "source_app_effects.csv").set_index("source_app")
    out = {}

    # 1. briefs: true T1 RPM (vs. the average of all creatives, same contexts)
    def t1(c, platform):
        return np.mean([true_rpm(cr.loc[c], re.loc[c], "T1", platform, n) for n in NETWORKS])
    briefs = cr[cr["brief"].notna()].reset_index()
    pred = {b["brief"]: b for b in plan["briefs"]}
    base = {p: np.mean([t1(c, p) for c in cr.index]) for p in ("android", "ios")}
    briefs["platform"] = briefs["brief"].map(lambda b: pred[b]["platform"])
    briefs["kind"] = briefs["brief"].map(lambda b: pred[b]["kind"])
    briefs["predicted"] = briefs["brief"].map(lambda b: pred[b]["pred_t1_rpm"])
    briefs["true_t1_rpm"] = [t1(c, p) / base[p] for c, p in zip(briefs["creative"], briefs["platform"])]
    rho = spearmanr(briefs["predicted"], briefs["true_t1_rpm"]).statistic
    out["briefs"] = {"rank_agreement": round(float(rho), 2),
                     "true_median_best_bet": round(float(briefs[briefs["kind"] == "best bet"]["true_t1_rpm"].median()), 2),
                     "true_median_learning": round(float(briefs[briefs["kind"] == "learning"]["true_t1_rpm"].median()), 2),
                     "share_above_average": round(float((briefs["true_t1_rpm"] > 1).mean()), 2)}
    print("1. Briefs: predicted vs TRUE T1 RPM (vs the average creative)")
    print(briefs[["brief", "creative", "kind", "platform", "predicted", "true_t1_rpm"]].round(2).to_string(index=False))
    print(f"   rank agreement {rho:+.2f}; {out['briefs']}")

    # 2. app blocks: true quality of the blocked apps
    b = pd.DataFrame(plan["app_blocks"])
    q = np.exp(apps.loc[b["source_app"], "re_ctr"].to_numpy() + apps.loc[b["source_app"], "re_value"].to_numpy())
    all_q = np.exp(apps["re_ctr"] + apps["re_value"])
    out["blocks"] = {"n": int(len(b)), "median_true_quality": round(float(np.median(q)), 2),
                     "share_truly_below_0_85": round(float((q < 0.85).mean()), 2),
                     "share_truly_above_average": round(float((q > 1).mean()), 2),
                     "all_apps_median": round(float(all_q.median()), 2)}
    print(f"\n2. Blocked apps: {out['blocks']}")
    print("   (quality = hidden CTR x user-value multiplier of the app; 1.00 = average app; genre effects not included)")

    # 3. creative swaps
    def wear(c):
        """True average click wear-out over the plan's 4 weeks at the creative's age (concept rate only)."""
        d = FAT.get(cr.loc[c, "concept"], FAT["default"])
        age = (pd.Timestamp("2026-11-30") - pd.Timestamp(cr.loc[c, "launch_week"])).days / 7
        return float(np.mean(np.exp(-d * (age + np.arange(4)))))

    ch = pd.DataFrame(plan["campaign_changes"])
    rows = []
    for camp, g in ch.groupby("campaign"):
        p = camp.split("_")
        tier, platform, network = TIER_OF.get(p[1], "T3"), p[0], p[2]
        rem, add = g[g["action"] == "remove"]["creative"], g[g["action"] == "add"]["creative"]
        if len(rem) and len(add):
            tr = np.mean([true_rpm(cr.loc[c], re.loc[c], tier, platform, network) * wear(c) for c in rem])
            ta = np.mean([true_rpm(cr.loc[c], re.loc[c], tier, platform, network) * wear(c) for c in add])
            rows.append({"campaign": camp, "added_vs_removed": ta / tr})
    s = pd.DataFrame(rows)
    out["swaps"] = {"campaigns": int(len(s)), "share_improved": round(float((s["added_vs_removed"] > 1).mean()), 2),
                    "median_true_gain": round(float(s["added_vs_removed"].median() - 1), 3)}
    print(f"\n3. Creative swaps (campaigns with both removals and additions): {out['swaps']}")
    json.dump(out, open(OUT / "evaluation_close_the_loop.json", "w"), indent=1)


if __name__ == "__main__":
    main()
