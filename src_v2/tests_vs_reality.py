"""
Did the creative tests pick the right creatives?

For every tested creative:
  test result   its IPM vs. the control (the current leader) in its test, and whether it won
                (the UA manager's rule: IPM >= 1.1 x control)
  reality       its estimated RPM in T1 (where most of the money is) from the creative model:
                its attributes + its measured execution quality. For creatives that never ran
                in T1 this is a prediction (flagged).
Then: does winning a test predict being good in T1 ROAS campaigns? Which winners disappointed,
and which losers would have been worth more than the winner of their test?

Outputs: outputs_v2/tests_vs_reality.csv (one row per tested creative), printed summary.

Run from the project root (after python -m src_v2.creative_model):
    python -m src_v2.tests_vs_reality
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src_v2.load import load
from src_v2.paths import DATA, OUT


def main():
    log = pd.read_csv(DATA / "ua_changelog.csv")
    if (log["action"] == "screen_pass").any():      # two-stage playbook (data v3)
        return main_two_stage(log)
    d = load()
    t = d[d["is_test"]]
    log = pd.read_csv(DATA / "ua_changelog.csv")
    winners = set(log.loc[log["action"] == "test_winner", "creative"].dropna())
    runs = log[log["action"] == "test_run"].copy()
    runs["control"] = runs["detail"].str.extract(r"control (PR_\d+)")
    control_of = dict(zip(runs["campaign"], runs["control"]))

    g = t.groupby(["campaign", "creative", "concept", "country", "network", "platform"], observed=True)[
        ["impressions", "installs"]].sum().reset_index()
    g["ipm"] = g["installs"] / g["impressions"] * 1000
    g["control"] = g["campaign"].map(control_of)
    ctrl = g[g["creative"] == g["control"]].set_index("campaign")["ipm"]
    g["ipm_vs_control"] = g["ipm"] / g["campaign"].map(ctrl)
    g = g[g["creative"] != g["control"]]                       # the new creatives
    g["won"] = g["creative"].isin(winners)

    sc = pd.read_csv(OUT / "creative_tier_scores.csv")
    t1 = sc[sc["tier"] == "T1"].set_index("creative")
    g["t1_rpm_index"] = g["creative"].map(t1["rpm"])
    g["t1_ipm_index"] = g["creative"].map(t1["ipm"])
    g["t1_rpi_index"] = g["creative"].map(t1["rpi"])
    g["t1_measured"] = g["creative"].map(t1["ran_there"]).fillna(False)
    g["control_t1_rpm"] = g["control"].map(t1["rpm"])
    best_in_test = g.groupby("campaign")["t1_rpm_index"].transform("max")
    g["missed_better"] = (~g["won"]) & (g["t1_rpm_index"] == best_in_test) & (g["t1_rpm_index"] > g["control_t1_rpm"] * 1.05)
    g["tier"] = g["country"].map(pd.read_csv(DATA / "countries.csv").set_index("country")["tier"])
    g.round(4).to_csv(OUT / "tests_vs_reality.csv", index=False)

    rho = spearmanr(g["ipm_vs_control"], g["t1_rpm_index"], nan_policy="omit").statistic
    print(f"{g['campaign'].nunique()} tests, {len(g)} new creatives, {g['won'].sum()} winners")
    print(f"Rank agreement between test IPM (vs control) and T1 RPM: Spearman {rho:+.2f}")
    print("\nWinners by concept:", g[g["won"]]["concept"].value_counts().to_dict())
    w = g[g["won"]]
    print(f"Winners that beat their control in T1 RPM: {(w['t1_rpm_index'] > w['control_t1_rpm']).mean():.0%}")
    print("\nBy concept: test IPM vs control (median), T1 RPM / IPM / RPI index (median), win rate")
    print(g.groupby("concept").agg(test_ipm_vs_ctrl=("ipm_vs_control", "median"), t1_rpm=("t1_rpm_index", "median"),
                                   t1_ipm=("t1_ipm_index", "median"), t1_rpi=("t1_rpi_index", "median"),
                                   win_rate=("won", "mean"), n=("creative", "count")).round(2).to_string())
    print(f"\nTests where a losing creative was clearly better in T1 than the control: {g['missed_better'].sum()}")
    print(g[g["missed_better"]][["campaign", "creative", "concept", "ipm_vs_control", "t1_rpm_index", "control_t1_rpm"]]
          .round(2).head(8).to_string(index=False))


# ---------------------------------------------------------------------
# Two-stage playbook (data v3): T3/T2 screens -> T2/T3 campaigns; US validations -> T1 campaigns
# ---------------------------------------------------------------------
def main_two_stage(log: pd.DataFrame):
    d = load()
    runs = log[log["action"] == "test_run"].copy()
    runs["stage"] = np.where(runs["detail"].str.startswith("T1 VALIDATION"), "validation", "screen")
    runs["control"] = runs["detail"].str.extract(r"control (PR_\d+)")
    passed = set(zip(log.loc[log["action"].isin(["screen_pass", "validation_win"]), "campaign"],
                     log.loc[log["action"].isin(["screen_pass", "validation_win"]), "creative"]))

    t = d[d["is_test"]].groupby(["campaign", "creative", "concept"], observed=True)[
        ["impressions", "clicks", "installs", "revenue_d7"]].sum().reset_index()
    t["ipm"] = t["installs"] / t["impressions"] * 1000
    t["cvr"] = t["installs"] / t["clicks"].clip(lower=1)
    t["rpm"] = t["revenue_d7"] / t["impressions"] * 1000
    t = t.merge(runs[["campaign", "stage", "control"]], on="campaign")
    ctrl = t[t["creative"] == t["control"]].set_index("campaign")[["ipm", "cvr", "rpm"]]
    for m in ("ipm", "cvr", "rpm"):
        t[f"test_{m}_vs_control"] = t[m] / t["campaign"].map(ctrl[m])
    t = t[t["creative"] != t["control"]].copy()
    t["passed"] = [(c, x) in passed for c, x in zip(t["campaign"], t["creative"])]

    # campaign RPM estimate (creative model) in the tiers the stage decides for: measured where the creative ran
    # in those campaigns, predicted from its attributes and test data where it did not
    sc = pd.read_csv(OUT / "creative_tier_scores.csv").pivot(index="creative", columns="tier", values="rpm")
    r = d[~d["is_test"] & d["revenue_d7_complete"]]
    sp = r.groupby("tier")["spend"].sum()
    sc["T23"] = (sc["T2"] * sp["T2"] + sc["T3"] * sp["T3"]) / (sp["T2"] + sp["T3"])
    t["target"] = np.where(t["stage"] == "validation", "T1", "T23")
    t["campaign_rpm_est"] = [sc.loc[c, tg] for c, tg in zip(t["creative"], t["target"])]
    t["control_campaign_rpm_est"] = [sc.loc[c, tg] for c, tg in zip(t["control"], t["target"])]
    t["better_in_campaigns"] = t["campaign_rpm_est"] > t["control_campaign_rpm_est"]
    ran = pd.read_csv(OUT / "creative_tier_scores.csv").pivot(index="creative", columns="tier", values="ran_there")
    ran["T23"] = ran["T2"] | ran["T3"]
    # True = the estimate rests on the creative's own campaign data; False = predicted from its attributes and test
    t["campaign_rpm_measured"] = [bool(ran.loc[c, tg]) for c, tg in zip(t["creative"], t["target"])]
    t["t1_rpm_est"] = t["creative"].map(sc["T1"])
    t["t23_rpm_est"] = t["creative"].map(sc["T23"])
    t.round(4).to_csv(OUT / "tests_vs_reality.csv", index=False)

    print(f"{runs['stage'].eq('screen').sum()} screens, {runs['stage'].eq('validation').sum()} T1 validations")
    for stage, g in t.groupby("stage"):
        rho = spearmanr(g["test_rpm_vs_control"], g["campaign_rpm_est"] / g["control_campaign_rpm_est"], nan_policy="omit").statistic
        p, f = g[g["passed"]], g[~g["passed"]]
        print(f"\n{stage.upper()} (decides for {'T1' if stage == 'validation' else 'T2/T3'} campaigns): "
              f"{len(g)} creatives, {len(p)} passed")
        print(f"  rank agreement, test RPM vs campaign RPM (both vs control): {rho:+.2f}")
        print(f"  passed and better than the control in campaigns: {p['better_in_campaigns'].mean():.0%} "
              f"(estimates measured for {p['campaign_rpm_measured'].mean():.0%} of them)")
        print(f"  rejected but better in campaigns: {f['better_in_campaigns'].mean():.0%} of rejected "
              f"(measured for {f['campaign_rpm_measured'].mean():.0%})")
    print("\nBy concept:")
    print(t.groupby(["stage", "concept"]).agg(n=("creative", "count"), pass_rate=("passed", "mean"),
                                              t1_rpm_est=("t1_rpm_est", "median"), t23_rpm_est=("t23_rpm_est", "median"))
          .round(2).to_string())


if __name__ == "__main__":
    main()
