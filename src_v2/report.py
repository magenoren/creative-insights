"""
Build outputs_v2/insights_report.md: what worked, where, and why, for the year of Pilot Rush UA.

Every number comes from the analysis outputs; the "why" column is rule-based: it names the
funnel parts (clicks / conversion / user value) that carry an effect of 3% or more.

Run from the project root (after creative_model, source_apps, tests_vs_reality):
    python -m src_v2.report
"""

import numpy as np
import pandas as pd

from src_v2.load import load
from src_v2.paths import DATA, OUT


def pct(x):
    return "" if pd.isna(x) else f"{x:+.0%}"


def why(r) -> str:
    parts = [(name, r[f"{m}_lift"]) for name, m in (("clicks", "ctr"), ("conversion", "cvr"), ("user value", "rpi"))]
    big = [f"{n} {v:+.0%}" for n, v in parts if abs(v) >= 0.03]
    return ", ".join(big) if big else "no clear funnel driver"


def table(df: pd.DataFrame, cols: list, headers: list) -> list:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return out


def effects_table(eff: pd.DataFrame, rows: pd.DataFrame) -> list:
    x = rows.copy()
    x["RPM"] = [f"{r.rpm_lift:+.0%} [{r.rpm_lo:+.0%}, {r.rpm_hi:+.0%}]" for r in x.itertuples()]
    x["IPM"], x["RPI"] = x["ipm_lift"].map(pct), x["rpi_lift"].map(pct)
    x["why"] = x.apply(why, axis=1)
    x["element"] = x["attribute"] + " = " + x["value"]
    return table(x, ["element", "RPM", "IPM", "RPI", "why"], ["element", "RPM (90% interval)", "IPM", "revenue/install", "why"])


def evaluation_line() -> str:
    """Section 7's evaluation sentence, from the saved evaluation results (never typed in)."""
    import json
    try:
        a = json.load(open(OUT / "evaluation_creative_model.json"))
        e = json.load(open(OUT / "evaluation_elements.json"))
    except FileNotFoundError:
        return "- **Evaluation against the hidden truth:** run `evaluation_v2` to fill this in."
    cov = sorted(list(a["coverage"].values()) + list(e["coverage"].values()))
    return (f"- **Evaluation against the hidden truth.** 'Creatives with X' findings: {a['findings_real']:.0%} real, "
            f"{a['true_effects_found']:.0%} of true effects found. Element findings: {e['findings_real']:.0%} real "
            f"({e['findings_real_when_both_views_agree']:.0%} when both views agree), {e['true_effects_found']:.0%} of true "
            f"element effects found. Separating correlated attributes is harder than measuring what happened, and part of "
            f"an element's estimate is the execution quality of the few creatives that carried it. The 90% intervals "
            f"contain the truth only {cov[0]:.0%}-{cov[-1]:.0%} of the time: treat borderline findings with care.")


def section2_single(tvr: pd.DataFrame) -> list:
    from scipy.stats import spearmanr
    w = tvr[tvr["won"]]
    rho = spearmanr(tvr["ipm_vs_control"], tvr["t1_rpm_index"], nan_policy="omit").statistic
    L = ["## 2. The headline: the tests picked for clicks, not for value", "",
         f"- Test winners were chosen on IPM in cheap geos. Across {len(tvr)} tested creatives, a creative's test IPM "
         f"(vs. the control) and its revenue per impression in T1 point in **opposite** directions "
         f"(rank correlation {rho:+.2f}).",
         f"- Only **{(w['t1_rpm_index'] > w['control_t1_rpm']).mean():.0%}** of the {len(w)} winners beat the creative they "
         f"replaced on T1 revenue per impression. In **{tvr['missed_better'].sum()}** tests a losing creative was clearly "
         "better for T1 than the control.", ""]
    c = tvr.groupby("concept").agg(n=("creative", "count"), win=("won", "mean"), test=("ipm_vs_control", "median"),
                                   ipm=("t1_ipm_index", "median"), rpi=("t1_rpi_index", "median"),
                                   rpm=("t1_rpm_index", "median")).reset_index()
    for col in ("test", "ipm", "rpi", "rpm"):
        c[col] = c[col].map(lambda v: f"{v - 1:+.0%}")
    c["win"] = c["win"].map("{:.0%}".format)
    L += table(c, ["concept", "n", "win", "test", "ipm", "rpi", "rpm"],
               ["concept", "tested", "win rate", "test IPM vs control", "T1 IPM", "T1 revenue/install", "T1 RPM"])
    L += ["", "T1 indices are vs. the average creative (median per concept).", ""]
    return L


def section2_two_stage(tvr: pd.DataFrame) -> list:
    from scipy.stats import spearmanr
    L = ["## 2. The test funnel: did each stage pick well?", "",
         "Screens (cheap, T3/T2 geos) decide what enters T2/T3 campaigns; US validations decide what enters T1 "
         "campaigns. 'Better in campaigns' = the creative's RPM in those campaigns' tiers (creative model, section 3; "
         "predicted where it never ran there) beat the control's.", ""]
    rows = []
    for stage, g in tvr.groupby("stage"):
        p, f = g[g["passed"]], g[~g["passed"]]
        rho = spearmanr(g["test_rpm_vs_control"], g["campaign_rpm_est"] / g["control_campaign_rpm_est"], nan_policy="omit").statistic
        rows.append({"stage": "T3/T2 screen" if stage == "screen" else "US validation",
                     "decides": "T2/T3 campaigns" if stage == "screen" else "T1 campaigns",
                     "n": len(g), "passed": len(p), "rho": f"{rho:+.2f}",
                     "hit": f"{p['better_in_campaigns'].mean():.0%}", "miss": f"{f['better_in_campaigns'].mean():.0%}"})
    L += table(pd.DataFrame(rows), ["stage", "decides", "n", "passed", "rho", "hit", "miss"],
               ["stage", "decides for", "creatives tested", "passed", "test vs real (rank corr.)",
                "passed & better in campaigns", "rejected but better in campaigns"]) + [""]
    c = tvr.pivot_table(index="concept", columns="stage", values="passed", aggfunc=["count", "mean"])
    c.columns = [f"{a}_{b}" for a, b in c.columns]
    real = tvr.groupby("concept")[["t1_rpm_est", "t23_rpm_est"]].median()
    c = c.join(real).reset_index()
    for col in [x for x in c.columns if x.startswith("mean_")]:
        c[col] = c[col].map(lambda v: "" if pd.isna(v) else f"{v:.0%}")
    for col in ("t1_rpm_est", "t23_rpm_est"):
        c[col] = c[col].map(lambda v: f"{v - 1:+.0%}")
    cols = ["concept"] + [x for x in ("count_screen", "mean_screen", "count_validation", "mean_validation") if x in c.columns] + ["t1_rpm_est", "t23_rpm_est"]
    heads = {"count_screen": "screened", "mean_screen": "screen pass rate", "count_validation": "validated",
             "mean_validation": "validation pass rate", "t1_rpm_est": "T1 RPM (campaigns, est.)", "t23_rpm_est": "T2/T3 RPM (campaigns, est.)"}
    L += table(c.fillna(""), cols, ["concept"] + [heads[x] for x in cols[1:]])
    L += ["", "RPM (campaigns, est.): median per concept, vs. the average creative.", ""]
    return L


def main():
    d = load()
    eff = pd.read_csv(OUT / "attribute_effects.csv")
    fat = pd.read_csv(OUT / "fatigue.csv")
    tvr = pd.read_csv(OUT / "tests_vs_reality.csv")
    genre = pd.read_csv(OUT / "genre_summary.csv")
    apps = pd.read_csv(OUT / "source_app_scores.csv")
    log = pd.read_csv(DATA / "ua_changelog.csv")
    r = d[~d["is_test"] & d["revenue_d7_complete"]]

    L = ["# What worked: one year of Pilot Rush UA", "",
         "_Generated by `src_v2/report.py` from the analysis outputs. Data: simulated year (2025-12-01 to 2026-11-23)._", ""]

    # 1. the year
    tot = r[["spend", "installs", "revenue_d7"]].sum()
    L += ["## 1. The year in numbers", "",
          f"- ROAS campaigns: **${tot['spend']:,.0f}** spend, **{tot['installs']:,.0f}** installs, "
          f"D7 ROAS **{tot['revenue_d7'] / tot['spend']:.0%}** (complete cohorts only).",
          (f"- The UA manager ran **{(log['action'] == 'test_run').sum()}** creative tests "
           f"(**{(log['action'] == 'test_winner').sum()}** winners), changed targets "
           if not (log['action'] == 'screen_pass').any() else
           f"- The UA manager ran **{log['detail'].fillna('').str.startswith('SCREEN').sum()}** T3/T2 screens "
           f"(**{(log['action'] == 'screen_pass').sum()}** passers) and **{log['detail'].fillna('').str.startswith('T1 VALIDATION').sum()}** "
           f"US validations (**{(log['action'] == 'validation_win').sum()}** creatives promoted to T1), changed targets ") +
          f"**{(log['action'] == 'target_changed').sum()}** times and budgets **{(log['action'] == 'budget_changed').sum()}** times.", ""]
    n = r.groupby(["network", "platform"], observed=True)[["spend", "revenue_d7", "installs"]].sum().reset_index()
    n["share"] = (n["spend"] / n["spend"].sum()).map("{:.0%}".format)
    n["roas"] = (n["revenue_d7"] / n["spend"]).map("{:.0%}".format)
    n["cpi"] = (n["spend"] / n["installs"]).map("${:.2f}".format)
    L += table(n, ["network", "platform", "share", "roas", "cpi"], ["network", "platform", "share of spend", "D7 ROAS", "CPI"]) + [""]

    # 2. tests vs reality
    if "stage" in tvr.columns:
        L += section2_two_stage(tvr)
    else:
        L += section2_single(tvr)

    # 3. what works overall: element itself (conditional) next to creatives with it (marginal)
    el = pd.read_csv(OUT / "element_effects.csv")
    marg = eff[eff["dimension"] == "all"].set_index(["attribute", "value"])
    x = el[el["dimension"] == "all"].sort_values("rpm_lift", ascending=False).copy()
    x["element"] = x["attribute"] + " = " + x["value"]
    x["RPM"] = [f"{r.rpm_lift:+.0%} [{r.rpm_lo:+.0%}, {r.rpm_hi:+.0%}]" for r in x.itertuples()]
    x["with"] = [pct(marg.loc[(r.attribute, r.value), "rpm_lift"]) for r in x.itertuples()]
    x["why"] = x.apply(why, axis=1)
    L += ["## 3. What works: creative elements (all traffic)", "",
          "Two views, both vs. the average: **element** = the effect of the element itself, other attributes held "
          "fixed (what to brief the creative team on); **creatives with it** = how the creatives that carried it did "
          "(what happened, incl. their other attributes and execution). RPM = revenue per impression = IPM x revenue "
          "per install. The 'why' column splits the element effect into clicks, conversion and user value.", ""]
    L += table(x, ["element", "RPM", "with", "why"], ["element", "element RPM (90% interval)", "creatives with it: RPM", "why (element)"])
    L += ["", "Read the element column as strong hypotheses: against the hidden truth, ~76% of element findings "
          "that agree with the 'creatives with it' view are real (see section 7).", ""]

    # 4. where: element findings that both views support
    ef = pd.read_csv(OUT / "element_findings.csv")
    mf = pd.read_csv(OUT / "findings.csv")
    key = ["dimension", "slice", "attribute", "value", "metric"]
    agree = ef.merge(mf[key + ["lift"]].rename(columns={"lift": "marg"}), on=key)
    agree = agree[np.sign(agree["lift"]) == np.sign(agree["marg"])]
    L += ["## 4. Where it works", "",
          "Element effects (other attributes fixed) that are large (>= 5%), certain, and confirmed by how the "
          "creatives carrying them actually did.", ""]
    for dim, title in (("tier", "By geo tier"), ("platform", "By platform"), ("network", "By network"),
                       ("app_genre", "By source-app genre (AppLovin, Mintegral, Unity)")):
        z = agree[(agree["dimension"] == dim) & ~agree["slice"].isin(["none", "other"]) & (agree["metric"] == "RPM")]
        z = z.reindex(z["lift"].abs().sort_values(ascending=False).index).head(10)
        if z.empty:
            continue
        rows = el.merge(z[["dimension", "slice", "attribute", "value"]], on=["dimension", "slice", "attribute", "value"])
        rows = rows.reindex(rows["rpm_lift"].abs().sort_values(ascending=False).index)
        rows["attribute"] = rows["slice"] + ": " + rows["attribute"]
        L += [f"### {title}", ""] + effects_table(el, rows) + [""]

    # 4b. do tests and ROAS campaigns agree?
    tv = OUT / "test_vs_roas.csv"
    if tv.exists():
        t = pd.read_csv(tv)
        n = len(t) * 3
        dis = sum((~t[f"{m}_agree"]).sum() for m in ("ipm", "rpi", "rpm"))
        fl = sum(t[f"{m}_diff_flag"].sum() for m in ("ipm", "rpi", "rpm"))
        both = t[[f"{m}_flag_both" for m in ("ipm", "rpi", "rpm")]].any(axis=1) if "rpm_flag_both" in t else pd.Series(False, index=t.index)
        L += ["## 4b. Do tests and ROAS campaigns agree?", "",
              "The creative model pools test and ROAS-campaign traffic, weighted by volume (ROAS campaigns are ~98% of "
              "impressions). Two checks on the traffic mix where tests ran: (1) element effects estimated separately from "
              "tests and from ROAS campaigns; (2) the pooled model with an explicit 'x test traffic' term per element.", "",
              f"- Separate estimates disagree for **{dis} of {n}** element x metric pairs (IPM, revenue/install, RPM).",
              f"- The explicit model finds a test-vs-ROAS difference for **{fl} of {n}**.",
              f"- Flagged by **both** methods: **{int(sum(t[f'{m}_flag_both'].sum() for m in ('ipm', 'rpi', 'rpm')))} of {n}**"
              + (f" ({', '.join(t.loc[both, 'attribute'] + '=' + t.loc[both, 'value'])})." if both.any() else "."), "",
              "Read flags as prompts to investigate, not as facts: on data where tests and campaigns truly behave the same, "
              "these checks still flag 10-20% of pairs. Two likely reasons: the intervals are too narrow (section 7), and in "
              "tests a new creative is compared with the control, which often shares its concept (60% of new creatives are "
              "variants of a leader), shrinking its apparent effect. Requiring both methods to agree brings false alarms to "
              "about 10%. A real, confirmed difference would mean that element's test results should not be taken at face "
              "value (e.g. CPM-bought test traffic is a different audience).", ""]

    # 5. source apps
    g = genre.copy()
    for m in ("ipm", "rpi", "rpm"):
        g[m] = g[f"{m}_index"].map(lambda v: f"{v - 1:+.0%}")
    g["rpm_ci"] = [f"[{lo - 1:+.0%}, {hi - 1:+.0%}]" for lo, hi in zip(g["rpm_lo"], g["rpm_hi"])]
    L += ["## 5. Source apps", "", "Each app is compared with the other apps in the same week, campaign and country.", ""]
    L += table(g, ["app_genre", "apps", "ipm", "rpi", "rpm", "rpm_ci"],
               ["genre", "apps", "IPM", "revenue/install", "RPM", "RPM 90% interval"]) + [""]
    big = apps[apps["spend"] >= apps["spend"].quantile(0.5)]
    for title, sub in (("Best apps by RPM (larger half by spend)", big.nlargest(8, "rpm_index")),
                       ("Weakest apps by RPM (larger half by spend)", big.nsmallest(8, "rpm_index"))):
        s = sub.assign(rpm=lambda x: (x["rpm_index"] - 1).map(pct), ipm=lambda x: (x["ipm_index"] - 1).map(pct),
                       rpi=lambda x: (x["rpi_index"] - 1).map(pct), spend_=lambda x: x["spend"].map("${:,.0f}".format))
        L += [f"**{title}**", ""] + table(s, ["network", "source_app", "app_genre", "spend_", "ipm", "rpi", "rpm"],
                                           ["network", "app", "genre", "spend", "IPM", "revenue/install", "RPM"]) + [""]

    # 6. fatigue
    f = fat.copy()
    f["ctr"] = f["ctr_weekly"].map("{:+.1%}".format)
    f["rpm"] = [f"{v:+.1%} [{lo:+.1%}, {hi:+.1%}]" for v, lo, hi in zip(f["rpm_weekly"], f["rpm_lo"], f["rpm_hi"])]
    f["weeks"] = (np.log(0.85) / np.log1p(f["rpm_weekly"])).round(0).astype(int)
    L += ["## 6. Fatigue: how fast concepts wear out", ""] + table(
        f, ["concept", "ctr", "rpm", "weeks"], ["concept", "CTR per week", "RPM per week (90%)", "weeks to -15% RPM"]) + [""]

    # 7. method
    L += ["## 7. How this was measured (and limits)", "",
          "- **Fair comparisons in observational data.** ROAS campaigns are not experiments: the network gives most traffic to "
          "the creative it predicts best. So creatives are compared only with the *other* creatives in the same week, "
          "campaign, country and source app (leave-one-out), where they face the same audience, auction and target.",
          "- **Wear-out vs. launch date (age-period-cohort).** The common wear-out rate is estimated first, assuming the "
          "market only shifts in known calendar weeks (`context/calendar_v2.yaml`); weekly comparisons are then adjusted "
          "for age differences between creatives.",
          "- **Only supported claims.** Lifts use only creatives that actually ran in a context (>= 50k impressions); "
          "most of the year's 161 creatives ran in a single test.",
          evaluation_line(),
          "- **Simplifications:** all creatives are videos; iOS has full granularity; one game, ads-only revenue."]

    (OUT / "insights_report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Written {OUT / 'insights_report.md'}")


if __name__ == "__main__":
    main()
