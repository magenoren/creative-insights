"""
Phase 2: the 4-week CREATIVE plan, built by rules from this year's analysis (outputs_v3).

Part 1  Changes to existing ROAS campaigns
        remove: expected 4-week RPM (incl. fatigue) < 0.85 x the campaign's best, running >= 3 weeks
        add:    T1 campaigns only validated creatives; T2/T3 campaigns screen passers or strong scorers; max 6
        block:  source apps with RPM index < 0.70 and >= 2,000 installs (AppLovin, Mintegral, Unity)
Part 2  New whitelist ROAS campaigns (AppLovin, Mintegral, Unity) on app genres whose RPM is clearly
        above average; max 4, max +10% of weekly ROAS spend, predicted to meet the geo's starting
        target with >= $1.5k/week of inventory
Part 3  Tests ($12k): US validations ($1,500 Android / $2,500 iOS per creative) for re-tests and
        screen passers; weekly T3/T2 screens ($100 per creative); 1-2 whitelist screens of promising
        unused apps; ~8 new creative briefs (~5 best bets, ~3 learning)
ROAS targets and budgets of existing campaigns are out of scope (the team's weekly rule handles them).

Output: outputs_v3/plan/creative_plan.xlsx (+ plan.json for the narrative step)

Run from the project root (after the v3 analysis):   python -m src_v2.plan   (with UA_VERSION=v3)
"""

import itertools
import json

import numpy as np
import pandas as pd

from src_v2.load import ATTRS, load
from src_v2.paths import DATA, OUT

PLAN_START = "2026-11-30"
WEEKS = 4
RUN_WEEKS = 4
TIER_OF = {"us": "T1", "t1x": "T1", "br": "T2", "latam": "T2", "sea": "T3", "ww": "T3"}
TARGET = {"T1": 40, "T2": 35, "T3": 35}          # starting D7 ROAS targets (+5 on iOS; US 45)
SOURCE_APP_NETWORKS = ["applovin", "mintegral", "unity"]
R = dict(remove_below=0.85, min_weeks_running=3, max_creatives=6,
         min_spend_share=0.05, max_adds=2,
         block_rpm=0.70, block_min_installs=2000,
         max_new_campaigns=4, max_extra_spend_share=0.10, min_campaign_budget=1500, inventory_winnable=0.40,
         test_budget=12000, validation_usd={"android": 1500, "ios": 2500}, screen_usd=100,
         new_briefs=8, best_bets=5, learning=3, max_per_concept=2, max_per_intro=3, whitelist_screens=2)


# =====================================================================
# Inputs
# =====================================================================
class Inputs:
    def __init__(self):
        self.d = load()
        self.W = self.d["date_week"].max()
        self.r = self.d[~self.d["is_test"]]
        self.log = pd.read_csv(DATA / "ua_changelog.csv")
        self.cr = pd.read_csv(DATA / "creatives.csv").set_index("creative")
        self.scores = pd.read_csv(OUT / "creative_scores.csv")          # creative x tier x platform (where it ran)
        self.tier_scores = pd.read_csv(OUT / "creative_tier_scores.csv")  # every creative x tier (incl. predicted)
        self.fat = pd.read_csv(OUT / "fatigue.csv").set_index("concept")["rpm_weekly"]
        self.elem = pd.read_csv(OUT / "element_effects.csv")
        self.apps = pd.read_csv(OUT / "source_app_scores.csv")
        self.genres = pd.read_csv(OUT / "genre_summary.csv").set_index("app_genre")
        self.tvr = pd.read_csv(OUT / "tests_vs_reality.csv")
        self.inv = pd.read_csv(DATA / "source_apps.csv")
        self.validated = set(self.log.loc[self.log["action"] == "validation_win", "creative"])
        self.screen_passed = set(self.log.loc[self.log["action"] == "screen_pass", "creative"])
        self.cv2 = self._revenue_noise()
        self.cpi = self._cpi()

    def _revenue_noise(self) -> float:
        """Per-install revenue CV^2: spread of revenue per install across apps of the same creative,
        campaign, country and week (conservative: app differences add to it)."""
        x = self.r[self.r["revenue_d7_complete"] & (self.r["installs"] >= 20) & self.r["source_app"].ne("none")]
        vals = []
        for _, s in x.groupby(["campaign", "date_week", "country", "creative"]):
            mu = s["revenue_d7"].sum() / s["installs"].sum()
            if len(s) >= 5 and mu > 0:
                vals.append((s["installs"] * (s["revenue_d7"] / s["installs"] - mu) ** 2).sum() / ((len(s) - 1) * mu ** 2))
        return float(np.median(vals))

    def _cpi(self) -> pd.Series:
        t = self.d[self.d["is_test"]]
        g = t.groupby(["country", "platform", "network"])[["spend", "installs"]].sum()
        return g["spend"] / g["installs"].clip(lower=1)

    def rpm(self, creative, tier, platform) -> float:
        s = self.scores[(self.scores["creative"] == creative) & (self.scores["tier"] == tier) & (self.scores["platform"] == platform)]
        if len(s):
            return float(s["rpm"].iloc[0])
        t = self.tier_scores[(self.tier_scores["creative"] == creative) & (self.tier_scores["tier"] == tier)]
        return float(t["rpm"].iloc[0]) if len(t) else np.nan

    def age(self, creative) -> float:
        return (pd.Timestamp(PLAN_START) - pd.Timestamp(self.cr.loc[creative, "launch_week"])).days / 7

    def expected_4w(self, creative, tier, platform) -> float:
        """Expected RPM index over the next 4 weeks: launch RPM x the concept's wear-out from its current age."""
        f = self.fat.get(self.cr.loc[creative, "concept"], -0.02)
        a = self.age(creative)
        return self.rpm(creative, tier, platform) * float(np.mean((1 + f) ** (a + np.arange(RUN_WEEKS))))

    def mde(self, installs: float) -> float:
        """Smallest RPM difference a 2-arm test detects with 80% power (one-sided 5%)."""
        return 2.49 * np.sqrt(2 * self.cv2 / max(installs, 1))


def campaign_info(name: str) -> dict:
    p = name.split("_")
    return {"platform": p[0], "setup": p[1], "network": p[2], "tier": TIER_OF.get(p[1], "T3")}


# =====================================================================
# Part 1: existing campaigns
# =====================================================================
def part1(I: Inputs) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    recent = I.r[I.r["date_week"] >= (pd.Timestamp(I.W) - pd.Timedelta(weeks=1)).date().isoformat()]
    active = recent.groupby(["campaign", "creative"], observed=True)["spend"].sum().reset_index()
    first_seen = I.r.groupby(["campaign", "creative"], observed=True)["date_week"].min()
    weekly_spend = I.r[I.r["date_week"] == I.W].groupby("campaign", observed=True)["spend"].sum()
    for camp, g in active.groupby("campaign"):
        info = campaign_info(camp)
        tier, plat = info["tier"], info["platform"]
        share = (g.set_index("creative")["spend"] / g["spend"].sum()).to_dict()
        cur = {c: I.expected_4w(c, tier, plat) for c in g["creative"] if c in I.cr.index}
        cur = {c: v for c, v in cur.items() if not np.isnan(v)}
        if not cur:
            continue
        best = max(cur.values())
        keep = dict(cur)
        for c, v in cur.items():
            weeks_running = (pd.Timestamp(PLAN_START) - pd.Timestamp(first_seen.loc[(camp, c)])).days / 7
            # creatives the network already starves (< 5% of spend) are left to the team's weekly pruning
            if (v < R["remove_below"] * best and weeks_running >= R["min_weeks_running"] and len(keep) > 2
                    and share.get(c, 0) >= R["min_spend_share"]):
                del keep[c]
                rows.append({"campaign": camp, **info, "action": "remove", "creative": c,
                             "expected_rpm_4w": round(v, 3), "campaign_best": round(best, 3),
                             "spend_share": round(share.get(c, 0), 3),
                             "reason": f"expected 4-week RPM {v / best:.2f}x the campaign's best "
                                       f"(incl. wear-out, {I.cr.loc[c, 'concept']}), running {weeks_running:.0f} weeks, "
                                       f"{share.get(c, 0):.0%} of the campaign's spend"})
        # candidates to add
        pool = I.validated if tier == "T1" else (I.screen_passed | I.validated)
        cands = {c: I.expected_4w(c, tier, plat) for c in pool if c not in cur and c in I.cr.index}
        cands = {c: v for c, v in cands.items() if not np.isnan(v)}
        worst_kept = min(keep.values())
        added = 0
        for c, v in sorted(cands.items(), key=lambda x: -x[1]):
            if len(keep) >= R["max_creatives"] or v <= worst_kept or added >= R["max_adds"]:
                break
            added += 1
            keep[c] = v
            rows.append({"campaign": camp, **info, "action": "add", "creative": c, "expected_rpm_4w": round(v, 3),
                         "campaign_best": round(best, 3),
                         "reason": f"{'validated in a US test' if c in I.validated else 'passed a T3/T2 screen'}; "
                                   f"expected 4-week RPM {v / best:.2f}x the campaign's best"})
    changes = pd.DataFrame(rows)
    if len(changes):
        changes["campaign_weekly_spend"] = changes["campaign"].map(weekly_spend).round(0)

    # app blocks: per network, apps clearly worse than the other apps in the same campaigns
    b = I.apps[(I.apps["rpm_index"] < R["block_rpm"]) & (I.apps["installs"] >= R["block_min_installs"])].copy()
    b["reason"] = [f"RPM index {x:.2f} (IPM {i:.2f} x revenue/install {v:.2f}) on {n:,} installs"
                   for x, i, v, n in zip(b["rpm_index"], b["ipm_index"], b["rpi_index"], b["installs"])]
    blocks = b[["network", "source_app", "app_genre", "spend", "installs", "ipm_index", "rpi_index", "rpm_index", "reason"]]
    return changes, blocks.sort_values("rpm_index")


# =====================================================================
# Part 2: new whitelist campaigns
# =====================================================================
def concept_genre_lift(I: Inputs, concept: str, genre: str) -> float:
    e = I.elem[(I.elem["dimension"] == "app_genre") & (I.elem["slice"] == genre) &
               (I.elem["attribute"] == "concept") & (I.elem["value"] == concept)]
    return float(e["rpm_lift"].iloc[0]) if len(e) else 0.0


def pick_creatives(I: Inputs, tier, platform, genre=None, pool=None, n=4) -> list:
    pool = pool if pool is not None else (I.validated if tier == "T1" else I.validated | I.screen_passed)
    sc = []
    for c in pool:
        if c not in I.cr.index:
            continue
        v = I.expected_4w(c, tier, platform)
        if genre:
            v *= 1 + concept_genre_lift(I, I.cr.loc[c, "concept"], genre)
        if not np.isnan(v):
            sc.append((c, v))
    out, per = [], {}
    for c, v in sorted(sc, key=lambda x: -x[1]):
        k = I.cr.loc[c, "concept"]
        if per.get(k, 0) < R["max_per_concept"]:
            out.append((c, v)); per[k] = per.get(k, 0) + 1
        if len(out) == n:
            break
    return out


def part2(I: Inputs, changes: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Worldwide whitelist campaigns on the app genres whose RPM is clearly above average.
    (Restricted to T1 these apps are too small: our campaigns already buy most of their inventory.)"""
    good = I.genres[I.genres["rpm_lo"] > 1.0].index.tolist()
    used = set(zip(I.apps["network"], I.apps["source_app"]))
    blocked = set(I.apps.loc[I.apps["rpm_index"] < R["block_rpm"], "source_app"])
    weekly_roas_spend = I.r[I.r["date_week"] == I.W]["spend"].sum()
    cap_total = R["max_extra_spend_share"] * weekly_roas_spend
    recent = I.r[I.r["revenue_d7_complete"] &
                 (I.r["date_week"] >= (pd.Timestamp(I.W) - pd.Timedelta(weeks=9)).date().isoformat())]
    g = recent.groupby(["network", "platform"])[["revenue_d7", "spend", "impressions"]].sum()
    base, cpm = g["revenue_d7"] / g["spend"], g["spend"] / g["impressions"] * 1000
    cands, whitelists = [], {}
    for net in SOURCE_APP_NETWORKS:
        for plat in ("android", "ios"):
            if (net, plat) not in base.index:
                continue
            inv = I.inv[(I.inv["network"] == net) & I.inv["genre"].isin(good)].copy()
            inv["imps"] = inv[f"weekly_impressions_{plat}"]
            inv = inv[(inv["imps"] > 0) & ~inv["source_app"].isin(blocked)]
            proven = set(I.apps[(I.apps["network"] == net) & (I.apps["rpm_index"] >= 1.0)]["source_app"])
            inv = inv[[a in proven or (net, a) not in used for a in inv["source_app"]]]   # proven good or never tried
            if inv.empty:
                continue
            capacity = float(inv["imps"].sum() * R["inventory_winnable"] * cpm.loc[(net, plat)] / 1000)
            lift = float(np.average(I.genres.loc[inv["genre"], "rpm_index"], weights=inv["imps"]))
            pred = base.loc[(net, plat)] * lift
            target = TARGET["T3"] + (5 if plat == "ios" else 0)
            genre_tag = "-".join(x.lower() for x in good)
            name = f"{plat}_ww-{genre_tag}_{net}_roas_{PLAN_START.replace('-', '')}"
            cands.append({"campaign": name, "network": net, "platform": plat, "geo": "WW (whitelist)",
                          "genres": ", ".join(good), "apps": len(inv), "predicted_d7_roas": round(pred * 100, 1),
                          "starting_target": target, "capacity_per_week": round(capacity, -2),
                          "meets_rules": pred * 100 >= target and capacity >= R["min_campaign_budget"],
                          "basis": f"recent D7 ROAS on {net} {plat} {base.loc[(net, plat)]:.0%} x whitelist genre RPM "
                                   f"index {lift:.2f}; capacity = {inv['imps'].sum():,.0f} weekly impressions x "
                                   f"{R['inventory_winnable']:.0%} winnable x ${cpm.loc[(net, plat)]:.2f} CPM"})
            whitelists[name] = inv[["source_app", "genre", "category", "imps", "top_countries"]].rename(
                columns={"imps": f"weekly_impressions_{plat}"})
    c = pd.DataFrame(cands)
    I.part2_candidates = c                      # kept for the narrative: why others were not proposed
    c = c[c["meets_rules"]].sort_values("predicted_d7_roas", ascending=False).head(R["max_new_campaigns"]).copy()
    budgets, left = [], cap_total
    for cap in c["capacity_per_week"]:
        bgt = float(min(cap, left / max(1, len(c) - len(budgets)))) if left > 0 else 0
        budgets.append(round(bgt, -2)); left -= bgt
    c["weekly_budget"] = budgets
    c = c[c["weekly_budget"] >= R["min_campaign_budget"]].copy()
    removed = {} if changes is None or changes.empty else \
        changes[changes["action"] == "remove"].groupby("platform")["creative"].apply(set).to_dict()
    picks, excluded = [], []
    for p in c["platform"]:
        pool = (I.validated | I.screen_passed) - removed.get(p, set())
        picks.append(", ".join(x for x, _ in pick_creatives(I, "T3", p, genre=good[0], pool=pool)))
        excluded.append(", ".join(sorted(removed.get(p, set()) & (I.validated | I.screen_passed))))
    c["creatives"] = picks
    c["excluded_creatives"] = excluded     # being removed from existing campaigns on this platform (part 1)
    return c.drop(columns="meets_rules"), {k: v for k, v in whitelists.items() if k in set(c["campaign"])}


# =====================================================================
# Part 3: tests and briefs
# =====================================================================
def predicted_combo(I: Inputs, combo: dict, tier: str, platform: str):
    """Approximate RPM index of an attribute combination: element effects for the tier and the platform,
    combined on the log scale (tier + platform - overall), with a rough uncertainty."""
    e = I.elem.set_index(["dimension", "slice", "attribute", "value"])
    mean, var = 0.0, 0.0
    for a, v in combo.items():
        parts = [("tier", tier, +1), ("platform", platform, +1), ("all", "all", -1)]
        for dim, sl, sgn in parts:
            r = e.loc[(dim, sl, a, v)]
            mean += sgn * np.log1p(r["rpm_lift"])
            hw = (np.log1p(r["rpm_hi"]) - np.log1p(r["rpm_lo"])) / (2 * 1.645)
            var += hw ** 2 * (1 if sgn > 0 else 0)
    return float(np.exp(mean)), float(np.sqrt(var))


def element_signs(I: Inputs, tier: str, platform: str) -> dict:
    """Combined estimated effect (tier + platform - overall, log scale) of every attribute value."""
    e = I.elem.set_index(["dimension", "slice", "attribute", "value"])
    out = {}
    for a in ATTRS:
        for v in sorted(I.cr[a].unique()):
            out[(a, v)] = sum(sgn * np.log1p(e.loc[(dim, sl, a, v), "rpm_lift"])
                              for dim, sl, sgn in (("tier", tier, 1), ("platform", platform, 1), ("all", "all", -1)))
    return out


def briefs(I: Inputs) -> pd.DataFrame:
    """~5 best bets (highest predicted T1 RPM, no element with a negative estimated effect) and ~3 learning
    briefs (promising but uncertain; may contain one weak element - that is the question they test).
    Diversity: max 2 per concept per platform, max 3 per intro overall, learning briefs on both platforms."""
    levels = {a: sorted(I.cr[a].unique()) for a in ATTRS}
    made = set(map(tuple, I.cr[ATTRS].to_numpy()))
    signs = {p: element_signs(I, "T1", p) for p in ("android", "ios")}
    rows = []
    for plat in ("android", "ios"):
        for combo in itertools.product(*(levels[a] for a in ATTRS)):
            if combo in made:
                continue
            m, s = predicted_combo(I, dict(zip(ATTRS, combo)), "T1", plat)
            weak = [f"{a}={v}" for a, v in zip(ATTRS, combo) if signs[plat][(a, v)] < 0]
            rows.append({"platform": plat, **dict(zip(ATTRS, combo)), "pred_t1_rpm": m, "uncertainty": s,
                         "upper": m * np.exp(1.645 * s), "weak_elements": ", ".join(weak)})
    df = pd.DataFrame(rows)
    out, per_concept, per_intro = [], {}, {}

    def ok(r):
        return (per_concept.get((r["platform"], r["concept"]), 0) < R["max_per_concept"]
                and per_intro.get(r["intro"], 0) < R["max_per_intro"]
                and not any(all(o[a] == r[a] for a in ATTRS) and o["platform"] == r["platform"] for o in out))

    def take(frame, kind, n):
        got = 0
        for _, r in frame.iterrows():
            if got >= n:
                return
            if not ok(r):
                continue
            per_concept[(r["platform"], r["concept"])] = per_concept.get((r["platform"], r["concept"]), 0) + 1
            per_intro[r["intro"]] = per_intro.get(r["intro"], 0) + 1
            out.append({**r.to_dict(), "kind": kind})
            got += 1

    best = df[df["weak_elements"] == ""]
    take(best[best["platform"] == "android"].sort_values("pred_t1_rpm", ascending=False), "best bet", 3)
    take(best[best["platform"] == "ios"].sort_values("pred_t1_rpm", ascending=False), "best bet", R["best_bets"] - 3)
    learn = df[(df["uncertainty"] > df["uncertainty"].median()) & (df["weak_elements"].str.count("=") <= 1)]
    take(learn[learn["platform"] == "android"].sort_values("upper", ascending=False), "learning", 1)
    take(learn[learn["platform"] == "ios"].sort_values("upper", ascending=False), "learning", R["learning"] - 1)
    b = pd.DataFrame(out)
    b.insert(0, "brief", [f"NEW_{i + 1:02d}" for i in range(len(b))])
    b["why"] = [f"{'highest predicted' if k == 'best bet' else 'promising but uncertain'} T1 RPM on {p}: "
                f"{m - 1:+.0%} vs. average (90% range {m * np.exp(-1.645 * s) - 1:+.0%} to {m * np.exp(1.645 * s) - 1:+.0%})"
                + (f"; open question: does it work despite {w}?" if w else "")
                for k, p, m, s, w in zip(b["kind"], b["platform"], b["pred_t1_rpm"], b["uncertainty"], b["weak_elements"])]
    return b.round(3)


def part3(I: Inputs, new_briefs: pd.DataFrame, new_campaigns: pd.DataFrame):
    tests, budget, screen_lists = [], R["test_budget"], {}
    nets = ["applovin", "mintegral", "unity", "meta"]
    leader = {}
    t1 = I.r[(I.r["date_week"] == I.W) & I.r["campaign"].astype(str).str.split("_").str[1].isin(["us", "t1x"])]
    for p in ("android", "ios"):
        s = t1[t1["platform"] == p].groupby("creative", observed=True)["spend"].sum()
        leader[p] = s.idxmax()
    t23 = I.r[(I.r["date_week"] == I.W) & ~I.r["campaign"].astype(str).str.split("_").str[1].isin(["us", "t1x"])]
    leader23 = t23.groupby("creative", observed=True)["spend"].sum().idxmax()

    # validation candidates: creatives probably better than the T1 leader that never passed a validation
    v = I.tvr.copy()
    missed = v[(~v["passed"]) & (v["t1_rpm_est"] > 1.0)].sort_values("t1_rpm_est", ascending=False)
    pending = [c for c in I.screen_passed if c not in set(v[v["stage"] == "validation"]["creative"])]
    cand = list(dict.fromkeys(list(missed["creative"]) + pending))
    cand = [c for c in cand if c not in I.validated and c in I.cr.index]
    by_plat = {p: sorted(cand, key=lambda c: -I.rpm(c, "T1", p))[:2] for p in ("android", "ios")}

    week = 1
    for p, net in (("android", "applovin"), ("ios", "applovin")):
        cs = [c for c in by_plat[p] if c != leader[p]][: (2 if p == "android" else 1)]
        if not cs:
            continue
        usd = R["validation_usd"][p]
        cost = usd * (len(cs) + 1)
        if cost > budget:
            continue
        inst = usd / float(I.cpi.loc[("US", p, net)])
        tests.append({"week": week, "type": "T1 validation", "network": net, "platform": p, "geo": "US",
                      "creatives": ", ".join([f"{leader[p]} (control)"] + cs), "whitelist": "",
                      "usd_per_creative": usd, "budget": cost, "installs_per_creative": round(inst, -1),
                      "detectable_rpm_difference": f"{I.mde(inst):.0%}",
                      "hypothesis": "re-test of creatives the analysis rates above the T1 leader but that never passed a validation",
                      "decision_rule": "promote to T1 campaigns if RPM >= 1.05 x control"})
        budget -= cost
        week += 2

    # screens: weeks 1-2 existing promising creatives; weeks 3-4 the new briefs (2 weeks of production)
    geo_cpi = I.cpi.xs("android", level="platform").groupby(level="country").mean()
    geo = geo_cpi[geo_cpi.index.isin(["IN", "PH", "ID", "MX", "BR"])].idxmin()
    def cheapest_geo(plat):
        c = I.cpi.xs(plat, level="platform").groupby(level="country").mean()
        return c[c.index.isin(["IN", "PH", "ID", "MX", "BR"])].idxmin()

    def add_screen(wk, plat, pool, label):
        nonlocal budget
        geo, net = cheapest_geo(plat), nets[len(tests) % 4]
        cost = R["screen_usd"] * (len(pool) + 1)
        if cost > budget:                       # stay within the test budget
            return
        cpi = float(I.cpi.get((geo, plat, net), np.nan))
        tests.append({"week": wk, "type": "T3/T2 screen", "network": net, "platform": plat, "geo": geo,
                      "creatives": ", ".join([f"{leader23} (control)"] + pool), "whitelist": "",
                      "usd_per_creative": R["screen_usd"], "budget": cost,
                      "installs_per_creative": round(R["screen_usd"] / cpi, -1) if cpi == cpi else "",
                      "detectable_rpm_difference": "screen: clear losers only",
                      "hypothesis": label, "decision_rule": "pass if RPM >= control, IPM >= 0.9x, CVR >= 0.85x"})
        budget -= cost

    # weeks 1-2: existing creatives with strong predicted T2/T3 RPM that never had a fair chance
    existing = [c for c in sorted(cand, key=lambda c: -I.rpm(c, "T3", "android")) if c != leader23]
    for wk in (1, 2):
        pool = existing[(wk - 1) * 3: wk * 3]
        if pool:
            add_screen(wk, "android", pool, "existing creatives with strong predicted T2/T3 RPM")
    # weeks 3-4: the new briefs (2 weeks of production), screened on their own platform
    wk = 3
    for plat in ("android", "ios"):
        nb = list(new_briefs.loc[new_briefs["platform"] == plat, "brief"])
        for i in range(0, len(nb), 3):
            add_screen(wk, plat, nb[i:i + 3], f"new {plat} briefs (best bets and learning)")
            wk = 4 if wk == 3 else 3
    # whitelist screens: promising unused apps of the best genres, before building more campaigns on them
    good = I.genres[I.genres["rpm_lo"] > 1.0].index.tolist()
    used = set(I.apps["source_app"])
    for i, net in enumerate(["unity", "mintegral"][: R["whitelist_screens"]]):
        inv = I.inv[(I.inv["network"] == net) & I.inv["genre"].isin(good) & ~I.inv["source_app"].isin(used)]
        inv = inv.sort_values("weekly_impressions_android", ascending=False).head(30)
        if inv.empty:
            continue
        top = [c for c, _ in pick_creatives(I, "T3", "android", n=2)]
        cost = R["screen_usd"] * 3
        if cost > budget:
            continue
        # test where these apps actually have inventory (a whitelist screen in a geo they don't serve gets no traffic)
        tc = inv["top_countries"].fillna("").str.split(", ").explode().value_counts()
        tc = tc[tc.index.isin(["IN", "PH", "ID", "MX", "BR"])]
        geo_wl = tc.idxmax() if len(tc) else geo
        screen_lists[f"WL screen {net}"] = inv[["source_app", "genre", "category", "weekly_impressions_android", "top_countries"]]
        tests.append({"week": 2 + i, "type": "whitelist screen", "network": net, "platform": "android", "geo": geo_wl,
                      "creatives": ", ".join([f"{leader23} (control)"] + top), "whitelist": f"{len(inv)} unused {'/'.join(good)} apps",
                      "usd_per_creative": R["screen_usd"], "budget": cost, "installs_per_creative": "",
                      "detectable_rpm_difference": "app group vs. regular traffic",
                      "hypothesis": f"unused {'/'.join(good)} apps on {net} deliver users as valuable as the genre's proven apps",
                      "decision_rule": "if app-group RPM >= 1.1 x the same creatives' regular traffic: add to whitelist campaigns"})
        budget -= cost
    return pd.DataFrame(tests).sort_values(["week", "type"]).reset_index(drop=True), screen_lists


# =====================================================================
# Main
# =====================================================================
def main():
    I = Inputs()
    out = OUT / "plan"
    out.mkdir(exist_ok=True)
    changes, blocks = part1(I)
    new_camps, whitelists = part2(I, changes)
    b = briefs(I)
    tests, screen_lists = part3(I, b, new_camps)
    budget = pd.DataFrame([
        {"item": "tests", "4-week total": tests["budget"].sum(), "note": f"cap ${R['test_budget']:,}"},
        {"item": "new whitelist campaigns (weekly)", "4-week total": new_camps["weekly_budget"].sum() * WEEKS if len(new_camps) else 0,
         "note": f"cap {R['max_extra_spend_share']:.0%} of weekly ROAS spend"}])
    summary = {"plan_start": PLAN_START, "weeks": WEEKS, "revenue_noise_cv2": round(I.cv2, 2),
               "creative_removals": int((changes["action"] == "remove").sum()) if len(changes) else 0,
               "creative_additions": int((changes["action"] == "add").sum()) if len(changes) else 0,
               "app_blocks": len(blocks), "new_campaigns": len(new_camps), "tests": len(tests),
               "test_budget": float(tests["budget"].sum()), "new_briefs": len(b)}
    from src_v2.plan_workbook import write_workbook
    write_workbook(out / "creative_plan.xlsx", summary, changes, blocks, new_camps, whitelists, screen_lists, tests, b, budget)
    with open(out / "plan.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rules": R, "campaign_changes": changes.to_dict("records"),
                   "app_blocks": blocks.to_dict("records"), "new_campaigns": new_camps.to_dict("records"),
                   "new_campaign_candidates": I.part2_candidates.drop(columns="meets_rules").to_dict("records"),
                   "tests": tests.to_dict("records"), "briefs": b.to_dict("records"),
                   "whitelists": {k: list(v["source_app"]) for k, v in {**whitelists, **screen_lists}.items()}},
                  f, indent=1, default=str)
    print(json.dumps(summary, indent=1))
    print("\nCampaign changes:\n", changes.groupby(["action", "tier"]).size().to_string() if len(changes) else "none")
    print("\nNew campaigns:\n", new_camps[["campaign", "apps", "predicted_d7_roas", "starting_target", "weekly_budget", "creatives"]].to_string(index=False))
    print("\nTests:\n", tests[["week", "type", "network", "platform", "geo", "creatives", "budget", "detectable_rpm_difference"]].to_string(index=False))
    print("\nBriefs:\n", b[["brief", "kind", "platform"] + ATTRS + ["pred_t1_rpm"]].to_string(index=False))


if __name__ == "__main__":
    main()
