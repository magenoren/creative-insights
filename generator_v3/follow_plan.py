"""
Close the loop: carry out the 4-week creative plan (outputs_v3/plan/plan.json) in the simulator,
the way the team would run it in real life, and record what happens.

1. Replays the year exactly (same seed, same decisions) - checked against data_v3.
2. Week 53 (2026-11-30): applies part 1 (creatives removed / added in existing campaigns, apps
   blocked on their networks) and launches part 2's whitelist campaigns.
3. Weeks 53-56: runs every planned test in its week. New briefs are produced when their screen
   comes up (each gets its own hidden execution quality - the brief only fixes the attributes).
   Decision rules are the playbook's: screen passers -> T2/T3 campaigns, US validation winners
   (RPM >= 1.05x control) -> T1 campaigns. Whitelist screens are recorded for evaluation.
   The team keeps managing targets, budgets and pruning with its weekly rules.

Outputs: data_v3_followup/ (the 4 new weeks: same files as data_v3, creatives.csv incl. the
produced briefs) and ground_truth_v3_followup/.

Run from the project root:   python generator_v3/follow_plan.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulate as S                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.load(open(ROOT / "outputs_v3" / "plan" / "plan.json", encoding="utf-8"))
YEAR_WEEKS = 52
S.CFG["n_weeks"] = YEAR_WEEKS + 4
S.CFG["calendar"] += [                                 # the same seasonal pattern as December 2025
    {"weeks": ["2026-11-30", "2026-12-07"], "countries": "all", "cpm": 1.20, "value": 1.15, "name": "Holiday season"},
    {"weeks": ["2026-12-14", "2026-12-21"], "countries": "all", "cpm": 1.35, "value": 1.25, "name": "Christmas"}]
S.OUT, S.TRUTH = ROOT / "data_v3_followup", ROOT / "ground_truth_v3_followup"
ATTRS = S.ATTRS


class Follow:
    def __init__(self):
        self.sim = S.Simulation()
        self.sim.calibrate()
        w = self.sim.world
        self.app_index = {n: i for i, n in enumerate(w.apps["source_app"])}
        self.brief_map = {}

    def ci(self, name, week):
        """Creative index from 'PR_0123', or produce a brief ('NEW_03') the first time it is needed."""
        crs = self.sim.crs
        if name.startswith("NEW_"):
            if name not in self.brief_map:
                b = next(x for x in PLAN["briefs"] if x["brief"] == name)
                self.brief_map[name] = crs.make(week, {a: b[a] for a in ATTRS}, "brief", name)
                self.log(week, "creative_produced", None, crs.rows[self.brief_map[name]]["creative"], f"brief {name}")
            return self.brief_map[name]
        return int(name.split("_")[1]) - 1

    def log(self, w, action, camp, creative, detail, c=None):
        self.sim.log.append({"week": w, "action": action, "campaign": camp, "creative": creative, "detail": detail,
                             "network": c["network"] if c else None, "platform": c["platform"] if c else None})

    def apply_plan(self, w):
        sim = self.sim
        by_name = {c["name"]: c for c in sim.active(w)}
        for ch in PLAN["campaign_changes"]:
            c = by_name.get(ch["campaign"])
            if c is None:
                continue
            ci = self.ci(ch["creative"], w)
            if ch["action"] == "remove" and ci in c["creatives"] and len(c["creatives"]) > 2:
                del c["creatives"][ci]
                self.log(w, "creative_removed", c["name"], ch["creative"], "plan: " + ch["reason"], c)
            elif ch["action"] == "add" and ci not in c["creatives"] and len(c["creatives"]) < 6:
                c["creatives"][ci] = w
                self.log(w, "creative_added", c["name"], ch["creative"], "plan: " + ch["reason"], c)
        blocked = {}
        for b in PLAN["app_blocks"]:
            blocked.setdefault(b["network"], set()).add(self.app_index[b["source_app"]])
        for nc in PLAN["new_campaigns"]:
            p = nc["campaign"].split("_")
            countries = list(sim.world.countries.index)
            c = sim._new_campaign(nc["network"], nc["platform"], p[1], countries, w, float(nc["weekly_budget"]),
                                  int(nc["starting_target"]), {self.ci(x, w): w for x in nc["creatives"].split(", ")})
            c["whitelist"] = {self.app_index[a] for a in PLAN["whitelists"][nc["campaign"]]}
            self.log(w, "whitelist_campaign_launched", c["name"], nc["creatives"],
                     f"plan: {len(c['whitelist'])} apps, ${nc['weekly_budget']:,.0f}/week, target {nc['starting_target']}%", c)
        for c in sim.active(w):
            if c["network"] in blocked:
                c["blocked"] = blocked[c["network"]]
        for net, apps in blocked.items():
            self.log(w, "apps_blocked", None, None, f"plan: {len(apps)} apps blocked on {net}")

    def run_test(self, w, t):
        sim, crs = self.sim, self.sim.crs
        names = [x.split(" ")[0] for x in t["creatives"].split(", ")]
        cidx = [self.ci(n, w) for n in names]
        wl, tag = None, ""
        if t["type"] == "whitelist screen":
            wl = {self.app_index[a] for a in PLAN["whitelists"][f"WL screen {t['network']}"]}
            tag = "-wl"
        m, name = sim._test(w, t["network"], t["platform"], t["geo"], cidx, float(t["usd_per_creative"]), wl, tag)
        ctrl = m.loc[cidx[0]]
        detail = "; ".join(f"{crs.rows[ci]['creative']} IPM {m.loc[ci, 'ipm']:.1f} CVR {m.loc[ci, 'cvr']:.0%} "
                           f"RPM ${m.loc[ci, 'rpm']:.2f}" for ci in cidx)
        self.log(w, "test_run", name, ", ".join(crs.rows[ci]["creative"] for ci in cidx), f"PLAN {t['type'].upper()} in "
                 f"{t['geo']}; control {crs.rows[cidx[0]]['creative']}; {detail}", {"network": t["network"], "platform": t["platform"]})
        g = S.PB["screen"]
        for ci in cidx[1:]:
            x = m.loc[ci]
            if t["type"] == "T1 validation":
                ok = x["rpm"] >= S.PB["validation"]["rpm_vs_control"] * ctrl["rpm"]
                self.log(w, "validation_win" if ok else "validation_fail", name, crs.rows[ci]["creative"],
                         f"RPM {x['rpm'] / ctrl['rpm']:.2f}x T1 leader", {"network": t["network"], "platform": t["platform"]})
                if ok:
                    sim.pending["T1"].append(ci)
            elif t["type"] == "T3/T2 screen":
                ok = (x["rpm"] >= g["rpm_vs_control"] * ctrl["rpm"] and x["ipm"] >= g["ipm_vs_control"] * ctrl["ipm"]
                      and x["cvr"] >= g["cvr_vs_control"] * ctrl["cvr"])
                self.log(w, "screen_pass" if ok else "screen_fail", name, crs.rows[ci]["creative"],
                         f"RPM {x['rpm'] / ctrl['rpm']:.2f}x, IPM {x['ipm'] / ctrl['ipm']:.2f}x, CVR {x['cvr'] / ctrl['cvr']:.2f}x control",
                         {"network": t["network"], "platform": t["platform"]})
                if ok:
                    sim.pending["T23"].append(ci)

    def run(self):
        sim = self.sim
        for w in range(YEAR_WEEKS):                          # the year, exactly as in data_v3
            sim.relaunch(w); sim.promote(w); sim.run_screen(w); sim.run_validation(w)
            for c in sim.active(w):
                sim.run_campaign(c, w)
            sim.manage(w)
        for w in range(YEAR_WEEKS, YEAR_WEEKS + 4):          # the plan's 4 weeks
            if w == YEAR_WEEKS:
                self.apply_plan(w)
            sim.promote(w)
            for t in PLAN["tests"]:
                if YEAR_WEEKS + int(t["week"]) - 1 == w:
                    self.run_test(w, t)
            for c in sim.active(w):
                if c["network"] in {b["network"] for b in PLAN["app_blocks"]} and "blocked" not in c:
                    c["blocked"] = {self.app_index[b["source_app"]] for b in PLAN["app_blocks"] if b["network"] == c["network"]}
                sim.run_campaign(c, w)
            sim.manage(w)
            print(f"  plan week {w - YEAR_WEEKS + 1}/4")


def main():
    f = Follow()
    f.run()
    df = S.write(f.sim)                                   # writes all 56 weeks to data_v3_followup/ ...
    year = pd.read_parquet(ROOT / "data_v3" / "ua_performance.parquet")
    replay = df[df["date_week"].astype(str) < "2026-11-30"]
    same = len(replay) == len(year) and int(replay["installs"].sum()) == int(year["installs"].sum())
    print(f"replay of the year identical to data_v3: {same}")
    new = df[df["date_week"].astype(str) >= "2026-11-30"].reset_index(drop=True)      # ... keep only the 4 new weeks
    new.to_parquet(S.OUT / "ua_performance.parquet", index=False)
    new.sample(min(20000, len(new)), random_state=1).sort_index().to_csv(S.OUT / "ua_performance_sample.csv", index=False)
    log = pd.read_csv(S.OUT / "ua_changelog.csv")
    log[log["date_week"] >= "2026-11-30"].to_csv(S.OUT / "ua_changelog.csv", index=False)
    cr = pd.read_csv(S.OUT / "creatives.csv")
    cr["brief"] = cr["creative"].map({f.sim.crs.rows[i]["creative"]: b for b, i in f.brief_map.items()})
    cr.to_csv(S.OUT / "creatives.csv", index=False)
    print(f"{len(new):,} rows in the 4 plan weeks; briefs produced: "
          f"{ {b: f.sim.crs.rows[i]['creative'] for b, i in f.brief_map.items()} }")


if __name__ == "__main__":
    main()
