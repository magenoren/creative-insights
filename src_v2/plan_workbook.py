"""Writes the 4-week creative plan workbook (one workbook, one tab per part)."""

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

from src.campaign_workbooks import FONT, write_section, write_table, write_title

PCT, RATIO, INT, USD = "0.0%", "0.00", "#,##0", "$#,##0"


def _sheet(wb, title, heading, note, df, formats=None, widths=None):
    ws = wb.create_sheet(title[:31])
    row = write_title(ws, 1, heading, note)
    if df is None or len(df) == 0:
        ws.cell(row=row, column=1, value="Nothing recommended.").font = Font(name=FONT)
        return ws
    write_table(ws, df, row, formats or {}, widths)
    ws.freeze_panes = ws.cell(row=row + 1, column=1)
    return ws


def write_workbook(path, summary, changes, blocks, new_camps, whitelists, screen_lists, tests, briefs, budget):
    wb = Workbook()
    wb.remove(wb.active)

    ws = wb.create_sheet("Plan summary")
    row = write_title(ws, 1, f"Creative plan: {summary['weeks']} weeks from {summary['plan_start']}",
                      "Rule-based plan from this year's analysis (outputs_v3). ROAS targets and budgets of existing "
                      "campaigns are left to the team's weekly rule.")
    row = write_section(ws, row, "At a glance")
    for label, val in [("Creatives to remove from campaigns", summary["creative_removals"]),
                       ("Creatives to add to campaigns", summary["creative_additions"]),
                       ("Source apps to block", summary["app_blocks"]),
                       ("New whitelist ROAS campaigns", summary["new_campaigns"]),
                       ("Tests", summary["tests"]), ("Test budget (4 weeks)", summary["test_budget"]),
                       ("New creative briefs", summary["new_briefs"]),
                       ("Per-install revenue noise (CV squared, from the data)", summary["revenue_noise_cv2"])]:
        ws.cell(row=row, column=1, value=label).font = Font(name=FONT)
        c = ws.cell(row=row, column=2, value=val); c.font = Font(name=FONT)
        if "budget" in label:
            c.number_format = USD
        row += 1
    ws.column_dimensions["A"].width = 55
    ws.column_dimensions["B"].width = 16

    _sheet(wb, "Campaign changes", "Part 1: creatives to remove from / add to existing ROAS campaigns",
           "Remove: expected 4-week RPM (incl. wear-out) < 0.85x the campaign's best, running >= 3 weeks, still >= 5% of the "
           "campaign's spend (smaller ones are left to weekly pruning). "
           "Add: T1 campaigns only validated creatives; T2/T3 also screen passers. RPM = index vs. the average creative.",
           changes, {"expected_rpm_4w": RATIO, "campaign_best": RATIO, "campaign_weekly_spend": USD, "spend_share": "0%"}, {"reason": 80})
    _sheet(wb, "Blocklist", "Part 1: source apps to block (AppLovin, Mintegral, Unity)",
           "RPM index < 0.70 vs. other apps in the same week, campaign and country, with >= 2,000 installs.",
           blocks, {"spend": USD, "installs": INT, "ipm_index": RATIO, "rpi_index": RATIO, "rpm_index": RATIO}, {"reason": 60})
    _sheet(wb, "New campaigns", "Part 2: new whitelist ROAS campaigns",
           "Worldwide whitelists of the best app genres (restricted to T1 these apps are too small). Predicted D7 ROAS = "
           "recent ROAS of the network/platform x the whitelist's genre RPM index (an estimate). "
           "Whitelists are in the WL tabs.", new_camps,
           {"predicted_d7_roas": "0.0", "capacity_per_week": USD, "weekly_budget": USD}, {"basis": 60, "creatives": 40})
    for name, wl in whitelists.items():
        p = name.split("_")
        _sheet(wb, f"WL {p[2]} {p[0]}", f"Whitelist for {name}", f"{len(wl)} apps, network's own app names.", wl,
               {c: INT for c in wl.columns if c.startswith("weekly")})
    for name, wl in screen_lists.items():
        _sheet(wb, name, f"Whitelist for the {name.replace('WL screen ', '')} whitelist screen",
               "Unused apps of the best genres, largest first.", wl, {c: INT for c in wl.columns if c.startswith("weekly")})
    _sheet(wb, "Tests", "Part 3: tests, week by week",
           "Detectable RPM difference = smallest difference the test finds with 80% power, from this year's revenue noise.",
           tests, {"budget": USD, "usd_per_creative": USD}, {"creatives": 45, "hypothesis": 60, "decision_rule": 50})
    _sheet(wb, "Creative briefs", "Part 3: new creatives to produce",
           "Predicted T1 RPM from this year's element effects (tier + platform), with a rough 90% range. "
           "Best bets: highest prediction. Learning: uncertain but promising - the test answers an open question.",
           briefs.drop(columns=["upper"]), {"pred_t1_rpm": RATIO, "uncertainty": "0.000"}, {"why": 70})
    _sheet(wb, "Budget", "Budget", "", budget, {"4-week total": USD})
    wb.save(path)
