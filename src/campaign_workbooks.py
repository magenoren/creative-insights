"""
Stage 4b: one Excel workbook per proposed campaign, ready to hand to a UA manager.

Tabs in each workbook
  Whitelist <network>   one per network: the apps to target, under the name
                        THAT network reports (whitelists must use the network's
                        own spelling), with historical volume and ROAS there
  Creatives             the 4 creatives in order, with description and evidence
  Recommendations       campaign summary, attribute recommendations, and the
                        apps left off the whitelists (with the reason)

The Discovery campaign is different: it targets new inventory, so its network
tabs are BLOCKLISTS - apps already covered by the other campaigns (to avoid
competing with ourselves) plus apps flagged for low ROAS.

Note: real whitelists need app IDs (bundle / store IDs). This project only
has app names, so the network's own app name is used.

Output: data/processed/campaigns/<n>_<group>.xlsx

Run from the project root (after python -m src.campaign_plan):
    python -m src.campaign_workbooks
"""

import re

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.paths import PROCESSED_DIR, RAW_DIR

OUT_DIR = PROCESSED_DIR / "campaigns"
FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="1F4E78")
SECTION_FILL = PatternFill("solid", start_color="DDEBF7")
PCT, RATIO, INT, USD = "0.0%", "0.00", "#,##0", "$#,##0"


# ---------------------------------------------------------------------
# Sheet helpers
# ---------------------------------------------------------------------
def write_table(ws, df: pd.DataFrame, start_row: int, formats: dict | None = None,
                widths: dict | None = None) -> int:
    """Write a header + rows starting at start_row; return the next free row."""
    formats = formats or {}
    for j, col in enumerate(df.columns, start=1):
        c = ws.cell(row=start_row, column=j, value=col)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HEADER_FILL
        c.alignment = Alignment(vertical="center", wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for j, (col, val) in enumerate(zip(df.columns, row), start=1):
            c = ws.cell(row=i, column=j, value=None if pd.isna(val) else val)
            c.font = Font(name=FONT)
            if col in formats:
                c.number_format = formats[col]
    for j, col in enumerate(df.columns, start=1):
        width = (widths or {}).get(col) or min(max(len(str(col)), *(len(str(v)) for v in df[col]), 8) + 2, 60)
        ws.column_dimensions[get_column_letter(j)].width = max(
            ws.column_dimensions[get_column_letter(j)].width or 0, width)
    return start_row + len(df) + 2


def write_title(ws, row: int, text: str, note: str | None = None) -> int:
    ws.cell(row=row, column=1, value=text).font = Font(name=FONT, bold=True, size=12)
    if note:
        ws.cell(row=row + 1, column=1, value=note).font = Font(name=FONT, italic=True, color="595959")
        return row + 3
    return row + 2


def write_section(ws, row: int, text: str) -> int:
    c = ws.cell(row=row, column=1, value=text)
    c.font = Font(name=FONT, bold=True)
    c.fill = SECTION_FILL
    return row + 1


# ---------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------
def network_rows(table: pd.DataFrame, app_ids, network: str) -> pd.DataFrame:
    t = table[(table["network"] == network) & table["app_id"].isin(app_ids)]
    df = t.groupby(["source_app", "app_id", "genre"], dropna=False, as_index=False).agg(
        impressions=("impressions", "sum"), installs=("installs", "sum"),
        spend=("cost", "sum"), revenue_d7=("revenue_d7", "sum"))
    df["ipm"] = df["installs"] / df["impressions"] * 1000
    df["roas_d7"] = df["revenue_d7"] / df["spend"]
    df = df.sort_values("installs", ascending=False)
    df = df.rename(columns={"source_app": f"app name on {network}",
                            "app_id": "app name (Sensor Tower)"})
    return df.drop(columns=["impressions", "revenue_d7"])


def whitelist_sheet(wb, table, apps_in, network, title, note):
    ws = wb.create_sheet(f"{title} {network}"[:31])
    row = write_title(ws, 1, f"{title} for {network}", note)
    df = network_rows(table, apps_in, network)
    write_table(ws, df, row, {"installs": INT, "spend": USD, "ipm": "0.0", "roas_d7": PCT})
    ws.freeze_panes = ws.cell(row=row + 1, column=1)
    ws.auto_filter.ref = f"A{row}:{get_column_letter(df.shape[1])}{row + len(df)}"
    return len(df)


def creatives_sheet(wb, chosen: pd.DataFrame, descriptions: pd.Series):
    ws = wb.create_sheet("Creatives")
    row = write_title(ws, 1, "Creatives to run, in order of priority",
                      "RPM index = predicted D7 revenue per impression over a 4-week run (fatigue included) "
                      "vs. the group's average creative "
                      "(1.20 = +20%). Stability = share of model re-fits that pick it again. "
                      "Refresh after = weeks until fatigue cuts RPM by 15%: plan replacements before then.")
    df = chosen.assign(description=chosen["creative_id"].map(descriptions))
    df = df[["rank", "creative_id", "intro", "concept", "length", "end_card", "rpm_index",
             "rpm_ci90", "ipm_index", "roas_index", "selection_stability", "rpm_weekly_change",
             "refresh_after_weeks", "description"]]
    df = df.rename(columns={"rpm_ci90": "rpm 90% interval", "selection_stability": "stability",
                            "rpm_weekly_change": "RPM change per week (fatigue)",
                            "refresh_after_weeks": "refresh after (weeks)"})
    write_table(ws, df, row, {"rpm_index": RATIO, "ipm_index": RATIO, "roas_index": RATIO,
                              "stability": "0%", "RPM change per week (fatigue)": PCT,
                              "refresh after (weeks)": "0.0"}, widths={"description": 80})
    for r in range(row + 1, row + 1 + len(df)):
        ws.cell(row=r, column=df.shape[1]).alignment = Alignment(wrap_text=True, vertical="top")


def recommendations_sheet(wb, plan_row, recs, excluded, wl_counts, table, apps_in, is_discovery):
    ws = wb.create_sheet("Recommendations")
    row = write_title(ws, 1, f"Campaign: {plan_row['app_group']}")

    row = write_section(ws, row, "Summary")
    g = table[table["app_id"].isin(apps_in)]
    hist = {n: d["revenue_d7"].sum() / d["cost"].sum() for n, d in g.groupby("network")}
    summary = [
        ("Genres", plan_row["genres"]),
        ("Apps in campaign", int(plan_row["n_apps"])),
        ("Share of historical installs", plan_row["install_share"]),
        ("Genre ROAS D7 range", plan_row["genre_roas_range"] or "n/a"),
        *[(f"Historical ROAS D7 on {n} (reference for the ROAS target)", v) for n, v in hist.items()],
        *[(f"{'Blocklist' if is_discovery else 'Whitelist'} size on {n}", c) for n, c in wl_counts.items()],
        ("Avg. RPM index of the 4 creatives", plan_row["rpm_of_selection"]),
    ]
    for label, val in summary:
        ws.cell(row=row, column=1, value=label).font = Font(name=FONT)
        c = ws.cell(row=row, column=2, value=val)
        c.font = Font(name=FONT)
        c.alignment = Alignment(horizontal="left")
        if isinstance(val, float):
            c.number_format = PCT if ("ROAS" in label or "Share" in label) else RATIO
        row += 1
    row += 1

    row = write_section(ws, row, "Creative recommendations (large and statistically clear effects)")
    if len(recs):
        df = recs[["action", "attribute", "value", "rpm_lift", "rpm_ci90", "ipm_lift", "roas_lift", "text"]]
        df = df.rename(columns={"rpm_ci90": "rpm 90% interval"})
        row = write_table(ws, df, row, {"rpm_lift": PCT, "ipm_lift": PCT, "roas_lift": PCT})
    else:
        ws.cell(row=row, column=1, value="No attribute effect is both >= 5% and clear for this group.").font = Font(name=FONT)
        row += 2

    row = write_section(ws, row, "Apps left off the whitelists: ROAS confidently >= 20% below the group"
                        if not is_discovery else "Apps flagged for low ROAS (also on the blocklists)")
    if len(excluded):
        df = excluded[["app_id", "genre", "installs", "roas_d7", "roas_vs_group", "network_names"]]
        df = df.rename(columns={"app_id": "app name (Sensor Tower)", "roas_vs_group": "ROAS vs group"})
        row = write_table(ws, df, row, {"installs": INT, "roas_d7": PCT, "ROAS vs group": RATIO})
    else:
        ws.cell(row=row, column=1, value="None.").font = Font(name=FONT)
        row += 2

    row = write_section(ws, row, "Notes")
    notes = [
        "Whitelists use each network's own app name; replace with app IDs before upload if the network requires them.",
        "Apps with little history (flag 'low_data') are included; review them after the first weeks.",
        "Creative effects are relative to the group's average creative; they were estimated from creative-testing data "
        "under CPI bidding and should be confirmed with a holdout test.",
    ]
    if is_discovery:
        notes.insert(0, "Discovery targets NEW inventory: run it open, with the blocklists, at a modest budget. "
                        "Apps that perform well can later join the group matching their genre.")
    for n in notes:
        ws.cell(row=row, column=1, value=f"- {n}").font = Font(name=FONT)
        row += 1
    ws.column_dimensions["A"].width = max(ws.column_dimensions["A"].width or 0, 55)
    ws.column_dimensions["B"].width = max(ws.column_dimensions["B"].width or 0, 22)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def main():
    plan = pd.read_csv(PROCESSED_DIR / "campaign_plan.csv")
    chosen = pd.read_csv(PROCESSED_DIR / "campaign_plan_creatives.csv")
    apps = pd.read_csv(PROCESSED_DIR / "campaign_plan_apps.csv")
    recs = pd.read_csv(PROCESSED_DIR / "campaign_recommendations.csv")
    table = pd.read_csv(PROCESSED_DIR / "analysis_table.csv")
    descriptions = (pd.read_csv(RAW_DIR / "creatives.csv")
                    .set_index("creative_id")["description"])
    networks = sorted(table["network"].unique())
    low_roas = apps[apps["flag"] == "low_roas"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in OUT_DIR.glob("*.xlsx"):          # remove workbooks of groups that no longer exist
        f.unlink()

    for n, p in enumerate(plan.itertuples(index=False), start=1):
        p = p._asdict()
        group = p["app_group"]
        is_discovery = group == "Discovery"
        g_apps = apps[apps["app_group"] == group]
        excluded = g_apps[g_apps["flag"] == "low_roas"]

        wb = Workbook()
        wb.remove(wb.active)
        wl_counts = {}
        for net in networks:
            if is_discovery:
                covered = apps[apps["app_group"] != "Discovery"]["app_id"]
                block = set(covered) | set(low_roas["app_id"])
                wl_counts[net] = whitelist_sheet(
                    wb, table, block, net, "Blocklist",
                    "Discovery campaign: block apps already targeted by the other campaigns and low-ROAS apps.")
            else:
                keep = g_apps.loc[g_apps["flag"] != "low_roas", "app_id"]
                wl_counts[net] = whitelist_sheet(
                    wb, table, keep, net, "Whitelist",
                    "Use the name in column A: it is how this network reports the app.")
        creatives_sheet(wb, chosen[chosen["app_group"] == group], descriptions)
        recommendations_sheet(wb, p, recs[recs["app_group"] == group], excluded, wl_counts,
                              table, g_apps["app_id"], is_discovery)

        path = OUT_DIR / f"{n}_{slug(group)}.xlsx"
        wb.save(path)
        counts = ", ".join(f"{k}: {v}" for k, v in wl_counts.items())
        print(f"{path.name:<55} {'blocklist' if is_discovery else 'whitelist'} {counts}")


if __name__ == "__main__":
    main()
