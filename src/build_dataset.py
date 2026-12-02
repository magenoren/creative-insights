"""
Stage 1: the data layer.

Reads the three raw CSVs, validates them, matches network app names to
Sensor Tower, and writes one clean analysis table plus reports:

    data/processed/analysis_table.csv    one row per network x app x creative x week,
                                         with app attributes, creative attributes and KPIs
    data/processed/name_match_report.csv one row per (network, source_app) match decision
    data/processed/review_queue.csv      names a human should confirm, biggest first
    data/processed/build_summary.json    data-quality checks and match coverage

Confirmed matches can be added to data/manual/name_overrides.csv
(columns: network, source_app, st_app_name). They are applied on the next run
with match method "manual".

Run from the project root:
    python -m src.build_dataset
"""

import json

import numpy as np
import pandas as pd

from src.name_matching import AppNameMatcher, compact
from src.paths import MANUAL_DIR, PROCESSED_DIR, RAW_DIR

GRAIN = ["network", "source_app", "creative_id", "week_start"]
COUNTS = ["impressions", "video_q25", "video_q50", "video_q75", "video_completions",
          "clicks_video", "clicks_endcard", "clicks", "installs", "cost", "revenue_d7",
          "rewarded_ad_impressions_d7", "interstitial_ad_impressions_d7"]

EXPECTED_COLUMNS = {
    "mmp_performance": GRAIN + COUNTS,
    "app_metadata": ["app_name", "category", "genre"],
    "creatives": ["creative_id", "type", "intro", "concept", "length", "end_card",
                  "start_date", "end_date", "description"],
}


# ---------------------------------------------------------------------
# Load + validate
# ---------------------------------------------------------------------
def load_raw() -> dict[str, pd.DataFrame]:
    tables = {}
    for name, cols in EXPECTED_COLUMNS.items():
        df = pd.read_csv(RAW_DIR / f"{name}.csv")
        missing = set(cols) - set(df.columns)
        if missing:
            raise ValueError(f"{name}.csv is missing columns: {sorted(missing)}")
        tables[name] = df
    return tables


def quality_checks(perf: pd.DataFrame, creatives: pd.DataFrame, st: pd.DataFrame) -> dict:
    """Each check counts offending rows. Zero everywhere = clean."""
    checks = {
        "duplicate_grain_rows": int(perf.duplicated(GRAIN).sum()),
        "negative_values": int((perf[COUNTS] < 0).any(axis=1).sum()),
        "clicks_gt_impressions": int((perf["clicks"] > perf["impressions"]).sum()),
        "installs_gt_clicks": int((perf["installs"] > perf["clicks"]).sum()),
        "video_quartiles_not_decreasing": int((
            (perf["video_q25"] > perf["impressions"]) | (perf["video_q50"] > perf["video_q25"])
            | (perf["video_q75"] > perf["video_q50"]) | (perf["video_completions"] > perf["video_q75"])).sum()),
        "clicks_not_video_plus_endcard": int((perf["clicks"] != perf["clicks_video"] + perf["clicks_endcard"]).sum()),
        "endcard_clicks_gt_completions": int((perf["clicks_endcard"] > perf["video_completions"]).sum()),
        "ad_impressions_without_installs": int(((perf["installs"] == 0) & (
            perf["rewarded_ad_impressions_d7"] + perf["interstitial_ad_impressions_d7"] > 0)).sum()),
        "installs_without_cost": int(((perf["installs"] > 0) & (perf["cost"] <= 0)).sum()),
        "unknown_creative_ids": int((~perf["creative_id"].isin(creatives["creative_id"])).sum()),
        "missing_source_app": int(perf["source_app"].isna().sum()),
        "duplicate_sensor_tower_names": int(st["app_name"].duplicated().sum()),
    }
    problems = {k: v for k, v in checks.items() if v}
    if problems:
        print(f"WARNING data-quality issues: {problems}")
    return checks


# ---------------------------------------------------------------------
# Name matching
# ---------------------------------------------------------------------
def match_app_names(perf: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    """One match decision per unique (network, source_app), with its volume."""
    volume = perf.groupby(["network", "source_app"], as_index=False)[["installs", "cost"]].sum()
    matcher = AppNameMatcher(st["app_name"])
    decisions = pd.DataFrame([matcher.match(n) for n in volume["source_app"]])
    report = pd.concat([volume, decisions.drop(columns="source_app")], axis=1)
    report = apply_overrides(report, st)
    return report.sort_values(["method", "installs"], ascending=[True, False]).reset_index(drop=True)


def apply_overrides(report: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    """Analyst-confirmed matches win over automatic decisions."""
    path = MANUAL_DIR / "name_overrides.csv"
    if not path.exists():
        return report
    overrides = pd.read_csv(path)
    unknown = set(overrides["st_app_name"]) - set(st["app_name"])
    if unknown:
        raise ValueError(f"name_overrides.csv points to unknown Sensor Tower apps: {unknown}")
    report = report.merge(overrides.rename(columns={"st_app_name": "override"}),
                          on=["network", "source_app"], how="left")
    has = report["override"].notna()
    report.loc[has, "st_app_name"] = report.loc[has, "override"]
    report.loc[has, "method"] = "manual"
    return report.drop(columns="override")


def coverage(report: pd.DataFrame) -> dict:
    out = {}
    for method, g in report.groupby("method"):
        out[method] = {
            "names": int(len(g)),
            "share_of_installs": round(g["installs"].sum() / report["installs"].sum(), 4),
            "share_of_cost": round(g["cost"].sum() / report["cost"].sum(), 4),
        }
    return out


# ---------------------------------------------------------------------
# Analysis table
# ---------------------------------------------------------------------
def safe_div(a, b):
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def build_analysis_table(perf, st, creatives, report) -> pd.DataFrame:
    df = perf.merge(report[["network", "source_app", "st_app_name", "method"]],
                    on=["network", "source_app"], how="left")
    df = df.rename(columns={"method": "match_method"})
    df = df.merge(st.rename(columns={"app_name": "st_app_name"}), on="st_app_name", how="left")

    # One identity per real app across networks. Matched apps use the
    # Sensor Tower name; unmatched apps fall back to their compact name, so
    # 'Gem Crush' and 'GemCrush' still end up as the same app.
    df["app_id"] = df["st_app_name"].where(
        df["st_app_name"].notna(), "unmatched:" + df["source_app"].map(compact))
    df["is_matched"] = df["st_app_name"].notna()

    df = df.merge(creatives.drop(columns=["type"]), on="creative_id", how="left")

    # Row-level KPIs for convenience. Aggregations must re-compute rates from
    # summed counts, never average these columns.
    df["ctr"] = safe_div(df["clicks"], df["impressions"])
    df["cvr"] = safe_div(df["installs"], df["clicks"])
    df["ipm"] = safe_div(df["installs"] * 1000, df["impressions"])
    df["cpi"] = safe_div(df["cost"], df["installs"])
    df["roas_d7"] = safe_div(df["revenue_d7"], df["cost"])
    df["hook_rate"] = safe_div(df["video_q25"], df["impressions"])
    df["completion_rate"] = safe_div(df["video_completions"], df["impressions"])
    df["ctr_video"] = safe_div(df["clicks_video"], df["impressions"])
    df["ctr_endcard"] = safe_div(df["clicks_endcard"], df["video_completions"])   # per completed view
    df["rewarded_per_install"] = safe_div(df["rewarded_ad_impressions_d7"], df["installs"])
    df["interstitial_per_install"] = safe_div(df["interstitial_ad_impressions_d7"], df["installs"])
    df["creative_age_weeks"] = ((pd.to_datetime(df["week_start"]) - pd.to_datetime(df["start_date"]))
                                .dt.days.clip(lower=0) // 7)

    cols = (["app_id", "is_matched", "match_method", "network", "source_app", "st_app_name",
             "category", "genre", "creative_id", "intro", "concept", "length",
             "end_card", "start_date", "end_date", "week_start", "creative_age_weeks"]
            + COUNTS + ["ctr", "cvr", "ipm", "cpi", "roas_d7", "hook_rate", "completion_rate",
                        "ctr_video", "ctr_endcard", "rewarded_per_install", "interstitial_per_install"])
    return df[cols]


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    raw = load_raw()
    perf, st, creatives = raw["mmp_performance"], raw["app_metadata"], raw["creatives"]

    checks = quality_checks(perf, creatives, st)
    report = match_app_names(perf, st)
    table = build_analysis_table(perf, st, creatives, report)

    # sanity: the joins must not create or drop rows, or change totals
    assert len(table) == len(perf), "row count changed during joins"
    assert table["installs"].sum() == perf["installs"].sum(), "installs changed during joins"

    summary = {
        "rows": len(table),
        "apps": int(table["app_id"].nunique()),
        "matched_apps": int(table.loc[table["is_matched"], "app_id"].nunique()),
        "data_quality": checks,
        "name_matching": coverage(report),
        "matched_share_of_installs": round(
            table.loc[table["is_matched"], "installs"].sum() / table["installs"].sum(), 4),
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(PROCESSED_DIR / "analysis_table.csv", index=False)
    report.to_csv(PROCESSED_DIR / "name_match_report.csv", index=False)
    review = report[report["method"].isin(["needs_review", "ambiguous"])]
    review.sort_values("installs", ascending=False).to_csv(
        PROCESSED_DIR / "review_queue.csv", index=False)
    with open(PROCESSED_DIR / "build_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
