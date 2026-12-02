"""
Generator QA: checks volumes and that each planted effect is visible in the data.

This is NOT the analysis. It is allowed to use the ground truth (true genre
per app) because its only job is to verify the generator did what config.yaml says.

Run from the project root:
    python generator/sanity_check.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TRUTH = ROOT / "ground_truth"
SUMS = ["impressions", "video_q25", "video_completions", "clicks_video", "clicks_endcard", "clicks",
        "installs", "cost", "revenue_d7", "rewarded_ad_impressions_d7", "interstitial_ad_impressions_d7"]

pd.set_option("display.width", 160)
pd.set_option("display.float_format", "{:,.3f}".format)


def kpis(df: pd.DataFrame, by) -> pd.DataFrame:
    """Aggregate counts first, then compute rates (never average rates)."""
    g = df.groupby(by, observed=True)[SUMS].sum()
    return pd.DataFrame({
        "installs": g["installs"],
        "hook": g["video_q25"] / g["impressions"],
        "completion": g["video_completions"] / g["impressions"],
        "CTR": g["clicks"] / g["impressions"],
        "CTR_video": g["clicks_video"] / g["impressions"],
        "CTR_endcard": g["clicks_endcard"] / g["video_completions"],
        "CVR": g["installs"] / g["clicks"],
        "IPM": g["installs"] / g["impressions"] * 1000,
        "RV_per_inst": g["rewarded_ad_impressions_d7"] / g["installs"],
        "IS_per_inst": g["interstitial_ad_impressions_d7"] / g["installs"],
        "ROAS_d7": g["revenue_d7"] / g["cost"],
    })


def section(title: str):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    perf = pd.read_csv(RAW / "mmp_performance.csv")
    creatives = pd.read_csv(RAW / "creatives.csv")
    truth = pd.read_csv(TRUTH / "app_name_mapping.csv")

    name_map = pd.concat(
        [truth[["app_key", "size", "genre", f"{net}_name"]].dropna(subset=[f"{net}_name"])
         .rename(columns={f"{net}_name": "source_app"}).assign(network=net)
         for net in perf["network"].unique()])
    df = perf.merge(name_map, on=["network", "source_app"], how="left").merge(creatives, on="creative_id")
    df["age_week"] = ((pd.to_datetime(df["week_start"]) - pd.to_datetime(df["start_date"])).dt.days // 7).clip(lower=0)

    section("Volumes")
    print(f"rows: {len(df):,}   unmapped rows: {df['app_key'].isna().sum()}   weeks: {df['week_start'].nunique()}")
    print(kpis(df.assign(all="all"), "all"))
    seg = df.groupby(["size", "app_key", "creative_id"])["installs"].sum().reset_index()
    print("\ninstalls per app x creative:")
    print(seg.groupby("size")["installs"].describe()[["count", "min", "50%", "max"]])

    section("Name messiness")
    st = pd.read_csv(RAW / "app_metadata.csv")
    print(f"rows whose source_app exactly matches a Sensor Tower name: {df['source_app'].isin(st['app_name']).mean():.1%}")

    cols = ["IPM", "RV_per_inst", "IS_per_inst", "ROAS_d7"]
    section("E1 + E2: concept x genre (rewarded / interstitial per install, ROAS)")
    print(kpis(df, ["genre", "concept"])[cols].unstack().round(2))
    section("E2 + E6: CTR during video vs on end card, by concept x genre")
    print(kpis(df, ["genre", "concept"])[["CTR_video", "CTR_endcard"]].unstack().round(3))
    section("E3: completion, CVR and IPM by genre x length")
    print(kpis(df, ["genre", "length"])[["completion", "CVR", "IPM"]].unstack().round(3))
    section("E4 + E9: funnel by intro")
    print(kpis(df, "intro")[["hook", "completion", "CTR_video", "CTR_endcard", "CVR", "IPM"]])
    section("E5 + E8: end-card CTR and CVR by genre x end_card")
    print(kpis(df, ["genre", "end_card"])[["CTR_endcard", "CVR"]].unstack().round(3))
    section("E7: by network")
    print(kpis(df, "network")[["CTR", "IPM", "RV_per_inst", "ROAS_d7"]])
    section("E10: CTR by creative age (weeks) x concept")
    print(kpis(df[df["age_week"] <= 8], ["concept", "age_week"])["CTR"].unstack().round(4))
    section("E11: by week")
    print(kpis(df, "week_start")[["CTR", "IPM", "ROAS_d7"]])


if __name__ == "__main__":
    main()
