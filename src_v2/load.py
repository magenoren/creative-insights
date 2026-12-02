"""
Data layer for the v2 analysis: load the year of UA data, attach creative attributes,
country tiers and source-app genres, and compute cell baselines.

A "cell" = week x campaign x country x source app. Within a cell, every creative faces the
same audience, auction, season and target; the network decides HOW MUCH each creative gets,
not WHICH users see it. So each creative is compared with the OTHER creatives in its cell:
    expected clicks   = impressions x CTR of the other creatives in the cell
    expected installs = impressions x IPM of the other creatives
    expected revenue  = installs    x revenue per install of the other creatives
Leave-one-out matters here: the network gives the leading creative most of a cell's traffic,
so a cell average that includes the creative itself would mostly be the creative itself, and
its advantage would shrink toward zero.
Cells with a single creative carry no comparison and are dropped from creative analyses.
"""

from functools import lru_cache

import pandas as pd

from src_v2.paths import DATA

ATTRS = ["intro", "concept", "length", "end_card"]
COUNTS = ["impressions", "clicks", "installs", "spend", "revenue_d7"]


@lru_cache
def load() -> pd.DataFrame:
    d = pd.read_parquet(DATA / "ua_performance.parquet")
    for c in ("platform", "country", "network", "campaign", "creative", "source_app", "target_type"):
        d[c] = d[c].astype(str).replace({"None": None, "nan": None})
    cr = pd.read_csv(DATA / "creatives.csv")
    ct = pd.read_csv(DATA / "countries.csv")
    apps = (pd.read_csv(DATA / "source_apps.csv")[["source_app", "genre", "category"]]
            .drop_duplicates("source_app").rename(columns={"genre": "app_genre", "category": "app_category"}))
    d = d.merge(cr[["creative", "launch_week"] + ATTRS], on="creative", how="left")
    d = d.merge(ct, on="country", how="left")
    d = d.merge(apps, on="source_app", how="left")
    d["app_genre"] = d["app_genre"].fillna(d["source_app"].map({"other": "other"})).fillna("none")
    d["source_app"] = d["source_app"].fillna("none")
    d["age"] = (pd.to_datetime(d["date_week"]) - pd.to_datetime(d["launch_week"])).dt.days // 7
    return d


def with_cell_baselines(d: pd.DataFrame, cell=("date_week", "campaign", "country", "source_app"),
                        weekly_decay: float = 0.0) -> pd.DataFrame:
    """Add expected clicks / installs / revenue from the OTHER creatives in the same cell.
    weekly_decay: common wear-out per week of creative age (e.g. 0.02). If given, the others'
    clicks and installs are adjusted to this creative's age, so a young creative is not
    flattered by competing against older, more worn-out ones."""
    cell = list(cell)
    d = d.copy()
    d["_age_imps"] = d["age"] * d["impressions"]
    g = d.groupby(cell, observed=True)
    tot = {c: g[c].transform("sum") for c in ("impressions", "clicks", "installs", "revenue_d7", "_age_imps")}
    oth = {c: tot[c] - d[c] for c in tot}                          # leave this creative out
    d["n_creatives"] = g["creative"].transform("nunique")
    others_age = oth["_age_imps"] / oth["impressions"].where(oth["impressions"] > 0)
    age_adj = (1 - weekly_decay) ** (d["age"] - others_age).fillna(0) if weekly_decay else 1.0
    d["exp_clicks"] = d["impressions"] * (oth["clicks"] / oth["impressions"].where(oth["impressions"] > 0)) * age_adj
    d["exp_installs"] = d["impressions"] * (oth["installs"] / oth["impressions"].where(oth["impressions"] > 0)) * age_adj
    d["exp_revenue"] = d["installs"] * (oth["revenue_d7"] / oth["installs"].where(oth["installs"] > 0))
    for c in ("exp_clicks", "exp_installs", "exp_revenue"):
        d[c] = d[c].fillna(0)
    return d.drop(columns="_age_imps")
