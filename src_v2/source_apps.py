"""
Where did users come from? Source apps and their genres / categories (AppLovin, Mintegral, Unity).

Each app is compared with the OTHER apps in the same week x campaign x country (leave-one-out):
the same creatives, audience market, auction and target, so the remaining difference is the app.
    IPM index  installs vs. what the other apps' IPM predicts for this app's impressions
    RPI index  revenue  vs. what the other apps' revenue per install predicts for its installs
    RPM index  IPM index x RPI index   (revenue per impression: what a ROAS campaign pays for)
Small apps are noisy, so each app's index is shrunk toward 1 (empirical Bayes, as in v1).

Outputs (outputs_v2/): source_app_scores.csv, genre_summary.csv, category_summary.csv,
untapped_inventory.csv (apps the networks offer that never appear by name: long tail or never served).

Run from the project root:   python -m src_v2.source_apps
"""

import numpy as np
import pandas as pd

from src_v2.load import load, with_cell_baselines
from src_v2.paths import DATA, OUT

NETWORKS = ["applovin", "mintegral", "unity"]
N_BOOT = 200
SEED = 3


def shrink(obs, exp, n):
    """Empirical-Bayes shrinkage of log(obs/exp) toward 0; noise variance ~ k / n."""
    ok = (obs > 0) & (exp > 0)
    y = np.log(np.where(ok, obs / np.where(exp > 0, exp, 1), 1.0))
    big = ok & (n >= np.quantile(n[ok], 0.5))
    X = np.column_stack([np.ones(big.sum()), 1 / n[big]])
    (tau2, k), *_ = np.linalg.lstsq(X, y[big] ** 2, rcond=None)
    tau2, k = max(tau2, 1e-4), max(k, 1e-3)
    w = np.where(ok, tau2 / (tau2 + k / np.maximum(n, 1)), 0.0)
    return np.exp(w * y), {"tau2": tau2, "k": k}


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    d = d[d["network"].isin(NETWORKS) & d["revenue_d7_complete"] & (d["source_app"] != "other")]
    d = d.rename(columns={"creative": "_creative"}).assign(creative=d["source_app"])     # 'unit' = the app
    d = with_cell_baselines(d.assign(age=0), cell=("date_week", "campaign", "country"))
    d = d[d["n_creatives"] > 1]

    apps = d.groupby(["network", "source_app", "app_genre", "app_category"], observed=True).agg(
        impressions=("impressions", "sum"), installs=("installs", "sum"), spend=("spend", "sum"),
        revenue_d7=("revenue_d7", "sum"), exp_installs=("exp_installs", "sum"),
        exp_revenue=("revenue_d7", lambda x: 0) ).reset_index()
    apps["exp_revenue"] = d.groupby(["network", "source_app", "app_genre", "app_category"], observed=True)["exp_revenue"].sum().to_numpy()
    apps["ipm_index"], _ = shrink(apps["installs"].to_numpy(float), apps["exp_installs"].to_numpy(), apps["impressions"].to_numpy() / 1000)
    apps["rpi_index"], _ = shrink(apps["revenue_d7"].to_numpy(), apps["exp_revenue"].to_numpy(), apps["installs"].to_numpy(float))
    apps["rpm_index"] = apps["ipm_index"] * apps["rpi_index"]
    apps["roas_d7"] = apps["revenue_d7"] / apps["spend"]
    apps = apps.drop(columns=["exp_installs", "exp_revenue"]).sort_values("spend", ascending=False)
    apps.round(4).to_csv(OUT / "source_app_scores.csv", index=False)

    # genre / category: pooled indices with a bootstrap over apps
    rng = np.random.default_rng(SEED)
    app_level = d.groupby(["source_app", "app_genre", "app_category"], observed=True)[
        ["impressions", "installs", "exp_installs", "revenue_d7", "exp_revenue", "spend"]].sum().reset_index()
    for col, name in (("app_genre", "genre_summary"), ("app_category", "category_summary")):
        def idx(df):
            g = df.groupby(col, observed=True)[["installs", "exp_installs", "revenue_d7", "exp_revenue"]].sum()
            return pd.DataFrame({"ipm": g["installs"] / g["exp_installs"], "rpi": g["revenue_d7"] / g["exp_revenue"],
                                 "rpm": g["installs"] / g["exp_installs"] * g["revenue_d7"] / g["exp_revenue"]})
        point = idx(app_level)
        boots = [idx(app_level.sample(len(app_level), replace=True, random_state=int(rng.integers(1e9))))
                 for _ in range(N_BOOT)]
        out = point.add_suffix("_index")
        for m in ("ipm", "rpi", "rpm"):
            B = pd.concat([b[m] for b in boots], axis=1)
            out[f"{m}_lo"], out[f"{m}_hi"] = B.quantile(0.05, axis=1), B.quantile(0.95, axis=1)
        sizes = app_level.groupby(col, observed=True).agg(apps=("source_app", "nunique"), spend=("spend", "sum"))
        out = sizes.join(out).sort_values("rpm_index", ascending=False).round(4)
        out.to_csv(OUT / f"{name}.csv")
        print(f"\n{name}:\n" + out[["apps", "spend", "ipm_index", "rpi_index", "rpm_index", "rpm_lo", "rpm_hi"]].to_string())

    # inventory the networks offer that was never used
    inv = pd.read_csv(DATA / "source_apps.csv")
    used = set(zip(apps["network"], apps["source_app"]))
    inv["used"] = [(n, a) in used for n, a in zip(inv["network"], inv["source_app"])]
    inv["weekly_impressions"] = inv["weekly_impressions_android"] + inv["weekly_impressions_ios"]
    unt = (inv[~inv["used"]].groupby(["network", "genre"]).agg(apps=("source_app", "count"),
                                                              weekly_impressions=("weekly_impressions", "sum")).reset_index())
    unt.to_csv(OUT / "untapped_inventory.csv", index=False)
    print(f"\nInventory never seen by name: {(~inv["used"]).sum():,} of {len(inv):,} network-app pairs (in the 'other' long tail or never served), "
          f"{inv.loc[~inv['used'], 'weekly_impressions'].sum() / inv['weekly_impressions'].sum():.0%} of available impressions")


if __name__ == "__main__":
    main()
