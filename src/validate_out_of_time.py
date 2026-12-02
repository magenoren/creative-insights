"""
Out-of-time validation: would the model have picked the right creatives
for weeks it had never seen?

This needs NO ground truth, so it works on real data too:
  1. Fit the attribute model (Q2) on the first weeks only (training period).
  2. For the last weeks (holdout), predict each creative's IPM and ROAS index in
     each genre, given its age in those weeks (fatigue included).
  3. Compare with what actually happened in the holdout:
       - rank agreement (Spearman) between predicted and observed RPM index
       - RPM captured: observed RPM of the model's top 4 creatives vs. the
         observed best 4 (100% = picked the best possible) and vs. the average

Each period gets its own app x network baseline, so nothing from the holdout
leaks into training.

Run from the project root (after python -m src.build_dataset):
    python -m src.validate_out_of_time
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.attribute_model import ATTRS, KEYS, TARGETS, aggregate, design_matrix, fit_target
from src.creative_ranking import add_expected
from src.paths import PROCESSED_DIR

HOLDOUT_WEEKS = 4
MIN_HOLDOUT_INSTALLS = 300     # per genre x creative, to keep the observed index meaningful


def period_data(table: pd.DataFrame) -> pd.DataFrame:
    df = add_expected(table)                       # baseline from THIS period only
    df = df[df["is_matched"]].rename(columns={"creative_age_weeks": "age"})
    sums = ["impressions", "installs", "cost", "revenue_d7", "exp_installs", "exp_revenue"]
    return df.groupby(["app_id"] + KEYS + ATTRS, as_index=False)[sums].sum()


def main():
    table = pd.read_csv(PROCESSED_DIR / "analysis_table.csv")
    weeks = sorted(table["week_start"].unique())
    cutoff = weeks[-HOLDOUT_WEEKS]
    train = period_data(table[table["week_start"] < cutoff])
    test = period_data(table[table["week_start"] >= cutoff])
    alphas = {m: v["alpha"] for m, v in
              json.load(open(PROCESSED_DIR / "attribute_model_cv.json", encoding="utf-8")).items()}

    levels = {a: sorted(train[a].unique()) for a in ATTRS}
    genres = sorted(train["genre"].unique())
    creative_ids = sorted(train["creative_id"].unique())

    agg_tr = aggregate(train)
    X_tr = design_matrix(agg_tr, levels, genres, creative_ids)
    models = {m: fit_target(agg_tr, X_tr, m, alphas[m]) for m in TARGETS}

    agg_te = aggregate(test)
    agg_te = agg_te[agg_te["creative_id"].isin(creative_ids)].reset_index(drop=True)
    X_te = design_matrix(agg_te, levels, genres, creative_ids)
    for m, (obs, exp) in TARGETS.items():
        agg_te[f"pred_{obs}"] = models[m].predict(X_te) * agg_te[exp]

    g = agg_te.groupby(["genre", "creative_id"]).sum(numeric_only=True)
    g = g[g["installs"] >= MIN_HOLDOUT_INSTALLS]
    res = pd.DataFrame({
        "obs_rpm": (g["installs"] / g["exp_installs"]) * (g["revenue_d7"] / g["exp_revenue"]),
        "pred_rpm": (g["pred_installs"] / g["exp_installs"]) * (g["pred_revenue_d7"] / g["exp_revenue"]),
        "installs": g["installs"]}).reset_index()

    print(f"Training: {weeks[0]} .. {weeks[-HOLDOUT_WEEKS - 1]}   Holdout: {cutoff} .. {weeks[-1]}\n")
    rows = []
    for genre, d in res.groupby("genre"):
        if len(d) < 8:
            continue
        rho = spearmanr(d["pred_rpm"], d["obs_rpm"]).statistic
        top_pred = d.nlargest(4, "pred_rpm")["obs_rpm"].mean()
        top_obs = d.nlargest(4, "obs_rpm")["obs_rpm"].mean()
        avg = d["obs_rpm"].mean()
        rows.append({"genre": genre, "creatives": len(d), "spearman": round(rho, 2),
                     "top4_vs_best4": round(top_pred / top_obs, 3),
                     "top4_vs_average": round(top_pred / avg - 1, 3),
                     "holdout_installs": int(d["installs"].sum())})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    w = out["holdout_installs"] / out["holdout_installs"].sum()
    print(f"\nInstall-weighted: Spearman {np.average(out['spearman'], weights=w):.2f}, "
          f"model's top 4 deliver {np.average(out['top4_vs_best4'], weights=w):.1%} of the best 4's RPM "
          f"and {np.average(out['top4_vs_average'], weights=w):+.1%} vs. the average creative.")
    print("Note: the observed holdout values are themselves noisy, so even a perfect model "
          "would not reach Spearman 1.0 or 100%.")
    out.to_csv(PROCESSED_DIR / "out_of_time_validation.csv", index=False)


if __name__ == "__main__":
    main()
