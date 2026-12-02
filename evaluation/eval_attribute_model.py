"""
Score the attribute model (Q2) against the hidden truth.

The truth for every (genre, attribute value, metric) lift is computed exactly
the way the model's lifts are, but from the TRUE creative multipliers
(planted effects + each creative's execution quality) instead of the fitted ones.

Reports:
  accuracy     mean absolute error of the lifts, and how often the 90% interval
               contains the truth (should be ~90%)
  findings     of the effects reported as findings, how many are real
               (true lift has the same sign and is at least 3%)
  recall       of the true effects of 5% or more, how many were reported

Run from the project root (after python -m src.attribute_model):
    python -m evaluation.eval_attribute_model
"""

import numpy as np
import pandas as pd

from evaluation.truth import creative_truth_table
from src.attribute_model import ATTRS, MIN_LIFT, creative_grid, genre_indices, lifts
from src.paths import PROCESSED_DIR, TRUTH_DIR




def true_indices():
    """True IPM / ROAS / RPM index of every creative in every genre (at launch)."""
    preds = pd.read_csv(PROCESSED_DIR / "creative_genre_predictions.csv")
    levels = {a: sorted(preds[a].unique()) for a in ATTRS}
    creatives = preds[["creative_id"] + ATTRS].drop_duplicates()
    grid = creative_grid(levels, sorted(preds["genre"].unique()), creatives)
    t = creative_truth_table(sorted(preds["genre"].unique()), creatives)
    grid = grid.merge(t, on=["genre", "creative_id"], how="left")
    idx = {"ipm": genre_indices(grid["true_ipm"].to_numpy(), grid),
           "roas": genre_indices(grid["true_rpi"].to_numpy(), grid)}      # CPI is constant
    idx["rpm"] = genre_indices(idx["ipm"] * idx["roas"], grid)
    return grid, idx


def true_effects() -> pd.DataFrame:
    grid, idx = true_indices()
    out = lifts(grid, idx["ipm"])[["genre", "attribute", "value"]]
    for m in idx:
        out[f"true_{m}"] = lifts(grid, idx[m])["lift"].to_numpy()
    return out


def main():
    est = pd.read_csv(PROCESSED_DIR / "attribute_effects.csv")
    est = est[est["genre"] != "ALL"]
    df = est.merge(true_effects(), on=["genre", "attribute", "value"])

    print("Lift accuracy by metric")
    for m in ("ipm", "roas", "rpm"):
        err = (df[f"{m}_lift"] - df[f"true_{m}"]).abs()
        cover = ((df[f"{m}_lo"] <= df[f"true_{m}"]) & (df[f"true_{m}"] <= df[f"{m}_hi"])).mean()
        print(f"  {m.upper():>4}: mean abs error {err.mean():.1%}, max {err.max():.1%}, "
              f"90% interval covers truth {cover:.0%}")

    f = pd.read_csv(PROCESSED_DIR / "attribute_findings.csv")
    f["m"] = f["metric"].str.lower()
    f = f.merge(df, on=["genre", "attribute", "value"])
    f["truth"] = f.apply(lambda r: r[f"true_{r['m']}"], axis=1)
    f["real"] = (np.sign(f["truth"]) == np.sign(f["lift"])) & (f["truth"].abs() >= 0.03)
    print(f"\nFindings reported: {len(f)}, real: {f['real'].sum()} "
          f"({f['real'].mean():.0%}), false: {(~f['real']).sum()}")
    if (~f["real"]).any():
        print(f.loc[~f["real"], ["genre", "attribute", "value", "metric", "lift", "truth"]]
              .to_string(index=False))

    # recall: true effects >= MIN_LIFT (positive side only for two-value attributes)
    long = []
    for m in ("ipm", "roas", "rpm"):
        t = df[["genre", "attribute", "value", f"true_{m}"]].rename(columns={f"true_{m}": "truth"})
        long.append(t.assign(metric=m.upper()))
    t = pd.concat(long)
    binary = [a for a in ATTRS if df.loc[df["attribute"] == a, "value"].nunique() == 2]
    t = t[(t["truth"].abs() >= MIN_LIFT) & ~(t["attribute"].isin(binary) & (t["truth"] < 0))]
    found = t.merge(f[["genre", "attribute", "value", "metric"]], how="left", indicator=True)
    found["found"] = found["_merge"] == "both"
    print(f"\nTrue effects >= {MIN_LIFT:.0%}: {len(found)}, found: {found['found'].sum()} "
          f"({found['found'].mean():.0%})")
    missed = found[~found["found"]]
    if len(missed):
        print(missed[["genre", "attribute", "value", "metric", "truth"]].to_string(index=False))


if __name__ == "__main__":
    main()
