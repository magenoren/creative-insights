"""
Score the CONDITIONAL element effects (src_v2 element_effects.csv) against the planted rules.

Truth per context: log multiplier of each attribute value from the planted rules (other
attributes fixed, no creative execution quality), centered over the attribute's values,
averaged over contexts with the same impression weights as the model.

Run from the project root (after python -m src_v2.creative_model):
    python -m evaluation_v2.eval_elements
"""

import json

import numpy as np
import pandas as pd

from evaluation_v2.eval_creative_model import planted
from src_v2.creative_model import DIMS, METRICS, MIN_LIFT
from src_v2.load import ATTRS
from src_v2.paths import DATA, OUT


def truth_effects() -> pd.DataFrame:
    cr = pd.read_csv(DATA / "creatives.csv")
    levels = {a: sorted(cr[a].unique()) for a in ATTRS}
    ctx = pd.read_csv(OUT / "context_weights.csv").drop_duplicates(DIMS)[DIMS + ["impressions"]].reset_index(drop=True)
    rows = []
    for a in ATTRS:
        L = {t: np.zeros((len(ctx), len(levels[a]))) for t in ("ctr", "cvr", "rpi")}
        for i, c in ctx.iterrows():
            for j, v in enumerate(levels[a]):
                m = planted({a: v, "tier": c["tier"], "platform": c["platform"], "network": c["network"], "app_genre": c["app_genre"]})
                L["ctr"][i, j], L["cvr"][i, j], L["rpi"][i, j] = np.log(m["ctr"]), np.log(m["cvr"]), np.log(m["value"])
        for t in L:
            L[t] -= L[t].mean(axis=1, keepdims=True)
        L["ipm"] = L["ctr"] + L["cvr"]
        L["rpm"] = L["ipm"] + L["rpi"]
        for dim, lvl in [("all", "all")] + [(d, l) for d in DIMS for l in sorted(ctx[d].unique())]:
            m = np.ones(len(ctx), bool) if dim == "all" else (ctx[dim] == lvl).to_numpy()
            w = ctx.loc[m, "impressions"].to_numpy()
            for j, v in enumerate(levels[a]):
                row = {"dimension": dim, "slice": lvl, "attribute": a, "value": v}
                row.update({f"true_{t}": float(np.exp(np.average(L[t][m, j], weights=w)) - 1) for t in METRICS})
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    key = ["dimension", "slice", "attribute", "value"]
    df = pd.read_csv(OUT / "element_effects.csv").merge(truth_effects(), on=key)
    results = {"view": "element (element_effects.csv)", "mae": {}, "coverage": {}}
    print("Element (conditional) effects vs. planted rules")
    for t in METRICS:
        err = (df[f"{t}_lift"] - df[f"true_{t}"]).abs()
        cover = ((df[f"{t}_lo"] <= df[f"true_{t}"]) & (df[f"true_{t}"] <= df[f"{t}_hi"])).mean()
        results["mae"][t], results["coverage"][t] = round(float(err.mean()), 4), round(float(cover), 3)
        print(f"  {t.upper():>4}: mean abs error {err.mean():.1%}, 90% interval covers truth {cover:.0%}")
    f = pd.read_csv(OUT / "element_findings.csv")
    f["m"] = f["metric"].str.lower()
    f = f.merge(df, on=key)
    f["truth"] = f.apply(lambda r: r[f"true_{r['m']}"], axis=1)
    f["real"] = (np.sign(f["truth"]) == np.sign(f["lift"])) & (f["truth"].abs() >= 0.03)
    results["findings"], results["findings_real"] = int(len(f)), round(float(f["real"].mean()), 3)
    agree = f.merge(pd.read_csv(OUT / "findings.csv")[key + ["metric", "lift"]].rename(columns={"lift": "marg"}),
                    on=key + ["metric"])
    agree = agree[np.sign(agree["lift"]) == np.sign(agree["marg"])]
    results["findings_real_when_both_views_agree"] = round(float(agree["real"].mean()), 3) if len(agree) else None
    print(f"\nElement findings: {len(f)}, real: {f['real'].mean():.0%}")
    print(f.groupby("metric")["real"].agg(["count", "mean"]).round(2).to_string())
    bad = f[~f["real"]].reindex(f.loc[~f["real"], "lift"].abs().sort_values(ascending=False).index)
    print(bad[key + ["metric", "lift", "truth"]].round(3).head(10).to_string(index=False))
    long = pd.concat([df[key + [f"true_{t}"]].rename(columns={f"true_{t}": "truth"}).assign(metric=t.upper()) for t in METRICS])
    real = long[long["truth"].abs() >= MIN_LIFT].merge(f[key + ["metric"]], how="left", indicator=True)
    results["true_effects_found"] = round(float((real["_merge"] == "both").mean()), 3)
    json.dump(results, open(OUT / "evaluation_elements.json", "w"), indent=1)
    print(f"\nTrue element effects >= 5%: {len(real)}, found: {(real['_merge'] == 'both').mean():.0%}")
    print("\nOverall (all traffic):")
    print(df[df["dimension"] == "all"][["attribute", "value", "rpm_lift", "true_rpm", "ipm_lift", "true_ipm", "rpi_lift", "true_rpi"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
