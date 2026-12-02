"""
Score the v2 creative model against the hidden truth.

The truth for every creative in every context (tier, platform, network, app genre) is
computed from the generator's planted rules plus each creative's hidden execution quality,
at launch (no fatigue). Lifts are then computed exactly like the model's (src_v2.creative_model.lifts).

Reports, per metric: mean absolute error of the lifts, interval coverage, and for the
findings (>= 5% and certain): how many are real (true lift same sign and >= 3%), plus the
share of true effects >= 5% that were found.

Run from the project root (after python -m src_v2.creative_model):
    python -m evaluation_v2.eval_creative_model
"""

import json

import numpy as np
import pandas as pd
import yaml

from src_v2.creative_model import DIMS, METRICS, MIN_LIFT, Design, lifts
from src_v2.load import ATTRS
from src_v2.paths import DATA, GENERATOR, OUT, TRUTH

CFG = yaml.safe_load(open(GENERATOR / "config.yaml", encoding="utf-8"))


def planted(row: dict) -> dict:
    m = {"ctr": 1.0, "cvr": 1.0, "value": 1.0}
    for eff in CFG["planted_effects"]:
        for rule in eff["rules"]:
            ok = all(row.get(k) in (v if isinstance(v, list) else [v]) for k, v in rule["when"].items())
            if ok:
                for k, v in rule["multiply"].items():
                    m[k] *= v
    return m


def true_grid() -> pd.DataFrame:
    creatives = pd.read_csv(DATA / "creatives.csv")
    re = pd.read_csv(TRUTH / "creative_effects.csv").set_index("creative")
    pairs = pd.read_csv(OUT / "context_weights.csv")          # the same creative x context pairs as the model
    grid = pairs.merge(creatives[["creative"] + ATTRS], on="creative")
    vals = []
    for r in grid.to_dict("records"):
        m = planted({**{a: r[a] for a in ATTRS}, "tier": r["tier"], "platform": r["platform"],
                     "network": r["network"], "app_genre": r["app_genre"]})
        e = re.loc[r["creative"]]
        vals.append((m["ctr"] * np.exp(e["re_ctr"]), m["cvr"] * np.exp(e["re_cvr"]), m["value"] * np.exp(e["re_value"])))
    v = np.array(vals)
    grid["ctr"], grid["cvr"], grid["rpi"] = v[:, 0], v[:, 1], v[:, 2]
    grid["ipm"] = grid["ctr"] * grid["cvr"]
    grid["rpm"] = grid["ipm"] * grid["rpi"]
    for t in METRICS:
        grid[t] = grid[t] / grid.groupby(DIMS, observed=True)[t].transform("mean")
    return grid.drop(columns=ATTRS)


def main():
    creatives = pd.read_csv(DATA / "creatives.csv")
    truth = lifts(true_grid(), Design(creatives))
    est = pd.read_csv(OUT / "attribute_effects.csv")
    key = ["dimension", "slice", "attribute", "value"]
    df = est.merge(truth.rename(columns={f"{t}_lift": f"true_{t}" for t in METRICS}), on=key)

    results = {"view": "creatives with X (attribute_effects.csv)", "mae": {}, "coverage": {}}
    print("Lift accuracy (all slices):")
    for t in METRICS:
        err = (df[f"{t}_lift"] - df[f"true_{t}"]).abs()
        cover = ((df[f"{t}_lo"] <= df[f"true_{t}"]) & (df[f"true_{t}"] <= df[f"{t}_hi"])).mean()
        results["mae"][t], results["coverage"][t] = round(float(err.mean()), 4), round(float(cover), 3)
        print(f"  {t.upper():>4}: mean abs error {err.mean():.1%}, 90% interval covers truth {cover:.0%}")

    f = pd.read_csv(OUT / "findings.csv")
    f["m"] = f["metric"].str.lower()
    f = f.merge(df, on=key)
    f["truth"] = f.apply(lambda r: r[f"true_{r['m']}"], axis=1)
    f["real"] = (np.sign(f["truth"]) == np.sign(f["lift"])) & (f["truth"].abs() >= 0.03)
    results["findings"], results["findings_real"] = int(len(f)), round(float(f["real"].mean()), 3)
    print(f"\nFindings: {len(f)}, real: {f['real'].mean():.0%}")
    print(f.groupby("metric")["real"].agg(["count", "mean"]).round(2).to_string())
    bad = f[~f["real"]].assign(lift=lambda x: x["lift"].map("{:+.1%}".format), truth=lambda x: x["truth"].map("{:+.1%}".format))
    print("\nNot real (largest first):")
    print(bad.reindex(f.loc[~f["real"], "lift"].abs().sort_values(ascending=False).index)
          [key + ["metric", "lift", "truth"]].head(12).to_string(index=False))

    long = pd.concat([df[key + [f"true_{t}"]].rename(columns={f"true_{t}": "truth"}).assign(metric=t.upper())
                      for t in METRICS])
    real = long[long["truth"].abs() >= MIN_LIFT]
    found = real.merge(f[key + ["metric"]], how="left", indicator=True)
    results["true_effects_found"] = round(float((found["_merge"] == "both").mean()), 3)
    json.dump(results, open(OUT / "evaluation_creative_model.json", "w"), indent=1)
    print(f"\nTrue effects >= 5%: {len(found)}, found: {(found['_merge'] == 'both').mean():.0%}")


if __name__ == "__main__":
    main()
