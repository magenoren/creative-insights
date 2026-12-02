"""
Score the creative rankings (Q1) against the hidden truth.

For every app we know each creative's TRUE relative performance:
the planted effects in config.yaml plus each creative's execution quality.
(App and network baselines cancel out within an app.)

Metrics:
  regret        how much worse the chosen creative truly is than the true best,
                e.g. 0.05 = we picked a creative with 5% lower true IPM.
                Compared for three pickers: our shrunk leader, the raw
                observed leader (no shrinkage), and a random creative.
  set coverage  how often the true best is inside the 90% credible set
                (should be close to 90% if the uncertainty is honest)
  clear winners how often a "clear_winner" really is the true best (or within 2%)

Run from the project root:
    python -m evaluation.eval_ranking
"""

import numpy as np
import pandas as pd

from evaluation.truth import creative_truth_table
from src.paths import PROCESSED_DIR, TRUTH_DIR

TRUE_LOG = {"ipm": None, "roas": None}


def app_truth() -> pd.DataFrame:
    """app_id -> true genre and size, via the network spellings."""
    table = pd.read_csv(PROCESSED_DIR / "analysis_table.csv",
                        usecols=["app_id", "network", "source_app"]).drop_duplicates()
    truth = pd.read_csv(TRUTH_DIR / "app_name_mapping.csv")
    long = pd.concat([truth.rename(columns={f"{n}_name": "source_app"})
                      [["source_app", "genre", "size"]].assign(network=n)
                      for n in ("Network_A", "Network_B")]).dropna(subset=["source_app"])
    m = table.merge(long, on=["network", "source_app"])
    return m.groupby("app_id")[["genre", "size"]].first().rename(columns={"genre": "true_genre"})


def run_factor() -> pd.Series:
    """Average click multiplier each creative experienced over its run (fatigue x events)."""
    from generator.generate_data import creative_weeks, load_config, weeks_of
    cfg = load_config()
    season = {pd.Timestamp(k): v.get("ctr", 1.0) for k, v in cfg["seasonality"].items()}
    creatives = pd.read_csv(PROCESSED_DIR.parent / "raw" / "creatives.csv")
    out = {}
    for cr in creatives.itertuples():
        decay = cfg["fatigue"]["by_concept"].get(cr.concept, cfg["fatigue"]["default_weekly_decay"])
        w = creative_weeks(cr, weeks_of(cfg))
        days = np.array([d for _, d, _ in w], float)
        mult = np.array([np.exp(-decay * age) * season.get(wk, 1.0) for wk, _, age in w])
        out[cr.creative_id] = float((days * mult).sum() / days.sum())
    return pd.Series(out)


def main():
    r = pd.read_csv(PROCESSED_DIR / "creative_rankings.csv", low_memory=False)
    r = r[r["level"] == "app"].join(app_truth(), on="app_id")
    creatives = r[["creative_id", "intro", "concept", "length", "end_card"]].drop_duplicates()
    truth = creative_truth_table(sorted(r["true_genre"].dropna().unique()), creatives)
    r = r.merge(truth.rename(columns={"genre": "true_genre"}), on=["true_genre", "creative_id"], how="left")
    r["true_roas"] = r["true_rpi"]                                     # CPI is constant
    # Q1 measures a creative's AVERAGE performance over its own run, so the truth
    # must include the fatigue and event weeks it went through (clicks only).
    r["true_ipm"] = r["true_ipm"] * r["creative_id"].map(run_factor())

    print("Q1 evaluation, level = app (truth = average over each creative's run, incl. fatigue)\n")
    for metric in TRUE_LOG:
        t = f"true_{metric}"
        rows = []
        for app, g in r.groupby("app_id"):
            best = g[t].max()
            pick = lambda col: g.loc[g[col].idxmax(), t]
            leader = g.loc[g[f"{metric}_p_best"].idxmax()]
            rows.append({
                "size": g["size"].iloc[0],
                "regret_shrunk": 1 - pick(f"{metric}_p_best") / best,
                "regret_raw": 1 - pick(f"{metric}_index") / best if g[f"{metric}_index"].notna().any() else np.nan,
                "regret_random": 1 - g[t].mean() / best,
                "true_best_in_set": bool(g.loc[g[t].idxmax(), f"{metric}_in_set"]),
                "set_size": int(g[f"{metric}_in_set"].sum()),
                "leader_within_2pct": leader[t] >= 0.98 * best,
                "leader_regret": 1 - leader[t] / best,
            })
        e = pd.DataFrame(rows)
        print(f"--- {metric.upper()} ---")
        print(e.groupby("size")[["regret_shrunk", "regret_raw", "regret_random",
                                 "true_best_in_set"]].mean().round(3))
        clear = e[e["set_size"] == 1]
        if len(clear):
            print(f"clear winners: {len(clear)}, leader truly within 2% of best: "
                  f"{clear['leader_within_2pct'].mean():.0%}, mean regret: {clear['leader_regret'].mean():.3f}")
        print()


if __name__ == "__main__":
    main()
