"""
Stage 2 / Question 1: which creative works best in each source app,
by IPM and by ROAS D7.

Method, in four steps:

1. Performance index (adjusts for network mix).
   Within each app x network, every creative is compared with the
   average of all creatives there. A creative's index is
       IPM index  = actual installs / expected installs
       ROAS index = actual revenue  / expected revenue
   where "expected" applies that network's baseline to the creative's own
   impressions (IPM) or cost (ROAS). Index 1.15 = 15% better than average
   in this app. Because the baseline is per network, a creative that happened
   to get more Network_B traffic (higher IPM there) is not unfairly favoured.

2. Noise model, estimated from the data.
   An observed index = true index + noise, with
       noise variance = k / installs + phi
   (counting noise that shrinks with volume, plus a floor that does not).
   k and phi are estimated by using the two networks as replicates: the same
   creative in the same app should score the same on both, so their gap is noise.
   tau^2, the real spread between creatives, is what remains after removing noise.

3. Empirical Bayes shrinkage.
   Each index is pulled toward 1 (the app average), more strongly when data
   is thin:  weight = tau^2 / (tau^2 + k / installs).
   A creative with 30 installs and a lucky 2.0 index ends up near 1.1;
   one with 600 installs keeps most of its measured difference.

4. Which creative is best, and how sure are we?
   Simulate many plausible "true" worlds from each creative's posterior,
   count how often each creative comes out on top -> P(best).
   The credible set = fewest creatives whose P(best) adds up to 90%.
   One creative in the set = clear winner; many = no single answer.

Run from the project root (after python -m src.build_dataset):
    python -m src.creative_ranking
"""

import json

import numpy as np
import pandas as pd

from src.paths import PROCESSED_DIR

CREATIVE_ATTRS = ["intro", "concept", "length", "end_card"]
APP_ATTRS = ["genre", "category"]
LEVELS = {
    "app": ["app_id"],
}
METRICS = {
    "ipm": ("installs", "exp_installs"),
    "roas": ("revenue_d7", "exp_revenue"),
}
N_DRAWS = 4000
CREDIBLE_MASS = 0.90
MIN_INSTALLS_FOR_FIT = 30
SEED = 7


# ---------------------------------------------------------------------
# 1. Index vs. expected
# ---------------------------------------------------------------------
def add_expected(df: pd.DataFrame) -> pd.DataFrame:
    # Baseline per app x network over the whole period. (A per-week baseline looks
    # safer but makes creative fatigue impossible to measure - see attribute_model.py.
    # Known event weeks are handled there.)
    keys = ["app_id", "network"]
    base = df.groupby(keys)[["impressions", "installs", "cost", "revenue_d7"]].sum()
    base["base_ipr"] = base["installs"] / base["impressions"]          # installs per impression
    base["base_roas"] = (base["revenue_d7"] / base["cost"]).where(base["cost"] > 0, 0.0)
    df = df.merge(base[["base_ipr", "base_roas"]], left_on=keys, right_index=True)
    df["exp_installs"] = df["impressions"] * df["base_ipr"]
    df["exp_revenue"] = df["cost"] * df["base_roas"]
    return df


def aggregate(df: pd.DataFrame, seg_keys: list) -> pd.DataFrame:
    sums = ["impressions", "clicks", "installs", "cost", "revenue_d7", "exp_installs", "exp_revenue"]
    agg = df.groupby(seg_keys + ["creative_id"], as_index=False)[sums].sum()
    agg["raw_ipm"] = agg["installs"] / agg["impressions"] * 1000
    agg["raw_roas"] = (agg["revenue_d7"] / agg["cost"]).where(agg["cost"] > 0)
    for m, (obs, exp) in METRICS.items():
        agg[f"{m}_index"] = (agg[obs] / agg[exp]).where(agg[exp] > 0)
    return agg


# ---------------------------------------------------------------------
# 2. Noise model
# ---------------------------------------------------------------------
def estimate_noise(df: pd.DataFrame, agg: pd.DataFrame, metric: str) -> dict:
    """
    Noise variance of an index = k / installs + phi.
      k / installs : counting noise, shrinks with volume
      phi          : extra noise that does NOT shrink with volume (day-to-day
                     and inventory variation). Ignoring it makes big apps look
                     more certain than they are.

    Estimating k and phi: the same creative in the same app runs on
    both networks. Its true relative performance is the same on both, so the
    difference between the two measured indices is pure noise:
        E[(index_A - index_B)^2] = k * (1/n_A + 1/n_B) + 2 * phi

    Estimating tau^2 (true spread between creatives): across all creatives,
        E[(index - 1)^2] = tau^2 + k / n + phi
    """
    obs, exp = METRICS[metric]
    cols = list(dict.fromkeys([obs, exp, "installs"]))   # no duplicate when obs == installs
    cell = df.groupby(["app_id", "creative_id", "network"])[cols].sum()
    cell["idx"] = (cell[obs] / cell[exp]).where(cell[exp] > 0)
    wide = cell[["idx", "installs"]].unstack("network").dropna()
    nets = wide["idx"].columns
    wide = wide[(wide["installs"] >= MIN_INSTALLS_FOR_FIT).all(axis=1)]
    d2 = (wide["idx"][nets[0]] - wide["idx"][nets[1]]) ** 2
    inv_n = 1 / wide["installs"][nets[0]] + 1 / wide["installs"][nets[1]]
    (two_phi, k), *_ = np.linalg.lstsq(np.column_stack([np.ones(len(d2)), inv_n]), d2, rcond=None)
    k, phi = max(k, 1e-3), max(two_phi / 2, 0.0)

    ok = agg[f"{metric}_index"].notna() & (agg["installs"] >= MIN_INSTALLS_FOR_FIT)
    excess = (agg.loc[ok, f"{metric}_index"] - 1) ** 2 - k / agg.loc[ok, "installs"] - phi
    tau2 = max(excess.mean(), 1e-4)
    return {"tau2": float(tau2), "k": float(k), "phi": float(phi), "replicate_pairs": int(len(d2))}


# ---------------------------------------------------------------------
# 3. Shrinkage
# ---------------------------------------------------------------------
def shrink(index: pd.Series, installs: pd.Series, noise: dict):
    tau2 = noise["tau2"]
    noise_var = noise["k"] / installs.clip(lower=1) + noise["phi"]
    weight = (tau2 / (tau2 + noise_var)).where(index.notna(), 0.0)
    post_mean = 1 + weight * (index.fillna(1) - 1)
    post_sd = np.sqrt(1 / (1 / tau2 + 1 / noise_var)).where(index.notna(), np.sqrt(tau2))
    return post_mean, post_sd, weight


# ---------------------------------------------------------------------
# 4. P(best) and credible sets
# ---------------------------------------------------------------------
def p_best(means: np.ndarray, sds: np.ndarray, rng) -> np.ndarray:
    draws = rng.normal(means, sds, size=(N_DRAWS, len(means)))
    winners = draws.argmax(axis=1)
    return np.bincount(winners, minlength=len(means)) / N_DRAWS


def credible_set(p: np.ndarray) -> np.ndarray:
    order = np.argsort(-p)
    n = int(np.searchsorted(np.cumsum(p[order]), CREDIBLE_MASS) + 1)
    members = np.zeros(len(p), dtype=bool)
    members[order[:n]] = True
    return members


def label(set_size: int) -> str:
    if set_size == 1:
        return "clear_winner"
    if set_size <= 5:
        return "short_list"
    return "many_contenders"


def shared_attributes(rows: pd.DataFrame) -> str:
    """Attributes on which every contender agrees, e.g. 'concept=crash_compilation; length=30s'."""
    shared = [f"{a}={rows[a].iloc[0]}" for a in CREATIVE_ATTRS if rows[a].nunique() == 1]
    return "; ".join(shared)


def rank_level(df: pd.DataFrame, creatives: pd.DataFrame, level: str, rng):
    seg_keys = LEVELS[level]
    agg = aggregate(df, seg_keys).merge(creatives[["creative_id"] + CREATIVE_ATTRS], on="creative_id")
    app_info = df.groupby("app_id")[APP_ATTRS].first()

    noise = {}
    for m in METRICS:
        noise[m] = estimate_noise(df, agg, m)
        agg[f"{m}_post"], agg[f"{m}_post_sd"], agg[f"{m}_weight"] = shrink(
            agg[f"{m}_index"], agg["installs"], noise[m])
        agg[f"{m}_p_best"] = 0.0
        agg[f"{m}_in_set"] = False

    summaries = []
    for seg, g in agg.groupby(seg_keys):
        seg = seg if isinstance(seg, tuple) else (seg,)
        row = dict(zip(seg_keys, seg))
        row.update(app_info.loc[row["app_id"]].to_dict())
        row.update(n_creatives=len(g), installs=int(g["installs"].sum()),
                   seg_ipm=g["installs"].sum() / g["impressions"].sum() * 1000,
                   seg_roas=g["revenue_d7"].sum() / g["cost"].sum() if g["cost"].sum() else np.nan)
        for m in METRICS:
            p = p_best(g[f"{m}_post"].to_numpy(), g[f"{m}_post_sd"].to_numpy(), rng)
            members = credible_set(p)
            agg.loc[g.index, f"{m}_p_best"] = p
            agg.loc[g.index, f"{m}_in_set"] = members
            leader = g.iloc[int(p.argmax())]
            row.update({
                f"{m}_leader": leader["creative_id"],
                f"{m}_leader_index": round(leader[f"{m}_post"], 3),
                f"{m}_leader_ci90": f"[{leader[f'{m}_post'] - 1.645 * leader[f'{m}_post_sd']:.2f}, "
                                    f"{leader[f'{m}_post'] + 1.645 * leader[f'{m}_post_sd']:.2f}]",
                f"{m}_leader_p_best": round(p.max(), 3),
                f"{m}_set_size": int(members.sum()),
                f"{m}_label": label(int(members.sum())),
                f"{m}_contenders_share": shared_attributes(g[members]),
            })
        # tension check: is the IPM winner confidently BELOW average on ROAS?
        # (needs the whole 90% interval below 1, not just a point estimate)
        lead = g.loc[g["creative_id"] == row["ipm_leader"]].iloc[0]
        row["ipm_leader_roas_index"] = round(lead["roas_post"], 3)
        row["ipm_roas_conflict"] = bool(lead["roas_post"] + 1.645 * lead["roas_post_sd"] < 1)
        summaries.append(row)

    agg.insert(0, "level", level)
    return agg, pd.DataFrame(summaries), noise


def main():
    df = add_expected(pd.read_csv(PROCESSED_DIR / "analysis_table.csv"))
    creatives = df[["creative_id"] + CREATIVE_ATTRS].drop_duplicates()
    rng = np.random.default_rng(SEED)

    all_rankings, noise_report = [], {}
    for level in LEVELS:
        rankings, summary, noise = rank_level(df, creatives, level, rng)
        all_rankings.append(rankings)
        noise_report[level] = noise
        summary.sort_values("installs", ascending=False).to_csv(
            PROCESSED_DIR / f"best_creative_per_{level}.csv", index=False)

        print(f"\n=== level: {level}  ({len(summary)} segments) ===")
        print("noise model:", json.dumps(noise))
        for m in METRICS:
            print(f"{m.upper():>4} labels:", summary[f"{m}_label"].value_counts().to_dict())
        print("IPM winner below average on ROAS:", int(summary["ipm_roas_conflict"].sum()), "segments")

    pd.concat(all_rankings).to_csv(PROCESSED_DIR / "creative_rankings.csv", index=False)
    with open(PROCESSED_DIR / "ranking_noise_model.json", "w", encoding="utf-8") as f:
        json.dump(noise_report, f, indent=2)


if __name__ == "__main__":
    main()
