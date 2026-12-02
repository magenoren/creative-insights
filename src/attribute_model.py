"""
Stage 3 / Question 2: which creative attributes work in which genres?

Q1 showed that single apps are too small to judge ROAS. Here we pool all apps
of a genre and ask, for each creative attribute value (e.g. concept =
crash_compilation): how much does it lift IPM, ROAS and RPM in each genre?

Metrics
  IPM index   installs vs. what the app x network average predicts
  ROAS index  revenue  vs. what the app x network average predicts for that spend
  RPM index   revenue per impression = IPM index x ROAS index. In a ROAS
              campaign the network bids per impression on predicted revenue,
              so RPM is the creative's real value: scale AND user quality.

Model (one per metric)
  A Poisson regression of the index, with exposure (expected installs /
  expected revenue) as weight:
      log(index) = attribute effects  +  attribute x genre effects
                   + creative effect  (execution quality the attributes don't capture)
                   + concept x creative age  (fatigue: how fast each concept wears out)
                   + known event weeks       (context/calendar_events.yaml)
  The attribute x genre and creative terms are penalised (ridge): "partial
  pooling" - a genre or creative gets its own effect only where the data
  clearly supports it. The penalty is chosen by cross-validation over apps.
  Predictions are made at launch (creative age 0); fatigue is reported apart.

Why there is no free week-by-week baseline (the age-period-cohort problem)
  A creative's age = calendar week - its launch week. If every week got its own
  free effect AND every creative its own effect, a common wear-out rate would be
  impossible to separate from a calendar trend plus launch-date differences:
  all three are linear in time. Some assumption is unavoidable. We assume the
  market has no trend over the quarter apart from the listed event weeks. Then
  wear-out per concept is measurable, and creative quality is not confounded
  with launch date. Check this assumption on real data (e.g. against the
  network's own CPM/CTR benchmarks) before trusting absolute fatigue rates.

Speed trick
  Rows are summed to genre x creative x age before fitting. For a Poisson
  model with exposure, summing rows that share the same features gives exactly
  the same fit, and 150,000 rows become about 5,000.

Uncertainty
  Bootstrap by app: resample apps with replacement, refit, repeat.

Outputs (data/processed/)
  creative_genre_predictions.csv  predicted IPM / ROAS / RPM index of every creative
                                  in every genre (at launch), with 90% intervals
  attribute_effects.csv           lift of every attribute value in every genre
  attribute_findings.csv          the effects that are both large and certain
  fatigue.csv                     weekly change of IPM / ROAS / RPM by concept
  creative_genre_bootstrap.npz    all bootstrap draws, for uncertainty downstream

Run from the project root (after python -m src.build_dataset):
    python -m src.attribute_model
"""

import itertools
import json
import time

import yaml

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

from src.creative_ranking import add_expected
from src.paths import CONTEXT_DIR, PROCESSED_DIR

ATTRS = ["intro", "concept", "length", "end_card"]
TARGETS = {"ipm": ("installs", "exp_installs"), "roas": ("revenue_d7", "exp_revenue")}
ALPHAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
N_BOOT = 100
N_FOLDS = 5
MIN_LIFT = 0.05          # a finding must be at least +-5% ...
CI = (5, 95)             # ... and its 90% interval must exclude 0
SEED = 11
KEYS = ["genre", "creative_id", "week_start", "age"]
EVENT_WEEKS = [e["week_start"] for e in
               yaml.safe_load(open(CONTEXT_DIR / "calendar_events.yaml", encoding="utf-8"))["events"]]


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
def load_model_data() -> pd.DataFrame:
    """One row per app x creative x creative-age week (networks pooled), matched apps only."""
    df = add_expected(pd.read_csv(PROCESSED_DIR / "analysis_table.csv"))
    df = df[df["is_matched"]].rename(columns={"creative_age_weeks": "age"})
    sums = ["impressions", "installs", "cost", "revenue_d7", "exp_installs", "exp_revenue"]
    return df.groupby(["app_id"] + KEYS + ATTRS, as_index=False)[sums].sum()


def aggregate(data: pd.DataFrame, weights: np.ndarray | None = None) -> pd.DataFrame:
    """Sum app-level rows to genre x creative x age (optionally weighting apps)."""
    cols = ["installs", "revenue_d7", "exp_installs", "exp_revenue"]
    vals = data[cols] if weights is None else data[cols].mul(weights, axis=0)
    agg = vals.groupby([data[k] for k in KEYS + ATTRS]).sum().reset_index()
    return agg


def design_matrix(df: pd.DataFrame, levels: dict, genres: list, creative_ids: list) -> np.ndarray:
    cols = [(df["creative_id"] == c).to_numpy(float) for c in creative_ids]     # execution quality
    for a in ATTRS:
        for v in levels[a]:
            is_v = (df[a] == v).to_numpy(float)
            cols.append(is_v)                                                    # all-genre effect
            cols += [is_v * (df["genre"] == g).to_numpy(float) for g in genres]  # genre-specific
    weeks = df["week_start"] if "week_start" in df else pd.Series("", index=df.index)
    cols += [(weeks == w).to_numpy(float) for w in EVENT_WEEKS]                   # market events
    age = df["age"].to_numpy(float) if "age" in df else np.zeros(len(df))
    cols += [age * (df["concept"] == v).to_numpy(float) for v in levels["concept"]]  # fatigue
    return np.column_stack(cols)


# ---------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------
def fit_target(agg: pd.DataFrame, X: np.ndarray, metric: str, alpha: float) -> PoissonRegressor:
    obs, exp = TARGETS[metric]
    ok = (agg[exp] > 0).to_numpy()
    rate = (agg[obs] / agg[exp].where(agg[exp] > 0, 1)).to_numpy()
    model = PoissonRegressor(alpha=alpha, max_iter=1000)
    return model.fit(X[ok], rate[ok], sample_weight=agg[exp].to_numpy()[ok])


def poisson_deviance(y, mu, w) -> float:
    d = 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))
    return float(np.sum(w * d) / np.sum(w))


def choose_alpha(data, metric, levels, genres, creative_ids, rng) -> tuple[float, dict]:
    """Penalty that best predicts apps the model has not seen (folds of whole apps)."""
    obs, exp = TARGETS[metric]
    apps = data["app_id"].unique()
    fold_of = dict(zip(rng.permutation(apps), np.arange(len(apps)) % N_FOLDS))
    fold = data["app_id"].map(fold_of).to_numpy()
    scores = {}
    for alpha in ALPHAS:
        dev = []
        for k in range(N_FOLDS):
            tr, te = aggregate(data[fold != k]), aggregate(data[fold == k])
            m = fit_target(tr, design_matrix(tr, levels, genres, creative_ids), metric, alpha)
            te = te[te[exp] > 0]
            mu = m.predict(design_matrix(te, levels, genres, creative_ids))
            dev.append(poisson_deviance((te[obs] / te[exp]).to_numpy(), mu, te[exp].to_numpy()))
        scores[alpha] = float(np.mean(dev))
    return min(scores, key=scores.get), scores


# ---------------------------------------------------------------------
# From model to indices and lifts
# ---------------------------------------------------------------------
def creative_grid(levels: dict, genres: list, creatives: pd.DataFrame) -> pd.DataFrame:
    """Every creative in every genre, at launch (rows in a fixed order: genre, then attributes)."""
    combos = list(itertools.product(*(levels[a] for a in ATTRS)))
    grid = pd.DataFrame(combos, columns=ATTRS).merge(creatives, on=ATTRS, how="left")
    return pd.concat([grid.assign(genre=g, age=0.0) for g in genres], ignore_index=True)


def genre_indices(pred: np.ndarray, grid: pd.DataFrame) -> np.ndarray:
    """Predicted rate -> index vs. the genre's average creative."""
    s = pd.Series(pred, index=grid.index)
    return (s / s.groupby(grid["genre"]).transform("mean")).to_numpy()


def lifts(grid: pd.DataFrame, idx: np.ndarray) -> pd.DataFrame:
    """Lift of each attribute value per genre: mean index of creatives with it, minus 1."""
    g = grid.assign(idx=idx)
    out = [g.groupby(["genre", a])["idx"].mean().rename("lift").reset_index()
           .rename(columns={a: "value"}).assign(attribute=a) for a in ATTRS]
    res = pd.concat(out, ignore_index=True)
    res["lift"] -= 1
    return res[["genre", "attribute", "value", "lift"]]


def predict_all(models: dict, grid: pd.DataFrame, Xg: np.ndarray) -> dict:
    idx = {m: genre_indices(models[m].predict(Xg), grid) for m in TARGETS}
    idx["rpm"] = genre_indices(idx["ipm"] * idx["roas"], grid)
    return idx


def fatigue_rates(models: dict, n_creative_cols: int, levels: dict) -> dict:
    """Weekly % change per concept (last coefficients of the design matrix)."""
    k = len(levels["concept"])
    out = {m: np.exp(models[m].coef_[-k:]) - 1 for m in TARGETS}
    out["rpm"] = (1 + out["ipm"]) * (1 + out["roas"]) - 1
    return out


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    data = load_model_data()
    levels = {a: sorted(data[a].unique()) for a in ATTRS}
    genres = sorted(data["genre"].unique())
    creatives = data[["creative_id"] + ATTRS].drop_duplicates()
    creative_ids = sorted(creatives["creative_id"])
    grid = creative_grid(levels, genres, creatives)
    Xg = design_matrix(grid, levels, genres, creative_ids)

    # 1. choose penalty + fit on all data
    agg = aggregate(data)
    X = design_matrix(agg, levels, genres, creative_ids)
    models, cv_report = {}, {}
    for m in TARGETS:
        alpha, scores = choose_alpha(data, m, levels, genres, creative_ids, rng)
        cv_report[m] = {"alpha": alpha, "cv_deviance": scores}
        models[m] = fit_target(agg, X, m, alpha)
    point = predict_all(models, grid, Xg)
    point_fat = fatigue_rates(models, len(creative_ids), levels)
    print(f"fitted in {time.time() - t0:.0f}s ({len(data):,} rows -> {len(agg):,} aggregated), "
          f"penalties: {({m: v['alpha'] for m, v in cv_report.items()})}")

    # 2. bootstrap by app
    apps = data["app_id"].to_numpy()
    unique_apps = np.unique(apps)
    app_pos = pd.Series(np.arange(len(unique_apps)), index=unique_apps)[apps].to_numpy()
    boot_idx = {m: [] for m in point}
    boot_fat = {m: [] for m in point_fat}
    for b in range(N_BOOT):
        counts = np.bincount(rng.integers(0, len(unique_apps), len(unique_apps)),
                             minlength=len(unique_apps))[app_pos]   # times each row's app was drawn
        ab = aggregate(data, counts)
        ab = ab[(ab["exp_installs"] > 0) | (ab["exp_revenue"] > 0)].reset_index(drop=True)
        Xb = design_matrix(ab, levels, genres, creative_ids)
        bm = {m: fit_target(ab, Xb, m, cv_report[m]["alpha"]) for m in TARGETS}
        for m, v in predict_all(bm, grid, Xg).items():
            boot_idx[m].append(v)
        for m, v in fatigue_rates(bm, len(creative_ids), levels).items():
            boot_fat[m].append(v)
        if (b + 1) % 25 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT}  ({time.time() - t0:.0f}s)")

    # 3. creative x genre predictions (at launch)
    preds = grid.drop(columns="age").copy()
    for m in point:
        B = np.array(boot_idx[m])
        preds[f"{m}_index"] = point[m].round(4)
        preds[f"{m}_lo"], preds[f"{m}_hi"] = np.percentile(B, CI, axis=0).round(4)
    preds = preds[["genre", "creative_id"] + ATTRS + [c for c in preds.columns
                  if c.split("_")[0] in point]]

    # 4. attribute lifts per genre (+ all-genre, weighted by installs)
    genre_w = data.groupby("genre")["installs"].sum()
    genre_w /= genre_w.sum()
    eff = lifts(grid, point["ipm"])[["genre", "attribute", "value"]]
    for m in point:
        est = lifts(grid, point[m])["lift"].to_numpy()
        boots = np.array([lifts(grid, bi)["lift"].to_numpy() for bi in boot_idx[m]])
        eff[f"{m}_lift"] = est.round(4)
        eff[f"{m}_lo"], eff[f"{m}_hi"] = np.percentile(boots, CI, axis=0).round(4)
    overall = eff.assign(w=eff["genre"].map(genre_w))
    cols = [c for c in eff.columns if c.split("_")[0] in point]
    overall = (overall[cols].mul(overall["w"], axis=0)
               .groupby([overall["attribute"], overall["value"]]).sum().reset_index()
               .assign(genre="ALL"))
    # (weighted average of genre intervals: approximate, for orientation only)
    eff = pd.concat([eff, overall[eff.columns]], ignore_index=True)

    # 5. fatigue per concept
    fat = pd.DataFrame({"concept": levels["concept"]})
    for m in point_fat:
        B = np.array(boot_fat[m])
        fat[f"{m}_weekly_change"] = point_fat[m].round(4)
        fat[f"{m}_lo"], fat[f"{m}_hi"] = np.percentile(B, CI, axis=0).round(4)
    fat["weeks_to_minus_15pct_rpm"] = (np.log(0.85) / np.log1p(fat["rpm_weekly_change"])).where(
        fat["rpm_weekly_change"] < 0).round(1)

    # 6. findings: large and certain
    rows = []
    for _, r in eff[eff["genre"] != "ALL"].iterrows():
        for m in point:
            lift, lo, hi = r[f"{m}_lift"], r[f"{m}_lo"], r[f"{m}_hi"]
            if abs(lift) >= MIN_LIFT and (lo > 0 or hi < 0):
                rows.append({"genre": r["genre"], "attribute": r["attribute"], "value": r["value"],
                             "metric": m.upper(), "lift": lift, "ci90": f"[{lo:+.1%}, {hi:+.1%}]",
                             "genre_install_share": round(genre_w[r["genre"]], 3)})
    findings = pd.DataFrame(rows)
    # a two-value attribute (length) mirrors itself: +10% for 60s = -10% for 30s.
    # keep only the positive side to avoid listing the same fact twice.
    binary = [a for a in ATTRS if len(levels[a]) == 2]
    findings = findings[~(findings["attribute"].isin(binary) & (findings["lift"] < 0))]
    findings = findings.reindex(findings["lift"].abs().sort_values(ascending=False).index)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_csv(PROCESSED_DIR / "creative_genre_predictions.csv", index=False)
    eff.to_csv(PROCESSED_DIR / "attribute_effects.csv", index=False)
    findings.to_csv(PROCESSED_DIR / "attribute_findings.csv", index=False)
    fat.to_csv(PROCESSED_DIR / "fatigue.csv", index=False)
    np.savez_compressed(PROCESSED_DIR / "creative_genre_bootstrap.npz",
                        genre=grid["genre"].to_numpy(dtype=str),
                        creative_id=grid["creative_id"].to_numpy(dtype=str),
                        **{m: np.array(v) for m, v in boot_idx.items()})
    with open(PROCESSED_DIR / "attribute_model_cv.json", "w", encoding="utf-8") as f:
        json.dump(cv_report, f, indent=2)

    print(f"\n{len(findings)} findings (|lift| >= {MIN_LIFT:.0%}, 90% CI excludes 0):")
    show = findings.assign(lift=findings["lift"].map("{:+.1%}".format))
    print(show.drop(columns="genre_install_share").to_string(index=False))
    print("\nFatigue (weekly change, 90% interval):")
    print(fat.to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
