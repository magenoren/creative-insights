"""
What works, where, and through which part of the funnel?

Three Poisson models, each comparing a creative with its cell average (see load.py):
    CTR   clicks   vs. expected clicks      -> attention and clicks
    IPM   installs vs. expected installs    -> clicks x conversion
    RPI   revenue  vs. expected revenue     -> user value (D7 revenue per install)
CVR follows as IPM / CTR, and RPM (revenue per impression, the ROAS-campaign metric) as IPM x RPI.

    log(index) = creative effect (execution quality)
               + attribute effects
               + attribute x tier + attribute x platform + attribute x network + attribute x app genre
               + concept x creative age (relative fatigue)

               + known calendar events (context/calendar_v2.yaml)

All terms are ridge-penalised (partial pooling). Two steps, because of the
age-period-cohort problem (as in v1): within one week an older creative carries more
wear-out than a younger one, so with a quality term per creative, late-launched creatives
look better just for being younger - and that bias leaks into whatever attributes happened
to be launched late.
  Step 1  Cells pooled over the year (campaign x country x source app); time enters only
          through creative age and the known calendar events (context/calendar_v2.yaml).
          Assumption: the market only shifts in the listed event weeks. This identifies the
          common wear-out rate per week.
  Step 2  Weekly cells (same week, same campaign, country and source app), so every
          comparison is between creatives running at the same time. The others' clicks and
          installs are adjusted to the creative's own age with the step-1 wear-out rate.
          Creative and attribute effects, and fatigue, come from this step.

Uncertainty: cluster bootstrap over campaigns (a whole campaign is resampled or not).

Outputs (outputs_v2/):
  attribute_effects.csv   lift of every attribute value, overall and by tier / platform /
                          network / app genre, for CTR, CVR, IPM, RPI and RPM, with 90% intervals
  creative_scores.csv     each creative's predicted RPM / IPM / RPI index by tier and platform
  fatigue.csv             weekly change of CTR / IPM / RPI / RPM as a creative ages, by concept
  findings.csv            effects that are both large (>= 5%) and certain (interval excludes 0)
  element_effects.csv     CONDITIONAL effect of each element (other attributes held fixed) - use
                          these for "what works"; attribute_effects.csv describes "creatives with X"
  element_findings.csv    the large and certain element effects

Run from the project root:
    python -m src_v2.creative_model
"""

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import PoissonRegressor

from src_v2.load import ATTRS, load, with_cell_baselines
from src_v2.paths import DATA, OUT

TARGETS = {"ctr": ("clicks", "exp_clicks"), "ipm": ("installs", "exp_installs"), "rpi": ("revenue_d7", "exp_revenue")}
DIMS = ["tier", "platform", "network", "app_genre"]
REAL_GENRES = ["Casino", "Hypercasual", "Match-3", "Merge", "RPG", "Sandbox", "Shooter", "Tycoon"]
ALPHA = 1e-3
FE_SCALE = 0.3      # creative quality terms are penalised ~11x more than attribute terms: a creative's
                    # own effect is a DEVIATION from what its attributes predict, so effects shared by
                    # all creatives with an attribute are carried by the attribute term
N_BOOT = 50
MIN_LIFT = 0.05
CI = (5, 95)
SEED = 7
KEYS = ["campaign", "creative", "tier", "platform", "network", "app_genre", "age_b", "events"]
SUMS = ["impressions", "clicks", "exp_clicks", "installs", "exp_installs", "revenue_d7", "exp_revenue"]


# ---------------------------------------------------------------------
# Data and design
# ---------------------------------------------------------------------
def calendar() -> list:
    import yaml
    from src_v2.paths import ROOT
    return yaml.safe_load(open(ROOT / "context" / "calendar_v2.yaml", encoding="utf-8"))["events"]


def event_labels(d: pd.DataFrame) -> pd.Series:
    """'christmas|game_update_2_0' etc.: the known events active for each row."""
    labels = pd.Series("", index=d.index)
    for ev in calendar():
        in_c = d["country"].isin(ev["countries"]) if ev["countries"] != "all" else True
        in_w = d["date_week"] >= ev["from_week"] if "from_week" in ev else d["date_week"].isin(ev["weeks"])
        labels = labels.where(~(in_c & in_w), labels + "|" + ev["name"])
    return labels.str.strip("|")


def model_data(step: int = 2, weekly_decay: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    cell = ("campaign", "country", "source_app") if step == 1 else ("date_week", "campaign", "country", "source_app")
    d = with_cell_baselines(load(), cell=cell, weekly_decay=weekly_decay)
    d = d[(d["n_creatives"] > 1) & d["revenue_d7_complete"]].copy()
    d["age_b"] = d["age"].clip(0, 30)
    d["events"] = event_labels(d) if step == 1 else ""      # weekly cells already compare within a week
    by_campaign = d.groupby(KEYS, observed=True)[SUMS].sum().reset_index()   # kept per campaign for the bootstrap
    creatives = pd.read_csv(DATA / "creatives.csv")
    return by_campaign, creatives


def collapse(rows: pd.DataFrame, weights: np.ndarray | None = None) -> pd.DataFrame:
    keys = [k for k in KEYS if k != "campaign"]
    vals = rows[SUMS] if weights is None else rows[SUMS].mul(weights, axis=0)
    return vals.groupby([rows[k] for k in keys], observed=True).sum().reset_index()


class Design:
    """Sparse one-hot design matrix, the same columns for fitting and for prediction."""

    def __init__(self, creatives: pd.DataFrame):
        self.cr = creatives.set_index("creative")
        self.creative_ids = list(self.cr.index)
        self.levels = {a: sorted(self.cr[a].unique()) for a in ATTRS}
        self.ctx = {"tier": ["T1", "T2", "T3"], "platform": ["android", "ios"],
                    "network": ["applovin", "google", "meta", "mintegral", "unity"], "app_genre": REAL_GENRES}
        cols = [("creative", c) for c in self.creative_ids]
        for a in ATTRS:
            for v in self.levels[a]:
                cols.append(("attr", a, v))
                cols += [("x", a, v, dim, lvl) for dim, lvls in self.ctx.items() for lvl in lvls]
        cols += [("age", v) for v in self.levels["concept"]]
        self.events = [e["name"] for e in calendar()]
        cols += [("event", e) for e in self.events]
        self.cols = cols
        self.index = {c: i for i, c in enumerate(cols)}
        self.scale = np.array([FE_SCALE if c[0] == "creative" else 1.0 for c in cols])

    def matrix(self, df: pd.DataFrame) -> sp.csr_matrix:
        n = len(df)
        attrs = {a: self.cr.loc[df["creative"], a].to_numpy() for a in ATTRS}
        rows, cols, vals = [], [], []

        def put(mask_rows, col, v=1.0):
            idx = np.nonzero(mask_rows)[0] if mask_rows.dtype == bool else mask_rows
            rows.append(idx); cols.append(np.full(len(idx), self.index[col])); vals.append(np.broadcast_to(v, len(idx)) if np.isscalar(v) else v[idx])

        cid = df["creative"].to_numpy()
        for c in self.creative_ids:
            put(cid == c, ("creative", c))
        ctx = {dim: df[dim].to_numpy() for dim in self.ctx}
        for a in ATTRS:
            for v in self.levels[a]:
                is_v = attrs[a] == v
                put(is_v, ("attr", a, v))
                for dim, lvls in self.ctx.items():
                    for lvl in lvls:
                        put(is_v & (ctx[dim] == lvl), ("x", a, v, dim, lvl))
        age = df["age_b"].to_numpy(float) if "age_b" in df else np.zeros(n)
        for v in self.levels["concept"]:
            put(attrs["concept"] == v, ("age", v), age)
        ev = df["events"].fillna("").to_numpy() if "events" in df else np.full(n, "")
        for e in self.events:
            put(np.array([e in x.split("|") for x in ev]), ("event", e))
        X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, len(self.cols)))
        return X @ sp.diags(self.scale)          # column scaling = per-group penalty strength


def fit(agg: pd.DataFrame, X, target: str) -> PoissonRegressor:
    obs, exp = TARGETS[target]
    ok = (agg[exp] > 0).to_numpy()
    rate = (agg[obs] / agg[exp].where(agg[exp] > 0, 1)).to_numpy()
    return PoissonRegressor(alpha=ALPHA, max_iter=3000).fit(X[ok], rate[ok], sample_weight=agg[exp].to_numpy()[ok])


# ---------------------------------------------------------------------
# Predictions on a grid of contexts -> lifts
# ---------------------------------------------------------------------
MIN_IMPRESSIONS = 50_000     # a creative counts in a context only if it really ran there


def context_grid(agg: pd.DataFrame) -> pd.DataFrame:
    """Creative x context pairs that the data supports (enough impressions), with the context's
    total impressions as weight. Lifts are computed among creatives that actually ran in a
    context - not extrapolated to creatives that never did (most ran in a single test)."""
    pairs = agg.groupby(["creative"] + DIMS, observed=True)["impressions"].sum().reset_index()
    pairs = pairs[pairs["impressions"] >= MIN_IMPRESSIONS]
    ctx = agg.groupby(DIMS, observed=True)["impressions"].sum().rename("ctx_impressions").reset_index()
    pairs = pairs.merge(ctx, on=DIMS)
    n = pairs.groupby(DIMS, observed=True)["creative"].transform("nunique")
    return pairs[n >= 3].drop(columns="impressions").rename(columns={"ctx_impressions": "impressions"})


def predict_indices(models: dict, design: Design, contexts: pd.DataFrame) -> pd.DataFrame:
    grid = contexts.reset_index(drop=True).copy()     # the normalisation below aligns on a clean 0..n-1 index
    grid["age_b"] = 0.0
    grid["events"] = ""
    X = design.matrix(grid)
    for t, m in models.items():
        p = m.predict(X)
        grid[t] = p / pd.Series(p).groupby([grid[d] for d in DIMS]).transform("mean").to_numpy()   # vs avg creative
    grid["cvr"] = grid["ipm"] / grid["ctr"]
    grid["rpm"] = grid["ipm"] * grid["rpi"]
    for t in ("cvr", "rpm"):
        grid[t] = grid[t] / grid.groupby(DIMS, observed=True)[t].transform("mean")
    return grid


METRICS = ["ctr", "cvr", "ipm", "rpi", "rpm"]


def element_effects(models: dict, design: Design, contexts: pd.DataFrame) -> pd.DataFrame:
    """CONDITIONAL effect of each attribute value: other attributes held fixed, read from the
    attribute terms of the model (not from averages over the creatives that carry the value).
    Per context: log effect = attribute term + its interactions with the context; centered over
    the attribute's values; averaged over contexts weighted by impressions."""
    ctx = contexts.drop_duplicates(DIMS)[DIMS + ["impressions"]].reset_index(drop=True)
    coef = {t: models[t].coef_ * design.scale for t in ("ctr", "ipm", "rpi")}
    rows = []
    for a in ATTRS:
        vals = design.levels[a]
        logs = {t: np.zeros((len(ctx), len(vals))) for t in coef}
        for j, v in enumerate(vals):
            for t in coef:
                eff = np.full(len(ctx), coef[t][design.index[("attr", a, v)]])
                for dim, lvls in design.ctx.items():
                    for lvl in lvls:
                        eff = eff + np.where(ctx[dim].to_numpy() == lvl, coef[t][design.index[("x", a, v, dim, lvl)]], 0)
                logs[t][:, j] = eff
        for t in coef:
            logs[t] -= logs[t].mean(axis=1, keepdims=True)          # vs. the average value of this attribute
        logs["cvr"] = logs["ipm"] - logs["ctr"]
        logs["rpm"] = logs["ipm"] + logs["rpi"]
        slices = [("all", "all")] + [(dim, lvl) for dim in DIMS for lvl in sorted(ctx[dim].unique())]
        for dim, lvl in slices:
            m = np.ones(len(ctx), bool) if dim == "all" else (ctx[dim] == lvl).to_numpy()
            w = ctx.loc[m, "impressions"].to_numpy()
            for j, v in enumerate(vals):
                row = {"dimension": dim, "slice": lvl, "attribute": a, "value": v}
                row.update({f"{t}_lift": float(np.exp(np.average(logs[t][m, j], weights=w)) - 1) for t in METRICS})
                rows.append(row)
    return pd.DataFrame(rows)


def lifts(grid: pd.DataFrame, design: Design) -> pd.DataFrame:
    """Lift of each attribute value vs. the average creative, overall and per slice of each dimension."""
    g = grid.merge(design.cr[ATTRS].reset_index(), on="creative")
    out = []
    slices = [("all", "all")] + [(dim, lvl) for dim in DIMS for lvl in sorted(g[dim].unique())]
    for dim, lvl in slices:
        s = g if dim == "all" else g[g[dim] == lvl]
        w = s.drop_duplicates(DIMS).set_index(DIMS)["impressions"]
        for a in ATTRS:
            m = s.groupby(DIMS + [a], observed=True)[METRICS].mean().reset_index()
            for v, mv in m.groupby(a):
                ww = w.loc[pd.MultiIndex.from_frame(mv[DIMS])].to_numpy()
                row = {"dimension": dim, "slice": lvl, "attribute": a, "value": v}
                row.update({f"{t}_lift": float(np.average(mv[t], weights=ww) - 1) for t in METRICS})
                out.append(row)
    return pd.DataFrame(out)


def common_wearout() -> tuple[float, pd.DataFrame]:
    """Step 1: the common weekly wear-out rate (pooled cells + known calendar events)."""
    by1, creatives = model_data(step=1)
    design = Design(creatives)
    a1 = collapse(by1)
    m1 = fit(a1, design.matrix(a1), "ctr")
    slopes = np.exp(m1.coef_[[design.index[("age", v)] for v in design.levels["concept"]]] * 1.0) - 1
    w = a1.groupby(a1["creative"].map(design.cr["concept"]))["impressions"].sum().reindex(design.levels["concept"])
    return float(np.average(slopes, weights=w)), creatives


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    # step 1: the common wear-out rate (pooled cells + known calendar)
    common, creatives = common_wearout()
    design = Design(creatives)
    print(f"step 1: common wear-out {common:+.2%} per week ({time.time() - t0:.0f}s)")
    # step 2: weekly cells, others adjusted to the creative's age
    by_campaign, _ = model_data(step=2, weekly_decay=-common)
    agg = collapse(by_campaign)
    X = design.matrix(agg)
    models = {t: fit(agg, X, t) for t in TARGETS}
    contexts = context_grid(agg)
    grid = predict_indices(models, design, contexts)
    point = lifts(grid, design)
    elem_point = element_effects(models, design, contexts)
    print(f"fitted on {len(agg):,} rows, {X.shape[1]} features ({time.time() - t0:.0f}s)")

    # fatigue: weekly change vs. the average concept (only differences are identifiable)
    age_cols = [design.index[("age", v)] for v in design.levels["concept"]]
    def fat(ms):
        out = {}
        for t in ("ctr", "ipm", "rpi"):
            c = ms[t].coef_[age_cols]
            base = np.log1p(common) if t in ("ctr", "ipm") else 0.0   # step-2 slopes are relative to the common rate
            out[t] = np.exp(c + base) - 1
        out["rpm"] = (1 + out["ipm"]) * (1 + out["rpi"]) - 1
        return out
    fat_point = fat(models)

    # cluster bootstrap over campaigns
    rng = np.random.default_rng(SEED)
    camps = by_campaign["campaign"].unique()
    pos = pd.Series(np.arange(len(camps)), index=camps)[by_campaign["campaign"]].to_numpy()
    boot_l, boot_f, boot_e = [], [], []
    for b in range(N_BOOT):
        cnt = np.bincount(rng.integers(0, len(camps), len(camps)), minlength=len(camps))[pos]
        ab = collapse(by_campaign, cnt)
        ab = ab[ab["impressions"] > 0].reset_index(drop=True)
        mb = {t: fit(ab, design.matrix(ab), t) for t in TARGETS}
        boot_l.append(lifts(predict_indices(mb, design, contexts), design))
        boot_e.append(element_effects(mb, design, contexts))
        boot_f.append(fat(mb))
        if (b + 1) % 10 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT} ({time.time() - t0:.0f}s)")

    # central value = median of the refits (consistent with the interval); full-data fit kept as *_full
    eff = point.copy()
    for t in METRICS:
        B = np.array([bl[f"{t}_lift"].to_numpy() for bl in boot_l])
        eff[f"{t}_full"] = eff[f"{t}_lift"]
        eff[f"{t}_lift"] = np.median(B, axis=0)
        eff[f"{t}_lo"], eff[f"{t}_hi"] = np.percentile(B, CI, axis=0)
    eff = eff.round(4)

    elem = elem_point.copy()
    for t in METRICS:
        B = np.array([be[f"{t}_lift"].to_numpy() for be in boot_e])
        elem[f"{t}_full"] = elem[f"{t}_lift"]
        elem[f"{t}_lift"] = np.median(B, axis=0)
        elem[f"{t}_lo"], elem[f"{t}_hi"] = np.percentile(B, CI, axis=0)
    elem = elem.round(4)
    elem.to_csv(OUT / "element_effects.csv", index=False)
    erows = []
    for _, r in elem.iterrows():
        for t in METRICS:
            lift, lo, hi = r[f"{t}_lift"], r[f"{t}_lo"], r[f"{t}_hi"]
            if abs(lift) >= MIN_LIFT and (lo > 0 or hi < 0):
                erows.append({"dimension": r["dimension"], "slice": r["slice"], "attribute": r["attribute"],
                              "value": r["value"], "metric": t.upper(), "lift": lift, "ci90": f"[{lo:+.1%}, {hi:+.1%}]"})
    pd.DataFrame(erows).to_csv(OUT / "element_findings.csv", index=False)

    fat_df = pd.DataFrame({"concept": design.levels["concept"]})
    for t in ("ctr", "ipm", "rpi", "rpm"):
        B = np.array([bf[t] for bf in boot_f])
        fat_df[f"{t}_weekly"] = fat_point[t]
        fat_df[f"{t}_lo"], fat_df[f"{t}_hi"] = np.percentile(B, CI, axis=0)
    fat_df = fat_df.round(4)

    # creative scores by tier x platform (impression-weighted over the other dimensions)
    sc = grid.copy()
    sc["w"] = sc["impressions"]
    scores = (sc.groupby(["creative", "tier", "platform"], observed=True)
              .apply(lambda x: pd.Series({t: np.average(x[t], weights=x["w"]) for t in ("ipm", "rpi", "rpm")}),
                     include_groups=False).reset_index().round(4))
    scores = scores.merge(creatives[["creative"] + ATTRS + ["launch_week", "origin"]], on="creative")

    # every creative scored per tier, incl. creatives that never ran there (predicted from their
    # attributes + their measured execution quality; flagged as extrapolated)
    ctx_all = agg.groupby(DIMS, observed=True)["impressions"].sum().reset_index()
    full = ctx_all.merge(pd.DataFrame({"creative": design.creative_ids}), how="cross")
    full = predict_indices(models, design, full)
    ran = set(map(tuple, contexts[["creative", "tier"]].to_numpy()))
    ref = (full.groupby(["creative", "tier"], observed=True)
           .apply(lambda x: pd.Series({t: np.average(x[t], weights=x["impressions"]) for t in ("ipm", "rpi", "rpm")}),
                  include_groups=False).reset_index().round(4))
    ref["ran_there"] = [(c, t) in ran for c, t in zip(ref["creative"], ref["tier"])]
    ref.to_csv(OUT / "creative_tier_scores.csv", index=False)

    rows = []
    for _, r in eff.iterrows():
        for t in METRICS:
            lift, lo, hi = r[f"{t}_lift"], r[f"{t}_lo"], r[f"{t}_hi"]
            if abs(lift) >= MIN_LIFT and (lo > 0 or hi < 0):
                rows.append({"dimension": r["dimension"], "slice": r["slice"], "attribute": r["attribute"],
                             "value": r["value"], "metric": t.upper(), "lift": lift,
                             "ci90": f"[{lo:+.1%}, {hi:+.1%}]"})
    findings = pd.DataFrame(rows)

    eff.to_csv(OUT / "attribute_effects.csv", index=False)
    contexts.to_csv(OUT / "context_weights.csv", index=False)      # creative x context pairs used for lifts
    fat_df.to_csv(OUT / "fatigue.csv", index=False)
    scores.to_csv(OUT / "creative_scores.csv", index=False)
    findings.to_csv(OUT / "findings.csv", index=False)
    print(f"\n{len(findings)} findings; done in {time.time() - t0:.0f}s")
    show = findings[findings["dimension"].isin(["all", "tier", "platform"]) & findings["metric"].isin(["RPM", "RPI", "IPM"])]
    print(show.assign(lift=show["lift"].map("{:+.1%}".format)).to_string(index=False))
    print("\nFatigue (weekly change as a creative ages):")
    print(fat_df[["concept", "ctr_weekly", "rpm_weekly", "rpm_lo", "rpm_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
