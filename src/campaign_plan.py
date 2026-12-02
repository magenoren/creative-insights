"""
Stage 4: the campaign plan.

Goal: open one ROAS campaign per group of source apps (whitelist), each with
the 4 creatives that work best for the apps in that group.

Steps
  1. Group genres. Genres that rank creatives similarly (by predicted RPM from
     the Q2 model) are merged with hierarchical clustering. We take the fewest
     groups such that
       - grouping costs at most MAX_GROUPING_LOSS of RPM: for each genre, the
         group's 4 creatives must be nearly as good as the genre's own best 4
       - every group has at least MIN_GROUP_SHARE of installs, so each campaign
         has enough volume for the network's algorithm to learn
       - genres in a group have similar ROAS levels (max/min <= MAX_ROAS_RATIO),
         because a campaign has ONE ROAS target: mixing 0.3-ROAS and 0.6-ROAS
         apps means the network effectively stops buying the low ones
  2. Pick 4 creatives per group, ordered by group RPM averaged over a planned
     run of RUN_WEEKS (launch RPM x fatigue of the creative's concept), so a
     creative that starts strong but wears out fast is not over-rated. Diversity rule: after
     MAX_PER_CONCEPT creatives of one concept, prefer another concept - but only
     if that costs less than DIVERSITY_TOLERANCE of RPM.
     Stability = share of bootstrap draws in which the creative is picked again.
  3. List the apps of each group (with each network's spelling, for whitelisting)
     and flag apps whose ROAS is confidently far below the group's.
  4. Attribute recommendations per group: what to prefer / avoid, with intervals.
  5. A Discovery group for unmatched and new apps, with all-genre creatives.

Outputs (data/processed/)
  campaign_plan.csv            one row per group: app_group, apps, creative_1..4
  campaign_plan_creatives.csv  the chosen creatives with their evidence
  campaign_plan_apps.csv       every app with its group, network names and flags
  campaign_recommendations.csv attribute-level recommendations per group
  campaign_plan.md             human-readable plan

Run from the project root (after python -m src.attribute_model):
    python -m src.campaign_plan
"""

import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

from src.paths import PROCESSED_DIR

ATTRS = ["intro", "concept", "length", "end_card"]
N_CREATIVES = 4
MAX_PER_CONCEPT = 2
DIVERSITY_TOLERANCE = 0.05    # diversify only if it costs < 5% RPM for that slot
MAX_GROUPING_LOSS = 0.02      # grouping may cost at most 2% RPM vs. per-genre campaigns
MIN_GROUP_SHARE = 0.10        # each campaign needs >= 10% of installs
MAX_ROAS_RATIO = 1.25         # genres in one campaign: highest ROAS / lowest ROAS
RUN_WEEKS = 4                 # planned time a creative runs before it is refreshed
LOW_ROAS = 0.80               # flag apps confidently >= 20% below their group's ROAS
LOW_DATA_INSTALLS = 500
MIN_REC_LIFT = 0.05
CI = (5, 95)


# ---------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------
def load_inputs():
    preds = pd.read_csv(PROCESSED_DIR / "creative_genre_predictions.csv")
    boot = np.load(PROCESSED_DIR / "creative_genre_bootstrap.npz")
    table = pd.read_csv(PROCESSED_DIR / "analysis_table.csv")
    with open(PROCESSED_DIR / "ranking_noise_model.json", encoding="utf-8") as f:
        roas_k = json.load(f)["app"]["roas"]["k"]

    genres = sorted(preds["genre"].unique())
    creatives = (preds[["creative_id"] + ATTRS].drop_duplicates()
                 .sort_values("creative_id").reset_index(drop=True))
    cids = creatives["creative_id"].tolist()

    def to_matrix(values, genre_col, cid_col):
        df = pd.DataFrame({"g": genre_col, "c": cid_col, "v": values})
        return df.pivot(index="g", columns="c", values="v").loc[genres, cids].to_numpy()

    point = {m: to_matrix(preds[f"{m}_index"], preds["genre"], preds["creative_id"])
             for m in ("ipm", "roas", "rpm")}
    draws = {m: np.stack([to_matrix(d, boot["genre"], boot["creative_id"]) for d in boot[m]])
             for m in ("ipm", "roas", "rpm")}                      # (n_boot, genres, creatives)

    matched = table[table["is_matched"]]
    weights = matched.groupby("genre")["impressions"].sum().loc[genres].to_numpy(float)
    install_share = matched.groupby("genre")["installs"].sum().loc[genres]
    install_share = (install_share / table["installs"].sum()).to_numpy()
    g = matched.groupby("genre")[["revenue_d7", "cost"]].sum().loc[genres]
    genre_roas = (g["revenue_d7"] / g["cost"]).to_numpy()
    fatigue = pd.read_csv(PROCESSED_DIR / "fatigue.csv").set_index("concept")
    # average multiplier over a RUN_WEEKS run, per creative (by its concept), for IPM and RPM
    run = {m: creatives["concept"].map(lambda c: np.mean(
        (1 + fatigue.loc[c, f"{m}_weekly_change"]) ** np.arange(RUN_WEEKS))).to_numpy()
        for m in ("ipm", "rpm")}
    for m in ("ipm", "rpm"):
        point[m] = point[m] * run[m]
        draws[m] = draws[m] * run[m]
    return dict(preds=preds, table=table, genres=genres, creatives=creatives, point=point, fatigue=fatigue,
                draws=draws, weights=weights, install_share=install_share,
                genre_roas=genre_roas, roas_k=roas_k)


# ---------------------------------------------------------------------
# Creative selection
# ---------------------------------------------------------------------
def select(scores: np.ndarray, concepts: np.ndarray) -> list[int]:
    """Top N_CREATIVES by score, with a soft diversity rule on concept."""
    remaining = [int(i) for i in np.argsort(-scores)]
    chosen, per_concept = [], {}
    while len(chosen) < N_CREATIVES and remaining:
        pick = remaining[0]
        if per_concept.get(concepts[pick], 0) >= MAX_PER_CONCEPT:
            alt = next((i for i in remaining if per_concept.get(concepts[i], 0) < MAX_PER_CONCEPT), None)
            if alt is not None and scores[alt] >= scores[pick] * (1 - DIVERSITY_TOLERANCE):
                pick = alt
        chosen.append(pick)
        remaining.remove(pick)
        per_concept[concepts[pick]] = per_concept.get(concepts[pick], 0) + 1
    return chosen


def group_scores(idx: np.ndarray, members: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Impression-weighted average index of each creative across the group's genres."""
    w = weights[members] / weights[members].sum()
    return w @ idx[members]


# ---------------------------------------------------------------------
# 1. Grouping
# ---------------------------------------------------------------------
def grouping_loss(labels, rpm, weights, concepts) -> float:
    """RPM lost because genres share creatives instead of each getting its own best 4."""
    got, best = 0.0, 0.0
    for g in np.unique(labels):
        members = np.where(labels == g)[0]
        pick = select(group_scores(rpm, members, weights), concepts)
        for i in members:
            got += weights[i] * rpm[i, pick].mean()
            best += weights[i] * rpm[i, select(rpm[i], concepts)].mean()
    return 1 - got / best


def choose_groups(inp) -> tuple[np.ndarray, list]:
    rpm, w, share = inp["point"]["rpm"], inp["weights"], inp["install_share"]
    roas = inp["genre_roas"]
    concepts = inp["creatives"]["concept"].to_numpy()

    # distance = how differently two genres rank creatives; genres whose ROAS
    # levels are too far apart get a huge distance so they merge last
    D = squareform(pdist(np.log(rpm)))
    ratio = np.maximum.outer(roas, roas) / np.minimum.outer(roas, roas)
    D[ratio > MAX_ROAS_RATIO] += 100
    tree = linkage(squareform(D, checks=False), method="average")

    options = []
    for k in range(1, len(inp["genres"]) + 1):
        labels = fcluster(tree, k, criterion="maxclust")
        if len(np.unique(labels)) != k:
            continue
        groups = [labels == g for g in np.unique(labels)]
        options.append({
            "k": k, "labels": labels,
            "loss": grouping_loss(labels, rpm, w, concepts),
            "min_share": min(share[m].sum() for m in groups),
            "max_roas_ratio": max(roas[m].max() / roas[m].min() for m in groups),
        })
    valid = [o for o in options
             if o["min_share"] >= MIN_GROUP_SHARE and o["max_roas_ratio"] <= MAX_ROAS_RATIO]
    good = [o for o in valid if o["loss"] <= MAX_GROUPING_LOSS]
    best = good[0] if good else min(valid, key=lambda o: o["loss"])
    return best["labels"], options


# ---------------------------------------------------------------------
# 3. Apps
# ---------------------------------------------------------------------
def app_table(inp, genre_group: dict) -> pd.DataFrame:
    t = inp["table"].copy()
    t["app_group"] = t["genre"].map(genre_group).fillna("Discovery")

    # ROAS expected if the app performed like its group, per network
    grp_net = t.groupby(["app_group", "network"])[["revenue_d7", "cost"]].sum()
    grp_roas = (grp_net["revenue_d7"] / grp_net["cost"]).rename("grp_roas")
    t = t.join(grp_roas, on=["app_group", "network"])
    t["exp_revenue"] = t["cost"] * t["grp_roas"]

    names = (t.groupby(["app_id", "network"])["source_app"].first().reset_index()
             .assign(n=lambda d: d["network"] + ": " + d["source_app"])
             .groupby("app_id")["n"].agg(" | ".join))
    apps = t.groupby(["app_group", "app_id"], as_index=False).agg(
        genre=("genre", "first"), installs=("installs", "sum"), cost=("cost", "sum"),
        revenue_d7=("revenue_d7", "sum"), exp_revenue=("exp_revenue", "sum"))
    apps["network_names"] = apps["app_id"].map(names)
    apps["roas_d7"] = apps["revenue_d7"] / apps["cost"]

    # shrink the app's ROAS index toward its group (same logic as Q1)
    idx = apps["revenue_d7"] / apps["exp_revenue"]
    noise = inp["roas_k"] / apps["installs"].clip(lower=1)
    tau2 = max(((idx - 1) ** 2 - noise)[apps["installs"] >= LOW_DATA_INSTALLS].mean(), 1e-4)
    wgt = tau2 / (tau2 + noise)
    apps["roas_vs_group"] = (1 + wgt * (idx - 1)).round(3)
    apps["roas_vs_group_hi"] = (apps["roas_vs_group"] + 1.645 * np.sqrt(wgt * noise)).round(3)

    apps["flag"] = "ok"
    apps.loc[apps["installs"] < LOW_DATA_INSTALLS, "flag"] = "low_data"
    apps.loc[apps["roas_vs_group_hi"] < LOW_ROAS, "flag"] = "low_roas"
    return apps.sort_values(["app_group", "installs"], ascending=[True, False])


# ---------------------------------------------------------------------
# 4. Recommendations
# ---------------------------------------------------------------------
def recommendations(group: str, scores_point: dict, scores_draws: dict, creatives) -> list:
    rows = []
    for a in ATTRS:
        values = sorted(creatives[a].unique())
        for v in values:
            mask = (creatives[a] == v).to_numpy()
            lift = {m: scores_point[m][mask].mean() / scores_point[m].mean() - 1 for m in scores_point}
            d = scores_draws["rpm"]
            boots = d[:, mask].mean(axis=1) / d.mean(axis=1) - 1
            lo, hi = np.percentile(boots, CI)
            if abs(lift["rpm"]) < MIN_REC_LIFT or lo <= 0 <= hi:
                continue
            if len(values) == 2 and lift["rpm"] < 0:     # mirror of the other value
                continue
            rows.append({
                "app_group": group,
                "action": "prefer" if lift["rpm"] > 0 else "avoid",
                "attribute": a, "value": v,
                "rpm_lift": round(lift["rpm"], 3), "rpm_ci90": f"[{lo:+.1%}, {hi:+.1%}]",
                "ipm_lift": round(lift["ipm"], 3), "roas_lift": round(lift["roas"], 3),
                "text": (f"{'Prefer' if lift['rpm'] > 0 else 'Avoid'} {a} = {v}: "
                         f"RPM {lift['rpm']:+.0%} (IPM {lift['ipm']:+.0%}, ROAS {lift['roas']:+.0%})"),
            })
    return rows


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    inp = load_inputs()
    genres, creatives = inp["genres"], inp["creatives"]
    concepts = creatives["concept"].to_numpy()
    labels, options = choose_groups(inp)

    print("Genre ROAS:", {g: round(r, 2) for g, r in zip(genres, inp["genre_roas"])})
    print("Grouping options: RPM lost vs. one campaign per genre | smallest group | max ROAS ratio")
    for o in options:
        print(f"  k={o['k']}: loss {o['loss']:.1%} | {o['min_share']:.0%} of installs | "
              f"{o['max_roas_ratio']:.2f}")
    print(f"chosen: k={len(np.unique(labels))}")

    groups = {}
    for g in np.unique(labels):
        members = np.where(labels == g)[0]
        groups[" + ".join(genres[i] for i in members)] = members
    genre_group = {genres[i]: name for name, m in groups.items() for i in m}
    all_members = np.arange(len(genres))

    plan_rows, creative_rows, rec_rows = [], [], []
    apps = app_table(inp, genre_group)
    genre_roas = pd.Series(inp["genre_roas"], index=genres)

    for name, members in list(groups.items()) + [("Discovery", all_members)]:
        sp = {m: group_scores(inp["point"][m], members, inp["weights"]) for m in inp["point"]}
        sd = {m: np.stack([group_scores(d, members, inp["weights"]) for d in inp["draws"][m]])
              for m in inp["draws"]}
        pick = select(sp["rpm"], concepts)
        stability = np.mean([[c in select(d, concepts) for c in pick] for d in sd["rpm"]], axis=0)
        lo, hi = np.percentile(sd["rpm"][:, pick], CI, axis=0)

        for rank, (c, st, l, h) in enumerate(zip(pick, stability, lo, hi), start=1):
            creative_rows.append({
                "app_group": name, "rank": rank, "creative_id": creatives.loc[c, "creative_id"],
                **creatives.loc[c, ATTRS].to_dict(),
                "rpm_index": round(sp["rpm"][c], 3), "rpm_ci90": f"[{l:.2f}, {h:.2f}]",
                "ipm_index": round(sp["ipm"][c], 3), "roas_index": round(sp["roas"][c], 3),
                "selection_stability": round(float(st), 2),
                "rpm_weekly_change": inp["fatigue"].loc[creatives.loc[c, "concept"], "rpm_weekly_change"],
                "refresh_after_weeks": inp["fatigue"].loc[creatives.loc[c, "concept"], "weeks_to_minus_15pct_rpm"]})

        g_apps = apps[apps["app_group"] == name]
        g_genres = [genres[i] for i in members] if name != "Discovery" else []
        roas_levels = genre_roas.loc[g_genres] if g_genres else pd.Series(dtype=float)
        plan_rows.append({
            "app_group": name,
            "genres": ", ".join(g_genres) if g_genres else "unmatched + new apps",
            "n_apps": len(g_apps),
            "install_share": round(g_apps["installs"].sum() / apps["installs"].sum(), 3),
            "rpm_of_selection": round(sp["rpm"][pick].mean(), 3),
            "genre_roas_range": (f"{roas_levels.min():.2f}-{roas_levels.max():.2f}"
                                 if len(roas_levels) else ""),
            **{f"creative_{r}": creatives.loc[c, "creative_id"] for r, c in enumerate(pick, start=1)},
            "apps": "; ".join(g_apps["app_id"]),
        })
        rec_rows += recommendations(name, sp, sd, creatives)

    plan = pd.DataFrame(plan_rows)
    chosen = pd.DataFrame(creative_rows)
    recs = pd.DataFrame(rec_rows)

    plan.to_csv(PROCESSED_DIR / "campaign_plan.csv", index=False)
    chosen.to_csv(PROCESSED_DIR / "campaign_plan_creatives.csv", index=False)
    apps.to_csv(PROCESSED_DIR / "campaign_plan_apps.csv", index=False)
    recs.to_csv(PROCESSED_DIR / "campaign_recommendations.csv", index=False)
    write_report(plan, chosen, apps, recs)

    print("\n" + plan.drop(columns="apps").to_string(index=False))
    print(f"\nWritten: campaign_plan.csv / _creatives / _apps / recommendations / campaign_plan.md")


# ---------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------
def write_report(plan, chosen, apps, recs):
    lines = ["# Campaign plan: one ROAS campaign per app group", "",
             f"RPM index = predicted D7 revenue per impression, averaged over a {RUN_WEEKS}-week run "
             "(launch performance x fatigue), vs. the group's average creative "
             "(1.20 = +20%). Stability = share of bootstrap re-fits that pick the creative again. "
             "Refresh after = weeks until fatigue cuts the creative's RPM by 15% (by concept).", ""]
    for _, p in plan.iterrows():
        g = p["app_group"]
        lines += [f"## {g}", "",
                  f"- Genres: {p['genres']}",
                  f"- Apps: {p['n_apps']} ({p['install_share']:.0%} of installs)"
                  + (f", genre ROAS range {p['genre_roas_range']}" if p["genre_roas_range"] else ""),
                  f"- Selected creatives deliver RPM index {p['rpm_of_selection']:.2f} on average", "",
                  "| # | creative | intro | concept | length | end card | RPM index [90%] | IPM | ROAS | stability | refresh after |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, c in chosen[chosen["app_group"] == g].iterrows():
            lines.append(f"| {c['rank']} | {c['creative_id']} | {c['intro']} | {c['concept']} | "
                         f"{c['length']} | {c['end_card']} | {c['rpm_index']:.2f} {c['rpm_ci90']} | "
                         f"{c['ipm_index']:.2f} | {c['roas_index']:.2f} | {c['selection_stability']:.0%} | "
                         f"~{c['refresh_after_weeks']:.0f} wk |")
        r = recs[recs["app_group"] == g] if len(recs) else recs
        if len(r):
            lines += ["", "Recommendations:"] + [f"- {t}" for t in r["text"]]
        flagged = apps[(apps["app_group"] == g) & (apps["flag"] == "low_roas")]
        if len(flagged):
            lines += ["", f"Apps with ROAS confidently >=20% below the group ({len(flagged)}), "
                          "consider leaving them off the whitelist:"]
            lines += [f"- {a} (ROAS vs group {v:.2f})"
                      for a, v in zip(flagged["app_id"].head(10), flagged["roas_vs_group"].head(10))]
        lines += ["", f"Full app list: campaign_plan_apps.csv (app_group = {g})", ""]
    with open(PROCESSED_DIR / "campaign_plan.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
