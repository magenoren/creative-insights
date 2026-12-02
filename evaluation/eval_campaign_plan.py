"""
Score the campaign plan against the hidden truth.

1. Creatives: for each group, the TRUE average RPM index of the 4 chosen
   creatives vs. the 4 a perfect-information planner would choose (same
   selection rules, true RPM) and vs. an average creative.
2. Grouping: true RPM given up by sharing creatives across genres, compared
   with one perfect campaign per genre.
3. App flags: are the apps flagged as low-ROAS truly worse than their group?
   An app's true ROAS level = genre baseline x planted genre effects x the
   app's own hidden quality (its random effect).

Run from the project root (after python -m src.campaign_plan):
    python -m evaluation.eval_campaign_plan
"""

import numpy as np
import pandas as pd

from evaluation.eval_attribute_model import true_indices
from evaluation.eval_ranking import app_truth
from generator.generate_data import load_config
from src.campaign_plan import RUN_WEEKS, group_scores, select
from src.paths import PROCESSED_DIR, TRUTH_DIR


def main():
    plan = pd.read_csv(PROCESSED_DIR / "campaign_plan.csv")
    table = pd.read_csv(PROCESSED_DIR / "analysis_table.csv")

    grid, idx = true_indices()
    genres = sorted(grid["genre"].unique())
    cids = sorted(grid["creative_id"].unique())
    true_rpm = (grid.assign(v=idx["rpm"]).pivot(index="genre", columns="creative_id", values="v")
                .loc[genres, cids].to_numpy())
    # the plan ranks by RPM averaged over a RUN_WEEKS run, so the truth must too (true decay rates)
    cfg = load_config()
    concept_of = grid.drop_duplicates("creative_id").set_index("creative_id").loc[cids, "concept"]
    decay = concept_of.map(lambda c: cfg["fatigue"]["by_concept"].get(c, cfg["fatigue"]["default_weekly_decay"]))
    true_rpm = true_rpm * np.array([np.mean(np.exp(-d * np.arange(RUN_WEEKS))) for d in decay])
    concepts = (grid.drop_duplicates("creative_id").set_index("creative_id")
                .loc[cids, "concept"].to_numpy())
    weights = (table[table["is_matched"]].groupby("genre")["impressions"].sum()
               .loc[genres].to_numpy(float))

    # 1 + 2. creatives and grouping
    print("Creatives: true RPM index of the 4 chosen vs. perfect-information choice")
    tot_got = tot_group_best = tot_genre_best = 0.0
    for _, p in plan.iterrows():
        members = (np.arange(len(genres)) if p["app_group"] == "Discovery"
                   else np.array([genres.index(g) for g in p["genres"].split(", ")]))
        scores = group_scores(true_rpm, members, weights)
        chosen = [cids.index(p[f"creative_{r}"]) for r in range(1, 5)]
        best = select(scores, concepts)
        got, ideal = scores[chosen].mean(), scores[best].mean()
        print(f"  {p['app_group']:<42} chosen {got:.3f} | perfect {ideal:.3f} | "
              f"regret {1 - got / ideal:.1%} | vs. average creative {got - 1:+.1%}")
        if p["app_group"] != "Discovery":
            for i in members:
                tot_got += weights[i] * true_rpm[i, chosen].mean()
                tot_group_best += weights[i] * true_rpm[i, best].mean()
                tot_genre_best += weights[i] * true_rpm[i, select(true_rpm[i], concepts)].mean()
    print(f"\nOverall (impression-weighted): creative choice regret {1 - tot_got / tot_group_best:.1%}, "
          f"grouping cost {1 - tot_group_best / tot_genre_best:.1%} "
          f"(vs. one perfect campaign per genre)")

    # 3. app flags
    truth = pd.read_csv(TRUTH_DIR / "app_name_mapping.csv")
    apps = pd.read_csv(PROCESSED_DIR / "campaign_plan_apps.csv")
    at = app_truth()
    apps = apps.join(at, on="app_id")
    # true app ARPU level (creative and network effects average out within an app)
    re_by_name = pd.concat([truth[[f"{n}_name", "re_arpu"]].rename(columns={f"{n}_name": "source_app"})
                            .assign(network=n) for n in cfg["networks"]]).dropna()
    app_re = (table[["app_id", "network", "source_app"]].drop_duplicates()
              .merge(re_by_name, on=["network", "source_app"]).groupby("app_id")["re_arpu"].mean())
    apps["re_arpu"] = apps["app_id"].map(app_re)

    # average true D7 revenue per install of the genre (over all creatives) x app quality
    from evaluation.truth import creative_truth_table
    creatives = pd.read_csv(PROCESSED_DIR.parent / "raw" / "creatives.csv")
    genre_rpi = creative_truth_table(sorted(apps["true_genre"].dropna().unique()), creatives) \
        .groupby("genre")["true_rpi"].mean()
    apps["true_arpu"] = apps["true_genre"].map(genre_rpi) * np.exp(apps["re_arpu"])
    grp_avg = apps.groupby("app_group").apply(
        lambda d: np.average(d["true_arpu"], weights=d["installs"]), include_groups=False)
    apps["true_vs_group"] = apps["true_arpu"] / apps["app_group"].map(grp_avg)

    flagged = apps[apps["flag"] == "low_roas"]
    truly_low = apps[(apps["true_vs_group"] < 0.8) & (apps["installs"] >= 500)]
    print(f"\nApp flags: {len(flagged)} flagged low_roas; "
          f"{(flagged['true_vs_group'] < 0.9).mean():.0%} of them are truly >10% below their group "
          f"(median true level {flagged['true_vs_group'].median():.2f})")
    print(f"Apps truly >=20% below their group (with >=500 installs): {len(truly_low)}, "
          f"flagged: {(truly_low['flag'] == 'low_roas').mean():.0%}")


if __name__ == "__main__":
    main()
