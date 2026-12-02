"""
Score the name matching against the hidden ground truth.

Every (network, source_app) decision falls into one of four outcomes:
    correct_match      matched to the right Sensor Tower app
    wrong_match        matched to the WRONG app (the dangerous error)
    missed             the right app exists in Sensor Tower but we did not match it
    correct_rejection  app is absent from Sensor Tower and we did not match it

Run from the project root (after python -m src.build_dataset):
    python -m evaluation.eval_matching
"""

import pandas as pd

from src.paths import PROCESSED_DIR, TRUTH_DIR


def load_truth() -> pd.DataFrame:
    truth = pd.read_csv(TRUTH_DIR / "app_name_mapping.csv")
    nets = [c.removesuffix("_name") for c in truth.columns
            if c.endswith("_name") and c not in ("true_name", "st_name")]
    return pd.concat(
        [truth[[f"{n}_name", "st_name"]].dropna(subset=[f"{n}_name"])
         .rename(columns={f"{n}_name": "source_app", "st_name": "true_st_name"})
         .assign(network=n)
         for n in nets],
        ignore_index=True,
    )


def outcome(row) -> str:
    in_st = pd.notna(row["true_st_name"])
    matched = pd.notna(row["st_app_name"])
    if matched:
        return "correct_match" if row["st_app_name"] == row["true_st_name"] else "wrong_match"
    return "missed" if in_st else "correct_rejection"


def main():
    report = pd.read_csv(PROCESSED_DIR / "name_match_report.csv")
    df = report.merge(load_truth(), on=["network", "source_app"], how="left")
    df["outcome"] = df.apply(outcome, axis=1)

    print("Outcomes by matching method (count of names):")
    print(pd.crosstab(df["method"], df["outcome"], margins=True), "\n")

    counts = df["outcome"].value_counts()
    tp, fp, fn = (counts.get(k, 0) for k in ("correct_match", "wrong_match", "missed"))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    inst = df.groupby("outcome")["installs"].sum() / df["installs"].sum()
    print(f"precision: {precision:.3%}   recall: {recall:.3%}")
    print("share of installs by outcome:")
    print(inst.map("{:.2%}".format), "\n")

    cols = ["network", "source_app", "method", "st_app_name", "best_candidate",
            "similarity", "runner_up_similarity", "true_st_name", "installs"]
    for kind in ("wrong_match", "missed"):
        bad = df[df["outcome"] == kind].sort_values("installs", ascending=False)
        if len(bad):
            print(f"{kind} ({len(bad)}), largest first:")
            print(bad[cols].head(15).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
