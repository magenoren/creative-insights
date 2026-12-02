"""
The TRUE performance of a creative, computed from the generator's own model
(planted effects + the creative's hidden execution quality), at launch (no
fatigue), without app or network effects - those cancel out when creatives are
compared within the same app and network. Used only by the evaluations.
"""

import pandas as pd

from generator.generate_data import NOISE_KEYS, expected_rates, load_config
from src.paths import TRUTH_DIR

ATTRS = ["intro", "concept", "length", "end_card"]


def creative_truth_table(genres: list, creatives: pd.DataFrame) -> pd.DataFrame:
    """One row per genre x creative: true IPM and true D7 revenue per install."""
    cfg = load_config()
    re = pd.read_csv(TRUTH_DIR / "creative_random_effects.csv").set_index("creative_id")
    from generator.generate_data import noise_to_parts
    rows = []
    for g in genres:
        for _, c in creatives.iterrows():
            ctx = {a: c[a] for a in ATTRS} | {"genre": g, "category": "", "network": ""}
            extra = noise_to_parts({m: re.loc[c["creative_id"], f"re_{m}"] for m in NOISE_KEYS})
            r = expected_rates(cfg, ctx, extra)
            rows.append({"genre": g, "creative_id": c["creative_id"],
                         "true_ipm": float(r["ipm"]), "true_rpi": float(r["revenue_per_install"])})
    out = pd.DataFrame(rows)
    out["true_rpm"] = out["true_ipm"] * out["true_rpi"]
    return out
