"""
Do creative TESTS and ROAS CAMPAIGNS tell the same story?

The creative model pools both kinds of traffic, weighted by volume (ROAS campaigns are ~98% of
impressions). That is fine only if the two agree. Two checks:

1. Agreement check: element effects estimated separately from test cells and from ROAS-campaign
   cells, compared on the SAME traffic mix (the contexts where tests ran), each with a 90%
   interval (bootstrap over campaigns). Flag: the two estimates differ by >= 5 points and their
   intervals do not overlap.
2. Explicit model: the pooled model plus one extra term per attribute value, "x test traffic".
   It gives each element's effect in ROAS traffic and how much it DIFFERS in test traffic, with a
   90% interval. Flag: difference >= 5 points and its interval excludes 0.

On real data, a flagged element means test results for it should not be taken at face value
(e.g. because CPM-bought test traffic is a different audience). In the simulated data there is
no such difference, so every flag here is a false alarm - a check of how often the method cries wolf.

Output: outputs_v3/test_vs_roas.csv (one row per element), printed summary.
Run (UA_VERSION=v3, after python -m src_v2.creative_model):   python -m src_v2.test_vs_roas
"""

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src_v2.creative_model import (CI, DIMS, KEYS, SUMS, TARGETS, Design, collapse, common_wearout,
                                   element_effects, fit, model_data)
from src_v2.load import ATTRS
from src_v2.paths import OUT

N_BOOT = 15
FLAG = 0.05
SEED = 5
M = ["ctr", "cvr", "ipm", "rpi", "rpm"]


class DesignT(Design):
    """The model's design + one 'attribute value x test traffic' column per attribute value."""

    def __init__(self, creatives):
        super().__init__(creatives)
        self.test_cols = [("test", a, v) for a in ATTRS for v in self.levels[a]]
        base = len(self.cols)
        self.cols = self.cols + self.test_cols
        self.index.update({c: base + i for i, c in enumerate(self.test_cols)})
        self.scale = np.concatenate([self.scale, np.ones(len(self.test_cols))])

    def matrix(self, df):
        X = Design.matrix(self, df).tolil()          # full width; the test columns are still empty
        is_t = df["is_test"].to_numpy(bool)
        for (_, a, v) in self.test_cols:
            rows = np.nonzero((self.cr.loc[df["creative"], a].to_numpy() == v) & is_t)[0]
            X[rows, self.index[("test", a, v)]] = 1.0
        return X.tocsr()


def collapse_t(rows, w=None):
    keys = [k for k in KEYS if k != "campaign"] + ["is_test"]
    vals = rows[SUMS] if w is None else rows[SUMS].mul(w, axis=0)
    return vals.groupby([rows[k] for k in keys], observed=True).sum().reset_index()


def test_diff(models, design) -> dict:
    """Per attribute value: how much its effect differs in test traffic (centered over the attribute)."""
    out = {}
    for t in ("ctr", "ipm", "rpi"):
        c = models[t].coef_ * design.scale
        for a in ATTRS:
            idx = [design.index[("test", a, v)] for v in design.levels[a]]
            d = c[idx] - c[idx].mean()
            for v, x in zip(design.levels[a], d):
                out[(a, v, t)] = x
    for a in ATTRS:
        for v in design.levels[a]:
            out[(a, v, "cvr")] = out[(a, v, "ipm")] - out[(a, v, "ctr")]
            out[(a, v, "rpm")] = out[(a, v, "ipm")] + out[(a, v, "rpi")]
    return {k: np.exp(x) - 1 for k, x in out.items()}


def main():
    t0 = time.time()
    common, creatives = common_wearout()
    by, _ = model_data(step=2, weekly_decay=-common)
    by["is_test"] = by["campaign"].astype(str).str.contains("_cpi_")
    design, designT = Design(creatives), DesignT(creatives)
    test_ctx = (by[by["is_test"]].groupby(DIMS, observed=True)["impressions"].sum().reset_index())
    test_ctx = test_ctx[test_ctx["impressions"] > 0]
    camps = by["campaign"].unique()
    pos = pd.Series(np.arange(len(camps)), index=camps)[by["campaign"]].to_numpy()
    rng = np.random.default_rng(SEED)

    def separate(rows):
        res = {}
        for src, sub in (("test", rows[rows["is_test"]]), ("roas", rows[~rows["is_test"]])):
            a = collapse(sub)
            a = a[a["impressions"] > 0].reset_index(drop=True)
            res[src] = element_effects({t: fit(a, design.matrix(a), t) for t in TARGETS}, design, test_ctx)
        return res

    def interaction(rows):
        a = collapse_t(rows)
        a = a[a["impressions"] > 0].reset_index(drop=True)
        X = designT.matrix(a)
        return test_diff({t: fit(a, X, t) for t in TARGETS}, designT)

    point_sep, point_int = separate(by), interaction(by)
    print(f"point estimates ({time.time() - t0:.0f}s)")
    boot_sep, boot_int = [], []
    for b in range(N_BOOT):
        cnt = np.bincount(rng.integers(0, len(camps), len(camps)), minlength=len(camps))[pos]
        rows = by.loc[cnt > 0].copy()
        rows[SUMS] = rows[SUMS].mul(cnt[cnt > 0], axis=0)
        boot_sep.append(separate(rows))
        boot_int.append(interaction(rows))
        if (b + 1) % 5 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT} ({time.time() - t0:.0f}s)")

    rows = []
    key = ["attribute", "value"]
    all_t = point_sep["test"][point_sep["test"]["dimension"] == "all"].set_index(key)
    all_r = point_sep["roas"][point_sep["roas"]["dimension"] == "all"].set_index(key)
    for (a, v) in all_t.index:
        row = {"attribute": a, "value": v}
        for m in ("ipm", "rpi", "rpm"):
            for src, pt, bs in (("test", all_t, [x["test"] for x in boot_sep]), ("roas", all_r, [x["roas"] for x in boot_sep])):
                B = np.array([x[(x["dimension"] == "all") & (x["attribute"] == a) & (x["value"] == v)][f"{m}_lift"].iloc[0]
                              for x in bs])
                lo, hi = np.percentile(B, CI)
                row[f"{m}_{src}"], row[f"{m}_{src}_lo"], row[f"{m}_{src}_hi"] = pt.loc[(a, v), f"{m}_lift"], lo, hi
            row[f"{m}_agree"] = not (abs(row[f"{m}_test"] - row[f"{m}_roas"]) >= FLAG and
                                     (row[f"{m}_test_lo"] > row[f"{m}_roas_hi"] or row[f"{m}_roas_lo"] > row[f"{m}_test_hi"]))
            B = np.array([bi[(a, v, m)] for bi in boot_int])
            lo, hi = np.percentile(B, CI)
            d = point_int[(a, v, m)]
            row[f"{m}_test_diff"], row[f"{m}_diff_lo"], row[f"{m}_diff_hi"] = d, lo, hi
            row[f"{m}_diff_flag"] = abs(d) >= FLAG and (lo > 0 or hi < 0)
        rows.append(row)
    df = pd.DataFrame(rows).round(4)
    for m in ("ipm", "rpi", "rpm"):
        df[f"{m}_flag_both"] = (~df[f"{m}_agree"]) & df[f"{m}_diff_flag"]   # act only when both methods agree
    df.to_csv(OUT / "test_vs_roas.csv", index=False)

    n = len(df) * 3
    disagree = sum((~df[f"{m}_agree"]).sum() for m in ("ipm", "rpi", "rpm"))
    flagged = sum(df[f"{m}_diff_flag"].sum() for m in ("ipm", "rpi", "rpm"))
    print(f"\n1. Agreement check: {disagree} of {n} element x metric pairs disagree (tests vs. ROAS campaigns, "
          f"on the traffic mix where tests ran)")
    print(f"2. Explicit model: {flagged} of {n} element x metric differences are >= 5 points with an interval excluding 0")
    both = sum(df[f"{m}_flag_both"].sum() for m in ("ipm", "rpi", "rpm"))
    print(f"   Flagged by BOTH methods: {both} of {n}")
    show = df[[c for c in df.columns if c in key or c.startswith("rpm_")]]
    print("\nRPM by element (test-only vs ROAS-only estimate; explicit test difference):")
    print(show[key + ["rpm_test", "rpm_roas", "rpm_agree", "rpm_test_diff", "rpm_diff_lo", "rpm_diff_hi", "rpm_diff_flag"]]
          .to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
