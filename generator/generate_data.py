"""
Synthetic data generator for the Creative Performance Agent project.

Writes three "raw" CSVs, shaped like what a UA analyst would export:
    data/raw/mmp_performance.csv   network x source app x creative x week, with video
                                   engagement and D7 ad impressions
    data/raw/app_metadata.csv      Sensor Tower-style app attributes
    data/raw/creatives.csv         creative taxonomy + readable descriptions

and hidden files used only for evaluation:
    ground_truth/app_name_mapping.csv
    ground_truth/creative_random_effects.csv   execution quality of each creative

All assumptions and planted effects live in generator/config.yaml.

Run from the project root:
    python generator/generate_data.py
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "generator" / "config.yaml"
RAW_DIR = ROOT / "data" / "raw"
TRUTH_DIR = ROOT / "ground_truth"

NOISE_KEYS = ("ctr", "cvr", "arpu", "completion")   # random-effect dimensions
CREATIVE_ATTRS = ("intro", "concept", "length", "end_card")


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------
# 1. Creatives
# ---------------------------------------------------------------------
def build_creatives(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Full factorial of creative attributes, with run dates and a description."""
    attrs = cfg["creative_attributes"]
    start = pd.Timestamp(cfg["period"]["start"])
    end = pd.Timestamp(cfg["period"]["end"])
    period_days = (end - start).days + 1
    min_days = cfg["period"]["min_creative_days"]

    combos = itertools.product(*(attrs[a].keys() for a in CREATIVE_ATTRS))
    rows = []
    for i, combo in enumerate(combos, start=1):
        creative = dict(zip(CREATIVE_ATTRS, combo))
        duration = int(rng.integers(min_days, period_days + 1))
        offset = int(rng.integers(0, period_days - duration + 1))
        c_start = start + pd.Timedelta(days=offset)
        c_end = c_start + pd.Timedelta(days=duration - 1)
        description = " ".join(
            [
                attrs["intro"][creative["intro"]],
                attrs["concept"][creative["concept"]],
                attrs["length"][creative["length"]],
                "End card: " + attrs["end_card"][creative["end_card"]],
            ]
        )
        rows.append(
            {
                "creative_id": f"CR_{i:03d}",
                "type": "video + end card",
                **creative,
                "start_date": c_start.date().isoformat(),
                "end_date": c_end.date().isoformat(),
                "description": description,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 2. Source apps (true identity, before name messiness)
# ---------------------------------------------------------------------
def make_unique_name(genre_cfg: dict, names_cfg: dict, used: set, rng) -> str:
    for _ in range(5000):
        name = f"{rng.choice(genre_cfg['name_first'])} {rng.choice(genre_cfg['name_second'])}"
        if rng.random() < names_cfg["extra_prob"]:
            name += f" {rng.choice(names_cfg['extras'])}"
        if name not in used:
            used.add(name)
            return name
    raise RuntimeError("Ran out of unique names; add more name parts to config.")


def build_apps(cfg: dict, rng: np.random.Generator, used_names: set) -> pd.DataFrame:
    genres = cfg["genres"]
    genre_names = list(genres)
    weights = np.array([genres[g]["weight"] for g in genre_names], dtype=float)
    weights /= weights.sum()
    networks = list(cfg["networks"])
    app_cfg = cfg["apps"]

    sizes = ["large"] * app_cfg["n_large"] + ["small"] * app_cfg["n_small"]
    rows = []
    for i, size in enumerate(sizes, start=1):
        genre = str(rng.choice(genre_names, p=weights))
        g_cfg = genres[genre]

        if rng.random() < app_cfg["network_coverage"][f"{size}_both"]:
            app_networks = networks
        else:
            app_networks = [str(rng.choice(networks))]

        rows.append(
            {
                "app_key": f"APP_{i:04d}",
                "true_name": make_unique_name(g_cfg, cfg["names"], used_names, rng),
                "size": size,
                "genre": genre,
                "category": str(rng.choice(g_cfg["categories"])),
                "networks": app_networks,
                # app-level random effects: apps differ beyond their genre
                **{f"re_{m}": rng.normal(0, cfg["noise"]["app_sd"][m]) for m in NOISE_KEYS},
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 3. Name messiness: Sensor Tower titles vs. network spellings
# ---------------------------------------------------------------------
def _typo(s: str, rng) -> str:
    idx = [i for i in range(len(s) - 1) if s[i].isalpha() and s[i + 1].isalpha()]
    if not idx:
        return s
    i = int(rng.choice(idx))
    return s[:i] + s[i + 1] + s[i] + s[i + 2:]


def _substitute(s: str, rng) -> str:
    idx = [i for i in range(len(s)) if s[i].isalpha()]
    i = int(rng.choice(idx))
    letter = str(rng.choice(list("abcdefghijklmnopqrstuvwxyz")))
    letter = letter.upper() if s[i].isupper() else letter
    return s[:i] + letter + s[i + 1:]


def network_variant(name: str, rng) -> str:
    ops = [
        lambda s: s.lower(),
        lambda s: s.replace(" ", ""),
        lambda s: s + "™",
        lambda s: _typo(s, rng),        # swapped letters
        lambda s: _substitute(s, rng),  # one wrong letter
        lambda s: s.upper(),
    ]
    return ops[int(rng.integers(len(ops)))](name)


def build_names(apps: pd.DataFrame, cfg: dict, rng, used_names: set):
    names_cfg = cfg["names"]
    genres = cfg["genres"]

    # Sensor Tower shows the full store title (sometimes with a subtitle)
    st_names, net_names = [], {n: [] for n in cfg["networks"]}
    for _, app in apps.iterrows():
        st = app["true_name"]
        if rng.random() < names_cfg["store_subtitle_prob"]:
            st += str(rng.choice(genres[app["genre"]]["store_subtitles"]))
        st_names.append(st)
        for net in cfg["networks"]:
            if net not in app["networks"]:
                net_names[net].append(None)
            elif rng.random() < names_cfg["network_variant_prob"][net]:
                net_names[net].append(network_variant(app["true_name"], rng))
            else:
                net_names[net].append(app["true_name"])

    apps = apps.copy()
    apps["st_name"] = st_names
    for net, col in net_names.items():
        apps[f"{net}_name"] = col

    # Some apps are missing from Sensor Tower entirely
    missing = rng.random(len(apps)) < names_cfg["missing_from_sensor_tower"]
    apps.loc[missing, "st_name"] = None

    # Sensor Tower metadata table
    st_rows = apps.loc[~missing, ["st_name", "category", "genre"]].rename(
        columns={"st_name": "app_name"}
    )

    # Decoys: look-alike apps that exist only in Sensor Tower, often in another genre
    decoys = []
    genre_names = list(genres)
    for app in apps.sample(names_cfg["decoy_apps"], random_state=int(rng.integers(1e9))).itertuples():
        for _ in range(20):
            cand = f"{app.true_name} {rng.choice(['2', 'Classic', 'Pro', 'Online', 'Lite'])}"
            if cand not in used_names:
                used_names.add(cand)
                break
        else:
            continue
        genre = app.genre if rng.random() < 0.5 else str(rng.choice(genre_names))
        decoys.append(
            {"app_name": cand, "genre": genre,
             "category": str(rng.choice(genres[genre]["categories"]))}
        )
    st_table = pd.concat([st_rows, pd.DataFrame(decoys)], ignore_index=True)
    st_table = st_table.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    return apps, st_table[["app_name", "category", "genre"]]


# ---------------------------------------------------------------------
# 4. The funnel and monetization model
# ---------------------------------------------------------------------
PARTS = ("hook", "completion", "ctr_video", "ctr_endcard", "cvr_video", "cvr_endcard",
         "rewarded", "interstitial")
SHORTCUTS = {"ctr": ("ctr_video", "ctr_endcard"), "cvr": ("cvr_video", "cvr_endcard"),
             "ad_impressions": ("rewarded", "interstitial")}
# which funnel parts each random-effect key (app / creative / cell noise) moves
NOISE_PARTS = {"ctr": SHORTCUTS["ctr"], "cvr": SHORTCUTS["cvr"],
               "arpu": SHORTCUTS["ad_impressions"], "completion": ("completion",)}


def rule_matches(when: dict, ctx: dict) -> bool:
    for key, allowed in when.items():
        allowed = allowed if isinstance(allowed, list) else [allowed]
        if str(ctx[key]) not in [str(a) for a in allowed]:
            return False
    return True


def planted_log_multipliers(ctx: dict, effects: list) -> dict:
    """Sum of log-multipliers of all planted rules that apply, per funnel part."""
    out = {p: 0.0 for p in PARTS}
    for effect in effects:
        for rule in effect["rules"]:
            if rule_matches(rule["when"], ctx):
                for key, mult in rule["multiply"].items():
                    for part in SHORTCUTS.get(key, (key,)):
                        out[part] += np.log(mult)
    return out


def raw_rates(cfg: dict, ctx: dict, log_extra: dict | None = None) -> dict:
    """Uncapped rates: baseline x genre baseline x planted effects x extra multipliers."""
    f, mon = cfg["funnel"], cfg["monetization"]
    g = cfg["genres"][ctx["genre"]]["baseline"]
    L = ctx["length"]
    base = {
        "hook": f["hook"], "completion": f["completion"][L],
        "ctr_video": f["ctr_video"] * g["ctr"], "ctr_endcard": f["ctr_endcard"] * g["ctr"],
        "cvr_video": f["cvr_video"] * g["cvr"], "cvr_endcard": f["cvr_endcard"][L] * g["cvr"],
        "rewarded": mon["rewarded_per_install"] * g["arpu"],
        "interstitial": mon["interstitial_per_install"] * g["arpu"],
    }
    logs = planted_log_multipliers(ctx, cfg["planted_effects"])
    extra = log_extra or {}
    return {p: base[p] * np.exp(logs[p] + extra.get(p, 0.0)) for p in PARTS}


def finalize(cfg: dict, r: dict) -> dict:
    """Apply physical caps and derive IPM and D7 revenue per install (works on arrays too)."""
    mon = cfg["monetization"]
    r = dict(r)
    r["hook"] = np.minimum(r["hook"], 0.98)
    r["completion"] = np.minimum(r["completion"], 0.98 * r["hook"])
    for part, cap in (("ctr_video", 0.3), ("ctr_endcard", 0.6), ("cvr_video", 0.95), ("cvr_endcard", 0.95)):
        r[part] = np.minimum(r[part], cap)
    # a viewer who clicks during the video leaves the ad, so only completers who
    # did NOT click can click the end card
    endcard_viewers = np.maximum(r["completion"] - r["ctr_video"], 0)
    r["ipm"] = 1000 * (r["ctr_video"] * r["cvr_video"]
                       + endcard_viewers * r["ctr_endcard"] * r["cvr_endcard"])
    r["revenue_per_install"] = (r["rewarded"] * mon["ecpm_rewarded"]
                                + r["interstitial"] * mon["ecpm_interstitial"]) / 1000
    return r


def expected_rates(cfg: dict, ctx: dict, log_extra: dict | None = None) -> dict:
    """Expected funnel + monetization for one context, without sampling noise.
    Also used by the evaluation to compute the TRUE performance of each creative."""
    return finalize(cfg, raw_rates(cfg, ctx, log_extra))


def noise_to_parts(noise: dict) -> dict:
    """{'ctr': 0.1, ...} random effects -> per funnel part log-multipliers."""
    out = {}
    for key, value in noise.items():
        for part in NOISE_PARTS[key]:
            out[part] = out.get(part, 0.0) + value
    return out


def weeks_of(cfg: dict) -> list:
    start, end = pd.Timestamp(cfg["period"]["start"]), pd.Timestamp(cfg["period"]["end"])
    return list(pd.date_range(start, end, freq="7D"))


def creative_weeks(cr, weeks) -> list:
    """(week_start, active_days, age_in_weeks) for each week the creative ran."""
    c_start, c_end = pd.Timestamp(cr.start_date), pd.Timestamp(cr.end_date)
    out = []
    for w in weeks:
        first, last = max(w, c_start), min(w + pd.Timedelta(days=6), c_end)
        days = (last - first).days + 1
        if days > 0:
            midpoint = first + (last - first) / 2
            out.append((w, days, max((midpoint - c_start).days / 7, 0.0)))
    return out


def simulate_cells(targets, r, cpi, ecpm_mult, cfg, rng) -> dict:
    """Vectorized: simulate several cells (network x week) of one app x creative."""
    mon = cfg["monetization"]
    n = np.maximum(1, np.round(targets / (r["ipm"] / 1000))).astype(int)
    hook, comp = r["hook"], r["completion"]
    p50 = hook * (comp / hook) ** (1 / 3)          # geometric drop-off between 25% and 100%
    p75 = hook * (comp / hook) ** (2 / 3)
    q25 = rng.binomial(n, hook)
    q50 = rng.binomial(q25, p50 / hook)
    q75 = rng.binomial(q50, p75 / p50)
    completions = rng.binomial(q75, comp / p75)
    clicks_video = rng.binomial(n, r["ctr_video"])
    clicks_endcard = rng.binomial(np.maximum(completions - clicks_video, 0), r["ctr_endcard"])
    installs = rng.binomial(clicks_video, r["cvr_video"]) + rng.binomial(clicks_endcard, r["cvr_endcard"])

    # engagement: a shared heavy-tailed factor drives both ad types (engaged users watch more of both)
    k = 1 / mon["engagement_cv"] ** 2
    engaged = np.where(installs > 0, rng.gamma(np.maximum(installs, 1) * k, 1 / k), 0.0)
    rewarded = rng.poisson(engaged * r["rewarded"])
    interstitial = rng.poisson(engaged * r["interstitial"])
    revenue = ((rewarded * mon["ecpm_rewarded"] + interstitial * mon["ecpm_interstitial"]) / 1000
               * ecpm_mult * np.exp(rng.normal(0, mon["ecpm_noise_sd"], len(n))))
    cost = installs * cpi * np.exp(rng.normal(0, cfg["noise"]["cpi_sd"], len(n)))
    return {
        "impressions": n, "video_q25": q25, "video_q50": q50, "video_q75": q75,
        "video_completions": completions, "clicks_video": clicks_video,
        "clicks_endcard": clicks_endcard, "clicks": clicks_video + clicks_endcard,
        "installs": installs, "cost": np.round(cost, 2), "revenue_d7": np.round(revenue, 2),
        "rewarded_ad_impressions_d7": rewarded, "interstitial_ad_impressions_d7": interstitial,
    }


def build_performance(apps, creatives, cfg, rng):
    app_cfg, noise = cfg["apps"], cfg["noise"]
    weeks = weeks_of(cfg)
    season = {pd.Timestamp(k): v for k, v in cfg.get("seasonality", {}).items()}
    fat = cfg["fatigue"]
    creative_re = {cid: {m: rng.normal(0, noise["creative_sd"][m]) for m in NOISE_KEYS}
                   for cid in creatives["creative_id"]}
    lo, hi = app_cfg["large_observed_range"]
    rows = []

    for app in apps.itertuples():
        nets = list(app.networks)
        net_split = rng.dirichlet([app_cfg["cell_split_alpha"]] * len(nets))
        app_re = {m: getattr(app, f"re_{m}") for m in NOISE_KEYS}

        for cr in creatives.itertuples():
            if app.size == "large":
                target = rng.uniform(*app_cfg["large_target_installs"])
            else:
                if rng.random() > app_cfg["small_creative_coverage"]:
                    continue
                s = app_cfg["small_installs"]
                target = min(rng.lognormal(np.log(s["median"]), s["sigma"]), s["cap"])

            cw = creative_weeks(cr, weeks)
            decay = fat["by_concept"].get(cr.concept, fat["default_weekly_decay"])
            base_extra = noise_to_parts({m: app_re[m] + creative_re[cr.creative_id][m] for m in NOISE_KEYS})

            # one row per (network, week)
            cells, shares, raws = [], [], []
            for net, nshare in zip(nets, net_split * rng.lognormal(0, 0.2, len(nets))):
                ctx = {"intro": cr.intro, "concept": cr.concept, "length": cr.length,
                       "end_card": cr.end_card, "genre": app.genre, "category": app.category, "network": net}
                raw_net = raw_rates(cfg, ctx, base_extra)
                for (w, days, age) in cw:
                    cells.append((net, w))
                    shares.append(nshare * days * rng.lognormal(0, 0.15))
                    sea = season.get(w, {})
                    raws.append({p: raw_net[p] * (np.exp(-decay * age) * sea.get("ctr", 1.0)
                                                  if p.startswith("ctr") else 1.0) for p in PARTS})
            shares = np.array(shares) / np.sum(shares)
            ecpm_mult = np.array([season.get(w, {}).get("ecpm", 1.0) for _, w in cells])
            cpi = np.array([cfg["networks"][net]["cpi_bid"] for net, _ in cells])

            for _ in range(50):          # retry until the segment total lands in its range
                cell_noise = {m: rng.normal(0, noise["cell_sd"][m], len(cells)) for m in NOISE_KEYS}
                extra = noise_to_parts(cell_noise)
                r = finalize(cfg, {p: np.array([x[p] for x in raws]) * np.exp(extra.get(p, 0.0))
                                   for p in PARTS})
                sim = simulate_cells(target * shares, r, cpi, ecpm_mult, cfg, rng)
                total = sim["installs"].sum()
                if (app.size == "large" and lo <= total <= hi) or (app.size == "small" and total < lo):
                    break
            else:
                raise RuntimeError(f"Could not hit install range for {app.app_key} x {cr.creative_id}")

            for i, (net, w) in enumerate(cells):
                rows.append({"network": net, "source_app": getattr(app, f"{net}_name"),
                             "creative_id": cr.creative_id, "week_start": w.date().isoformat(),
                             **{k: v[i] for k, v in sim.items()}})

    df = pd.DataFrame(rows)
    df = df.sort_values(["network", "source_app", "creative_id", "week_start"]).reset_index(drop=True)
    creative_re_df = pd.DataFrame.from_dict(creative_re, orient="index").rename_axis("creative_id")
    return df, creative_re_df.add_prefix("re_").reset_index()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TRUTH_DIR.mkdir(parents=True, exist_ok=True)

    creatives = build_creatives(cfg, rng)
    used_names: set = set()
    apps = build_apps(cfg, rng, used_names)
    apps, st_table = build_names(apps, cfg, rng, used_names)
    performance, creative_re = build_performance(apps, creatives, cfg, rng)

    performance.to_csv(RAW_DIR / "mmp_performance.csv", index=False)
    st_table.to_csv(RAW_DIR / "app_metadata.csv", index=False)
    creatives.to_csv(RAW_DIR / "creatives.csv", index=False)

    truth_cols = ["app_key", "true_name", "size", "genre", "category", "st_name"] + \
                 [f"{n}_name" for n in cfg["networks"]] + [f"re_{m}" for m in NOISE_KEYS]
    apps[truth_cols].to_csv(TRUTH_DIR / "app_name_mapping.csv", index=False)
    creative_re.to_csv(TRUTH_DIR / "creative_random_effects.csv", index=False)

    print(f"creatives:       {len(creatives):>7,} rows")
    print(f"app_metadata:    {len(st_table):>7,} rows")
    print(f"mmp_performance: {len(performance):>7,} rows, "
          f"{performance['installs'].sum():,} installs, "
          f"${performance['cost'].sum():,.0f} spend")
    print(f"Written to {RAW_DIR} and {TRUTH_DIR}")


if __name__ == "__main__":
    main()
