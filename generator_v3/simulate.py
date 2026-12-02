"""
Generator v3: the same market as v2, but the UA team plays a RATIONAL playbook built from
what it learned the year before (the v2 analysis), never from the hidden truth:
  - Weekly cheap T3/T2 creative SCREEN: leader of the T2/T3 campaigns + 3 new creatives.
    Pass = RPM >= control, IPM >= 0.9 x control, CVR >= 0.85 x control (no click-bait).
    Up to 2 passers go into the T2/T3 ROAS campaigns.
  - Every 2 weeks a T1 VALIDATION test in the US: up to 2 recent screen passers vs. the T1
    leader (about $500 per creative on Android, $1,000 on iOS). Promoted into T1 campaigns
    only if RPM >= 1.05 x the T1 leader.
  - Separate leaders for T1 and T2/T3 campaigns; new variants are built from the T1 leader.
  - What gets produced is weighted by last year's element findings (playbook.beliefs).
Everything else (market, networks, targets, budgets, pruning) works as in v2.

Original v2 description:
Generator v2: simulate one year of UA for one game, the way a studio runs it.

Each week:
  1. Relaunched campaigns start; last week's test winner is added to every ROAS
     campaign (removing the lowest-spend creative if a campaign is full).
  2. A creative test runs: the current leader + 3 new creatives, bought on CPM
     with an even split, $100 per creative, mostly in cheap geos.
     Winner rule (the UA manager's): IPM >= 1.1 x the leader's.
  3. Every ROAS campaign buys traffic. The network predicts each creative's
     revenue per impression (it only partly sees user value), allocates spend
     between creatives, and bids per country so that its PREDICTED ROAS meets
     the target, within the campaign budget. True performance then decides
     what the campaign really earns.
  4. The UA manager adjusts targets (2 weeks +-10% off target -> 5-point step)
     and prunes creatives that the network starves.

Outputs
  data_v2/ua_performance.parquet   week x platform x country x network x campaign x creative x source app
  data_v2/ua_performance_sample.csv  a small sample for Excel
  data_v2/creatives.csv, countries.csv, ua_changelog.csv, source_apps.csv
  ground_truth_v2/                 hidden: creative and app effects, test truth

Run from the project root:
    python generator_v2/simulate.py
"""

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "generator_v3" / "config.yaml", encoding="utf-8"))
OUT = ROOT / "data_v3"
TRUTH = ROOT / "ground_truth_v3"
PB = CFG["playbook"]
ATTRS = ["intro", "concept", "length", "end_card"]
# invented brand words, so no generated app name is a real game title
NAME_A = ["Vexo", "Lumio", "Quirka", "Brixo", "Zentu", "Fablo", "Morvi", "Tazzo", "Kivra", "Pexil",
          "Drabo", "Snivo", "Yulo", "Gremo", "Haxxi", "Ploni", "Wizzo", "Orvak", "Jumpi", "Talvo"]
NAME_B = {"Match-3": ["Jewel Rows", "Sweet Swap", "Gem Lanes", "Candy Rows", "Tile Burst"],
          "Merge": ["Merge Manor", "Merge Isles", "Merge Bakery", "Merge Grove", "Merge Harbor"],
          "RPG": ["Rune Lords", "Blade Saga", "Hero Vale", "Dragon Oath", "Iron Legends"],
          "Tycoon": ["Burger Boss", "Mine Mogul", "Hotel Empire", "Taxi Tycoon", "Farm Inc"],
          "Sandbox": ["Block Lands", "Pixel Town", "Craft Isle", "Build Bay", "Cube Life"],
          "Shooter": ["Sniper Ops", "Zombie Strike", "Squad Fire", "Bullet Rush", "Gun Valley"],
          "Casino": ["Slots Palace", "Lucky Reels", "Bingo Night", "Poker Club", "Jackpot Bay"],
          "Hypercasual": ["Stack Dash", "Rope Twist", "Color Sort", "Ball Hop", "Paper Fold"]}


# =====================================================================
# Static world: weeks, countries, calendar, networks, source apps
# =====================================================================
class World:
    def __init__(self):
        self.rng = np.random.default_rng(CFG["seed"])
        self.weeks = list(pd.date_range(CFG["start_week"], periods=CFG["n_weeks"], freq="7D"))
        self.countries = pd.DataFrame(CFG["countries"]).T
        self.countries.index.name = "country"
        self.cidx = {c: i for i, c in enumerate(self.countries.index)}
        self.networks = CFG["networks"]
        self._calendar()
        self._source_apps()
        self.cache = {}
        self._apps_cache = {}
        self.net_scale = {}

    def _calendar(self):
        W, K = len(self.weeks), len(self.countries)
        self.cal = {m: np.ones((W, K)) for m in ("cpm", "value", "ctr")}
        widx = {w.strftime("%Y-%m-%d"): i for i, w in enumerate(self.weeks)}
        for ev in CFG["calendar"]:
            ks = range(K) if ev["countries"] == "all" else [self.cidx[c] for c in ev["countries"]]
            for wk in ev["weeks"]:
                for m in ("cpm", "value", "ctr"):
                    if m in ev:
                        self.cal[m][widx[wk], list(ks)] *= ev[m]
        upd = widx[CFG["game_update"]["week"]]
        self.update = np.where(np.arange(W) >= upd, CFG["game_update"]["value"], 1.0)

    def _source_apps(self):
        sa, rng = CFG["source_apps"], self.rng
        n = sa["pool_size"]
        genres = list(sa["genres"])
        g = rng.choice(genres, n, p=np.array(list(sa["genres"].values())) / sum(sa["genres"].values()))
        names, used = [], set()
        for gi in g:
            for _ in range(100):
                nm = f"{rng.choice(NAME_A)} {rng.choice(NAME_B[gi])}"
                if rng.random() < 0.35:
                    nm += f" {rng.choice(['2', 'Go', 'Plus', 'Story', 'World', 'Saga', 'Deluxe', 'Pro'])}"
                if nm not in used:
                    used.add(nm)
                    break
            names.append(nm)
        regions = sorted(self.countries["region"].unique())
        plat = rng.choice(["both", "android", "ios"], n, p=[0.70, 0.25, 0.05])
        apps = pd.DataFrame({
            "source_app": names, "genre": g,
            "category": [rng.choice(sa["categories"][x]) for x in g],
            "platforms": plat, "home_region": rng.choice(regions, n),
            "base_volume": rng.lognormal(0, 1.3, n),
            "re_ctr": rng.normal(0, CFG["noise"]["app_sd"]["ctr"], n),
            "re_value": rng.normal(0, CFG["noise"]["app_sd"]["value"], n)})
        # where each app has inventory: its home region almost always, elsewhere sometimes
        home = apps["home_region"].to_numpy()[:, None] == self.countries["region"].to_numpy()[None, :]
        present = np.where(home, rng.random(home.shape) < 0.9, rng.random(home.shape) < 0.3)
        self.app_vol = present * apps["base_volume"].to_numpy()[:, None] * rng.lognormal(0, 0.5, home.shape)
        self.apps = apps
        # network membership, network-specific volume, named apps (the rest is reported as "other")
        self.net_apps = {}
        for net, p in sa["membership"].items():
            member = rng.random(n) < p
            factor = np.where(member, rng.lognormal(0, 0.5, n), 0.0)
            top = np.argsort(-(factor * apps["base_volume"].to_numpy()))[:sa["named_per_network"]]
            self.net_apps[net] = {"member": member, "factor": factor, "named": np.sort(top)}

    # -----------------------------------------------------------------
    def apps_for(self, net, platform, k):
        """Named apps + an 'other' bucket for network/platform/country: indices, weights, genres, REs."""
        key = (net, platform, k)
        if key not in self._apps_cache:
            self._apps_cache[key] = self._apps_for(net, platform, k)
        return self._apps_cache[key]

    def _apps_for(self, net, platform, k):
        info = self.net_apps[net]
        ok_plat = self.apps["platforms"].isin(["both", platform]).to_numpy()
        w_all = self.app_vol[:, k] * info["factor"] * ok_plat
        named = info["named"][w_all[info["named"]] > 0]
        tail_mask = w_all > 0
        tail_mask[info["named"]] = False
        tail_w = w_all[tail_mask]
        genres = list(self.apps["genre"].to_numpy()[named])
        weights = list(w_all[named])
        re_ctr = list(self.apps["re_ctr"].to_numpy()[named])
        re_val = list(self.apps["re_value"].to_numpy()[named])
        idx = list(named)
        if tail_w.sum() > 0:                       # the long tail as one bucket
            tg = self.apps["genre"].to_numpy()[tail_mask]
            mix = pd.Series(tail_w, index=tg).groupby(level=0).sum()
            genres.append(("mix", tuple((mix / mix.sum()).items())))
            weights.append(tail_w.sum()); re_ctr.append(0.0); re_val.append(0.0); idx.append(-1)
        w = np.array(weights)
        return np.array(idx), w / w.sum() if w.sum() else w, genres, np.array(re_ctr), np.array(re_val)

    def market_cpm(self, k):
        """Competitive market price: other advertisers bid CPMs up until an average creative
        earns about market_roas at the median clearing price (Android baseline)."""
        c, f, t = self.countries.iloc[k], CFG["funnel"], CFG["tier"][self.countries.iloc[k]["tier"]]
        rpm = 1000 * f["ctr"] * t["ctr"] * f["cvr"] * t["cvr"] * c["value"]
        return rpm / CFG["market_roas"]

    def apps_from(self, net, platform, k, apps):
        """A whitelist served app by app (incl. long-tail apps that are normally reported as 'other').
        Returns indices, weights, genres, app effects, and the whitelist's share of the network's inventory."""
        info = self.net_apps[net]
        ok_plat = self.apps["platforms"].isin(["both", platform]).to_numpy()
        w_all = self.app_vol[:, k] * info["factor"] * ok_plat
        idx = np.array(sorted(apps), dtype=int)
        w = w_all[idx]
        keep = w > 0
        if not keep.any() or w_all.sum() == 0:
            return idx[:0], w[:0], [], w[:0], w[:0], 0.0
        idx, w = idx[keep], w[keep]
        return (idx, w / w.sum(), list(self.apps["genre"].to_numpy()[idx]), self.apps["re_ctr"].to_numpy()[idx],
                self.apps["re_value"].to_numpy()[idx], float(w.sum() / w_all.sum()))

    def capacity(self, net, platform, k):
        c = self.countries.iloc[k]
        share = c["ios_share"] if platform == "ios" else 1 - c["ios_share"]
        return (CFG["capacity_scale"] * self.net_scale.get(net, 1.0) * c["volume"]
                * self.networks[net]["capacity"][platform] * share)


# =====================================================================
# Creatives and the planted truth
# =====================================================================
class Creatives:
    def __init__(self, rng):
        self.rng, self.rows = rng, []
        self.values = {a: list(CFG["taxonomy"][a]) for a in ATTRS}

    def _exists(self, attrs):
        return any(all(r[a] == attrs[a] for a in ATTRS) for r in self.rows)

    def _pick(self, a, exclude=None):
        w = PB["beliefs"][a]
        vals = [v for v in self.values[a] if v != exclude]
        p = np.array([w[v] for v in vals], float)
        return str(self.rng.choice(vals, p=p / p.sum()))

    def make(self, week, attrs: dict, origin: str, brief: str | None = None) -> int:
        """A creative produced to a brief: given attributes, its own hidden execution quality."""
        sd = CFG["noise"]["creative_sd"]
        i = len(self.rows)
        self.rows.append({"creative": f"PR_{i + 1:04d}", **{a: attrs[a] for a in ATTRS}, "launch_week": week,
                          "parent_creative": None, "origin": origin, "brief": brief,
                          "re_ctr": self.rng.normal(0, sd["ctr"]), "re_cvr": self.rng.normal(0, sd["cvr"]),
                          "re_value": self.rng.normal(0, sd["value"]), "cum_impressions": 0.0})
        return i

    def new(self, week, leader=None):
        """New creative: a variant of the T1 leader (one attribute changed, toward what last
        year's findings favour) or a fresh combination drawn from the same beliefs."""
        rng = self.rng
        variant = leader is not None and rng.random() < CFG["tests"]["variant_share"]
        for _ in range(200):
            if variant:
                attrs = {a: self.rows[leader][a] for a in ATTRS}
                a = rng.choice(ATTRS)
                attrs[a] = self._pick(a, exclude=attrs[a])
            else:
                attrs = {a: self._pick(a) for a in ATTRS}
            if not self._exists(attrs):
                break
        sd = CFG["noise"]["creative_sd"]
        i = len(self.rows)
        self.rows.append({"creative": f"PR_{i + 1:04d}", **attrs, "launch_week": week,
                          "parent_creative": self.rows[leader]["creative"] if variant else None,
                          "origin": "variant" if variant else ("initial" if leader is None else "new"),
                          "re_ctr": rng.normal(0, sd["ctr"]), "re_cvr": rng.normal(0, sd["cvr"]),
                          "re_value": rng.normal(0, sd["value"]), "cum_impressions": 0.0})
        return i


def filter_apps(app_idx, aw, genres, rc, rv, whitelist=None, blocked=None):
    """Keep only whitelisted apps (drops the long-tail bucket) and drop blocked ones.
    Returns the filtered arrays and the share of the original inventory that remains."""
    keep = np.ones(len(app_idx), bool)
    if whitelist is not None:
        keep &= np.isin(app_idx, list(whitelist))
    if blocked:
        keep &= ~np.isin(app_idx, list(blocked))
    frac = float(aw[keep].sum() / aw.sum()) if aw.sum() else 0.0
    if not keep.any():
        return app_idx[:0], aw[:0], [], rc[:0], rv[:0], 0.0
    aw = aw[keep] / aw[keep].sum()
    return app_idx[keep], aw, [g for g, k in zip(genres, keep) if k], rc[keep], rv[keep], frac


def rule_matches(when, ctx):
    for key, allowed in when.items():
        allowed = allowed if isinstance(allowed, list) else [allowed]
        if ctx.get(key) not in allowed:
            return False
    return True


def planted(world, cr, net, platform, tier, genre):
    """(ctr, cvr, value) multipliers from the planted effects, cached."""
    key = (cr["creative"], net, platform, tier, genre if isinstance(genre, str) or genre is None else genre[1])
    if key in world.cache:
        return world.cache[key]
    if isinstance(genre, tuple):                    # 'other' bucket: genre-mix average
        parts = [planted(world, cr, net, platform, tier, g) for g, _ in genre[1]]
        sh = np.array([s for _, s in genre[1]])
        out = tuple(float(np.dot(sh, [p[j] for p in parts])) for j in range(3))
    else:
        ctx = {a: cr[a] for a in ATTRS} | {"network": net, "platform": platform, "tier": tier, "app_genre": genre}
        m = {"ctr": 1.0, "cvr": 1.0, "value": 1.0}
        for eff in CFG["planted_effects"]:
            for rule in eff["rules"]:
                if rule_matches(rule["when"], ctx):
                    for k, v in rule["multiply"].items():
                        m[k] *= v
        out = (m["ctr"], m["cvr"], m["value"])
    world.cache[key] = out
    return out


def performance(world, crs, cidx, net, platform, k, w, genres, app_re_ctr, app_re_val):
    """True CTR, CVR, D7 value per install for creatives x apps, plus the market CPM."""
    c = world.countries.iloc[k]
    tier, pf, nw, f = c["tier"], CFG["platform"][platform], world.networks[net], CFG["funnel"]
    ctr0 = f["ctr"] * CFG["tier"][tier]["ctr"] * pf["ctr"] * nw["ctr"] * world.cal["ctr"][w, k]
    cvr0 = f["cvr"] * CFG["tier"][tier]["cvr"] * pf["cvr"]
    val0 = c["value"] * pf["value"] * nw["value"][platform] * world.cal["value"][w, k] * world.update[w]
    cpm = world.market_cpm(k) * pf["cpm"] * nw["cpm"][platform] * world.cal["cpm"][w, k]
    fw = CFG["fatigue"]
    C, A = len(cidx), len(genres)
    pm = np.ones((3, C, A))
    for i, ci in enumerate(cidx):
        for j, g in enumerate(genres):
            pm[:, i, j] = planted(world, crs.rows[ci], net, platform, tier, g)
    re = {k2: np.array([crs.rows[ci][f"re_{k2}"] for ci in cidx])[:, None] for k2 in ("ctr", "cvr", "value")}
    age = np.array([w - crs.rows[ci]["launch_week"] for ci in cidx])[:, None]
    decay = np.array([fw["weekly"].get(crs.rows[ci]["concept"], fw["weekly"]["default"]) for ci in cidx])[:, None]
    cum = np.array([crs.rows[ci]["cum_impressions"] for ci in cidx])[:, None]
    fatigue = np.exp(-(decay * age + fw["per_billion_impressions"] * cum / 1e9))
    ctr = np.minimum(ctr0 * pm[0] * np.exp(re["ctr"] + app_re_ctr[None, :]) * fatigue, 0.3)
    cvr = np.minimum(cvr0 * pm[1] * np.exp(re["cvr"]) * np.ones((1, A)), 0.95)
    val = val0 * pm[2] * np.exp(re["value"] + app_re_val[None, :])
    return ctr, cvr, val, cpm


# =====================================================================
# Auction helpers
# =====================================================================
SIG = CFG["auction_sigma"]


def win_and_price(bid, m):
    """Share of impressions won and average price paid, clearing prices ~ lognormal(m, SIG)."""
    z = (np.log(np.maximum(bid, 1e-9)) - np.log(m)) / SIG
    win = norm.cdf(z)
    price = m * np.exp(SIG ** 2 / 2) * norm.cdf(z - SIG) / np.maximum(win, 1e-12)
    return win, price


def solve_bids(P, m, cap, target, budget, noise=1.0):
    """Network bidding: scale bids so PREDICTED ROAS = target, then respect the budget."""
    def outcome(alpha):
        win, price = win_and_price(alpha * P / target, m)
        imps = cap * win
        return imps, price, (imps * price).sum() / 1000, (imps * P).sum() / 1000
    lo, hi = np.log(0.05), np.log(20)
    for _ in range(40):                       # predicted ROAS falls as alpha rises
        mid = (lo + hi) / 2
        _, _, spend, rev = outcome(np.exp(mid))
        if spend > 0 and rev / spend > target:
            lo = mid
        else:
            hi = mid
    alpha = np.exp(lo) * noise
    imps, price, spend, _ = outcome(alpha)
    if spend > budget:                        # budget-bound: bid lower, buy the cheaper impressions
        lo2, hi2 = np.log(1e-4), np.log(alpha)
        for _ in range(40):
            mid = (lo2 + hi2) / 2
            if outcome(np.exp(mid))[2] > budget:
                hi2 = mid
            else:
                lo2 = mid
        imps, price, spend, _ = outcome(np.exp(lo2))
    return imps, price


# =====================================================================
# Simulation
# =====================================================================
class Simulation:
    def __init__(self):
        self.world = World()
        self.rng = self.world.rng
        self.crs = Creatives(self.rng)
        self.log, self.cols, self.test_truth = [], {}, []
        self.campaigns = []
        self.pending = {"T1": [], "T23": []}       # creatives to add next week, per campaign group
        self.queue = []                            # screen passers waiting for T1 validation
        self.n_val = 0
        for _ in range(CFG["initial_creatives"]):
            self.crs.new(0)
        self._build_campaigns()

    # ---------------- campaigns ----------------
    def _geo_countries(self, net, platform):
        setups = CFG["campaign_setups"][net][platform]
        geo = {s: list(CFG["geo_setups"][s]) for s in setups}
        if "latam" in geo and "br" not in setups:
            geo["latam"] = ["MX", "BR"]
        if "ww" in geo:
            covered = {c for s, cs in geo.items() if s != "ww" for c in cs}
            geo["ww"] = [c for c in self.world.countries.index if c not in covered]
        return geo

    def _new_campaign(self, net, platform, setup, countries, week, budget, target, creatives):
        name = f"{platform}_{setup}_{net}_roas_{self.world.weeks[week].strftime('%Y%m%d')}"
        c = {"name": name, "network": net, "platform": platform, "setup": setup,
             "countries": [self.world.cidx[x] for x in countries], "start": week, "end": None,
             "budget": budget, "target": target, "creatives": dict(creatives), "spend_hist": {},
             "roas_hist": [], "low": {}, "last_change": week, "cum": {}}
        self.campaigns.append(c)
        self.log.append({"week": week, "action": "campaign_launched", "campaign": name,
                         "network": net, "platform": platform, "detail": f"target {target}%, budget ${budget:,.0f}/week"})
        return c

    def _build_campaigns(self):
        for net in self.world.networks:
            for platform in ("android", "ios"):
                for setup, countries in self._geo_countries(net, platform).items():
                    target = CFG["targets"]["initial"][setup] + (CFG["targets"]["ios_bonus"] if platform == "ios" else 0)
                    self._new_campaign(net, platform, setup, countries, 0, 0.0, target,   # budget: see calibrate()
                                       {i: 0 for i in range(len(self.crs.rows))})

    def active(self, week):
        return [c for c in self.campaigns if c["start"] <= week and (c["end"] is None or c["end"] > week)]

    # ---------------- rows ----------------
    def _emit(self, **cols):
        for k, v in cols.items():
            self.cols.setdefault(k, []).append(np.asarray(v))

    def _sample_rows(self, w, camp_name, is_test, ttype, tvalue, net, platform, k, cidx, app_idx,
                     exp_imps, ctr, cvr, val, price):
        rng, n = self.rng, exp_imps.size
        imps = rng.poisson(exp_imps.ravel())
        keep = imps > 0
        if not keep.any():
            return pd.DataFrame(columns=["imps", "clk", "spend", "inst", "rev"])
        clicks = rng.binomial(imps, np.broadcast_to(ctr, exp_imps.shape).ravel())
        inst = rng.binomial(clicks, np.broadcast_to(cvr, exp_imps.shape).ravel())
        price_r = np.broadcast_to(np.asarray(price), exp_imps.shape).ravel() if np.ndim(price) else np.full(n, price)
        spend = imps * price_r / 1000 * rng.lognormal(0, CFG["noise"]["cost_sd"], n)
        kk = 1 / CFG["revenue_per_user_cv"] ** 2
        v = np.broadcast_to(val, exp_imps.shape).ravel()
        rev = np.where(inst > 0, rng.gamma(np.maximum(inst, 1) * kk, v / kk), 0.0)
        C, A = exp_imps.shape
        cr = np.repeat(np.asarray(cidx), A)
        ap = np.tile(np.asarray(app_idx), C)
        self._emit(week=np.full(keep.sum(), w), platform=np.full(keep.sum(), platform),
                   country=np.full(keep.sum(), k), network=np.full(keep.sum(), net),
                   campaign=np.full(keep.sum(), camp_name), is_test=np.full(keep.sum(), is_test),
                   target_type=np.full(keep.sum(), ttype), target_value=np.full(keep.sum(), tvalue),
                   creative=cr[keep], app=ap[keep], impressions=imps[keep], clicks=clicks[keep],
                   installs=inst[keep], spend=spend[keep], revenue_d7=rev[keep])
        by_cr = pd.DataFrame({"c": cr, "imps": imps, "clk": clicks, "spend": spend, "inst": inst, "rev": rev}).groupby("c").sum()
        return by_cr

    # ---------------- one ROAS campaign-week ----------------
    def run_campaign(self, c, w):
        world, crs, rng = self.world, self.crs, self.rng
        net, platform = c["network"], c["platform"]
        cidx = list(c["creatives"])
        lam = CFG["network_value_learning"]
        has_apps = world.networks[net]["source_apps"]
        cells, P_k, m_k, cap_k = [], [], [], []
        pred_noise = {ci: np.exp(rng.normal(0, CFG["prediction_noise"] /
                                            np.sqrt(1 + c["cum"].get(ci, 0) / 2e5))) for ci in cidx}
        for k in c["countries"]:
            if has_apps:
                app_idx, aw, genres, rc, rv = world.apps_for(net, platform, k)
                if aw.sum() == 0:
                    continue
                frac = 1.0
                if c.get("whitelist") is not None:
                    app_idx, aw, genres, rc, rv, frac = world.apps_from(net, platform, k, c["whitelist"])
                    if frac == 0:
                        continue
                if c.get("blocked"):
                    app_idx, aw, genres, rc, rv, f2 = filter_apps(app_idx, aw, genres, rc, rv, None, c["blocked"])
                    frac *= f2
                    if frac == 0:
                        continue
                # networks favour apps they predict to be valuable
                aw = aw * np.exp(rc + lam * rv)
                aw = aw / aw.sum()
            else:
                app_idx, aw, genres, rc, rv = np.array([-2]), np.array([1.0]), [None], np.zeros(1), np.zeros(1)
                frac = 1.0
            ctr, cvr, val, cpm = performance(world, crs, cidx, net, platform, k, w, genres, rc, rv)
            ipm = ctr * cvr * 1000
            ipm_bar = ipm @ aw
            val_bar = (ipm * val) @ aw / np.maximum(ipm_bar, 1e-12)
            gmean = np.exp(np.mean(np.log(val_bar)))
            prpm = ipm_bar * gmean ** (1 - lam) * val_bar ** lam * np.array([pred_noise[ci] for ci in cidx])
            cells.append((k, app_idx, aw, ctr, cvr, val, prpm))
            m_k.append(cpm)
            cap_k.append(world.capacity(net, platform, k) * frac)
        if not cells:
            return
        # creative shares: concentrate on predicted winners; new creatives get an exploration slice
        cap_arr = np.array(cap_k)
        prpm_c = sum(cap * cell[6] for cap, cell in zip(cap_arr, cells)) / cap_arr.sum()
        share = prpm_c ** CFG["allocation_beta"]
        share = share / share.sum()
        new = [i for i, ci in enumerate(cidx) if c["creatives"][ci] == w and w > c["start"]]
        if new:
            expl = rng.uniform(*CFG["exploration_share"], len(new))
            rest = [i for i in range(len(cidx)) if i not in new]
            share[rest] = share[rest] / share[rest].sum() * (1 - expl.sum())
            share[new] = expl
        # networks recalibrate the overall level of their predictions from observed revenue
        P = np.array([share @ cell[6] for cell in cells]) * c.get("kappa", 1.0)
        learning = w - c["start"] < CFG["targets"]["learning_weeks"]
        noise = np.exp(rng.normal(0, 0.3)) if learning else np.exp(rng.normal(0, 0.05))
        imps_k, price_k = solve_bids(P, np.array(m_k), cap_arr, c["target"] / 100, c["budget"], noise)
        pred_rev = float((imps_k * P).sum() / 1000)
        tot = pd.DataFrame(columns=["imps", "clk", "spend", "inst", "rev"])
        for (k, app_idx, aw, ctr, cvr, val, _), n_k, pr in zip(cells, imps_k, price_k):
            exp_imps = n_k * share[:, None] * aw[None, :]
            r = self._sample_rows(w, c["name"], False, "roas_d7", c["target"], net, platform, k, cidx,
                                  app_idx, exp_imps, ctr, cvr, val, pr)
            if isinstance(r, pd.DataFrame):
                tot = r if tot.empty else tot.add(r, fill_value=0)
        if tot.empty:
            return
        for ci, row in tot.iterrows():
            crs.rows[ci]["cum_impressions"] += row["imps"]
            c["cum"][ci] = c["cum"].get(ci, 0) + row["imps"]
            c["spend_hist"].setdefault(ci, {})[w] = row["spend"]
        c["roas_hist"].append((w, tot["rev"].sum(), tot["spend"].sum()))
        if pred_rev > 0 and tot["rev"].sum() > 0:
            ratio = tot["rev"].sum() / pred_rev
            c["kappa"] = float(np.clip(c.get("kappa", 1.0) * ratio ** CFG["network_recalibration"], 0.3, 3.0))
        c["last_share"] = dict(zip(tot.index, tot["spend"] / tot["spend"].sum()))

    # ---------------- one creative test ----------------
    @staticmethod
    def group(c):
        return "T1" if c["setup"] in PB["t1_setups"] else "T23"

    def leader(self, w, group):
        spend = {}
        for c in self.campaigns:
            if self.group(c) != group:
                continue
            for ci, hist in c["spend_hist"].items():
                spend[ci] = spend.get(ci, 0) + hist.get(w - 1, 0)
        return max(spend, key=spend.get) if spend else 0

    def _test(self, w, net, platform, geo, cidx, usd_per_creative, whitelist=None, tag=""):
        """CPM-bought test with an even split; returns per-creative totals and the campaign name."""
        world, crs, rng = self.world, self.crs, self.rng
        k = world.cidx[geo]
        name = f"{platform}_{geo.lower()}{tag}_{net}_cpi_{world.weeks[w].strftime('%Y%m%d')}"
        if world.networks[net]["source_apps"]:
            app_idx, aw, genres, rc, rv = world.apps_for(net, platform, k)
            if whitelist is not None:
                app_idx, aw, genres, rc, rv, _ = world.apps_from(net, platform, k, whitelist)
        else:
            app_idx, aw, genres, rc, rv = np.array([-2]), np.array([1.0]), [None], np.zeros(1), np.zeros(1)
        ctr, cvr, val, cpm = performance(world, crs, cidx, net, platform, k, w, genres, rc, rv)
        exp_cpi = cpm / (float(np.mean(ctr * cvr @ aw)) * 1000)
        guard = round(CFG["tests"]["cpi_guardrail"] * exp_cpi, 2)
        per_creative = usd_per_creative * rng.uniform(1.0, 1.08) / cpm * 1000
        exp_imps = np.full((len(cidx), 1), per_creative) * aw[None, :]
        r = self._sample_rows(w, name, True, "cpi", guard, net, platform, k, cidx, app_idx,
                              exp_imps, ctr, cvr, val, cpm)
        for ci, row in r.iterrows():
            crs.rows[ci]["cum_impressions"] += row["imps"]
        r = r.reindex(cidx).fillna(0)
        m = pd.DataFrame({"ipm": r["inst"] / r["imps"].clip(lower=1) * 1000,
                          "ctr": r["clk"] / r["imps"].clip(lower=1),
                          "cvr": r["inst"] / r["clk"].clip(lower=1),
                          "rpm": r["rev"] / r["imps"].clip(lower=1) * 1000, "installs": r["inst"]})
        return m, name

    def _fmt(self, m, ci):
        x = m.loc[ci]
        return f"{self.crs.rows[ci]['creative']} IPM {x['ipm']:.1f} CVR {x['cvr']:.0%} RPM ${x['rpm']:.2f}"

    def run_screen(self, w):
        """Weekly cheap screen in T3/T2 geos: T2/T3 leader + 3 new creatives."""
        crs, rng, t, g = self.crs, self.rng, CFG["tests"], PB["screen"]
        pairs = [(n, p) for n in t["networks"] for p in ("android", "ios")]
        net, platform = pairs[w % len(pairs)]
        geo = rng.choice(list(t["geos"]), p=np.array(list(t["geos"].values())) / sum(t["geos"].values()))
        control = self.leader(w, "T23")
        new = [crs.new(w, self.leader(w, "T1")) for _ in range(t["new_creatives"])]
        cidx = [control] + new
        m, name = self._test(w, net, platform, geo, cidx, t["spend_per_creative"])
        c = m.loc[control]
        ok = [ci for ci in new if m.loc[ci, "rpm"] >= g["rpm_vs_control"] * c["rpm"]
              and m.loc[ci, "ipm"] >= g["ipm_vs_control"] * c["ipm"] and m.loc[ci, "cvr"] >= g["cvr_vs_control"] * c["cvr"]]
        ok = sorted(ok, key=lambda ci: -m.loc[ci, "rpm"])[:g["max_pass"]]
        self.log.append({"week": w, "action": "test_run", "campaign": name, "network": net, "platform": platform,
                         "creative": ", ".join(crs.rows[ci]["creative"] for ci in cidx),
                         "detail": f"SCREEN in {geo}; control {crs.rows[control]['creative']}; " +
                                   "; ".join(self._fmt(m, ci) for ci in cidx)})
        for ci in ok:
            self.log.append({"week": w, "action": "screen_pass", "campaign": name, "network": net, "platform": platform,
                             "creative": crs.rows[ci]["creative"],
                             "detail": f"RPM {m.loc[ci, 'rpm'] / c['rpm']:.2f}x, IPM {m.loc[ci, 'ipm'] / c['ipm']:.2f}x, "
                                       f"CVR {m.loc[ci, 'cvr'] / c['cvr']:.2f}x control -> T2/T3 campaigns, queued for T1 validation"})
            self.queue.append({"ci": ci, "week": w, "score": m.loc[ci, "rpm"] / c["rpm"]})
        if not ok:
            self.log.append({"week": w, "action": "screen_no_pass", "campaign": name, "network": net, "platform": platform,
                             "detail": "no creative met RPM, IPM and CVR gates"})
        self.pending["T23"] += ok
        self.test_truth.append({"week": w, "kind": "screen", "campaign": name, "geo": geo, "network": net,
                                "platform": platform, "control": crs.rows[control]["creative"],
                                "passed": ", ".join(crs.rows[ci]["creative"] for ci in ok)})

    def run_validation(self, w):
        """Every 2 weeks: up to 2 recent screen passers vs. the T1 leader, in the US."""
        v = PB["validation"]
        self.queue = [q for q in self.queue if w - q["week"] <= v["max_age_weeks"]]
        if w % v["every_weeks"] != v["every_weeks"] - 1 or not self.queue:
            return
        cands = sorted(self.queue, key=lambda q: -q["score"])[:v["max_candidates"]]
        self.queue = [q for q in self.queue if q not in cands]
        pairs = [(n, p) for n in CFG["tests"]["networks"] for p in ("android", "ios")]
        net, platform = pairs[self.n_val % len(pairs)]
        self.n_val += 1
        control = self.leader(w, "T1")
        cidx = [control] + [q["ci"] for q in cands if q["ci"] != control]
        m, name = self._test(w, net, platform, v["geo"], cidx, v["usd_per_creative"][platform])
        c = m.loc[control]
        wins = [ci for ci in cidx[1:] if m.loc[ci, "rpm"] >= v["rpm_vs_control"] * c["rpm"]]
        self.log.append({"week": w, "action": "test_run", "campaign": name, "network": net, "platform": platform,
                         "creative": ", ".join(self.crs.rows[ci]["creative"] for ci in cidx),
                         "detail": f"T1 VALIDATION in {v['geo']}; control {self.crs.rows[control]['creative']}; " +
                                   "; ".join(self._fmt(m, ci) for ci in cidx)})
        for ci in cidx[1:]:
            won = ci in wins
            self.log.append({"week": w, "action": "validation_win" if won else "validation_fail", "campaign": name,
                             "network": net, "platform": platform, "creative": self.crs.rows[ci]["creative"],
                             "detail": f"RPM {m.loc[ci, 'rpm'] / c['rpm']:.2f}x T1 leader" +
                                       (" -> T1 campaigns" if won else " (needs 1.05x)")})
        self.pending["T1"] += wins
        self.test_truth.append({"week": w, "kind": "validation", "campaign": name, "geo": v["geo"], "network": net,
                                "platform": platform, "control": self.crs.rows[control]["creative"],
                                "passed": ", ".join(self.crs.rows[ci]["creative"] for ci in wins)})

    # ---------------- the UA manager ----------------
    def promote(self, w):
        cap = CFG["campaign_creatives"]["max_active"]
        reason = {"T1": "validated in T1 test", "T23": "passed T3/T2 screen"}
        for grp, items in self.pending.items():
            for ci in items:
                for c in self.active(w):
                    if self.group(c) != grp or ci in c["creatives"]:
                        continue
                    if len(c["creatives"]) >= cap:
                        spend2 = {x: sum(c["spend_hist"].get(x, {}).get(v, 0) for v in (w - 1, w - 2)) for x in c["creatives"]}
                        drop = min(spend2, key=spend2.get)
                        del c["creatives"][drop]
                        self.log.append({"week": w, "action": "creative_removed", "campaign": c["name"],
                                         "network": c["network"], "platform": c["platform"],
                                         "creative": self.crs.rows[drop]["creative"],
                                         "detail": "lowest spend in the last 2 weeks; replaced by a new creative"})
                    c["creatives"][ci] = w
                    self.log.append({"week": w, "action": "creative_added", "campaign": c["name"], "network": c["network"],
                                     "platform": c["platform"], "creative": self.crs.rows[ci]["creative"],
                                     "detail": reason[grp]})
        self.pending = {"T1": [], "T23": []}

    def manage(self, w):
        tcfg, pc = CFG["targets"], CFG["campaign_creatives"]
        for c in self.active(w):
            # targets: two weeks in a row more than 10% off -> 5-point step
            hist = [h for h in c["roas_hist"] if h[0] > c["last_change"]][-2:]
            if len(hist) == 2 and w - c["start"] >= tcfg["learning_weeks"]:
                roas = [r / s * 100 if s else 0 for _, r, s in hist]
                capped = all(s >= 0.95 * c["budget"] for _, _, s in hist)
                new = c["target"]
                if capped and all(x > c["target"] * (1 + tcfg["band"]) for x in roas):
                    # beating the target while spending the whole budget: scale with budget, not target
                    old_b = c["budget"]
                    c["budget"] *= CFG["budget_rule"]["step"]
                    c["last_change"] = w
                    self.log.append({"week": w, "action": "budget_changed", "campaign": c["name"],
                                     "network": c["network"], "platform": c["platform"],
                                     "detail": f"${old_b:,.0f} -> ${c['budget']:,.0f}/week (budget-capped, realized "
                                               f"D7 ROAS {roas[0]:.0f}%, {roas[1]:.0f}% vs target {c['target']}%)"})
                elif all(x > c["target"] * (1 + tcfg["band"]) for x in roas):
                    spend_now = np.mean([s for _, _, s in hist])
                    before = c.get("spend_before_cut")
                    if before is not None and spend_now < 1.10 * before:
                        # the last cut did not buy more volume: lowering further is pointless
                        if not c.get("saturated"):
                            c["saturated"] = True
                            self.log.append({"week": w, "action": "target_held", "campaign": c["name"],
                                             "network": c["network"], "platform": c["platform"],
                                             "detail": f"beating target {c['target']}% but the last cut added no volume "
                                                       f"(spend ${before:,.0f} -> ${spend_now:,.0f}/week)"})
                    else:
                        new = max(c["target"] - tcfg["step"], tcfg["floor"])
                        c["spend_before_cut"], c["saturated"] = spend_now, False
                elif all(x < c["target"] * (1 - tcfg["band"]) for x in roas):
                    new = min(c["target"] + tcfg["step"], tcfg["ceiling"])
                    c["spend_before_cut"], c["saturated"] = None, False
                if new != c["target"]:
                    self.log.append({"week": w, "action": "target_changed", "campaign": c["name"],
                                     "network": c["network"], "platform": c["platform"],
                                     "detail": f"{c['target']}% -> {new}% (realized D7 ROAS {roas[0]:.0f}%, {roas[1]:.0f}%)"})
                    c["target"], c["last_change"] = new, w
            # pruning: under 3% of spend for 3 weeks in a row (keep at least 2 creatives)
            for ci in c["creatives"]:
                sh = c.get("last_share", {}).get(ci, 0.0)
                c["low"][ci] = c["low"].get(ci, 0) + 1 if sh < pc["prune_share"] else 0
            for ci in list(c["creatives"]):
                if c["low"].get(ci, 0) >= pc["prune_weeks"] and len(c["creatives"]) > 2:
                    del c["creatives"][ci]
                    c["low"][ci] = 0
                    self.log.append({"week": w, "action": "creative_removed", "campaign": c["name"],
                                     "network": c["network"], "platform": c["platform"],
                                     "creative": self.crs.rows[ci]["creative"],
                                     "detail": f"under {pc['prune_share']:.0%} of spend for {pc['prune_weeks']} weeks"})

    def relaunch(self, w):
        for r in CFG["relaunches"]:
            if r["week"] != w:
                continue
            old = next(c for c in self.active(w) if c["network"] == r["network"] and
                       c["platform"] == r["platform"] and c["setup"] == r["setup"])
            old["end"] = w
            self.log.append({"week": w, "action": "campaign_stopped", "campaign": old["name"], "network": old["network"],
                             "platform": old["platform"], "detail": "relaunched as a new campaign"})
            countries = [self.world.countries.index[k] for k in old["countries"]]
            self._new_campaign(old["network"], old["platform"], old["setup"], countries, w, old["budget"],
                               old["target"], {ci: w for ci in old["creatives"]})

    # ---------------- calibration and main loop ----------------
    def calibrate(self):
        """Size the market and the budgets like a UA manager would at launch:
        each network keeps its agreed share of the total budget, split between its
        campaigns in proportion to what their markets can absorb at target; the market
        size is set so that total demand at targets is demand_vs_budget x the budget."""
        CFG["capacity_scale"] = 1.0
        self.world.net_scale = {}
        saved = (self.cols, self.log, [dict(r) for r in self.crs.rows])
        self.cols, self.log = {}, []
        demand = {}
        for c in self.campaigns:
            c["budget"] = 1e12
            self.run_campaign(c, 0)
            demand[c["name"]] = sum(s for _, _, s in c["roas_hist"])
        total = CFG["weekly_budget_usd"]
        self.world.net_scale = {}
        for net, nc in self.world.networks.items():
            mine = [c for c in self.campaigns if c["network"] == net]
            d_net = sum(demand[c["name"]] for c in mine)
            # this network's reach: its demand at target = demand_vs_budget x its budget share
            self.world.net_scale[net] = CFG["budget_rule"]["demand_vs_budget"] * total * nc["spend_share"] / d_net
            for c in mine:
                c["budget"] = max(total * nc["spend_share"] * demand[c["name"]] / d_net, CFG["min_budget_usd"])
        for c in self.campaigns:
            c.update(roas_hist=[], spend_hist={}, cum={}, low={}, kappa=1.0)
            c.pop("last_share", None)
        self.log = [e for e in saved[1]]
        for e in self.log:                       # launch notes with the final budgets
            if e["action"] == "campaign_launched":
                c = next(x for x in self.campaigns if x["name"] == e["campaign"])
                e["detail"] = f"target {c['target']}%, budget ${c['budget']:,.0f}/week"
        self.cols = saved[0]
        self.crs.rows = saved[2]
        self.world.cache = {}

    def run(self):
        t0 = time.time()
        self.calibrate()
        for w in range(len(self.world.weeks)):
            self.relaunch(w)
            self.promote(w)
            self.run_screen(w)
            self.run_validation(w)
            for c in self.active(w):
                self.run_campaign(c, w)
            self.manage(w)
            if (w + 1) % 13 == 0:
                print(f"  week {w + 1}/52  ({time.time() - t0:.0f}s)")


# =====================================================================
# Output
# =====================================================================
def write(sim: Simulation):
    world, crs = sim.world, sim.crs
    df = pd.DataFrame({k: np.concatenate(v) for k, v in sim.cols.items()})
    weeks = np.array([w.date().isoformat() for w in world.weeks])
    names = world.apps["source_app"].to_numpy()
    df["date_week"] = weeks[df.pop("week").to_numpy()]
    df["country"] = world.countries.index.to_numpy()[df["country"].to_numpy()]
    df["creative"] = np.array([r["creative"] for r in crs.rows])[df["creative"].to_numpy()]
    app = df.pop("app").to_numpy()
    df["source_app"] = np.where(app >= 0, names[np.maximum(app, 0)], np.where(app == -1, "other", None))
    df["spend"] = df["spend"].round(2)
    last, prev = weeks[-1], weeks[-2]
    df["revenue_d7_complete"] = ~df["date_week"].isin([last, prev])
    df.loc[df["date_week"] == last, "revenue_d7"] *= 0.55     # cohort only partly through its first 7 days
    df.loc[df["date_week"] == prev, "revenue_d7"] *= 0.97
    df["revenue_d7"] = df["revenue_d7"].round(2)
    cols = ["date_week", "platform", "country", "network", "campaign", "is_test", "target_type", "target_value",
            "creative", "source_app", "impressions", "clicks", "installs", "spend", "revenue_d7", "revenue_d7_complete"]
    df = df[cols].sort_values(["date_week", "network", "campaign", "country", "creative"]).reset_index(drop=True)
    for c in ("platform", "country", "network", "campaign", "target_type", "creative", "source_app"):
        df[c] = df[c].astype("category")

    OUT.mkdir(exist_ok=True)
    TRUTH.mkdir(exist_ok=True)
    df.to_parquet(OUT / "ua_performance.parquet", index=False)
    df.sample(20000, random_state=1).sort_index().to_csv(OUT / "ua_performance_sample.csv", index=False)

    tax = CFG["taxonomy"]
    cr = pd.DataFrame(crs.rows)
    cr["launch_week"] = weeks[cr["launch_week"].to_numpy()]
    cr["description"] = [" ".join(tax[a][r[a]] for a in ATTRS) for _, r in cr.iterrows()]
    cr[["creative"] + ATTRS + ["launch_week", "parent_creative", "origin", "description"]].to_csv(
        OUT / "creatives.csv", index=False)
    cr[["creative", "re_ctr", "re_cvr", "re_value"]].to_csv(TRUTH / "creative_effects.csv", index=False)

    world.countries[["tier", "region"]].reset_index().to_csv(OUT / "countries.csv", index=False)

    log = pd.DataFrame(sim.log)
    log.insert(0, "date_week", weeks[log.pop("week").to_numpy()])
    log.to_csv(OUT / "ua_changelog.csv", index=False)
    pd.DataFrame(sim.test_truth).assign(week=lambda d: weeks[d["week"].to_numpy()]).to_csv(
        TRUTH / "tests.csv", index=False)

    # source-app inventory: every app each network carries, with its available weekly volume
    inv = []
    for net, info in world.net_apps.items():
        for platform in ("android", "ios"):
            caps = np.array([world.capacity(net, platform, k) for k in range(len(world.countries))])
            ok = world.apps["platforms"].isin(["both", platform]).to_numpy()
            w_all = world.app_vol * info["factor"][:, None] * ok[:, None]
            share = w_all / np.maximum(w_all.sum(axis=0, keepdims=True), 1e-12)
            inv.append(pd.DataFrame({"network": net, "platform": platform, "app": np.arange(len(world.apps)),
                                     "imps": (share * caps).sum(axis=1)}))
    inv = pd.concat(inv)
    inv = inv[inv["imps"] > 0].pivot_table(index=["network", "app"], columns="platform", values="imps",
                                           fill_value=0).reset_index()
    top = {i: ", ".join(world.countries.index[np.argsort(-world.app_vol[i])[:3]]) for i in inv["app"].unique()}
    apps = world.apps
    out = pd.DataFrame({
        "network": inv["network"], "source_app": apps["source_app"].to_numpy()[inv["app"]],
        "genre": apps["genre"].to_numpy()[inv["app"]], "category": apps["category"].to_numpy()[inv["app"]],
        "platforms": apps["platforms"].to_numpy()[inv["app"]],
        "weekly_impressions_android": inv.get("android", 0).round(-3).astype(int),
        "weekly_impressions_ios": inv.get("ios", 0).round(-3).astype(int),
        "top_countries": inv["app"].map(top)})
    out = out[(out["weekly_impressions_android"] + out["weekly_impressions_ios"]) > 0]
    out.sort_values(["network", "source_app"]).to_csv(OUT / "source_apps.csv", index=False)
    apps[["source_app", "genre", "home_region", "re_ctr", "re_value"]].to_csv(TRUTH / "source_app_effects.csv", index=False)
    return df


def main():
    t0 = time.time()
    sim = Simulation()
    sim.run()
    df = write(sim)
    print(f"\n{len(df):,} rows, {df['installs'].sum():,} installs, ${df['spend'].sum():,.0f} spend, "
          f"D7 ROAS {df['revenue_d7'].sum() / df['spend'].sum():.1%}   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
