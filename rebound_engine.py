#!/usr/bin/env python3
"""
Nasdaq Pullback-Rebound & Cheap-Vol Call Screener  (Mfaza Investment, daily)

Pipeline
  1. Universe   : Nasdaq-listed common stocks, liquidity-filtered (price, $ volume).
  2. History    : daily adjusted OHLCV since 1990 (or listing) + Nasdaq Composite.
  3. Setup      : today's pullback signature per stock
                  (vol-normalised 5d move z5, RSI(2), 200d trend, market state).
  4. Analogs    : every past day since 1990 with the same signature
                  -> forward 7-session return (entry next open, exit 7th close),
                  per stock and pooled across the whole universe.
  5. Shrinkage  : empirical-Bayes blend of the stock's own analog record with the
                  pooled Nasdaq record (k0 estimated from cross-sectional dispersion).
  6. OOS check  : pooled signature edges estimated 1990-2010, tested 2011-today.
  7. Monte Carlo: iterative nested bootstrap (Bayesian bootstrap over analog events
                  x path resampling x vol uncertainty), batches until the standard
                  error of P(up) converges. Reports P(up), E[r], VaR/CVaR, touch odds.
  8. Calls      : valuation screen (fwd P/E, PEG, FCF yield, EV/EBITDA) on beaten-down
                  liquid names; ATM IV vs earnings-adjusted forecast vol (GARCH/RV
                  blend); contract chosen and its P&L simulated to expiry and to day 7.

Usage
  python rebound_engine.py --out reports            # live (needs Yahoo Finance hosts)
  python rebound_engine.py --synthetic --out test   # offline self-test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- config
CFG = dict(
    start="1990-01-01",
    horizon=7,                 # trading sessions
    min_price=5.0,
    min_dollar_vol=20e6,       # 60d median $ volume
    max_universe=1200,         # most liquid names kept
    z_bins=[-np.inf, -3.0, -2.25, -1.5, -0.75, np.inf],
    rsi_bins=[-1, 5, 10, 25, 101],
    mkt_bins=[-np.inf, -1.0, 1.0, np.inf],
    min_own_events=8,
    oos_split="2011-01-01",
    mc_batch=20000,
    mc_max_batches=100,
    mc_min_batches=8,
    mc_tol=0.0025,             # SE target for P(up)
    vol_uncert=0.15,           # lognormal sd on volatility scale
    call_dte=(25, 63),         # calendar days
    call_target_dte=45,
    call_delta=(0.35, 0.60),
    call_max_spread=0.12,
    call_min_oi=100,
    val_shortlist=60,
    seed=7,
)
LISTING_URL = ("https://raw.githubusercontent.com/datasets/nasdaq-listings/"
               "main/data/nasdaq-listed-symbols.csv")
MKT = "^IXIC"


# ============================================================================ data layer
class YahooData:
    """Live data via yfinance. Needs query1/query2.finance.yahoo.com + fc.yahoo.com."""

    def __init__(self, cache_dir: str):
        import yfinance as yf
        self.yf = yf
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    # -- universe
    def listing(self) -> pd.DataFrame:
        return pd.read_csv(LISTING_URL)

    # -- prices
    def _dl(self, tickers, start, end=None):
        out = {}
        for i in range(0, len(tickers), 80):
            chunk = tickers[i:i + 80]
            for attempt in range(3):
                try:
                    df = self.yf.download(chunk, start=start, end=end, auto_adjust=True,
                                          group_by="ticker", threads=True, progress=False)
                    break
                except Exception as e:  # rate limit etc.
                    time.sleep(5 * (attempt + 1))
                    df = None
            if df is None or df.empty:
                continue
            for t in chunk:
                try:
                    d = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                    if len(d):
                        d.index = pd.to_datetime(d.index).tz_localize(None)
                        out[t] = d
                except Exception:
                    pass
        return out

    def recent(self, tickers, days=100):
        return self._dl(tickers, (date.today() - timedelta(days=days)).isoformat())

    def prices(self, tickers, start):
        """Full history with an incremental parquet cache (re-pulls a ticker if the
        adjusted series changed, i.e. a split/dividend re-based the history)."""
        path = os.path.join(self.cache_dir, "prices.parquet")
        cache = {}
        if os.path.exists(path):
            big = pd.read_parquet(path)
            for t, g in big.groupby("ticker"):
                cache[t] = g.drop(columns="ticker").set_index("date")
        need_full = [t for t in tickers if t not in cache]
        have = [t for t in tickers if t in cache]
        if have:
            last = min(cache[t].index.max() for t in have)
            upd = self._dl(have, (last - timedelta(days=10)).date().isoformat())
            for t in have:
                if t not in upd:
                    continue
                old, new = cache[t], upd[t]
                ov = old.index.intersection(new.index)
                if len(ov) and np.nanmax(np.abs(new.loc[ov, "Close"] / old.loc[ov, "Close"] - 1)) > 0.005:
                    need_full.append(t)  # re-based history
                else:
                    cache[t] = pd.concat([old[old.index < new.index.min()], new])
        if need_full:
            cache.update(self._dl(need_full, start))
        rows = [g.assign(ticker=t).reset_index().rename(columns={"index": "date", "Date": "date"})
                for t, g in cache.items()]
        if rows:
            pd.concat(rows).to_parquet(path)
        return {t: cache[t] for t in tickers if t in cache}

    # -- fundamentals / options / events
    def info(self, t):
        try:
            return self.yf.Ticker(t).info or {}
        except Exception:
            return {}

    def expiries(self, t):
        try:
            return list(self.yf.Ticker(t).options)
        except Exception:
            return []

    def calls(self, t, exp):
        try:
            return self.yf.Ticker(t).option_chain(exp).calls
        except Exception:
            return pd.DataFrame()

    def earnings(self, t):
        """(past reaction dates with session flag, next earnings date or None)"""
        try:
            ed = self.yf.Ticker(t).get_earnings_dates(limit=28)
        except Exception:
            return [], None
        if ed is None or ed.empty:
            return [], None
        idx = pd.to_datetime(ed.index)
        now = pd.Timestamp.now(tz=idx.tz)
        past = [(d.tz_localize(None).normalize(), d.hour < 12) for d in idx if d < now]
        fut = sorted(d.tz_localize(None).normalize() for d in idx if d >= now)
        return past, (fut[0] if fut else None)

    def rate(self):
        try:
            irx = self.yf.download("^IRX", period="10d", progress=False)["Close"].dropna()
            return float(np.asarray(irx).ravel()[-1]) / 100
        except Exception:
            return 0.04


class SyntheticData:
    """Offline stand-in with the same interface: GARCH-t returns, short-term
    over-reaction in some names, quarterly earnings jumps, BS-priced option chains."""

    def __init__(self, n=160, seed=1):
        self.rng = np.random.default_rng(seed)
        self.n = n
        self.dates = pd.bdate_range("1990-01-02", date.today() - timedelta(days=1))
        self._build()

    def _build(self):
        rng, T = self.rng, len(self.dates)
        self.px, self.meta, self.earn = {}, {}, {}
        mret = np.zeros(T)
        for i in range(self.n):
            t = f"Z{chr(65 + i // 26)}{chr(65 + i % 26)}"
            start = 0 if i < 60 else int(rng.integers(0, T - 900))
            omega, a, b = 2e-6, 0.08, 0.90
            mr = rng.uniform(0.0, 0.12) if i % 2 == 0 else 0.0   # over-reaction strength
            mu = rng.normal(0.0003, 0.0002)
            eps = rng.standard_t(5, T) / math.sqrt(5 / 3)
            r, h = np.zeros(T), np.full(T, omega / (1 - a - b))
            eday = set(range(start + 40, T, 63))
            for k in range(start + 1, T):
                h[k] = omega + a * r[k - 1] ** 2 + b * h[k - 1]
                rev = -mr * r[max(start, k - 5):k].sum() / 5 if k - start > 5 else 0.0
                r[k] = mu + rev + math.sqrt(h[k]) * eps[k]
                if k in eday:
                    r[k] += rng.normal(0, 0.06)
            r[:start + 1] = 0
            c = 30 * np.exp(np.cumsum(r))
            gap = 0.3 * r
            o = c * np.exp(-r + gap)
            v = rng.lognormal(np.log(2e6), 0.4, T)
            d = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.005,
                              "Low": np.minimum(o, c) * 0.995, "Close": c, "Volume": v},
                             index=self.dates).iloc[start:]
            self.px[t] = d
            mret[start:] += r[start:] / self.n
            self.earn[t] = [self.dates[k] for k in sorted(eday)]
            g = rng.uniform(-0.1, 0.4)
            self.meta[t] = dict(shortName=f"Synthetic {i}", forwardPE=rng.uniform(8, 60),
                                earningsGrowth=g, forwardEps=2.0 * (1 + g), trailingEps=2.0,
                                enterpriseToEbitda=rng.uniform(5, 40),
                                freeCashflow=rng.uniform(-0.02, 0.08) * 1e10, marketCap=1e10,
                                trailingAnnualDividendYield=0.0, sector="Synthetic")
        mc = 1000 * np.exp(np.cumsum(mret))
        self.px[MKT] = pd.DataFrame({"Open": mc, "High": mc, "Low": mc, "Close": mc,
                                     "Volume": 1e9}, index=self.dates)
        # force a handful of fresh pullbacks on the last 5 days
        for t in list(self.px)[:12]:
            d = self.px[t]
            shock = np.exp(np.cumsum(np.full(5, -0.025)))
            d.iloc[-5:, :4] = d.iloc[-5:, :4].values * shock[:, None]

    def listing(self):
        return pd.DataFrame({"Symbol": [t for t in self.px if t != MKT],
                             "Security Name": "Common Stock", "ETF": "N",
                             "Test Issue": "N", "Financial Status": "N"})

    def recent(self, tickers, days=100):
        return {t: self.px[t].iloc[-70:] for t in tickers if t in self.px}

    def prices(self, tickers, start):
        return {t: self.px[t] for t in tickers if t in self.px}

    def info(self, t):
        return dict(self.meta.get(t, {}))

    def expiries(self, t):
        today = pd.Timestamp(date.today())
        fr = [today + pd.offsets.Week(weekday=4) * k for k in (1, 2, 3, 5, 7, 9, 13)]
        return [d.date().isoformat() for d in fr]

    def calls(self, t, exp):
        s = float(self.px[t]["Close"].iloc[-1])
        lr = np.diff(np.log(self.px[t]["Close"].values[-60:]))
        rv = lr.std() * math.sqrt(252)
        T = max((pd.Timestamp(exp) - pd.Timestamp(date.today())).days, 1) / 365
        iv0 = rv * self.rng.uniform(0.75, 1.3)
        ks = np.round(s * np.linspace(0.8, 1.25, 19), 1)
        rows = []
        for k in ks:
            iv = iv0 * (1 + 0.25 * max(0, (s - k) / s))  # put-side skew
            p = bs_call(s, k, T, 0.04, 0.0, iv)
            sp = max(0.02, 0.04 * p)
            rows.append(dict(strike=k, bid=max(p - sp / 2, 0.0), ask=p + sp / 2,
                             openInterest=int(self.rng.integers(50, 5000)),
                             volume=int(self.rng.integers(0, 2000)), impliedVolatility=iv))
        return pd.DataFrame(rows)

    def earnings(self, t):
        e = self.earn.get(t, [])
        past = [(d, True) for d in e]
        last = e[-1] if e else pd.Timestamp(date.today())
        return past, last + pd.offsets.BDay(63)

    def rate(self):
        return 0.04


# ============================================================================ math helpers
def bs_call(s, k, T, r, q, sig):
    if T <= 0 or sig <= 0:
        return max(s - k, 0.0)
    d1 = (math.log(s / k) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    return s * math.exp(-q * T) * norm.cdf(d1) - k * math.exp(-r * T) * norm.cdf(d2)


def bs_call_vec(s, k, T, r, q, sig):
    s = np.asarray(s, float)
    if T <= 0:
        return np.maximum(s - k, 0.0)
    d1 = (np.log(s / k) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    return s * math.exp(-q * T) * norm.cdf(d1) - k * math.exp(-r * T) * norm.cdf(d2)


def bs_delta(s, k, T, r, q, sig):
    d1 = (math.log(s / k) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    return math.exp(-q * T) * norm.cdf(d1)


def implied_vol(price, s, k, T, r, q):
    intrinsic = max(s * math.exp(-q * T) - k * math.exp(-r * T), 0.0)
    if price <= intrinsic + 1e-6 or T <= 0:
        return np.nan
    try:
        return brentq(lambda v: bs_call(s, k, T, r, q, v) - price, 1e-3, 5.0, xtol=1e-6)
    except Exception:
        return np.nan


def rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


# ============================================================================ features
def features(d: pd.DataFrame, H: int) -> pd.DataFrame:
    c, o = d["Close"].astype(float), d["Open"].astype(float)
    lc = np.log(c)
    lr = lc.diff()
    f = pd.DataFrame(index=d.index)
    f["close"] = c
    f["lr"] = lr
    f["sig"] = np.sqrt((lr ** 2).ewm(alpha=0.06, adjust=False).mean())      # EWMA, known at t
    pre = lr.rolling(60, min_periods=40).std().shift(5)                     # pre-move vol
    f["z5"] = (lc - lc.shift(5)) / (pre * math.sqrt(5))
    f["rsi2"] = rsi(c, 2)
    f["rsi14"] = rsi(c, 14)
    sma200 = c.rolling(200, min_periods=150).mean()
    f["trend"] = (c > sma200).astype(int)
    f["dist200"] = c / sma200 - 1
    f["dd52"] = c / c.rolling(252, min_periods=60).max() - 1
    f["dvol"] = (c * d["Volume"]).rolling(60, min_periods=20).median()
    # forward path: entry next open, exit close of session t+H; daily legs for MC
    legs = [np.log(c.shift(-1) / o.shift(-1))] + [lr.shift(-j) for j in range(2, H + 1)]
    for j, leg in enumerate(legs):
        f[f"n{j}"] = leg / f["sig"]
    f["fwd"] = sum(legs)
    f["y"] = f["fwd"] / (f["sig"] * math.sqrt(H))                           # vol-normalised
    return f


def bin_cols(f: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    f["zbin"] = pd.cut(f["z5"], CFG["z_bins"], labels=False)
    f["rbin"] = pd.cut(f["rsi2"], CFG["rsi_bins"], labels=False)
    mz = m["z5"].reindex(f.index)
    f["mbin"] = pd.cut(mz, CFG["mkt_bins"], labels=False)
    f["mtrend"] = m["trend"].reindex(f.index)
    return f


def decluster(idx_pos: np.ndarray, gap: int) -> np.ndarray:
    keep, last = [], -10 ** 9
    for p in idx_pos:
        if p - last >= gap:
            keep.append(p)
            last = p
    return np.array(keep, dtype=int)


# ============================================================================ study
@dataclass
class Candidate:
    ticker: str
    name: str = ""
    close: float = 0.0
    z5: float = 0.0
    rsi2: float = 0.0
    dd52: float = 0.0
    trend: int = 0
    sig_ann: float = 0.0
    n_own: int = 0
    own_mean_y: float = 0.0
    own_hit: float = 0.0
    pool_n: int = 0
    pool_mean_y: float = 0.0
    pool_hit: float = 0.0
    pool_stable: bool = False
    k0: float = 0.0
    mu_hat_y: float = 0.0
    p_hat: float = 0.0
    uncond_y: float = 0.0
    exp_ret: float = 0.0
    earnings_in_window: bool | None = None
    mc: dict = field(default_factory=dict)


def run_study(px: dict, names: dict, log=print):
    H = CFG["horizon"]
    m = features(px[MKT], H)
    feats, pool_rows = {}, []
    for t, d in px.items():
        if t == MKT or len(d) < 260:
            continue
        f = bin_cols(features(d, H), m)
        feats[t] = f
        ok = f.dropna(subset=["zbin", "rbin", "mbin", "y"])
        cand = ok[(ok["zbin"] <= 2) | (ok["rbin"] <= 1)]
        if len(cand):
            g = cand[["zbin", "rbin", "trend", "mbin", "y"] + [f"n{j}" for j in range(H)]].copy()
            g["ticker"] = t
            g["pos"] = f.index.get_indexer(g.index)
            g["date"] = g.index
            pool_rows.append(g)
    pool = pd.concat(pool_rows, ignore_index=True)
    # decluster within ticker x signature
    keep = []
    for (t, zb, rb, tr), g in pool.groupby(["ticker", "zbin", "rbin", "trend"]):
        kp = decluster(g["pos"].values, H)
        keep.append(g[g["pos"].isin(kp)])
    pool = pd.concat(keep, ignore_index=True)
    log(f"  analog events since {CFG['start'][:4]} (declustered): {len(pool):,} across {pool.ticker.nunique()} stocks")

    sig4 = ["zbin", "rbin", "trend", "mbin"]
    ptab = pool.groupby(sig4)["y"].agg(["mean", "std", "count"])
    ptab["hit"] = pool.assign(up=pool.y > 0).groupby(sig4)["up"].mean()
    split = pd.Timestamp(CFG["oos_split"])
    early = pool[pool.date < split].groupby(sig4)["y"].mean()
    late = pool[pool.date >= split].groupby(sig4)["y"].mean()
    ptab["stable"] = (early.reindex(ptab.index) > 0) & (late.reindex(ptab.index) > 0)

    # out-of-sample check: in-sample positive bins (n>=200) evaluated after split
    ins = pool[pool.date < split].groupby(sig4)["y"].agg(["mean", "count"])
    oos = pool[pool.date >= split].groupby(sig4)["y"].agg(["mean", "count"])
    j = ins.join(oos, lsuffix="_is", rsuffix="_oos").dropna()
    j = j[(j.count_is >= 200) & (j.count_oos >= 100)]
    oos_res = {}
    if len(j) >= 3:
        pos = j[j.mean_is > 0]
        oos_res = dict(
            bins=int(len(j)),
            corr_is_oos=float(np.corrcoef(j.mean_is, j.mean_oos)[0, 1]),
            oos_mean_y_of_is_positive=float(np.average(pos.mean_oos, weights=pos.count_oos)) if len(pos) else None,
            oos_mean_y_all=float(np.average(j.mean_oos, weights=j.count_oos)),
            share_positive_bins_still_positive=float((pos.mean_oos > 0).mean()) if len(pos) else None,
        )

    # cross-sectional dispersion -> shrinkage strength k0 per 3-way signature
    own = pool.groupby(["ticker", "zbin", "rbin", "trend"])["y"].agg(["mean", "var", "count"])
    k0_tab = {}
    for key, g in own[own["count"] >= 10].groupby(level=[1, 2, 3]):
        if len(g) < 10:
            continue
        s2 = g["var"].mean()
        tau2 = max(g["mean"].var() - (g["var"] / g["count"]).mean(), 1e-4)
        k0_tab[key] = float(np.clip(s2 / tau2, 10, 400))
    k0_default = float(np.median(list(k0_tab.values()))) if k0_tab else 100.0

    # today's candidates
    cands = []
    for t, f in feats.items():
        last = f.iloc[-1]
        if np.isnan(last[["zbin", "rbin", "mbin"]].astype(float)).any():
            continue
        if not (last.zbin <= 2 or last.rbin <= 1):
            continue
        key4 = (last.zbin, last.rbin, last.trend, last.mbin)
        key3 = key4[:3]
        if key4 not in ptab.index:
            continue
        pr = ptab.loc[key4]
        ev = pool[(pool.ticker == t) & (pool.zbin == last.zbin) & (pool.rbin == last.rbin)
                  & (pool.trend == last.trend)]
        n = len(ev)
        k0 = k0_tab.get(key3, k0_default)
        ybar = ev.y.mean() if n else 0.0
        hit = (ev.y > 0).mean() if n else 0.0
        mu = (n * ybar + k0 * pr["mean"]) / (n + k0)
        p = (n * hit + k0 * pr["hit"]) / (n + k0)
        sig = float(last.sig)
        c = Candidate(ticker=t, name=names.get(t, ""), close=float(last.close), z5=float(last.z5),
                      rsi2=float(last.rsi2), dd52=float(last.dd52), trend=int(last.trend),
                      sig_ann=sig * math.sqrt(252), n_own=n, own_mean_y=float(ybar), own_hit=float(hit),
                      pool_n=int(pr["count"]), pool_mean_y=float(pr["mean"]), pool_hit=float(pr["hit"]),
                      pool_stable=bool(pr["stable"]), k0=k0, mu_hat_y=float(mu), p_hat=float(p),
                      uncond_y=float(f["y"].mean()),
                      exp_ret=float(math.exp(mu * sig * math.sqrt(H)) - 1))
        cands.append(c)
    cands.sort(key=lambda c: c.mu_hat_y, reverse=True)
    return cands, pool, feats, m, oos_res, ptab


# ============================================================================ Monte Carlo
def iterative_mc(own_paths, pool_paths, w_own, sig_now, rng, H, extra_days=0, extra_sampler=None):
    """Nested bootstrap. Outer: Bayesian-bootstrap weights over analog events
    (parameter uncertainty). Inner: path draws x lognormal vol uncertainty.
    Runs batches until SE of P(up) < tol. Returns terminal log-returns of all paths
    plus convergence diagnostics."""
    B = CFG["mc_batch"]
    all_r, all_max, batch_p, batch_m = [], [], [], []
    for b in range(CFG["mc_max_batches"]):
        n_own = rng.binomial(B, w_own) if len(own_paths) else 0
        parts = []
        if n_own:
            w = rng.dirichlet(np.ones(len(own_paths)))
            parts.append(own_paths[rng.choice(len(own_paths), n_own, p=w)])
        if B - n_own:
            boot = rng.integers(0, len(pool_paths), len(pool_paths))      # outer resample
            parts.append(pool_paths[boot[rng.integers(0, len(boot), B - n_own)]])
        z = np.vstack(parts)
        vm = np.exp(rng.normal(-0.5 * CFG["vol_uncert"] ** 2, CFG["vol_uncert"], (B, 1)))
        legs = z * sig_now * vm
        if extra_days and extra_sampler is not None:
            legs = np.hstack([legs, extra_sampler(B, rng)])
        cum = np.cumsum(legs, axis=1)
        r = cum[:, -1]
        all_r.append(r)
        all_max.append(cum[:, :H].max(axis=1))
        batch_p.append((r > 0).mean())
        batch_m.append(r.mean())
        nb = b + 1
        if nb >= CFG["mc_min_batches"]:
            se = np.std(batch_p, ddof=1) / math.sqrt(nb)
            if se < CFG["mc_tol"]:
                break
    R = np.concatenate(all_r)
    M = np.concatenate(all_max)
    diag = dict(batches=nb, paths=int(nb * B),
                p_up_se=float(np.std(batch_p, ddof=1) / math.sqrt(nb)),
                p_up_band90=[float(np.percentile(batch_p, 5)), float(np.percentile(batch_p, 95))],
                mean_band90=[float(np.percentile(batch_m, 5)), float(np.percentile(batch_m, 95))])
    return R, M, diag


def summarize_7d(R, M):
    s = np.exp(R) - 1
    q5 = np.percentile(s, 5)
    return dict(p_up=float((s > 0).mean()), mean=float(s.mean()), median=float(np.median(s)),
                p_gt_5=float((s > 0.05).mean()), p_lt_m5=float((s < -0.05).mean()),
                var5=float(q5), cvar5=float(s[s <= q5].mean()),
                p_touch_5=float((np.exp(M) - 1 > 0.05).mean()),
                p10=float(np.percentile(s, 10)), p90=float(np.percentile(s, 90)),
                hist=hist_bins(s))


def hist_bins(s, lo=None, hi=None, n=48):
    lo = float(np.percentile(s, 0.5)) if lo is None else lo
    hi = float(np.percentile(s, 99.5)) if hi is None else hi
    cnt, edges = np.histogram(np.clip(s, lo, hi), bins=n, range=(lo, hi))
    return dict(lo=lo, hi=hi, counts=[int(x) for x in cnt])


# ============================================================================ options leg
def earnings_moves(px_d: pd.DataFrame, past):
    c = px_d["Close"]
    moves, days = [], []
    for d, bmo in past:
        try:
            i = c.index.searchsorted(d)
            if i >= len(c) or i < 1:
                continue
            if c.index[i] != d:   # date not a session
                continue
            j0, j1 = (i - 1, i) if bmo else (i, i + 1)
            if j1 >= len(c):
                continue
            moves.append(math.log(c.iloc[j1] / c.iloc[j0]))
            days.append(c.index[j1])
        except Exception:
            pass
    return np.array(moves), days


def forecast_vol(lr: pd.Series, h_days: int, drop_days=()):
    lr = lr.dropna()
    lr = lr[~lr.index.isin(list(drop_days))].iloc[-1000:]
    rv60 = lr.iloc[-60:].std() * math.sqrt(252)
    rv252 = lr.iloc[-252:].std() * math.sqrt(252)
    garch = np.nan
    try:
        from arch import arch_model
        am = arch_model(lr * 100, vol="GARCH", p=1, q=1, dist="t", mean="Constant")
        res = am.fit(disp="off")
        fc = res.forecast(horizon=max(h_days, 1)).variance.values[-1]
        garch = math.sqrt(fc.mean()) / 100 * math.sqrt(252)
    except Exception:
        pass
    parts = [(0.5, garch), (0.25, rv60), (0.25, rv252)]
    w = sum(a for a, v in parts if np.isfinite(v))
    blend = sum(a * v for a, v in parts if np.isfinite(v)) / w
    roll30 = lr.rolling(21).std().dropna().iloc[-504:] * math.sqrt(252)
    return dict(garch=garch, rv60=rv60, rv252=rv252, blend=blend), roll30


def valuation_table(src, tickers, log=print):
    rows = []
    for t in tickers:
        i = src.info(t)
        if not i:
            continue
        fpe = i.get("forwardPE")
        fe, te = i.get("forwardEps"), i.get("trailingEps")
        g = (fe / te - 1) if (fe and te and fe > 0 and te > 0) else i.get("earningsGrowth")
        g = float(np.clip(g, -0.5, 1.0)) if g is not None else np.nan
        peg = fpe / (100 * g) if (fpe and fpe > 0 and g == g and g > 0.02) else np.nan
        mc = i.get("marketCap") or np.nan
        fcfy = (i.get("freeCashflow") or np.nan) / mc if mc == mc else np.nan
        rows.append(dict(ticker=t, name=i.get("shortName", ""), sector=i.get("sector", ""),
                         fpe=fpe if (fpe and fpe > 0) else np.nan, growth=g, peg=peg, fcfy=fcfy,
                         ev_ebitda=i.get("enterpriseToEbitda") if (i.get("enterpriseToEbitda") or -1) > 0 else np.nan,
                         q=i.get("trailingAnnualDividendYield") or 0.0, mcap=mc))
    v = pd.DataFrame(rows)
    if v.empty:
        return v
    pr = lambda s, asc: s.rank(pct=True, ascending=asc).fillna(0.25)
    v["val_score"] = (pr(v.peg, False) + pr(v.fpe, False) + pr(v.fcfy, True) + pr(v.ev_ebitda, False)) / 4
    v["attractive"] = (v.val_score >= 0.6) & (v.fpe > 0) & (v.fcfy > 0)
    return v.sort_values("val_score", ascending=False)


def choose_call(src, t, d: pd.DataFrame, r, q, log=print):
    s = float(d["Close"].iloc[-1])
    today = pd.Timestamp(date.today())
    exps = [e for e in src.expiries(t)
            if CFG["call_dte"][0] <= (pd.Timestamp(e) - today).days <= CFG["call_dte"][1]]
    if not exps:
        return None
    exp = min(exps, key=lambda e: abs((pd.Timestamp(e) - today).days - CFG["call_target_dte"]))
    ch = src.calls(t, exp)
    if ch is None or ch.empty:
        return None
    dte = (pd.Timestamp(exp) - today).days
    T = dte / 365
    ch = ch[(ch.bid > 0) & (ch.ask > ch.bid)].copy()
    if ch.empty:
        return None
    ch["mid"] = (ch.bid + ch.ask) / 2
    ch["spread"] = (ch.ask - ch.bid) / ch.mid
    ch["iv"] = [implied_vol(m, s, k, T, r, q) for m, k in zip(ch.mid, ch.strike)]
    ch = ch.dropna(subset=["iv"])
    if ch.empty:
        return None
    ch["delta"] = [bs_delta(s, k, T, r, q, v) for k, v in zip(ch.strike, ch.iv)]
    atm = ch.iloc[(ch.strike - s).abs().argsort()[:2]]
    atm_iv = float(np.average(atm.iv, weights=1 / (1e-6 + (atm.strike - s).abs())))
    ok = ch[(ch.delta.between(*CFG["call_delta"])) & (ch.spread <= CFG["call_max_spread"])
            & (ch.openInterest.fillna(0) >= CFG["call_min_oi"])]
    return dict(expiry=exp, dte=dte, T=T, spot=s, atm_iv=atm_iv, chain=ok)


def mc_call(own_paths, pool_paths, w_own, sig_now, lr_hist, fv_daily, earn_moves, earn_step,
            n_steps, K, iv_k, T, r, q, ask, bid_frac, rng, H):
    """Simulate to expiry: first H sessions from the analog mixture (conditional
    drift), remaining sessions = stationary bootstrap of normalised history,
    demeaned, scaled to forecast vol, drift r-q; earnings jump on its session."""
    z_hist = (lr_hist / lr_hist.std()).dropna().values
    z_hist = z_hist - z_hist.mean()
    extra = max(n_steps - H, 0)
    mu_d = (r - q) / 252

    def sampler(B, rg):
        if extra == 0:
            return np.zeros((B, 0))
        # stationary block bootstrap (mean block 5)
        idx = np.empty((B, extra), dtype=int)
        idx[:, 0] = rg.integers(0, len(z_hist), B)
        newb = rg.random((B, extra)) < 0.2
        rnd = rg.integers(0, len(z_hist), (B, extra))
        for k in range(1, extra):
            idx[:, k] = np.where(newb[:, k], rnd[:, k], (idx[:, k - 1] + 1) % len(z_hist))
        vm = np.exp(rg.normal(-0.5 * 0.2 ** 2, 0.2, (B, 1)))
        legs = z_hist[idx] * fv_daily * vm + mu_d
        if earn_step is not None and len(earn_moves) and earn_step >= H and earn_step - H < extra:
            em = earn_moves - earn_moves.mean()
            legs[:, earn_step - H] += em[rg.integers(0, len(em), B)]
        return legs

    R, M, diag = iterative_mc(own_paths, pool_paths, w_own, sig_now, rng, H,
                              extra_days=extra, extra_sampler=sampler)
    return R, diag



# ============================================================================ outputs
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return str(o)


def _p(x, d=0):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def _sp(x, d=1):
    return "n/a" if x is None else f"{100 * x:+.{d}f}%"


def _n(x, d=1):
    return "n/a" if x is None else f"{x:,.{d}f}"


def summary_text(rep, url=""):
    if rep.get("status") != "ok":
        return ("Nasdaq rebound screen: no run today. " + rep.get("message", "") +
                " Allow those hosts in Settings > Capabilities on claude.ai (web).")
    L = [f"Nasdaq rebound screen, data to {rep['as_of']} close ({rep['universe']:,} liquid names)."]
    mk = rep["market"]
    L.append(f"Nasdaq: 5-day move {mk['z5']:+.1f} sd, {'above' if mk['above_200d'] else 'below'} 200-day, "
             f"{_p(mk['dd52'], 1)} from 52-wk high.")
    p = rep.get("rebound_pick")
    if p:
        m = p["mc"]
        b = m["convergence"]["p_up_band90"]
        L.append(f"REBOUND, next 7 sessions: {p['ticker']} ${p['close']:,.2f}. P(higher) {_p(m['p_up'])} "
                 f"[{_p(b[0])}-{_p(b[1])}], expected {_sp(m['mean'])}, P(>+5%) {_p(m['p_gt_5'])}, "
                 f"5% VaR {_sp(m['var5'])}.")
        L.append(f"  Setup: 5-day move {p['z5']:.1f} sd, RSI(2) {p['rsi2']:.0f}, "
                 f"{'above' if p['trend'] else 'below'} 200-day. Own analogs since 1990: {p['n_own']} "
                 f"(up {_p(p['own_hit'])}); Nasdaq analogs {p['pool_n']:,} (up {_p(p['pool_hit'])})."
                 + (" Earnings inside the window." if p.get("earnings_in_window") else ""))
    else:
        L.append("REBOUND: no setup cleared the bar today (needs P(higher) > 50% and positive expected return).")
    c = rep.get("call_pick")
    if c:
        k = c["contract"]
        L.append(f"CHEAP-VOL CALL: {c['ticker']} {c['expiry']} {k['strike']:g}C at ${k['ask']:.2f} ask. "
                 f"IV {_p(c['atm_iv'])} vs fair {_p(c['fair_vol'])} ({c['iv_fair']:.2f}x). "
                 f"Fwd P/E {_n(c['fpe'])}, PEG {_n(c['peg'], 2)}.")
        L.append(f"  MC: P(profit at expiry) {_p(k['p_profit'])}, EV {_sp(k['ev_per_prem'], 0)} of premium; "
                 f"after 7 sessions P(gain) {_p(k['d7_p_profit'])}.")
    else:
        L.append("CALL: no attractively valued name had implied vol below forecast with a positive simulated edge.")
    L.append("Model output, not investment advice.")
    if url:
        L.append(url)
    return "\n".join(L)


PAGE_CSS = """/* VOICE work: a desk-grade daily screen, finding first
   IDEA an audit report: the verdict as the title, the simulated distribution as the exhibit
   PICTURE Monte Carlo histogram of the pick's 7-session return, zero line and VaR marked
   COLOUR white, ink #101418, one yellow slab behind the key probability, slate; night #101418
   TYPE Manrope 700 + Manrope
   LAYOUT chart and key figures side by side above 900px; stacked title, chart, figures on a phone */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#101418);--ink:light-dark(#101418,#eef1f4);--slate:light-dark(#5b6673,#9aa6b2);--rule:light-dark(#dfe3e8,#2a323b);--soft:light-dark(#f4f6f8,#171d24);--y:#ffd84a;--up:light-dark(#1d6b45,#5fd39a);--dn:light-dark(#b3261e,#ff8a80)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Manrope,system-ui,sans-serif;overflow-x:clip}
h1,h2{font-weight:700;letter-spacing:-.02em;line-height:1.08;text-wrap:balance;margin:0}
h1{font-size:clamp(30px,4.6vw,48px)}h2{font-size:clamp(22px,2.6vw,28px);margin-bottom:14px}
.band{padding:clamp(24px,4vw,56px) max(5vw,16px)}.wrap{max-width:1240px;margin:0 auto}
.alt{background:var(--soft)}.lede{color:var(--slate);margin:0 0 10px}
table{border-collapse:collapse;width:100%;font-size:15px}th,td{padding:8px 10px;border-bottom:1px solid var(--rule);text-align:right;white-space:nowrap}
th{color:var(--slate);font-weight:600;font-size:13px}td:first-child,th:first-child{text-align:left}
.scroll{overflow-x:auto}.num{font-variant-numeric:tabular-nums}
.up{color:var(--up)}.dn{color:var(--dn)}.note{color:var(--slate);font-size:14px}
@media(max-width:600px){table{font-size:13px}th,td{padding:6px 5px}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}"""

HIST_JS = """{
const D=window.__HIST;const s=document.getElementById('hs');
if(D&&s){const draw=()=>{const W=s.clientWidth,H=s.clientHeight;if(!W||!H)return;
const m={l:12,r:12,t:28,b:34};const n=D.counts.length,mx=Math.max(...D.counts);
const x=v=>m.l+(v-D.lo)/(D.hi-D.lo)*(W-m.l-m.r);const bw=(W-m.l-m.r)/n;
let h='';D.counts.forEach((c,i)=>{const v0=D.lo+i*(D.hi-D.lo)/n,v1=v0+(D.hi-D.lo)/n;const bh=c/mx*(H-m.t-m.b);
const col=v1<=0?'var(--dn)':(v0>=0?'var(--up)':'var(--slate)');
h+=`<rect x="${x(v0)+0.5}" y="${H-m.b-bh}" width="${Math.max(bw-1,1)}" height="${bh}" fill="${col}" opacity="${v1<=D.var5?0.45:0.85}"/>`});
const z=x(0);h+=`<line x1="${z}" x2="${z}" y1="${m.t-6}" y2="${H-m.b}" stroke="var(--ink)" stroke-width="1.5"/>`;
h+=`<text x="${z+6}" y="${m.t+4}" font-size="13" fill="var(--ink)">0%</text>`;
if(D.var5>D.lo){const v=x(D.var5);h+=`<line x1="${v}" x2="${v}" y1="${m.t+14}" y2="${H-m.b}" stroke="var(--dn)" stroke-dasharray="3 3"/><text x="${v-4}" y="${m.t+26}" font-size="13" text-anchor="end" fill="var(--dn)">5% VaR</text>`}
const ticks=W<520?[D.lo,0,D.hi]:[D.lo,D.lo/2,0,D.hi/2,D.hi];
ticks.forEach(t=>{h+=`<text x="${x(t)}" y="${H-10}" font-size="13" text-anchor="middle" fill="var(--slate)">${(t*100).toFixed(1)}%</text>`});
s.innerHTML=h};const ro=new ResizeObserver(draw);ro.observe(s);draw()}
}"""


def _e(x):
    import html as _h
    return _h.escape("" if x is None else str(x))


def page_html(rep, engine_note=""):
    head = ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Nasdaq rebound screen</title>'
            '<meta name="claude:search" content="A daily quantitative screen of Nasdaq stocks. It ranks stocks in a '
            'short-term pullback by how similar setups since 1990 behaved over the next seven sessions, runs an '
            'iterative Monte Carlo on the best one, and looks for a call option whose implied volatility is below '
            'forecast on an attractively valued stock. Styled as a figure-first audit report.">'
            '<link rel="preconnect" href="https://fonts.googleapis.com">'
            '<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700&display=swap" rel="stylesheet">'
            f'<style>{PAGE_CSS}</style></head><body>')
    method = (
        '<section class="band"><div class="wrap"><h2>How the screen works</h2><div class="cols">'
        '<ol class="method">'
        '<li>Universe: Nasdaq-listed common stocks above $5 with at least $20M median daily dollar volume (up to 1,200 names).</li>'
        '<li>Setup today: 5-day move in standard deviations of the stock\'s own pre-move volatility, RSI(2), position vs the 200-day average, and the Nasdaq Composite\'s own 5-day move.</li>'
        '<li>Analogs: every day since 1990 with the same setup, in that stock and across the whole universe, de-clustered so overlapping days count once. Outcome: buy the next open, sell the 7th close.</li>'
        '<li>Blend: the stock\'s own record is shrunk toward the Nasdaq-wide record (empirical Bayes), with the weight set by how much stocks genuinely differ.</li>'
        '<li>Monte Carlo: Bayesian bootstrap over the analog events (parameter uncertainty), path resampling scaled to today\'s volatility with a random vol multiplier, run in 20,000-path batches until the error on P(higher) is below 0.25 points.</li>'
        '<li>Calls: beaten-down liquid names scored on forward P/E, PEG, FCF yield and EV/EBITDA; at-the-money implied vol compared with a GARCH and realized-vol forecast plus the stock\'s typical earnings move; the chosen strike is simulated to expiry and to day 7.</li>'
        '</ol><div class="note"><p>Limits worth keeping in mind: the universe is today\'s listings, so stocks that were delisted after falling are missing and history looks kinder than it was. Entry assumes the next open with no slippage. Implied volatility history is not available, so "cheap" means below forecast realized volatility, not low versus its own past.</p>'
        f'<p>{_e(engine_note)}</p><p>Model output for research. Not investment advice; I am not a licensed adviser.</p></div></div></div></section>')
    style2 = ('<style>.cols{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:32px}'
              '.method{margin:0;padding-left:20px}.method li{margin-bottom:8px}'
              '@media(max-width:800px){.cols{grid-template-columns:minmax(0,1fr)}}</style>')

    if rep.get("status") != "ok":
        body = (f'{style2}<header class="band"><div class="wrap"><p class="lede">Last attempt {_e(rep.get("generated"))}</p>'
                '<h1>Waiting for market data before the first run</h1>'
                f'<p style="max-width:62ch">{_e(rep.get("message"))} The engine is installed and tested; the daily run '
                'starts producing picks as soon as these hosts are allowed under Settings, Capabilities on claude.ai '
                '(on a Team or Enterprise plan, an admin does this):</p>'
                '<p class="num"><b>query1.finance.yahoo.com &nbsp; query2.finance.yahoo.com &nbsp; fc.yahoo.com &nbsp; guce.yahoo.com</b></p>'
                '</div></header>')
        return head + body + method + "</body></html>"

    p, c, mk = rep.get("rebound_pick"), rep.get("call_pick"), rep["market"]
    lede = (f'Data to the {_e(rep["as_of"])} close. {rep["universe"]:,} liquid Nasdaq stocks screened; '
            f'{rep["candidates_today"]} in a pullback setup today. Nasdaq Composite: 5-day move {mk["z5"]:+.1f} sd, '
            f'{"above" if mk["above_200d"] else "below"} its 200-day average.')
    out = [head, style2,
           '<style>.hero{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:28px;margin-top:22px}'
           '.fig{position:relative;min-height:320px}.fig>svg{position:absolute;inset:0;width:100%;height:100%}'
           '.keys{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:2px;align-content:start}'
           '.k{padding:12px 14px;border-top:1px solid var(--rule)}.k b{display:block;font-size:clamp(24px,3vw,32px);letter-spacing:-.02em}'
           '.k span{color:var(--slate);font-size:13px}.k.y{background:var(--y);color:#101418;border:0}.k.y span{color:#3a3f45}'
           '@media(max-width:900px){.hero{grid-template-columns:minmax(0,1fr)}}</style>',
           f'<header class="band"><div class="wrap"><p class="lede">{lede}</p>']
    if p:
        m = p["mc"]
        b = m["convergence"]["p_up_band90"]
        out.append(f'<h1>{_e(p["ticker"])} has the strongest 7-session rebound setup: '
                   f'{_p(m["p_up"])} chance of finishing higher</h1>')
        out.append('<div class="hero"><div><p class="note" style="margin:0">Simulated 7-session return, '
                   f'{_e(p["ticker"])} ({_e(p["name"])}), {m["convergence"]["paths"]:,} paths</p>'
                   '<div class="fig"><svg id="hs" role="img" aria-label="Histogram of simulated returns"></svg></div></div>'
                   '<div class="keys">'
                   f'<div class="k y"><b>{_p(m["p_up"])}</b><span>P(higher after 7 sessions), 90% band {_p(b[0])} to {_p(b[1])}</span></div>'
                   f'<div class="k"><b>{_sp(m["mean"])}</b><span>Expected return; median {_sp(m["median"])}</span></div>'
                   f'<div class="k"><b>{_p(m["p_gt_5"])}</b><span>P(up more than 5%)</span></div>'
                   f'<div class="k"><b>{_p(m["p_touch_5"])}</b><span>P(closes 5% higher at some point)</span></div>'
                   f'<div class="k"><b class="dn">{_sp(m["var5"])}</b><span>5% value at risk</span></div>'
                   f'<div class="k"><b class="dn">{_sp(m["cvar5"])}</b><span>Average of worst 5%</span></div>'
                   f'<div class="k"><b>${p["close"]:,.2f}</b><span>Last close</span></div>'
                   f'<div class="k"><b>{_p(p["sig_ann"])}</b><span>Current volatility, annualised</span></div>'
                   '</div></div></div></header>')
        hist = dict(m["hist"], var5=m["var5"])
        conv = m["convergence"]
        out.append('<section class="band alt"><div class="wrap"><h2>Why the model ranks it first</h2><div class="cols"><div class="scroll"><table>'
                   '<tr><th>Setup today</th><th></th></tr>'
                   f'<tr><td>5-day move vs own volatility</td><td class="num">{p["z5"]:.2f} sd</td></tr>'
                   f'<tr><td>RSI(2)</td><td class="num">{p["rsi2"]:.1f}</td></tr>'
                   f'<tr><td>Versus 200-day average</td><td>{"above" if p["trend"] else "below"}</td></tr>'
                   f'<tr><td>From 52-week high</td><td class="num">{_p(p["dd52"], 1)}</td></tr>'
                   f'<tr><td>Earnings inside the 7 sessions</td><td>{"yes" if p.get("earnings_in_window") else ("no" if p.get("earnings_in_window") is False else "unknown")}</td></tr>'
                   '</table></div><div class="scroll"><table><tr><th>Same setup since 1990</th><th>Events</th><th>Higher</th><th>Avg, vol units</th></tr>'
                   f'<tr><td>{_e(p["ticker"])} alone</td><td class="num">{p["n_own"]}</td><td class="num">{_p(p["own_hit"])}</td><td class="num">{p["own_mean_y"]:+.2f}</td></tr>'
                   f'<tr><td>All Nasdaq names</td><td class="num">{p["pool_n"]:,}</td><td class="num">{_p(p["pool_hit"])}</td><td class="num">{p["pool_mean_y"]:+.2f}</td></tr>'
                   f'<tr><td>Blended (weight on own {_p(m["w_own"])})</td><td></td><td class="num">{_p(p["p_hat"])}</td><td class="num">{p["mu_hat_y"]:+.2f}</td></tr>'
                   f'<tr><td>Any day, unconditional</td><td></td><td></td><td class="num">{p["uncond_y"]:+.2f}</td></tr>'
                   f'</table><p class="note">Nasdaq-wide edge positive in both 1990-2010 and 2011-now: {"yes" if p["pool_stable"] else "no"}. '
                   f'Monte Carlo converged after {conv["batches"]} batches ({conv["paths"]:,} paths), standard error on P(higher) {_p(conv["p_up_se"], 2)}.</p>'
                   '</div></div></div></section>')
    else:
        hist = None
        out.append('<h1>No pullback setup cleared the bar today</h1><p style="max-width:62ch">A pick needs a simulated '
                   'chance above 50% of finishing higher after 7 sessions and a positive expected return. The ranked list below shows what came closest.</p></div></header>')

    rows = []
    mcmap = {r["ticker"]: r.get("mc", {}) for r in rep.get("rebound_ranked", [])}
    for r in rep.get("rebound_table", [])[:12]:
        mc = mcmap.get(r["ticker"]) or {}
        rows.append(f'<tr><td><b>{_e(r["ticker"])}</b></td><td class="num">{r["z5"]:.2f}</td><td class="num">{r["rsi2"]:.0f}</td>'
                    f'<td class="num">{r["n_own"]}</td><td class="num">{_p(r["own_hit"])}</td><td class="num">{_p(r["pool_hit"])}</td>'
                    f'<td class="num">{_p(r["p_hat"])}</td><td class="num">{_p(mc.get("p_up")) if mc else "-"}</td>'
                    f'<td class="num">{_sp(r["exp_ret"])}</td></tr>')
    out.append('<section class="band"><div class="wrap"><h2>Other pullback setups, ranked by blended edge</h2><div class="scroll"><table>'
               '<tr><th>Stock</th><th>5d move, sd</th><th>RSI(2)</th><th>Own events</th><th>Own higher</th><th>Nasdaq higher</th>'
               '<th>Blended</th><th>Simulated</th><th>Exp. 7d</th></tr>' + "".join(rows) +
               '</table></div><p class="note">Simulated column is filled for the names that went through the Monte Carlo (those without earnings in the window are preferred).</p></div></section>')

    if c:
        k = c["contract"]
        out.append('<section class="band alt"><div class="wrap">'
                   f'<h2>Cheap-vol call: {_e(c["ticker"])} {_e(c["expiry"])} {k["strike"]:g} call, implied vol {c["iv_fair"]:.2f}x forecast</h2>'
                   f'<p class="lede">{_e(c["name"])}. Spot ${c["spot"]:,.2f}, {c["dte"]} days to expiry, ask ${k["ask"]:.2f}, delta {k["delta"]:.2f}, open interest {k["oi"]:,}. '
                   f'Breakeven at expiry ${k["breakeven"]:,.2f}.</p><div class="cols"><div class="scroll"><table>'
                   '<tr><th>Volatility and value</th><th></th></tr>'
                   f'<tr><td>At-the-money implied vol</td><td class="num">{_p(c["atm_iv"], 1)}</td></tr>'
                   f'<tr><td>Forecast vol incl. earnings</td><td class="num">{_p(c["fair_vol"], 1)}</td></tr>'
                   f'<tr><td>Implied above this share of 2y realized</td><td class="num">{_p(c["iv_vs_rv_hist_pct"])}</td></tr>'
                   f'<tr><td>Earnings before expiry</td><td>{"yes" if c["earnings_in_life"] else "no"}</td></tr>'
                   f'<tr><td>Forward P/E</td><td class="num">{_n(c["fpe"])}</td></tr>'
                   f'<tr><td>PEG</td><td class="num">{_n(c["peg"], 2)}</td></tr>'
                   f'<tr><td>FCF yield</td><td class="num">{_p(c["fcfy"], 1)}</td></tr>'
                   f'<tr><td>EV/EBITDA</td><td class="num">{_n(c["ev_ebitda"])}</td></tr>'
                   '</table></div><div class="scroll"><table><tr><th>Simulated outcome</th><th></th></tr>'
                   f'<tr><td>Expected P&amp;L, % of premium</td><td class="num">{_sp(k["ev_per_prem"], 0)}</td></tr>'
                   f'<tr><td>P(profit at expiry)</td><td class="num">{_p(k["p_profit"])}</td></tr>'
                   f'<tr><td>P(doubles or better)</td><td class="num">{_p(k["p_double"])}</td></tr>'
                   f'<tr><td>P(expires worthless)</td><td class="num">{_p(k["p_zero"])}</td></tr>'
                   f'<tr><td>After 7 sessions: P(gain)</td><td class="num">{_p(k["d7_p_profit"])}</td></tr>'
                   f'<tr><td>After 7 sessions: average P&amp;L per contract</td><td class="num">${100 * k["d7_mean"]:,.0f}</td></tr>'
                   f'</table><p class="note">{k["mc_paths"]:,} paths. Day-7 marks hold the strike\'s implied vol unchanged and exit at mid less half the spread. '
                   f'{"In a pullback setup, so the first 7 sessions use its analog record." if c["in_pullback_setup"] else "Not in a pullback setup, so the path has no short-term drift."}</p></div></div></div></section>')
    else:
        out.append('<section class="band alt"><div class="wrap"><h2>No cheap-vol call today</h2><p>None of the attractively valued, beaten-down names had at-the-money implied vol below forecast with a positive simulated edge.</p></div></section>')
    cs = rep.get("call_screen", [])
    if cs:
        rr = "".join(f'<tr><td><b>{_e(r["ticker"])}</b></td><td class="num">{_n(r.get("fpe"))}</td><td class="num">{_n(r.get("peg"), 2)}</td>'
                     f'<td class="num">{_p(r.get("atm_iv"))}</td><td class="num">{_p(r.get("fair_vol"))}</td>'
                     f'<td class="num">{_n(r.get("iv_fair"), 2)}</td><td>{"yes" if r.get("earnings_in_life") else "no"}</td></tr>'
                     for r in sorted(cs, key=lambda r: r.get("iv_fair") or 9)[:12])
        out.append('<section class="band"><div class="wrap"><h2>Valuation and volatility screen</h2><div class="scroll"><table>'
                   '<tr><th>Stock</th><th>Fwd P/E</th><th>PEG</th><th>ATM IV</th><th>Forecast</th><th>IV/forecast</th><th>Earnings</th></tr>'
                   + rr + '</table></div></div></section>')
    o = rep.get("oos_check") or {}
    if o:
        out.append('<section class="band alt"><div class="wrap"><h2>Out-of-sample check</h2>'
                   f'<p style="max-width:70ch">Setups whose Nasdaq-wide average was positive in 1990-2010 averaged {_n(o.get("oos_mean_y_of_is_positive"), 2)} '
                   f'volatility units over 7 sessions in 2011-now, versus {_n(o.get("oos_mean_y_all"), 2)} for all setups; '
                   f'{_p(o.get("share_positive_bins_still_positive"))} of them stayed positive. Correlation of setup averages between the two periods: '
                   f'{_n(o.get("corr_is_oos"), 2)} across {o.get("bins")} setups.</p></div></section>')
    out.append(method)
    if hist:
        out.append(f'<script>window.__HIST={json.dumps(hist)};</script><script>{HIST_JS}</script>')
    out.append("</body></html>")
    return "".join(out)


def write_outputs(rep, out_dir, url=""):
    os.makedirs(out_dir, exist_ok=True)
    rep = clean(rep)
    note = f"Generated {rep.get('generated')} by rebound_engine.py (stored with this page)."
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(summary_text(rep, url))
    with open(os.path.join(out_dir, "index.html"), "w") as fh:
        fh.write(page_html(rep, note))


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--cache", default="data")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(CFG["seed"])
    H = CFG["horizon"]
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:6.1f}s]", *x, flush=True)

    src = SyntheticData() if a.synthetic else YahooData(a.cache)

    # 1. universe
    lst = src.listing()
    sec = lst.get("Security Name", pd.Series("", index=lst.index)).fillna("")
    good = ((lst.get("ETF", "N") == "N") & (lst.get("Test Issue", "N") == "N")
            & (lst.get("Financial Status", "N").fillna("N") == "N")
            & sec.str.contains("Common Stock|Ordinary Share|Class A|American Depositary", case=False)
            & ~sec.str.contains("Warrant|Unit|Right|Preferred|Notes|Debenture|Depositary Shares, each representing a", case=False)
            & lst.Symbol.str.fullmatch(r"[A-Z]{1,5}"))
    cn = lst["Company Name"] if "Company Name" in lst else sec
    names = dict(zip(lst.Symbol, cn.fillna("")))
    univ = lst.loc[good, "Symbol"].tolist()
    if a.limit:
        univ = univ[:a.limit]
    log(f"universe: {len(univ)} Nasdaq common stocks")
    rec = src.recent(univ)
    liq = []
    for t, d in rec.items():
        if len(d) < 20:
            continue
        p = float(d.Close.iloc[-1])
        dv = float((d.Close * d.Volume).iloc[-60:].median())
        if p >= CFG["min_price"] and dv >= CFG["min_dollar_vol"]:
            liq.append((t, dv))
    liq = [t for t, _ in sorted(liq, key=lambda x: -x[1])][:CFG["max_universe"]]
    if not liq:
        msg = ("No price data came back for any Nasdaq stock. The market-data hosts "
               "(query1.finance.yahoo.com, query2.finance.yahoo.com, fc.yahoo.com, guce.yahoo.com) are probably not allowed "
               "in this session's network settings.")
        log("DATA UNAVAILABLE: " + msg)
        rep = dict(status="data_unavailable", message=msg, as_of=None,
                   generated=datetime.now().isoformat(timespec="seconds"), synthetic=a.synthetic,
                   universe_listed=len(univ))
        write_outputs(rep, a.out)
        sys.exit(2)
    dvol_rank = {t: i for i, t in enumerate(liq)}
    log(f"liquid universe: {len(liq)} names (price>={CFG['min_price']}, 60d median $vol>={CFG['min_dollar_vol']/1e6:.0f}M)")

    # 2. history
    px = src.prices(liq + [MKT], CFG["start"])
    log(f"history loaded: {len(px)} series, {sum(len(v) for v in px.values()):,} rows")

    # 3-6. study
    cands, pool, feats, m, oos, ptab = run_study(px, names, log)
    asof = str(m.index[-1].date())
    mkt_state = dict(z5=float(m["z5"].iloc[-1]), above_200d=bool(m["trend"].iloc[-1]),
                     dd52=float(m["dd52"].iloc[-1]))
    log(f"as of {asof}: {len(cands)} stocks in a pullback signature today")
    elig = [c for c in cands if c.n_own >= CFG["min_own_events"] and c.mu_hat_y > c.uncond_y]

    # 7. MC on top rebound candidates (check earnings first)
    top = []
    for c in elig[:15]:
        past, nxt = src.earnings(c.ticker)
        if nxt is not None:
            win_end = pd.Timestamp(asof) + pd.offsets.BDay(H)
            c.earnings_in_window = bool(pd.Timestamp(asof) < nxt <= win_end)
        top.append(c)
        if len([x for x in top if not x.earnings_in_window]) >= 5:
            break
    nc = [f"n{j}" for j in range(H)]
    for c in top:
        f = feats[c.ticker].iloc[-1]
        own = pool[(pool.ticker == c.ticker) & (pool.zbin == f.zbin) & (pool.rbin == f.rbin)
                   & (pool.trend == f.trend)][nc].dropna().values
        pp = pool[(pool.zbin == f.zbin) & (pool.rbin == f.rbin) & (pool.trend == f.trend)
                  & (pool.mbin == f.mbin)][nc].dropna().values
        if len(pp) > 50000:
            pp = pp[rng.choice(len(pp), 50000, replace=False)]
        w_own = c.n_own / (c.n_own + c.k0)
        R, M, diag = iterative_mc(own, pp, w_own, float(f.sig), rng, H)
        c.mc = summarize_7d(R, M) | dict(convergence=diag, w_own=w_own)
        log(f"  MC {c.ticker}: P(up)={c.mc['p_up']:.1%} E={c.mc['mean']:+.2%} "
            f"({diag['paths']:,} paths, {diag['batches']} batches, SE {diag['p_up_se']:.2%})")
    ranked = sorted(top, key=lambda c: (not c.earnings_in_window, c.mc.get("mean", -1) / max(1e-9, -c.mc.get("cvar5", -1))),
                    reverse=True)
    qual = [c for c in ranked if c.mc and c.mc["p_up"] > 0.5 and c.mc["mean"] > 0]
    pick = qual[0] if qual else None

    # 8. cheap-vol call on attractive valuation
    beaten = [t for t in liq[:400] if t in feats and
              (feats[t]["dd52"].iloc[-1] <= -0.10 or feats[t]["z5"].iloc[-1] <= -1.0)]
    shortlist = sorted(beaten, key=lambda t: dvol_rank[t])[:CFG["val_shortlist"]]
    vt = valuation_table(src, shortlist, log)
    log(f"valuation screen: {len(vt)} beaten-down liquid names, {int(vt.attractive.sum()) if len(vt) else 0} attractive")
    r = src.rate()
    call_rows = []
    for _, v in vt[vt.attractive].head(20).iterrows() if len(vt) else []:
        t = v.ticker
        q = float(v.q or 0.0)
        ch = choose_call(src, t, px[t], r, q, log)
        if not ch or ch["chain"].empty:
            continue
        past, nxt = src.earnings(t)
        moves, edays = earnings_moves(px[t], past)
        n_steps = int(np.busday_count(pd.Timestamp(asof).date() + timedelta(days=1),
                                      pd.Timestamp(ch["expiry"]).date() + timedelta(days=1)))
        fv, roll30 = forecast_vol(feats[t]["lr"], n_steps, edays)
        e_in = nxt is not None and pd.Timestamp(asof) < nxt <= pd.Timestamp(ch["expiry"])
        e_sd = float(np.sqrt(np.mean(moves ** 2))) if (e_in and len(moves)) else 0.0
        Ty = max(n_steps, 1) / 252
        fair = math.sqrt(fv["blend"] ** 2 + e_sd ** 2 / Ty)
        cheap = ch["atm_iv"] / fair
        ivpct = float((roll30 < ch["atm_iv"]).mean()) if len(roll30) else np.nan
        call_rows.append(dict(ticker=t, name=v["name"], val_score=v.val_score, fpe=v.fpe, peg=v.peg,
                              fcfy=v.fcfy, ev_ebitda=v.ev_ebitda, atm_iv=ch["atm_iv"], fair_vol=fair,
                              iv_fair=cheap, iv_vs_rv_hist_pct=ivpct, earnings_in_life=e_in,
                              earn_sd=e_sd, _ch=ch, _fv=fv, _moves=moves, _nxt=nxt, _n=n_steps, _q=q))
    calls = pd.DataFrame(call_rows)
    call_pick = None
    if len(calls):
        calls = calls.sort_values("iv_fair")
        for _, row in calls[calls.iv_fair < 1.0].head(4).iterrows():
            t, ch = row.ticker, row["_ch"]
            f = feats[t].iloc[-1]
            in_setup = (f.zbin <= 2 or f.rbin <= 1) and not np.isnan(f.mbin)
            if in_setup:
                own = pool[(pool.ticker == t) & (pool.zbin == f.zbin) & (pool.rbin == f.rbin)
                           & (pool.trend == f.trend)][nc].dropna().values
                pp = pool[(pool.zbin == f.zbin) & (pool.rbin == f.rbin) & (pool.trend == f.trend)
                          & (pool.mbin == f.mbin)][nc].dropna().values
            else:
                own = np.empty((0, H))
                z = (feats[t][nc].dropna().values)
                pp = z[-2520:] - z[-2520:].mean(axis=0)
            if len(pp) > 50000:
                pp = pp[rng.choice(len(pp), 50000, replace=False)]
            w_own = len(own) / (len(own) + 100) if len(own) else 0.0
            earn_step = None
            if row.earnings_in_life and row["_nxt"] is not None:
                earn_step = int(np.busday_count(pd.Timestamp(asof).date() + timedelta(days=1),
                                                row["_nxt"].date() + timedelta(days=1)))
            best = None
            for _, k in ch["chain"].iterrows():
                R, diag = mc_call(own, pp, w_own, float(f.sig), feats[t]["lr"].iloc[-1000:],
                                  row["_fv"]["blend"] / math.sqrt(252), row["_moves"], earn_step,
                                  row["_n"], k.strike, k.iv, ch["T"], r, row["_q"], k.ask, 0.5, rng, H)
                ST = ch["spot"] * np.exp(R)
                disc = math.exp(-r * ch["T"])
                pnl = disc * np.maximum(ST - k.strike, 0) - k.ask
                ev = float(pnl.mean())
                if best is None or ev / k.ask > best["ev_per_prem"]:
                    best = dict(strike=float(k.strike), bid=float(k.bid), ask=float(k.ask),
                                iv=float(k.iv), delta=float(k.delta), oi=int(k.openInterest or 0),
                                ev=ev, ev_per_prem=ev / k.ask, p_profit=float((pnl > 0).mean()),
                                p_double=float((pnl > k.ask).mean()),
                                p_zero=float((ST <= k.strike).mean()),
                                pnl_p10=float(np.percentile(pnl, 10)), pnl_p90=float(np.percentile(pnl, 90)),
                                breakeven=float(k.strike + k.ask), mc_paths=diag["paths"],
                                mc_batches=diag["batches"])
            # 7-day mark-to-market of the chosen strike (sticky-strike IV)
            if best:
                R7, M7, d7 = iterative_mc(own, pp, w_own, float(f.sig), rng, H)
                S7 = ch["spot"] * np.exp(R7)
                T7 = max(ch["T"] - 10 / 365, 1e-4)   # 7 sessions ~ 10 calendar days
                v7 = bs_call_vec(S7, best["strike"], T7, r, row["_q"], best["iv"])
                exit_px = v7 * (1 - 0.5 * (best["ask"] - best["bid"]) / ((best["ask"] + best["bid"]) / 2))
                p7 = exit_px - best["ask"]
                best |= dict(d7_mean=float(p7.mean()), d7_p_profit=float((p7 > 0).mean()),
                             d7_p10=float(np.percentile(p7, 10)), d7_p90=float(np.percentile(p7, 90)))
                cand = dict(ticker=t, name=row["name"], expiry=ch["expiry"], dte=ch["dte"],
                            spot=ch["spot"], atm_iv=row.atm_iv, fair_vol=row.fair_vol,
                            iv_fair=row.iv_fair, iv_vs_rv_hist_pct=row.iv_vs_rv_hist_pct,
                            earnings_in_life=bool(row.earnings_in_life), val_score=row.val_score,
                            fpe=row.fpe, peg=row.peg, fcfy=row.fcfy, ev_ebitda=row.ev_ebitda,
                            in_pullback_setup=bool(in_setup), contract=best)
                log(f"  call {t} {ch['expiry']} {best['strike']}C: IV/fair {row.iv_fair:.2f}, "
                    f"EV/prem {best['ev_per_prem']:+.1%}, P(profit@exp) {best['p_profit']:.1%}")
                if best["ev"] > 0 and (call_pick is None or best["ev_per_prem"] > call_pick["contract"]["ev_per_prem"]):
                    call_pick = cand

    # report
    rep = dict(status="ok", as_of=asof, generated=datetime.now().isoformat(timespec="seconds"),
               synthetic=a.synthetic, universe=len(liq), market=mkt_state, oos_check=oos,
               candidates_today=len(cands), eligible=len(elig),
               rebound_pick=asdict(pick) if pick else None,
               rebound_ranked=[asdict(c) for c in ranked],
               rebound_table=[dict(ticker=c.ticker, z5=c.z5, rsi2=c.rsi2, n_own=c.n_own, own_hit=c.own_hit,
                                   pool_hit=c.pool_hit, p_hat=c.p_hat, exp_ret=c.exp_ret,
                                   stable=c.pool_stable) for c in elig[:25]],
               call_pick=call_pick,
               call_screen=[{k: v for k, v in rw.items() if not k.startswith("_")}
                            for rw in (calls.to_dict("records") if len(calls) else [])])
    rep = clean(rep)
    write_outputs(rep, a.out)
    log(f"report written: {a.out}/index.html, summary.txt, report.json")
    return rep


if __name__ == "__main__":
    main()
