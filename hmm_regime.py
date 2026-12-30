#!/usr/bin/env python3
"""
hmm_regime.py - Mfaza Investment risk-on / risk-off regime detector.

A Python port of the "Regime Signal Model" page (claude.ai artifact UnJG3kGXdNwQgZ34orEuve).
Same model, same inputs, same fixed coefficients, so for the same data it gives the page's
answer. Run daily on Jay's Windows PC by:  run_daily.ps1 -Job hmm

MODEL
  Each week (Mon-Fri, labelled by its Friday) is described by five numbers:
    1. S&P 500 weekly return  = 100 * log change of the weekly average close
    2. log of the weekly average VIX
    3. VIX curve              = weekly average of daily VIX / VIX3M (above 1 = inverted)
    4. real-yield jump        = change in the 10-year TIPS real yield since the prior week's
                                last reading, in bp
    5. margin-debt rollover   = year-on-year % growth of FINRA margin debt (debit balances in
                                customers' securities margin accounts) minus its highest YoY
                                reading of the last 12 months, in points (0 = growth at its
                                12-month high; negative = growth rolling over, as in BofA's
                                margin-debt chart). Uses the latest month published by that
                                Friday: FINRA publishes in the third week of the next month, so a
                                month's figure counts from the 22nd of the next month
                                (MARGIN_PUB_DAY) - no look-ahead in the history.
                                Added 30 Dec 2026 at Jay's request.
  A three-state Gaussian HMM (diagonal covariance, Baum-Welch, best of 10 random starts) is
  fitted to the standardised weekly history since Dec 2007 (changed from Dec 2023 on 30 Dec 2026
  after a walk-forward test: fewer switches, smaller drawdowns). States are named by average VIX:
  Risk-on < Transition < Risk-off.
    official    = filtered probability for the last completed week
    provisional = adds the week in progress (average of its closes so far)
    exposure    = probability-weighted equity weight (100% / 60% / 20%)
  A second model without margin debt (the four-input model used before 30 Dec 2026) is fitted
  as a check. If the margin-debt data cannot be downloaded, the four-input model is the main
  model and the check drops real-yield jumps, as before.
  Margin debt / M2 (FRED M2SL) is shown for context but is not a model input.
  Three-month outlook: probabilities carried 13 weeks through the fitted transition matrix,
  tilted when the rates-shock flag is on; drawdown odds use fixed per-regime rates.

DATA (free; no key needed)
  S&P 500, VIX, VIX3M, VIX9D   Cboe daily index files (as the page uses); FRED as backup
  2y, 10y, 10y real yields    US Treasury daily par yield curves; FRED as backup
  Broad dollar, HY OAS, EFFR   FRED (DTWEXBGS, BAMLH0A0HYM2, DFF)
  Margin debt                 FINRA margin statistics (Excel file + the table on its web page)
  M2 money stock              FRED (M2SL), for the margin debt / M2 ratio only
  SPY options, futures, Brent, gold   Yahoo Finance via yfinance (optional extras)
  FRED_API_KEY (optional): if set, FRED is read through its API, otherwise through FRED's
  public CSV download.

OUTPUT
  stdout   phone-sized plain-text briefing (the runner saves it as out_hmm\\briefing.txt)
  stderr   progress log
  files written to --out (default: the current folder):
    result.json     this run's numbers, in the page's LAST_RUN shape, plus detail
    page_data.json  FRED / DAILY / MACRO / HY / MARGIN in the page's own data shapes
    last_run.json   state used for "change vs last run" next time

EXIT CODES  0 ok | 2 market data unavailable (no S&P 500 or VIX closes) | 1 other error

USAGE
  python hmm_regime.py                       normal daily run
  python hmm_regime.py --asof 2026-12-14     treat that date as today (testing)
  python hmm_regime.py --check-page page.html   run the model on a saved copy of the page's
                                                embedded data (to compare with the page)

Model output, not investment advice.
"""
from __future__ import annotations

import argparse
import csv
import html as htmllib
import io
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

# =============================================================================================
# SETTINGS - fixed to match the page. Change them only if you mean to change the model.
# =============================================================================================
HISTORY_START = "2007-12-03"       # first week = week ending Fri 7 Dec 2007 (VIX3M starts Dec 2007); full history since 30 Dec 2026
N_STATES, N_STARTS, MAX_ITER, TOL, VAR_FLOOR = 3, 10, 400, 1e-7, 0.03
NAMES = ["Risk-on", "Transition", "Risk-off"]
VIX_ALERT = {"level": 25, "jumpPct": 20, "curve": 1.0}
MACRO_WEEKS = 30                   # weeks of 2y / 10y / real-yield history kept in page_data
# OUTLOOK_MODEL: fixed coefficients set at the 7 Dec 2026 rebuild of the page. Never change.
OUTLOOK_MODEL = {
    "horizon": 13,
    "expo": [1.0, 0.6, 0.2],
    "dd": [0.06, 0.18, 0.42],
    "shock": {"y2": 25, "real": 20, "usd": 2},
    "shockTilt": 0.1,
    "shockDD": 0.05,
    "scen": [
        "Volatility settles, the VIX curve stays in contango and dips are bought.",
        "Choppy range: VIX in the high teens to mid 20s, leadership rotates.",
        "VIX above 25 with an inverted curve; the drawdown extends.",
    ],
}
MODEL_LABEL = "S&P return + VIX + VIX curve + real-yield jumps + margin-debt rollover"
MODEL_LABEL_NO_MG = "S&P return + VIX + VIX curve + real-yield jumps"
# Margin debt (FINRA). A month's figure counts from this day of the following month.
FINRA_PAGE = "https://www.finra.org/rules-guidance/key-topics/margin-accounts/margin-statistics"
FINRA_XLSX = "https://www.finra.org/sites/default/files/2021-03/margin-statistics.xlsx"
MARGIN_PUB_DAY = 22
MARGIN_SINCE = "1997-01"

# =============================================================================================
# FORWARD VIEWS - your three-month views, printed under the outlook. Edit freely.
# Live levels are added when the script can fetch them (Yahoo tickers, FRED series).
# Set a row to None to hide it. Starting text = the page's forward-curve reads on 14 Dec 2026.
# =============================================================================================
FORWARD_VIEWS_ASOF = "2026-12-14"
FORWARD_VIEWS = {
    "Brent":     {"live": ("yahoo", "BZ=F", "${:,.2f}"),
                  "view": "Backwardation (Feb/Mar spread ~$1.7); Gulf supply risk vs four-month lows."},
    "Gold":      {"live": ("yahoo", "GC=F", "${:,.0f}"),
                  "view": "Mild contango; capped by Fed-hike bets, supported when oil and yields fall."},
    "Fed funds": {"live": ("fred", "DFF", "{:.2f}% EFFR"),
                  "view": "Target 4.00-4.25%; roughly 75% odds of another 25 bp hike on 27 Jan."},
    "10-year":   {"live": ("treasury", "y10", "{:.2f}%"),
                  "view": "Fell ~13 bp the week after the Fed; real 10-year near 2.8%."},
}

# =============================================================================================
# Small helpers
# =============================================================================================
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) mfaza-hmm/1.0"
W = OUTLOOK_MODEL["expo"]
_ASCII = {"–": "-", "—": "-", "−": "-", "±": "+/-", "≥": ">=", "≤": "<=",
          "·": "|", "’": "'", "‘": "'", "“": '"', "”": '"', "→": "->",
          "÷": "/", "…": "...", " ": " ", "≈": "~", "✓": "ok"}


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def ascii_text(s: str) -> str:
    """Briefing text is kept to plain ASCII so it survives the PowerShell pipeline on any code page."""
    for k, v in _ASCII.items():
        s = s.replace(k, v)
    return s.encode("ascii", "replace").decode("ascii")


def js_round(x: float) -> int:
    """Math.round as in JavaScript (halves go up), so integers match the page."""
    return int(math.floor(x + 0.5))


def pct(x: float, d: int = 0) -> str:
    return f"{x * 100:.{d}f}%"


def signed(x: float, d: int = 0, unit: str = "") -> str:
    return f"{'+' if x > 0 else ''}{x:.{d}f}{unit}"


def fmt_d(s: str) -> str:
    """'2026-12-11' -> '11 Dec'"""
    d = date.fromisoformat(s[:10])
    return f"{d.day} {d.strftime('%b')}"


def fmt_dw(s: str) -> str:
    """'2026-12-11' -> 'Fri 11 Dec'"""
    d = date.fromisoformat(s[:10])
    return f"{d.strftime('%a')} {d.day} {d.strftime('%b')}"


def last_nn(a):
    for v in reversed(a):
        if v is not None:
            return v
    return None


def mean_nn(a):
    b = [x for x in a if x is not None]
    return sum(b) / len(b) if b else None


def today_new_york() -> date:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/New_York")).date()
    except Exception:
        try:
            return pd.Timestamp.now(tz="America/New_York").date()
        except Exception:  # last resort: US Eastern without DST rules
            return (datetime.now(timezone.utc) - timedelta(hours=5)).date()


def friday_of(d: date) -> date:
    return d + timedelta(days=4 - d.weekday())


FIXED_HOLIDAYS = {(1, 1), (6, 19), (7, 4), (12, 25)}   # US market holidays on fixed dates


def third_friday(y: int, m: int) -> date:
    d = date(y, m, 1)
    return d + timedelta(days=(4 - d.weekday()) % 7 + 14)


# =============================================================================================
# DATA
# =============================================================================================
class DataError(Exception):
    pass


def http_get(url: str, timeout: int = 45, tries: int = 3) -> str:
    err = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/csv,application/json,*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8-sig", "replace")
        except Exception as e:  # network, HTTP or decode errors: retry with back-off
            err = e
            if i < tries - 1:
                time.sleep(2 * (i + 1))
    raise DataError(f"{url.split('?')[0]}: {err}")


def http_get_bytes(url: str, timeout: int = 45, tries: int = 3) -> bytes:
    err = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            err = e
            if i < tries - 1:
                time.sleep(2 * (i + 1))
    raise DataError(f"{url.split('?')[0]}: {err}")


def _to_float(v):
    try:
        v = str(v).strip()
        if v in ("", ".", "NaN", "nan", "N/A"):
            return None
        return float(v)
    except Exception:
        return None


def _series(pairs, name) -> pd.Series:
    s = pd.Series({d: v for d, v in pairs if v is not None and math.isfinite(v)}, dtype=float, name=name)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def fetch_cboe(symbol: str) -> pd.Series:
    """Cboe daily index history: DATE(MM/DD/YYYY) and either CLOSE or a column named after the index."""
    text = http_get(f"https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise DataError(f"Cboe {symbol}: empty file")
    col = "CLOSE" if "CLOSE" in rows[0] else symbol if symbol in rows[0] else list(rows[0])[-1]
    pairs = []
    for r in rows:
        try:
            d = datetime.strptime(r["DATE"].strip(), "%m/%d/%Y").date()
        except Exception:
            continue
        pairs.append((d, _to_float(r.get(col))))
    s = _series(pairs, symbol)
    if s.empty:
        raise DataError(f"Cboe {symbol}: no values")
    return s


def fetch_treasury(kind: str, years) -> pd.DataFrame:
    """US Treasury daily par yield curves. kind = 'nominal' or 'real'. Returns a frame by date."""
    typ = "daily_treasury_yield_curve" if kind == "nominal" else "daily_treasury_real_yield_curve"
    frames = []
    for y in years:
        url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
               f"daily-treasury-rates.csv/{y}/all?type={typ}&field_tdr_date_value={y}&page&_format=csv")
        try:
            text = http_get(url)
        except DataError as e:
            log(f"Treasury {kind} {y}: {e}")
            continue
        rows = list(csv.DictReader(io.StringIO(text)))
        recs = {}
        for r in rows:
            try:
                d = datetime.strptime(r["Date"].strip(), "%m/%d/%Y")
            except Exception:
                continue
            keys = {k.strip().lower(): v for k, v in r.items() if k}
            if kind == "nominal":
                recs[d] = {"y2": _to_float(keys.get("2 yr")), "y10": _to_float(keys.get("10 yr"))}
            else:
                recs[d] = {"rr": _to_float(keys.get("10 yr"))}
        if recs:
            frames.append(pd.DataFrame.from_dict(recs, orient="index"))
    if not frames:
        raise DataError(f"Treasury {kind}: nothing downloaded")
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated(keep="last")].astype(float)


def fetch_fred(series_id: str, start: str) -> pd.Series:
    key = os.environ.get("FRED_API_KEY", "").strip()
    if key:
        q = urllib.parse.urlencode({"series_id": series_id, "api_key": key, "file_type": "json",
                                    "observation_start": start})
        obs = json.loads(http_get(f"https://api.stlouisfed.org/fred/series/observations?{q}")).get("observations", [])
        pairs = [(o["date"], _to_float(o.get("value"))) for o in obs]
    else:
        text = http_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}")
        rows = list(csv.reader(io.StringIO(text)))
        pairs = [(r[0], _to_float(r[1])) for r in rows[1:] if len(r) >= 2 and re.match(r"\d{4}-\d\d-\d\d", r[0])]
    s = _series(pairs, series_id)
    if s.empty:
        raise DataError(f"FRED {series_id}: no values")
    return s


_MON = {m: i + 1 for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}


def fetch_finra_margin() -> dict:
    """FINRA monthly debit balances in customers' securities margin accounts, $ millions, keyed 'YYYY-MM'.
    History from FINRA's Excel file; the table on FINRA's page (latest ~13 months) wins on the months it shows."""
    vals, errs, page = {}, [], None
    try:
        page = http_get(FINRA_PAGE)
    except DataError as e:
        errs.append(str(e))
    urls = [FINRA_XLSX]
    if page:
        for h in re.findall(r'href="([^"]*margin-statistics[^"]*\.xlsx)"', page, flags=re.I):
            u = urllib.parse.urljoin(FINRA_PAGE, htmllib.unescape(h))
            if u not in urls:
                urls.insert(0, u)
    for u in urls:
        try:
            x = pd.read_excel(io.BytesIO(http_get_bytes(u)), header=0)
            got = {}
            for ym, v in zip(x.iloc[:, 0], x.iloc[:, 1]):
                mm = re.match(r"(\d{4})-(\d{2})", str(ym).strip())
                fv = _to_float(v)
                if mm and fv:
                    got[f"{mm.group(1)}-{mm.group(2)}"] = fv
            if got:
                vals.update(got)
                log(f"Margin debt: FINRA Excel ok, {len(got)} months, last {max(got)}")
                break
        except Exception as e:
            errs.append(f"{u}: {e}")
    n_page = 0
    if page:
        text = htmllib.unescape(re.sub(r"<[^>]+>", " ", page))
        for mon, yy, v in re.findall(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-(\d\d)\s+([\d,]{7,})", text):
            fv = _to_float(v.replace(",", ""))
            if fv:
                vals[f"{2000 + int(yy)}-{_MON[mon]:02d}"] = fv
                n_page += 1
        if n_page:
            log(f"Margin debt: FINRA page table ok, {n_page} months")
    if not vals:
        raise DataError("FINRA margin statistics: " + "; ".join(errs)[:300])
    return dict(sorted(vals.items()))


def ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7]) - 1 + k
    return f"{y + m // 12}-{m % 12 + 1:02d}"


def margin_pub_date(ym: str) -> date:
    """The day a month's FINRA figure counts as known (MARGIN_PUB_DAY of the following month)."""
    n = ym_add(ym, 1)
    return date(int(n[:4]), int(n[5:7]), MARGIN_PUB_DAY)


def margin_yoy(md: dict, ym: str):
    a, b = md.get(ym), md.get(ym_add(ym, -12))
    return 100.0 * (a / b - 1.0) if (a and b) else None


def margin_roll(md: dict, ym: str):
    """Model input: YoY growth minus the highest YoY of the last 12 months (this one included), in points."""
    y = margin_yoy(md, ym)
    if y is None:
        return None
    w = [v for v in (margin_yoy(md, ym_add(ym, -k)) for k in range(12)) if v is not None]
    return y - max(w)


def margin_asof(md: dict, d: date):
    """(month, rollover in points) of the latest month published by date d, or (None, None)."""
    for ym in sorted(md, reverse=True):
        if margin_pub_date(ym) <= d:
            v = margin_roll(md, ym)
            return (ym, _r(v, 1)) if v is not None else (None, None)
    return None, None


def load_margin(today: date, spx_full: pd.Series | None) -> dict | None:
    """Margin debt, M2 and month-end S&P 500 since MARGIN_SINCE, as known on `today`."""
    try:
        md_all = fetch_finra_margin()
    except DataError as e:
        log(f"Margin debt unavailable ({e}); the four-input model will be used")
        return None
    md = {k: v for k, v in md_all.items() if margin_pub_date(k) <= today}
    m2 = {}
    try:
        s = fetch_fred("M2SL", "1996-01-01")
        for d, v in s.items():
            ym = f"{d.year}-{d.month:02d}"
            if margin_pub_date(ym) + timedelta(days=6) <= today:     # H.6 comes out around the 4th Tuesday
                m2[ym] = float(v)
        log(f"M2: FRED ok, last {max(m2) if m2 else 'none'}")
    except DataError as e:
        log(f"M2 unavailable ({e}); margin debt / M2 not shown")
    spx_m = {}
    if spx_full is not None and not spx_full.empty:
        s = spx_full[spx_full.index <= pd.Timestamp(today)]
        for ts_, v in s.groupby([s.index.year, s.index.month]).last().items():
            spx_m[f"{ts_[0]}-{ts_[1]:02d}"] = float(v)
    months = [k for k in md if k >= MARGIN_SINCE]
    return {"md": md, "m2": m2, "spx_m": spx_m, "months": months}


CUTOFF = [None]   # with --asof, data after that date is ignored


def merged(name, primary, backup, required=False) -> pd.Series | None:
    """Union of two sources for one series; the primary wins on dates both have."""
    got = []
    for label, fn in (primary, backup):
        if fn is None:
            continue
        try:
            s = fn()
            got.append(s)
            log(f"{name}: {label} ok, {len(s)} values, last {s.index[-1].date()}")
        except Exception as e:
            log(f"{name}: {label} failed ({e})")
    if not got:
        if required:
            raise DataError(f"{name} unavailable from every source")
        return None
    s = got[0]
    for extra in got[1:]:
        s = s.combine_first(extra)
    s = s.sort_index()
    return s[s.index <= CUTOFF[0]] if CUTOFF[0] is not None else s


def load_daily(start: str, today: date) -> pd.DataFrame:
    """Daily frame on S&P 500 trading days with every input the briefing needs."""
    CUTOFF[0] = pd.Timestamp(today)
    fred_start = (date.fromisoformat(start) - timedelta(days=21)).isoformat()
    years = range(date.fromisoformat(fred_start).year, today.year + 1)
    spx = merged("S&P 500", ("Cboe", lambda: fetch_cboe("SPX")), ("FRED", lambda: fetch_fred("SP500", fred_start)), True)
    vix = merged("VIX", ("Cboe", lambda: fetch_cboe("VIX")), ("FRED", lambda: fetch_fred("VIXCLS", fred_start)), True)
    vix3m = merged("VIX3M", ("Cboe", lambda: fetch_cboe("VIX3M")), ("FRED", lambda: fetch_fred("VXVCLS", fred_start)))
    vix9d = merged("VIX9D", ("Cboe", lambda: fetch_cboe("VIX9D")), (None, None))

    try:
        nom = fetch_treasury("nominal", years)
        log(f"Treasury nominal ok, last {nom.index[-1].date()}")
    except DataError as e:
        log(str(e)); nom = pd.DataFrame(columns=["y2", "y10"], dtype=float)
    try:
        real = fetch_treasury("real", years)
        log(f"Treasury real ok, last {real.index[-1].date()}")
    except DataError as e:
        log(str(e)); real = pd.DataFrame(columns=["rr"], dtype=float)

    def tr_or_fred(name, col, frame, fred_id):
        prim = (("Treasury", lambda: frame[col].dropna()) if col in frame and frame[col].notna().any() else None)
        return merged(name, prim or (None, None), ("FRED", lambda: fetch_fred(fred_id, fred_start)))

    y2 = tr_or_fred("2-year", "y2", nom, "DGS2")
    y10 = tr_or_fred("10-year", "y10", nom, "DGS10")
    rr = tr_or_fred("10-year real", "rr", real, "DFII10")
    usd = merged("Broad dollar", ("FRED", lambda: fetch_fred("DTWEXBGS", fred_start)), (None, None))
    hy = merged("HY OAS", ("FRED", lambda: fetch_fred("BAMLH0A0HYM2", fred_start)), (None, None))
    dff = merged("EFFR", ("FRED", lambda: fetch_fred("DFF", fred_start)), (None, None))

    # Trading days = days with both an S&P 500 and a VIX close (Cboe sometimes prints VIX on holidays).
    idx = spx.index.intersection(vix.index)
    idx = idx[(idx >= pd.Timestamp(fred_start)) & (idx.date <= today)]
    if len(idx) == 0:
        raise DataError("no days with both an S&P 500 and a VIX close")
    df = pd.DataFrame(index=idx)
    df["spx"], df["vix"] = spx.reindex(idx), vix.reindex(idx)
    for name, s in (("vix3m", vix3m), ("vix9d", vix9d), ("y2", y2), ("y10", y10), ("rr", rr),
                    ("usd", usd), ("hy", hy), ("dff", dff)):
        df[name] = s.reindex(idx) if s is not None else np.nan
    # Values published on non-trading days (or not on the S&P calendar) are kept for "latest" lines.
    df.attrs["latest"] = {n: (None if s is None or s.empty else (s.index[-1].date().isoformat(), float(s.iloc[-1])))
                          for n, s in (("usd", usd), ("hy", hy), ("dff", dff), ("y2", y2), ("y10", y10), ("rr", rr))}
    df.attrs["usd_series"] = usd
    df.attrs["hy_series"] = hy
    df.attrs["margin"] = load_margin(today, spx)
    return df


def _r(x, d):
    """Plain Python rounding of the float, as used when the page's history was built."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return round(float(x), d)


def _mean(series) -> float:
    """Left-to-right sum / count (not numpy's pairwise sum), so last-digit rounding matches the page."""
    vals = [float(v) for v in series if pd.notna(v)]
    return sum(vals) / len(vals)


def build_page_data(df: pd.DataFrame, start: str, today: date) -> dict:
    """Weekly and daily constants in the same shapes the page keeps (FRED, DAILY, MACRO, HY)."""
    df = df.copy()
    df["ts_d"] = [_r(v, 3) if pd.notna(v) else np.nan for v in df["vix"] / df["vix3m"]]   # daily VIX / VIX3M, 3 dp
    df["cv_d"] = df["y10"] - df["y2"]
    df["week"] = [friday_of(d.date()) for d in df.index]
    weeks = sorted(df["week"].unique())
    complete = [w for w in weeks if w < today]                  # a week is complete once its Friday has passed
    current = [w for w in weeks if w >= today]

    def nn(series):
        return [None if pd.isna(v) else float(v) for v in series]

    MG = df.attrs.get("margin")
    md = MG["md"] if MG else {}
    F = {"d": [], "spx": [], "vix": [], "cv": [], "ts": [], "rj": []}
    if MG:
        F["mg"] = []
    MAC = {"d": [], "y2": [], "y10": [], "real10": [], "usd": []}
    HYW = {"d": [], "oas": []}
    notes = []
    last_rr = None
    first_week = friday_of(date.fromisoformat(start))
    for w in complete:
        g = df[df["week"] == w]
        rr_w = last_nn(nn(g["rr"]))
        if w >= first_week:
            ts_vals = [v for v in nn(g["ts_d"]) if v is not None]
            ts = _r(sum(ts_vals) / len(ts_vals), 3) if ts_vals else (F["ts"][-1] if F["ts"] else None)
            if not ts_vals:
                notes.append(f"week of {w}: no VIX3M, VIX curve repeated")
            if rr_w is not None and last_rr is not None:
                rj = js_round((rr_w - last_rr) * 100)
            else:
                rj = 0
                if w > first_week:
                    notes.append(f"week of {w}: no real yield, jump set to 0")
            cv = mean_nn(nn(g["cv_d"]))
            F["d"].append(w.isoformat())
            F["spx"].append(_r(_mean(g["spx"]), 2))
            F["vix"].append(_r(_mean(g["vix"]), 2))
            F["cv"].append(_r(cv, 3) if cv is not None else (F["cv"][-1] if F["cv"] else None))
            F["ts"].append(ts)
            F["rj"].append(rj)
            if MG:
                F["mg"].append(margin_asof(md, w)[1])
            MAC["d"].append(w.isoformat())
            for k, col in (("y2", "y2"), ("y10", "y10"), ("real10", "rr"), ("usd", "usd")):
                MAC[k].append(_r(mean_nn(nn(g[col])), 4 if k == "usd" else 3))
            oas = mean_nn(nn(g["hy"]))
            if oas is not None:
                HYW["d"].append(w.isoformat()); HYW["oas"].append(_r(oas, 2))
        if rr_w is not None:
            last_rr = rr_w
    if len(F["d"]) < 30:
        raise DataError(f"only {len(F['d'])} complete weeks of data; need at least 30")

    # Fill the dollar from FRED's own calendar when its weekly average is missing on the S&P days.
    usd_s = df.attrs.get("usd_series")
    if usd_s is not None and not usd_s.empty:
        for i, wd in enumerate(MAC["d"]):
            if MAC["usd"][i] is None:
                fri = pd.Timestamp(wd)
                seg = usd_s[(usd_s.index > fri - pd.Timedelta(days=7)) & (usd_s.index <= fri)]
                if len(seg):
                    MAC["usd"][i] = _r(seg.mean(), 4)

    last_w = date.fromisoformat(F["d"][-1])
    g_last = df[df["week"] == last_w]
    prev = {"d": g_last.index[-1].date().isoformat(), "spx": _r(g_last["spx"].iloc[-1], 2),
            "vix": _r(g_last["vix"].iloc[-1], 2), "ts": last_nn(nn(g_last["ts_d"])),
            "rr": last_rr, "vix9d": _r(g_last["vix9d"].iloc[-1], 2)}
    D = {"prev": prev, "d": [], "spx": [], "vix": [], "ts": [], "vix9d": [], "rr": []}
    for w in current:
        for ts_, r in df[df["week"] == w].iterrows():
            D["d"].append(ts_.date().isoformat())
            D["spx"].append(_r(r["spx"], 2)); D["vix"].append(_r(r["vix"], 2))
            D["ts"].append(_r(r["ts_d"], 3)); D["vix9d"].append(_r(r["vix9d"], 2)); D["rr"].append(_r(r["rr"], 2))
    if MG:   # margin-debt rollover known at the latest close (used for the week in progress)
        ref = date.fromisoformat(D["d"][-1]) if D["d"] else date.fromisoformat(prev["d"])
        D["mgm"], D["mg"] = margin_asof(md, ref)

    MARGIN = None
    if MG and MG["months"]:
        ms = MG["months"]
        MARGIN = {"src": "FINRA margin statistics (debit balances in customers' securities margin accounts); "
                         "M2 = FRED M2SL; S&P 500 = month-end close (Cboe)",
                  "pubDay": MARGIN_PUB_DAY,
                  "m": ms,
                  "md": [_r(md[k] / 1000.0, 1) for k in ms],
                  "yoy": [_r(margin_yoy(md, k), 1) for k in ms],
                  "roll": [_r(margin_roll(md, k), 1) for k in ms],
                  "ratio": [_r(100.0 * md[k] / 1000.0 / MG["m2"][k], 3) if MG["m2"].get(k) else None for k in ms],
                  "spx": [_r(MG["spx_m"].get(k), 2) for k in ms]}

    latest = df.attrs.get("latest", {})
    pick = lambda k: latest.get(k)[1] if latest.get(k) else None
    MAC = {k: v[-MACRO_WEEKS:] for k, v in MAC.items()}
    MAC["now"] = {"asof": (latest.get("y2") or (None,))[0], "y2": pick("y2"), "y10": pick("y10"),
                  "real10": pick("rr"), "usd": pick("usd")}
    HYW = {"d": HYW["d"][-MACRO_WEEKS:], "oas": HYW["oas"][-MACRO_WEEKS:],
           "note": "Weekly average of daily ICE BofA US High Yield OAS from FRED (BAMLH0A0HYM2)."}
    extra = {"last_close": df.index[-1].date().isoformat(), "notes": notes,
             "latest": latest,
             "spx_close": float(df["spx"].iloc[-1]), "spx_prev": float(df["spx"].iloc[-2]),
             "vix_close": float(df["vix"].iloc[-1]), "vix_prev": float(df["vix"].iloc[-2]),
             "vix3m_close": last_nn(nn(df["vix3m"])), "vix9d_close": last_nn(nn(df["vix9d"])),
             "ts_close": last_nn(nn(df["ts_d"]))}
    return {"FRED": F, "DAILY": D, "MACRO": MAC, "HY": HYW, "MARGIN": MARGIN, "extra": extra}


def page_data_from_html(path: str) -> dict:
    """Read the data constants embedded in a saved copy of the Regime Signal Model page."""
    s = open(path, encoding="utf-8").read()
    out = {}
    for name in ("FRED", "DAILY", "MACRO", "HY", "MARGIN", "LAST_RUN", "VIX_ALERT", "OUTLOOK_MODEL"):
        m = re.search(r"const " + name + r"\s*=\s*(.*?);\s*\n", s)
        if m and m.group(1).strip() != "null":
            out[name] = json.loads(m.group(1))
    if out.get("OUTLOOK_MODEL") and out["OUTLOOK_MODEL"] != OUTLOOK_MODEL:
        log("note: the page's OUTLOOK_MODEL differs from this script's; using the script's")
    return out


# =============================================================================================
# MODEL - a line-by-line port of the page's JavaScript
# =============================================================================================
def park_miller(seed: int):
    s = seed % 2147483647
    if s <= 0:
        s += 2147483646

    def r():
        nonlocal s
        s = s * 16807 % 2147483647
        return s / 2147483647
    return r


def log_emis(Z, mu, va):
    d = Z[:, None, :] - mu[None, :, :]
    return (-0.5 * (np.log(2 * np.pi * va)[None, :, :] + d * d / va[None, :, :])).sum(-1)


def log_b(x, mu, va):
    d = x - mu
    return float((-0.5 * (np.log(2 * np.pi * va) + d * d / va)).sum())


def forward(Z, m):
    l = log_emis(Z, m["mu"], m["va"])
    sh = l.max(1)
    B = np.exp(l - sh[:, None])
    n, K = B.shape
    al, c, ll = np.empty((n, K)), np.empty(n), 0.0
    for t in range(n):
        a = (m["pi"] if t == 0 else al[t - 1] @ m["A"]) * B[t]
        z = float(a.sum()) or 1e-300
        al[t], c[t] = a / z, z
        ll += math.log(z) + sh[t]
    return al, c, B, ll


def fit(Z, K, seed):
    n, p = Z.shape
    R = park_miller(seed)
    m = {"pi": np.full(K, 1.0 / K), "A": np.where(np.eye(K, dtype=bool), 0.9, 0.1 / (K - 1))}
    if seed == 1:  # quantile start; never reached with the page's seeds (multiples of 7919), kept for fidelity
        idx = np.argsort(Z[:, 1], kind="stable")
        m["mu"] = np.array([Z[idx[(k * n) // K:((k + 1) * n) // K]].mean(0) for k in range(K)])
    else:
        m["mu"] = np.array([Z[int(math.floor(R() * n))].copy() for _ in range(K)])
    m["va"] = np.ones((K, p))
    prev, it = -math.inf, 0
    while it < MAX_ITER:
        al, c, B, ll = forward(Z, m)
        be = np.ones((n, K))
        for t in range(n - 2, -1, -1):
            be[t] = (m["A"] @ (B[t + 1] * be[t + 1])) / c[t + 1]
        g = al * be
        xi = np.zeros((K, K))
        for t in range(n - 1):
            xi += al[t][:, None] * m["A"] * (B[t + 1] * be[t + 1])[None, :] / c[t + 1]
        rs = xi.sum(1)
        rs[rs == 0] = 1e-12
        sw = g.sum(0)
        sw[sw == 0] = 1e-12
        mu = (g.T @ Z) / sw[:, None]
        va = np.array([np.maximum((g[:, k:k + 1] * (Z - mu[k]) ** 2).sum(0) / sw[k], VAR_FLOOR) for k in range(K)])
        m = {"pi": g[0].copy(), "A": np.maximum(xi / rs[:, None], 1e-6), "mu": mu, "va": va}
        if abs(ll - prev) < TOL:
            break
        prev = ll
        it += 1
    _, _, _, ll = forward(Z, m)
    return m, ll, it


def margin_usable(F) -> bool:
    """Margin debt enters the model only when every week has a value (same rule as the page)."""
    mg = F.get("mg")
    return isinstance(mg, list) and len(mg) == len(F["d"]) and all(v is not None for v in mg)


def features(F, use_rj, use_mg=False):
    X = []
    for t in range(1, len(F["d"])):
        r = [100 * math.log(F["spx"][t] / F["spx"][t - 1]), math.log(F["vix"][t]), F["ts"][t]]
        if use_rj:
            r.append(F["rj"][t])
        if use_mg:
            r.append(F["mg"][t])
        X.append(r)
    return np.array(X, dtype=float)


def provisional_obs(F, D, use_rj, use_mg=False):
    if not D["d"]:
        return None
    s, v = mean_nn(D["spx"]), mean_nn(D["vix"])
    ts = mean_nn(D["ts"])
    if ts is None:
        ts = F["ts"][-1]
    lr = last_nn(D["rr"])
    rj = js_round((lr - D["prev"]["rr"]) * 100) if (lr is not None and D["prev"].get("rr") is not None) else 0
    mg = D.get("mg") if D.get("mg") is not None else (F["mg"][-1] if use_mg else None)
    x = [100 * math.log(s / F["spx"][-1]), math.log(v), ts]
    if use_rj:
        x.append(rj)
    if use_mg:
        x.append(mg)
    return {"x": x, "rj": rj, "mg": mg, "days": len(D["d"]), "spx": s, "vix": v, "ts": ts}


def posterior(official, m, z):
    pr = official @ m["A"]
    l = np.array([log_b(z, m["mu"][k], m["va"][k]) for k in range(len(pr))])
    u = pr * np.exp(l - l.max())
    return u / u.sum()


def run_model(F, D, use_rj, use_mg=False):
    X = features(F, use_rj, use_mg)
    mu, sd = X.mean(0), np.sqrt(((X - X.mean(0)) ** 2).mean(0))
    Z = (X - mu) / sd
    best = None
    for s in range(1, N_STARTS + 1):
        m, ll, it = fit(Z, N_STATES, s * 7919)
        if best is None or ll > best[1]:
            best = (m, ll, it)
    bm, bll, bit = best
    order = sorted(range(N_STATES), key=lambda k: bm["mu"][k][1])   # by mean log VIX
    m = {"pi": bm["pi"][order], "A": bm["A"][np.ix_(order, order)], "mu": bm["mu"][order], "va": bm["va"][order]}
    al, _, _, _ = forward(Z, m)
    official = al[-1]
    po = provisional_obs(F, D, use_rj, use_mg)
    prov = None
    if po:
        z = (np.array(po["x"]) - mu) / sd
        prov = dict(po, p=posterior(official, m, z))
    return {"m": m, "official": official, "prov": prov, "filt": al, "ll": bll, "it": bit,
            "n": len(Z), "mu": mu, "sd": sd, "use_rj": use_rj, "use_mg": use_mg}


def expo(p):
    return float(sum(v * w for v, w in zip(p, W)))


def argmax(p):
    return int(np.argmax(p))


def flip_line(full, F, D):
    """The VIX week-average at which this week's reading would change regime.
    VIX3M, the S&P return and the real-yield change are held at this week's values, so the VIX curve
    moves with VIX (curve = VIX / VIX3M). A rough guide, not part of the page's model."""
    m, mu, sd = full["m"], full["mu"], full["sd"]
    po = full["prov"]
    if po:
        x0, who = list(po["x"]), "this week's"
    else:  # no closes yet this week: next week starting from last week's levels, flat S&P
        x0 = ([0.0, math.log(F["vix"][-1]), F["ts"][-1]] + ([0] if full["use_rj"] else [])
              + ([D.get("mg") if D.get("mg") is not None else F["mg"][-1]] if full["use_mg"] else []))
        who = "this week's"
    v_now = math.exp(x0[1])
    v3m = v_now / x0[2] if x0[2] else None
    if not v3m:
        return ""
    held = "S&P, real yield and margin debt held" if full["use_mg"] else "S&P and real yield held"

    def regime_at(v):
        x = list(x0)
        x[1], x[2] = math.log(v), v / v3m
        return argmax(posterior(full["official"], m, (np.array(x) - mu) / sd))

    cur = regime_at(v_now)
    grid = np.round(np.arange(9.0, 80.01, 0.1), 1)
    labels = np.array([regime_at(v) for v in grid])
    out = []
    below = np.where((grid < v_now) & (labels != cur))[0]
    above = np.where((grid > v_now) & (labels != cur))[0]
    if len(below):
        i = below[-1]
        out.append(f"{NAMES[labels[i]]} if {who} VIX averages below {grid[i] + 0.1:.1f}")
    if len(above):
        i = above[0]
        out.append(f"{NAMES[labels[i]]} if it averages above {grid[i]:.1f}")
    if not out:
        return f"What would flip it: nothing in VIX alone - stays {NAMES[cur]} for a week-average VIX from 9 to 80."
    return f"What would flip it: {'; '.join(out)} (VIX3M at {v3m:.1f}, {held})."


def margin_summary(MG, F, D) -> dict | None:
    """Latest margin-debt numbers for the briefing (same logic as the page's margin line)."""
    if not MG or not MG.get("m"):
        return None
    m, yoy, md, ratio = MG["m"], MG["yoy"], MG["md"], MG["ratio"]
    i = max(k for k in range(len(m)) if yoy[k] is not None)
    pk = max(v for v in yoy[max(0, i - 11):i + 1] if v is not None)
    ri = [k for k in range(len(m)) if ratio[k] is not None]
    out = {"month": m[i], "md": md[i], "yoy": yoy[i], "peak12": pk,
           "input": D.get("mg") if D.get("mg") is not None else F["mg"][-1],
           "input_month": D.get("mgm")}
    if ri:
        j = ri[-1]
        r = max(ri, key=lambda k: ratio[k])
        out.update({"ratio": ratio[j], "ratio_month": m[j], "record": ratio[r], "record_month": m[r]})
    return out


def evaluate(pd_: dict, last_run: dict | None) -> dict:
    """Everything the page shows, computed from the page-shaped data."""
    F, D, MAC = pd_["FRED"], pd_["DAILY"], pd_["MACRO"]
    use_mg = margin_usable(F)
    if use_mg:
        log("fitting full model (5 inputs incl. margin-debt rollover, 10 starts)")
        full = run_model(F, D, True, True)
        log("fitting check model (without margin debt = the earlier 4-input model)")
        alt = run_model(F, D, True, False)
        alt_label = "Without margin debt"
    else:
        log("margin-debt input not available for every week; fitting the 4-input model")
        full = run_model(F, D, True)
        log("fitting check model (no real-yield jumps)")
        alt = run_model(F, D, False)
        alt_label = "Without real-yield jumps"
    off = full["official"]
    off_k = argmax(off)
    cur = full["prov"]["p"] if full["prov"] else off

    # rates shock - vs the week four weeks before the last completed one, as on the page
    mi = len(MAC["d"]) - 1
    b4 = max(0, mi - 4)
    now = MAC.get("now") or {}
    now2 = now.get("y2") if now.get("y2") is not None else MAC["y2"][mi]
    now_r = next((v for v in (now.get("real10"), last_nn(D["rr"]), D["prev"].get("rr"), MAC["real10"][mi]) if v is not None), None)
    now_u = now.get("usd") if now.get("usd") is not None else MAC["usd"][mi]
    d2 = js_round((now2 - MAC["y2"][b4]) * 100)
    dR = js_round((now_r - MAC["real10"][b4]) * 100)
    dU = 100 * (now_u / MAC["usd"][b4] - 1) if (now_u is not None and MAC["usd"][b4] is not None) else None
    S = OUTLOOK_MODEL["shock"]
    shock = d2 >= S["y2"] or dR >= S["real"] or (dU is not None and dU >= S["usd"])

    # outlook
    H = OUTLOOK_MODEL["horizon"]
    p, acc = np.array(cur, dtype=float), 0.0
    for _ in range(H):
        p = p @ full["m"]["A"]
        acc += expo(p)
    split = p.copy()
    if shock:
        mv = split[0] * OUTLOOK_MODEL["shockTilt"]
        split[0] -= mv
        split[2] += mv
    fwd_expo = acc / H
    p_dd = float(np.dot(cur, OUTLOOK_MODEL["dd"])) + (OUTLOOK_MODEL["shockDD"] if shock else 0.0)

    result = {
        "asof": D["d"][-1] if D["d"] else D["prev"]["d"],
        "model": MODEL_LABEL if use_mg else MODEL_LABEL_NO_MG,
        "official": {"week": F["d"][-1], "regime": NAMES[off_k], "p": round(float(off[off_k]), 4),
                     "exposure": round(expo(off), 4)},
        "provisional": None,
        "outlook": {"flag": "ON" if shock else "OFF", "pOff13": round(float(split[2]), 4), "pDD": round(p_dd, 4),
                    "split": [round(float(v), 4) for v in split], "exposure": round(fwd_expo, 4)},
    }
    if full["prov"]:
        pp = full["prov"]["p"]
        result["provisional"] = {"days": full["prov"]["days"], "regime": NAMES[argmax(pp)],
                                 "p": round(float(max(pp)), 4), "exposure": round(expo(pp), 4)}
    ak = argmax(alt["official"])
    detail = {
        "probs_official": [round(float(v), 4) for v in off],
        "probs_provisional": [round(float(v), 4) for v in full["prov"]["p"]] if full["prov"] else None,
        "prov_inputs": {k: full["prov"][k] for k in ("days", "spx", "vix", "ts", "rj", "mg")} if full["prov"] else None,
        "alt": {"label": alt_label, "regime": NAMES[ak], "p": round(float(alt["official"][ak]), 4),
                "exposure": round(expo(alt["official"]), 4), "agrees": ak == off_k, "ll": round(alt["ll"], 1),
                "probs": [round(float(v), 4) for v in alt["official"]],
                "provisional": ({"regime": NAMES[argmax(alt["prov"]["p"])], "p": round(float(max(alt["prov"]["p"])), 4),
                                 "exposure": round(expo(alt["prov"]["p"]), 4)} if alt["prov"] else None)},
        "use_mg": use_mg,
        "margin": margin_summary(pd_.get("MARGIN"), F, D) if use_mg else None,
        "fit": {"weeks": full["n"], "ll": round(full["ll"], 1), "iterations": full["it"],
                "regime_avg_vix": [round(math.exp(full["m"]["mu"][k][1] * full["sd"][1] + full["mu"][1]), 1) for k in range(3)],
                "stay": [round(float(full["m"]["A"][k][k]), 4) for k in range(3)],
                "p_off_last13": [round(float(r[2]), 3) for r in full["filt"][-13:]]},
        "shock": {"on": shock, "d2": d2, "dR": dR, "dU": None if dU is None else round(dU, 2), "now2": now2,
                  "nowR": now_r, "nowU": now_u, "vs_week": MAC["d"][b4]},
        "flip": flip_line(full, F, D),
    }
    if last_run and last_run.get("official"):
        L = last_run["official"]
        detail["vs_last"] = {"asof": last_run.get("asof", "")[:10], "regime": L.get("regime"), "p": L.get("p"),
                             "exposure": L.get("exposure"), "same": L.get("regime") == NAMES[off_k],
                             "d_expo_pts": js_round((expo(off) - L.get("exposure", 0)) * 100)}
    return {"result": result, "detail": detail}


# =============================================================================================
# OPTIONAL EXTRAS from Yahoo Finance (never block the briefing)
# =============================================================================================
def easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mo = (h + l - 7 * m + 114) // 31
    return date(y, mo, (h + l - 7 * m + 114) % 31 + 1)


def friday_closed(d: date) -> bool:
    """Fixed-date holidays (also when observed on the Friday before a Saturday) and Good Friday."""
    sat = d + timedelta(days=1)
    return ((d.month, d.day) in FIXED_HOLIDAYS or (sat.month, sat.day) in FIXED_HOLIDAYS
            or d == easter(d.year) - timedelta(days=2))


def expiry_friday(d: date) -> date:
    """The Friday expiry, or the Thursday before it when the market is closed that Friday."""
    return d - timedelta(days=1) if friday_closed(d) else d


def pick_expiries(expiries, today: date):
    """As on the page: nearest weekly, next weekly, next standard monthly, next two quarterlies.
    A weekly is the last expiry of its calendar week (Friday, or Thursday in a holiday week)."""
    ex = sorted({date.fromisoformat(e) for e in expiries if date.fromisoformat(e) > today})
    if not ex:
        return []
    by_week = {}
    for d in ex:
        by_week[d - timedelta(days=d.weekday())] = d      # keeps the last expiry of each week
    weeklies = sorted(by_week.values())
    chosen = []

    def add(d, label):
        if d not in [c[0] for c in chosen]:
            chosen.append((d, label))
    for i, d in enumerate(weeklies[:2]):
        add(d, ("by " if i == 0 else "") + fmt_dw(d.isoformat()))
    monthlies = [d for d in ex if d == expiry_friday(third_friday(d.year, d.month))]
    for d in monthlies:
        if d not in [c[0] for c in chosen]:
            add(d, f"{fmt_d(d.isoformat())} monthly")
            break
    quarterlies = [d for d in monthlies if d.month in (3, 6, 9, 12) and d not in [c[0] for c in chosen]]
    for d in quarterlies[:2]:
        add(d, f"{fmt_d(d.isoformat())} quarterly")
    return sorted(chosen)[:5]


def yahoo_extras(today: date, want_views=True) -> dict:
    out = {"implied": None, "implied_src": None, "futures": None, "live": {}}
    try:
        import yfinance as yf
    except Exception as e:
        log(f"yfinance not available ({e})")
        return out
    # S&P futures pre-market
    try:
        fi = yf.Ticker("ES=F").fast_info
        last, prevc = float(fi["lastPrice"]), float(fi["previousClose"])
        if math.isfinite(last) and math.isfinite(prevc) and prevc > 0:
            out["futures"] = (last, 100 * (last / prevc - 1))
    except Exception as e:
        log(f"ES futures: {e}")
    # SPY option-implied moves: ATM straddle / SPY price (the usual "expected move").
    # Before the open Yahoo shows no bid/ask, so last trades are used, but only trades from the
    # final 45 minutes of the latest session (an older last trade at another price would distort it).
    try:
        t = yf.Ticker("SPY")
        hist = t.history(period="5d", auto_adjust=False)
        close = float(hist["Close"].iloc[-1])
        rows, live_quotes, spot_used = [], False, close
        for d, label in pick_expiries(t.options, today):
            ch = t.option_chain(d.isoformat())
            c, p_ = ch.calls.set_index("strike"), ch.puts.set_index("strike")
            strikes = sorted(set(c.index) & set(p_.index), key=lambda k: abs(k - close))[:6]
            if not strikes:
                continue
            sub_c, sub_p = c.loc[strikes], p_.loc[strikes]
            quoted = ((sub_c["bid"] > 0) & (sub_c["ask"] > 0) & (sub_p["bid"] > 0) & (sub_p["ask"] > 0))
            if quoted.sum() >= 2:      # market open: use mid quotes against the live price
                live_quotes = True
                spot = float(t.fast_info["lastPrice"])
                k = min((k for k in strikes if quoted[k]), key=lambda k: abs(k - spot))
                straddle = (c.loc[k, "bid"] + c.loc[k, "ask"] + p_.loc[k, "bid"] + p_.loc[k, "ask"]) / 2
            else:
                spot = close
                last_c = pd.to_datetime(sub_c["lastTradeDate"], utc=True)
                last_p = pd.to_datetime(sub_p["lastTradeDate"], utc=True)
                cutoff = max(last_c.max(), last_p.max()) - pd.Timedelta(minutes=45)
                fresh = [k for k in strikes if last_c[k] >= cutoff and last_p[k] >= cutoff
                         and sub_c.loc[k, "lastPrice"] > 0 and sub_p.loc[k, "lastPrice"] > 0]
                if not fresh:
                    continue
                k = min(fresh, key=lambda k: abs(k - spot))
                straddle = float(sub_c.loc[k, "lastPrice"] + sub_p.loc[k, "lastPrice"])
            spot_used = spot
            if straddle > 0 and math.isfinite(straddle):
                rows.append({"exp": d.isoformat(), "move": round(100 * float(straddle) / spot, 2), "label": label})
        if rows:
            out["implied"] = {"spot": round(spot_used, 2), "rows": rows}
            out["implied_src"] = "SPY ATM straddle / price, " + ("live quotes" if live_quotes else "last session's closing trades")
    except Exception as e:
        log(f"SPY options: {e}")
    if want_views:
        for name, cfg in FORWARD_VIEWS.items():
            if cfg and cfg.get("live") and cfg["live"][0] == "yahoo":
                try:
                    out["live"][name] = float(yf.Ticker(cfg["live"][1]).fast_info["lastPrice"])
                except Exception as e:
                    log(f"{name} live price: {e}")
    return out


def implied_fallback(today: date, vix, vix3m):
    """The page's fallback: 0.8 x IV x sqrt(days/365), IV = VIX up to 45 days, VIX3M beyond."""
    fri = today + timedelta(days=(4 - today.weekday()) % 7 or 7)
    cands = [(expiry_friday(fri), "by "), (expiry_friday(fri + timedelta(days=7)), "")]
    cands = [(d, p + fmt_dw(d.isoformat())) for d, p in cands]
    y, mo = today.year, today.month
    picked = [c[0] for c in cands]
    monthly = None
    while monthly is None:
        m = expiry_friday(third_friday(y, mo))
        if m > today and m not in picked:
            monthly = m
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    cands.append((monthly, f"{fmt_d(monthly.isoformat())} monthly"))
    y, q = today.year, []
    while len(q) < 2:
        for mo in (3, 6, 9, 12):
            qd = expiry_friday(third_friday(y, mo))
            if qd > monthly and len(q) < 2:
                q.append((qd, f"{fmt_d(qd.isoformat())} quarterly"))
        y += 1
    rows = []
    for d, label in sorted(cands + q):
        days = max((d - today).days, 1)
        iv = (vix if days <= 45 or not vix3m else vix3m) / 100
        rows.append({"exp": d.isoformat(), "move": round(100 * 0.8 * iv * math.sqrt(days / 365), 2), "label": label})
    return rows


# =============================================================================================
# BRIEFING
# =============================================================================================
def briefing(ev: dict, pd_: dict, extras: dict, today: date, page_mode: bool) -> str:
    R, X = ev["result"], ev["detail"]
    F, D, MAC = pd_["FRED"], pd_["DAILY"], pd_["MACRO"]
    E = pd_.get("extra", {})
    off = R["official"]
    asof = R["asof"]
    L = []
    L.append(f"MFAZA REGIME SIGNAL - {fmt_dw(today.isoformat())} {today.year} - data through {fmt_dw(asof)} close")
    L.append(f"REGIME: {off['regime'].upper()} {pct(off['p'])} - equity exposure {pct(off['exposure'])} "
             f"(week ending {fmt_d(off['week'])})")
    if R["provisional"]:
        P, pi = R["provisional"], X["prov_inputs"]
        L.append(f"Week to date ({P['days']} day{'s' if P['days'] > 1 else ''}): {P['regime']} {pct(P['p'])}, "
                 f"exposure {pct(P['exposure'])}. S&P avg {pi['spx']:,.0f}, VIX avg {pi['vix']:.1f}, "
                 f"real yield {signed(pi['rj'], 0, ' bp')}"
                 + (f", margin rollover {signed(pi['mg'], 1, ' pts')}" if X.get("use_mg") and pi.get("mg") is not None else ""))
    else:
        L.append("Week to date: no closes yet this week; the official reading stands.")
    V = X.get("vs_last")
    if V:
        L.append(f"Vs last run ({fmt_d(V['asof']) if V['asof'] else '?'}): {V['regime']} {pct(V['p'] or 0)}, exposure "
                 f"{pct(V['exposure'] or 0)} - {'regime unchanged' if V['same'] else 'REGIME CHANGED'}, "
                 f"exposure {signed(V['d_expo_pts'], 0, ' pts') if V['d_expo_pts'] else '+0 pts'}")
    else:
        L.append("Vs last run: no earlier run on file.")

    # closes
    if E.get("spx_close"):
        sc, sp, vc, vp = E["spx_close"], E["spx_prev"], E["vix_close"], E["vix_prev"]
        line = (f"S&P 500 {sc:,.2f} ({signed(100 * (sc / sp - 1), 2, '%')}) | VIX {vc:.2f} "
                f"({signed(100 * (vc / vp - 1), 1, '%')})")
        if extras.get("futures"):
            fl, fc = extras["futures"]
            line += f" | ES fut {fl:,.0f} ({signed(fc, 2, '%')})"
        L.append(line)
    A = X["alt"]
    L.append(f"{A.get('label', 'Without real-yield jumps')}: {A['regime']} {pct(A['p'])}, exposure {pct(A['exposure'])} "
             f"({'agrees' if A['agrees'] else 'DISAGREES'})")
    M = X.get("margin")
    if M:
        mon = lambda ym: datetime.strptime(ym, "%Y-%m").strftime("%b %Y")
        line = (f"Margin debt (FINRA, {mon(M['month'])}): ${M['md']:,.0f}bn, {signed(M['yoy'], 1, '%')} YoY "
                f"vs 12-mo peak {signed(M['peak12'], 1, '%')} = rollover {signed(M['input'], 1, ' pts')} (model input)")
        if M.get("ratio") is not None:
            line += (f"; margin debt / M2 {M['ratio']:.2f}% ({mon(M['ratio_month'])}; record {M['record']:.2f}%, "
                     f"{mon(M['record_month'])})")
        L.append(line)
    elif X.get("use_mg") is False and pd_.get("MARGIN") is None:
        L.append("Margin debt: FINRA data not available this run; four-input model used.")
    rr_now = X["shock"]["nowR"]
    rr_prev = D["prev"].get("rr")
    if rr_now is not None:
        wk = f", {signed(js_round((rr_now - rr_prev) * 100), 0, ' bp')} this week" if (D["d"] and rr_prev is not None) else ""
        L.append(f"10y real yield {rr_now:.2f}%{wk}")

    # VIX alert and curve
    if E.get("vix_close"):
        lv, pv = E["vix_close"], E["vix_prev"]
        lts, l9 = E.get("ts_close"), E.get("vix9d_close")
    else:  # page mode: same logic as the page
        dl = len(D["d"])
        lv = D["vix"][-1] if dl else D["prev"]["vix"]
        pv = D["vix"][-2] if dl > 1 else (D["prev"]["vix"] if dl == 1 else None)
        lts = last_nn(D["ts"]) if dl else D["prev"]["ts"]
        l9 = last_nn(D["vix9d"]) if dl else D["prev"].get("vix9d")
    jump = 100 * (lv / pv - 1) if pv else None
    trig = []
    if lv >= VIX_ALERT["level"]:
        trig.append(f"VIX {lv:.2f} >= {VIX_ALERT['level']}")
    if jump is not None and jump >= VIX_ALERT["jumpPct"]:
        trig.append(f"one-day jump +{jump:.0f}%")
    if lts is not None and lts >= VIX_ALERT["curve"]:
        trig.append(f"curve inverted {lts:.3f}")
    L.append(("VIX alert: ALERT - " + "; ".join(trig)) if trig else
             f"VIX alert: none (VIX {lv:.2f}; rule >= {VIX_ALERT['level']}, jump >= {VIX_ALERT['jumpPct']}%, "
             f"curve >= {VIX_ALERT['curve']:.2f})")
    if lts is not None:
        L.append(f"VIX curve {lts:.3f} - {'inverted' if lts >= 1 else 'contango'} (VIX {lv:.2f} vs VIX3M {lv / lts:.2f}); "
                 f"9-day/VIX {f'{l9 / lv:.2f}' if l9 else 'n/a'}")
    else:
        L.append("VIX curve: VIX3M not available for the latest close.")

    # SPY implied
    imp = extras.get("implied")
    if imp:
        L.append("SPY implied: +/-" + " | +/-".join(f"{r['move']:.1f}% {r['label']}" for r in imp["rows"]) +
                 f" ({extras.get('implied_src')}, SPY {imp['spot']})")
    elif extras.get("implied_fallback"):
        L.append("SPY implied (estimated from VIX/VIX3M): +/-" +
                 " | +/-".join(f"{r['move']:.1f}% {r['label']}" for r in extras["implied_fallback"]))

    # rates shock
    Sx, S = X["shock"], OUTLOOK_MODEL["shock"]
    usd_txt = "n/a" if Sx["dU"] is None else signed(Sx["dU"], 1, "%")
    L.append(f"Rates shock: {'ON' if Sx['on'] else 'OFF'} - vs week of {fmt_d(Sx['vs_week'])}: 2y {signed(Sx['d2'], 0, ' bp')} "
             f"to {Sx['now2']:.2f}%, 10y real {signed(Sx['dR'], 0, ' bp')} to {Sx['nowR']:.2f}%, dollar {usd_txt} "
             f"(triggers +{S['y2']} bp / +{S['real']} bp / +{S['usd']}%)")

    # outlook
    O = R["outlook"]
    sp = O["split"]
    L.append(f"3-month outlook: on {pct(sp[0])} / transition {pct(sp[1])} / off {pct(sp[2])} | "
             f"P(10%+ Nasdaq drawdown) {pct(O['pDD'])} | forward exposure {pct(O['exposure'])}")
    L.append(X["flip"])

    # credit, rates, forward views
    lat = E.get("latest") or {}
    bits = []
    if lat.get("hy"):
        hyw = pd_["HY"]["oas"][-1] if pd_["HY"]["oas"] else None
        bits.append(f"HY OAS {lat['hy'][1]:.2f}% ({fmt_d(lat['hy'][0])})" + (f", wk avg {hyw:.2f}%" if hyw else ""))
    elif pd_.get("HY", {}).get("oas"):
        bits.append(f"HY OAS {pd_['HY']['oas'][-1]:.2f}% (week of {fmt_d(pd_['HY']['d'][-1])})")
    if MAC.get("now", {}).get("y2") is not None:
        bits.append(f"2y {MAC['now']['y2']:.2f}%")
    if MAC.get("now", {}).get("y10") is not None:
        bits.append(f"10y {MAC['now']['y10']:.2f}%")
    if lat.get("dff"):
        bits.append(f"EFFR {lat['dff'][1]:.2f}%")
    if lat.get("usd"):
        bits.append(f"broad dollar {lat['usd'][1]:.1f} ({fmt_d(lat['usd'][0])})")
    if bits:
        L.append("Credit & rates: " + ", ".join(bits))
    rows = [(n, c) for n, c in FORWARD_VIEWS.items() if c]
    if rows:
        L.append(f"Forward views (as of {fmt_d(FORWARD_VIEWS_ASOF)}; edit FORWARD_VIEWS in hmm_regime.py):")
        for name, cfg in rows:
            live, txt = None, ""
            src = cfg.get("live")
            if src:
                if src[0] == "yahoo":
                    live = extras.get("live", {}).get(name)
                elif src[0] == "fred":
                    live = (lat.get(src[1].lower()) or (None, None))[1]
                elif src[0] == "treasury":
                    live = (MAC.get("now") or {}).get(src[1])
                if live is not None:
                    txt = src[2].format(live) + " now. "
            L.append(f"  {name}: {txt}{cfg.get('view', '')}")

    # model
    fz = X["fit"]
    rv = fz["regime_avg_vix"]
    L.append(f"Model: {fz['weeks']} weeks to {fmt_d(F['d'][-1])}, LL {fz['ll']} (best of {N_STARTS}); regime avg VIX "
             f"{rv[0]} / {rv[1]} / {rv[2]}; stay {pct(fz['stay'][0])} / {pct(fz['stay'][1])} / {pct(fz['stay'][2])}")
    for n in (E.get("notes") or [])[-3:]:
        L.append(f"Note: {n}")
    if E.get("stale"):
        L.append(f"Note: {E['stale']}")
    if page_mode:
        L.append("Source: data embedded in the saved page (check mode).")
    L.append("Model output, not investment advice.")
    return ascii_text("\n".join(L))


# =============================================================================================
# MAIN
# =============================================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Mfaza risk-on / risk-off regime detector (weekly HMM).")
    ap.add_argument("--out", default=".", help="folder for result.json, page_data.json, last_run.json")
    ap.add_argument("--asof", help="treat this date (YYYY-MM-DD, New York) as today")
    ap.add_argument("--start", default=HISTORY_START, help="history start (default %(default)s, as on the page)")
    ap.add_argument("--check-page", metavar="HTML", help="run on the data embedded in a saved copy of the page")
    ap.add_argument("--no-yahoo", action="store_true", help="skip the Yahoo extras (SPY implied, futures, Brent, gold)")
    ap.add_argument("--no-state", action="store_true", help="do not read or write last_run.json")
    a = ap.parse_args()

    today = date.fromisoformat(a.asof) if a.asof else today_new_york()
    os.makedirs(a.out, exist_ok=True)
    state_path = os.path.join(a.out, "last_run.json")

    if a.check_page:
        raw = page_data_from_html(a.check_page)
        pdata = {k: raw[k] for k in ("FRED", "DAILY", "MACRO", "HY")}
        pdata["MARGIN"] = raw.get("MARGIN")
        last_run = raw.get("LAST_RUN")
    else:
        log(f"today (New York) {today}; history from {a.start}")
        try:
            daily = load_daily(a.start, today)
            pdata = build_page_data(daily, a.start, today)
        except DataError as e:
            print(f"DATA UNAVAILABLE - {e}")
            print("No regime reading this run. Model output, not investment advice.")
            log(f"data unavailable: {e}")
            return 2
        last_run = None
        if not a.no_state and os.path.exists(state_path):
            try:
                last_run = json.load(open(state_path, encoding="utf-8"))
            except Exception as e:
                log(f"could not read last_run.json ({e})")
        # staleness: the latest close should be the last weekday before today (holidays aside)
        lc = date.fromisoformat(pdata["extra"]["last_close"])
        gap = np.busday_count(lc, today)
        if gap > 2:
            pdata["extra"]["stale"] = f"latest close is {fmt_dw(lc.isoformat())}, {gap} weekdays ago - check the data sources."

    ev = evaluate(pdata, last_run)

    extras = {}
    E = pdata.get("extra", {})
    vix_now = E.get("vix_close") or (pdata["DAILY"]["vix"][-1] if pdata["DAILY"]["d"] else pdata["DAILY"]["prev"]["vix"])
    ts_now = E.get("ts_close") or (last_nn(pdata["DAILY"]["ts"]) if pdata["DAILY"]["d"] else pdata["DAILY"]["prev"]["ts"])
    vix3m_now = E.get("vix3m_close") or (vix_now / ts_now if ts_now else None)
    if a.asof and today != today_new_york():
        a.no_yahoo = True          # Yahoo extras are live-only; skip them when replaying a past date
    if not a.check_page and not a.no_yahoo:
        log("Yahoo extras (optional)")
        extras = yahoo_extras(today)
    if not extras.get("implied"):
        extras["implied_fallback"] = implied_fallback(today, vix_now, vix3m_now)

    text = briefing(ev, pdata, extras, today, bool(a.check_page))
    print(text, flush=True)

    out = dict(ev["result"])
    out["detail"] = ev["detail"]
    out["generated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out["implied"] = extras.get("implied") or {"rows": extras.get("implied_fallback"), "src": "estimated from VIX/VIX3M"}
    with open(os.path.join(a.out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    page_out = {k: pdata[k] for k in ("FRED", "DAILY", "MACRO", "HY")}
    page_out["MARGIN"] = pdata.get("MARGIN")
    page_out["LAST_RUN"] = ev["result"]
    with open(os.path.join(a.out, "page_data.json"), "w", encoding="utf-8") as f:
        json.dump(page_out, f, default=float)
    if not a.check_page and not a.no_state:
        state = dict(ev["result"])
        state["asof"] = f"{today.isoformat()} (data through {ev['result']['asof']} close)"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
    log("done")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"SCRIPT ERROR - {type(e).__name__}: {e}")
        sys.exit(1)
