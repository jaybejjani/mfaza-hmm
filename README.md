# mfaza-hmm

Daily models for Mfaza Investment, run on Jay's Windows PC by Claude scheduled tasks.
Running locally means Yahoo Finance data comes from the PC's own connection
(Yahoo blocks cloud servers with HTTP 429).

| File | What it is |
|---|---|
| `rebound_engine.py` | Nasdaq pullback-rebound and cheap-vol call screen (the 7:47 ET task) |
| `hmm_regime.py` | HMM risk-on / risk-off regime detector: Python port of the Regime Signal Model page |
| `run_daily.ps1` | Windows runner: pulls the latest files from this repo, sets up a private Python environment, runs the job |
| `requirements.txt` | Python packages for both jobs |

## How a daily run works

1. The scheduled task downloads `run_daily.ps1` from this repo into the run folder on the PC.
2. `run_daily.ps1 -Job rebound` (or `-Job hmm`) pulls the latest script and `requirements.txt`,
   creates `.venv` the first time, updates packages and runs the script.
3. Results land in `out\` (rebound) or `out_hmm\` (hmm); `status\<job>.done` holds the exit code.

The hmm job writes `out_hmm\briefing.txt` (phone-sized text), `result.json` (this run's numbers),
`page_data.json` (weekly and daily data in the page's own shapes) and keeps `last_run.json` for
"change vs last run". Data come from Cboe and US Treasury daily files (the page's sources), FRED and
FINRA margin statistics;
`FRED_API_KEY` is optional. Check it against a saved copy of the page with
`python hmm_regime.py --check-page page.html`.

## History window and margin debt (since 30 Dec 2026)

The HMM is fitted on every week since 7 Dec 2007 (`HISTORY_START`), not just since Dec 2023: in a
walk-forward test over Dec 2010 - Dec 2026 this gave fewer regime switches, a smaller worst drawdown
(-17% vs -23%) and a higher Sharpe ratio (0.80 vs 0.66) than the 3-year window.


The HMM's fifth weekly input is the **margin-debt rollover**: FINRA margin debt's year-on-year growth
minus its highest YoY reading of the last 12 months, in points (0 = growth at its 12-month high,
negative = rolling over). Each week uses the latest month already published; a month counts from the
22nd of the following month (`MARGIN_PUB_DAY`), so the history has no look-ahead. Margin debt / M2
(FRED `M2SL`) is shown on the page for context only. The check model is the earlier four-input model
("Without margin debt"). If FINRA cannot be reached, the script falls back to the four-input model.

Exit codes: `0` ok, `2` market data unavailable, `3` Python/setup problem, `4` script missing from GitHub.

To change a model, push a new version here; the next daily run picks it up.

Model output, not investment advice.
