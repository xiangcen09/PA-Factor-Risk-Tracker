# Portfolio Factor Risk Tracker

A personal, **read-only** risk tool for an IBKR account. It estimates factor exposures
(Fama-French 5 + Momentum + Short-Term Reversal, plus US industry factors), shows a
correlation matrix, and flags hidden concentration risk. Inspired by Sparkline Capital's
ETF factor regression / correlation views. The phased roadmap is in `PLAN.md`.

## Working agreement (how to work on this project)
- The user reads Python but prefers that you write the code.
- Before writing code for anything non-trivial, give a short plain-English plan and wait for an OK.
- After each change, explain in 2–4 sentences what you changed, why, and how to run or check it.
- Keep code simple and readable over clever. Short functions, clear names, comments that explain
  the *finance* reasoning (why), not just the mechanics.
- Work in small steps. Run the tests after every change. Commit to git after each working step
  with a clear message.
- When you finish a step in `PLAN.md`, tick its checkbox.
- If something is ambiguous about the finance/methodology, ask instead of guessing.

## Hard rules
- **Never place, modify, or cancel orders.** This tool only reads positions and prices.
- Secrets (IBKR Flex token, query ID) live in `.env` only. `.env` must be in `.gitignore`.
  Never print secrets or hardcode them.
- **No hardcoded factor lists anywhere in the code.** Every factor, factor group, and model preset
  comes from `config/factors.yaml`. Adding or removing a factor must be a YAML-only change with
  no Python edits. If a new factor needs a new *kind* of data source, add a source type once,
  generically, and then it works for any factor of that type.
- Keep the computation engine (`src/data`, `src/models`) completely separate from the UI
  (`src/app.py`). The engine must not import Streamlit. I plan to turn this into a website later,
  so the UI should be swappable.
- Cache every download to `data/cache/` as parquet, with a refresh option. Don't re-download
  on every dashboard load.

## Tech stack
- Python 3.11+, managed with `uv` (`uv add <pkg>`, `uv run ...`). Ask before adding new dependencies.
- pandas, numpy, statsmodels (OLS + Newey-West), pyyaml, yfinance, ibflex (IBKR Flex XML),
  plotly, streamlit, scipy (clustering), pytest.

## Project layout
```
config/factors.yaml     # factor registry + model presets + factor data modes (the on/off switches)
config/settings.yaml    # windows, base currency, positions source, paths
config/ticker_map.yaml  # IBKR symbol -> price ticker overrides, exchange suffixes, short-history proxies
config/stress_scenarios.yaml  # historical stress windows
src/data/positions.py   # load holdings: manual CSV or IBKR Flex (same table)
src/data/flex.py        # IBKR Flex Query download + parse (read-only)
src/data/prices.py      # daily adjusted-close prices + FX rates (the only yfinance module)
src/data/french.py      # Ken French factor downloads
src/data/factors.py     # builds the factor return matrix from the registry (all source types)
src/data/returns.py, refresh.py, snapshots.py, cache.py
src/models/regression.py, orthogonalize.py, collinearity.py
src/models/exposures.py # per-holding betas -> portfolio exposures + attribution (options delta-adjusted)
src/models/options.py   # implied vol + Black-Scholes delta
src/models/risk.py      # correlations, variance decomposition, effective bets, FX split
src/models/stress.py, risk_report.py, snapshot.py, tables.py
src/models/analysis.py  # the single entry point every UI calls
src/app.py              # Streamlit dashboard (display only)
src/api.py              # read-only JSON API (FastAPI)
src/report.py, snapshot.py  # command-line report and snapshot
tests/
```

## Methodology (follow this unless I say otherwise)
**Returns**
- Daily simple returns from adjusted closes (total return, dividends included).
- Regress **excess** returns: asset return minus the daily risk-free rate (`RF` from the French files).
  French factors are already long-short (excess) returns, so don't subtract RF from them.
- French files are in percent. Convert to decimals on load.

**Holdings-based synthetic portfolio (core design)**
- Use **today's** weights applied to each holding's return history. Do not regress the account's
  realized NAV history as the main view, because trades and deposits mix into it.
- Regress each holding separately, then portfolio beta = sum(weight × holding beta). This is
  equivalent to regressing the synthetic portfolio, and it gives per-holding attribution
  ("which names drive my momentum exposure").
- Weights are % of net liquidation value. Shorts are negative weights. Cash is a holding with zero beta.
- Options (later): use delta-adjusted notional (delta × multiplier × qty × underlying price) as the weight.

**Regression outputs**
- OLS with Newey-West (HAC) standard errors, 5 lags for daily data.
- Report: annualized alpha (daily alpha × 252), beta per factor, t-stat per beta, R², number of observations.
- Significance stars: `*` for |t| ≥ 1.96, `**` for |t| ≥ 2.58.
- Default window: trailing 252 trading days. Support a configurable window and a weekly-return option.
- Rolling betas: same regression on a rolling window (default 126 days), for time-series charts.
- Short history (IPOs, spinoffs, new ETFs): never drop silently. Below `min_observations` (126 days /
  52 weeks), flag the holding and regress the data available. If a proxy is set in
  `short_history_proxies` (`config/ticker_map.yaml`), use the proxy's betas instead. Below
  `absolute_min_observations` (30), the holding can't be regressed: beta counts as 0, flag it, and report
  the uncovered weight. Goal: the exposure snapshot covers the whole portfolio.
- Weekly option: 104-week window, 2 Newey-West lags, minimum 52 weeks, 52-week rolling window.

**Industry factors: orthogonalize them**
- Sector ETFs correlate 0.7–0.9 with the market. Putting them raw next to MKT makes the betas unstable.
- For each group with `orthogonalize: true`, regress each factor's excess return on the *currently
  enabled* academic factors (same window) and use the **residual** as the factor return.
  Because these residuals are orthogonal to the academic factors, turning industry factors on or off
  doesn't change the academic betas (Frisch–Waugh). Write a test that checks this.
- Industry residuals can still be collinear with each other. Compute the condition number / VIFs.
  If they're high, warn in the dashboard and offer a ridge-regression toggle (sklearn-free is fine:
  closed-form ridge in numpy).
- Ridge penalizes only the orthogonalized factors (dimensionless penalty 0.1 in `settings.yaml`), so academic
  betas stay unchanged with ridge on. Penalized betas get no t-stats/stars.
- Rolling betas residualize inside every rolling window, so toggling sectors never moves academic rolling betas.
- Toggling sectors leaves academic *betas* unchanged, not their t-stats: sectors soak up noise, so the same
  betas become more precise. Explain this when t-stats change.

**Correlations and concentration**
- Same window, frequency and return series as the exposures (a proxied holding uses its proxy's returns).
- Two views: total returns, and residual returns after each holding's factor exposures (shared risk the
  model misses). Holdings × factors always uses total returns vs. the regression's (orthogonalized) factors.
- Clusters: average-linkage on 1 − correlation, cut so a group's average pairwise correlation is ≥ the
  threshold (0.7 total, 0.5 residual, in `settings.yaml`). Report members, average/weakest pair, combined weight.
- Flag a holding that is itself a factor input (e.g. holding XLU with an XLU factor): its fit is circular.

**Risk decomposition and stress tests**
- Variance split from the synthetic-portfolio regression: factor = b'Σb, specific = total − factor; per-factor
  and per-holding shares are Euler contributions (can be negative = hedge).
- Effective bets: by weight (1/Σw²) and by risk (Meucci PCA entropy). Beta-adjusted exposure uses
  `market_factor` from `factors.yaml`.
- CAD-terms vs FX-neutral (hedged) volatility and return run to the latest price date with today's weights;
  report the FX share of variance.
- Stress replays come from `config/stress_scenarios.yaml`: actual (or proxy) close-to-close returns with today's
  weights, in CAD and USD, plus factor-implied (today's betas on raw factors via `to_raw_betas`). Holdings
  without history fall back to factor-implied and are named.

**Currency: base currency is CAD**
- The factors are USD, so run factor regressions on **USD returns**. Convert CAD-listed holdings'
  returns to USD with the daily USD/CAD rate.
- Report FX exposure separately: % of the portfolio in USD-denominated assets = unhedged USD exposure
  for a CAD investor. Also show portfolio return/volatility in CAD terms.
- An optional `USDCAD` factor exists in the registry (off by default) for a "CAD-terms" regression view.
- Non-US listings (TSX, etc.) will have lower R² against US factors. That's expected; show it.
  Their closes are at different times / holidays than NYSE: align on common dates, and note that
  the weekly-return option is more robust for them.

**Data notes**
- Ken French data lags by 1–3 months. Always show the last available factor date in the dashboard.
- Factor data toggle (`factor_data_modes` in `factors.yaml`): `french` (default) or `etf` proxies.
  ETF mode is current to yesterday and uses ^IRX as the risk-free rate, but its betas are not on the
  French scale (diluted, not market-neutral). Factors with no proxy (CMA, STREV) are dropped there;
  always tell the user which factors were dropped.
- `hybrid` mode: French data where it exists; after the last French date, factors whose proxy has full-overlap
  correlation ≥ `min_proxy_correlation` (0.75) are estimated as a + b × proxy (fitted on the last 504 overlapping
  days) and the risk-free rate is spliced to ^IRX. Others are dropped. Always say which values are estimates.
  Truncate regression windows to the overlap of factor and price data.
- Verify French dataset file names against the data library page instead of assuming. Download the
  zipped CSVs directly and parse them (strip whitespace from column names, e.g. `"Mom   "`).
  Don't rely on pandas-datareader if it's broken with the installed pandas.
- yfinance is unofficial and can break or rate-limit: wrap it in one module, retry gently, cache aggressively.
- Yahoo FX ("=X") bars are labeled with the session they open, so the value labeled D is the previous
  session's close. `prices.align_fx_to_session` shifts them back; checked by FXC vs CAD=X and RY.TO vs RY tests.
- Exposure snapshots (`data/snapshots/`, gitignored): one per day per settings; the dashboard auto-saves only on
  default settings; `src.snapshot` can be scheduled. Tests redirect them via `RISK_TRACKER_SNAPSHOTS`.
- Positions sources: `csv` (quantities), `flex` (IBKR), `holdings` (manual entry in `data/holdings.yaml`: % weights or
  dollar values with a values-currency FX toggle; converted to quantities at today's prices/FX in
  `src/data/holdings.py`). Every source must produce the same standard positions table. Tests redirect the
  holdings file via `RISK_TRACKER_HOLDINGS`.
- Screenshot/PDF import (`src/data/screenshot.py`) uses the Claude API with a strict JSON schema; results are only
  ever loaded into the editor for review, never analyzed directly. Tests use a fake client: never spend API money in
  tests.
- Yahoo quotes some exchanges in minor units (London GBp): divide by `listing_currency(...)[1]` for prices in money.

## Testing (must pass before anything is "done")
Sanity checks against known ETFs with the FF5+MOM+STREV model on recent data:
- SPY: MKT beta ≈ 1.0 (0.95–1.05), R² > 0.95
- IWM: SMB beta clearly positive
- IWD (value) vs IWF (growth): IWD's HML beta > IWF's HML beta
- MTUM: MOM beta positive
- XLU: MKT beta < 1
- Toggling industry factors on/off leaves academic betas unchanged (orthogonalization test)
- Portfolio beta equals the weighted sum of holding betas
Also add unit tests on small synthetic data where the true betas are known.

## Commands
- Run dashboard: `uv run streamlit run src/app.py`
- Run tests: `uv run pytest` (offline). Internet tests incl. ETF sanity checks: `uv run pytest -m network`
- Regression report: `uv run python -m src.report` (portfolio) or `--tickers SPY IWM`;
  options `--model FF3`, `--factor-data etf|hybrid`, `--frequency weekly`, `--exclude-groups industry`, `--ridge`
- Save today's exposure snapshot: `uv run python -m src.snapshot` (add `--no-refresh` to skip downloading)
- Check the IBKR Flex connection: `uv run python -m src.data.flex --check` (setup: `docs/ibkr_flex_setup.md`)
- JSON API: `uv run uvicorn src.api:app --host 127.0.0.1 --port 8600` (docs at `/docs`)
- Refresh data cache: `uv run python -m src.data.refresh` (add `--cached` to only print the coverage summary,
  `--factor-data etf` to summarize with ETF proxy factors)
