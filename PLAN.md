# Build Plan: Portfolio Factor Risk Tracker

## Decisions so far
- **Account:** IBKR, base currency **CAD**, mostly stocks + ETFs, a few non-US listings, occasional options.
- **Academic model:** FF5 + Momentum + Short-Term Reversal ("FF7"), with CAPM/FF3/Carhart/FF5/FF6 presets.
- **Extra factors (v1):** US industry factors from the 11 SPDR sector ETFs, orthogonalized vs. the academic factors.
- **Flexibility:** every factor is toggled/added in `config/factors.yaml` (and live in the dashboard sidebar).
- **Interface:** local Streamlit dashboard now; engine kept UI-independent so it can become a website later.
- **Currency approach:** regressions in USD (factors are USD); FX exposure reported separately; optional USD/CAD factor.

## Things you do by hand (not Claude Code)
- [ ] Install Claude Code: `curl -fsSL https://claude.ai/install.sh | bash` (or use the Code tab in the Claude desktop app).
- [ ] Make a folder `risk-tracker`, put `CLAUDE.md`, `PLAN.md`, and `config/factors.yaml` in it, then run `claude` inside it.
- [ ] (Phase 1b) In IBKR Client Portal, create an **Activity Flex Query** with the *Open Positions* section
      (XML format), and enable the **Flex Web Service** to get a token. Put the token and query ID in `.env`.
      Ask Claude Code to walk you through this if the menus are confusing.

## Phases
Start each phase by pasting its prompt. Use plan mode (Shift+Tab) so Claude proposes before it codes.

### Phase 0: Project setup
- [x] git repo, `.gitignore` (incl. `.env`, `data/cache/`), uv project, folder skeleton, empty test that passes
> Prompt: *Read CLAUDE.md and PLAN.md. Set up Phase 0: initialize git, a uv project with the dependencies
> listed in CLAUDE.md, the folder layout, .gitignore, a .env.example, and one passing placeholder test.
> Explain each step to me as you go.*

### Phase 1a: Data layer (manual positions first)
- [x] `positions.py` loads a hand-written `data/positions.csv` (symbol, exchange, currency, quantity)
- [x] `ticker_map.yaml` + logic to map IBKR symbols to price tickers (TSX names → `.TO`, etc.)
- [x] `prices.py`: adjusted closes + USD/CAD, cached to parquet
- [x] `french.py`: download + parse FF5/MOM/STREV daily, convert % → decimals, cached
- [x] `factors.py`: reads `factors.yaml`, builds the factor return matrix for enabled factors (all source types)
- [x] Print a summary: last available French date, date coverage per holding
- [x] Factor data toggle: Ken French vs. ETF proxies (current to yesterday; CMA/STREV dropped in ETF mode),
      ^IRX risk-free in ETF mode, proxy-quality table in the refresh summary
> Prompt: *Do Phase 1a from PLAN.md. Start with french.py and verify the dataset file names on the
> Ken French site. Then prices.py, then factors.py driven entirely by config/factors.yaml. I'll give you a
> sample positions.csv with a few of my holdings.*

### Phase 1b: IBKR Flex positions
- [x] Fetch the Flex statement with the token from `.env`, parse with `ibflex`, output the same table as the CSV loader
      (tested on a made-up statement; run `uv run python -m src.data.flex --check` once `.env` is filled in)
- [x] Compute weights as % of net liquidation value (CAD), with cash as a holding (+ reconciliation vs IBKR's NAV)
> Prompt: *Do Phase 1b. Add a Flex Query loader that returns exactly the same format as the CSV loader, so
> the rest of the code doesn't care where positions came from. Read-only: never touch orders.*

### Phase 2: Regression engine + sanity tests
- [x] OLS on excess returns, Newey-West SEs, alpha (annualized), betas, t-stats, R², n obs, stars
- [x] Per-holding regressions → portfolio exposures (weighted sum) + per-holding attribution table
- [x] Rolling betas
- [x] Sanity tests from CLAUDE.md (SPY, IWM, IWD vs IWF, MTUM, XLU) + synthetic-data tests
- [x] Short-history handling: flag, regress available data, optional proxy ticker (`short_history_proxies` in ticker_map.yaml)
- [x] Report command: `uv run python -m src.report` (portfolio) / `--tickers SPY IWM`
> Prompt: *Do Phase 2. Write the sanity tests first, then the engine, and show me the test results and the
> SPY/IWM regression tables when done.*

### Phase 3: Industry factors (orthogonalized)
- [x] Residualize `orthogonalize: true` groups vs. enabled academic factors
- [x] Test: toggling industry factors leaves academic betas unchanged
- [x] Collinearity diagnostics (condition number / VIF) + ridge toggle
> Prompt: *Do Phase 3 as described in CLAUDE.md's "Industry factors" section. Explain the
> orthogonalization to me in plain English with one example from my holdings.*

### Phase 4: Dashboard v1
- [x] Sidebar: model preset, per-factor toggles (grouped), window length, daily/weekly, refresh data
- [x] Overview: holdings, weights, USD vs CAD exposure, last factor-data date
- [x] Factor Regression tab: Sparkline-style table (betas, t-stat shading, stars, alpha, R²) + rolling-beta chart
- [x] Attribution: which holdings drive each factor exposure
> Prompt: *Do Phase 4. Build the Streamlit app as a thin layer over src/models; no calculations in app.py.*

### Phase 5: Correlation matrix
- [x] Holdings × holdings and holdings × factors, hierarchically clustered heatmap
- [x] Rolling correlation for any chosen pair
- [x] Flag highly correlated clusters ("these 4 names behave like one position")
- [x] Residual-correlation view (risk the factor model misses), opposite-pair hedges, circular-holding flag (holding is itself a factor input)

### Phase 6: Risk decomposition and hidden-risk flags
- [x] Portfolio variance split: factor vs. idiosyncratic; % of risk from each factor
- [x] Effective number of bets, beta-adjusted exposure, FX contribution to CAD-terms volatility
- [x] Historical stress replays with current weights (Mar 2020, 2022 rates, Aug 2024 carry unwind, Jan 2025 DeepSeek)

### Phase 7: Nice-to-haves
- [x] Options: delta-adjusted weights from the Flex positions (implied vol from the Flex price, Black-Scholes delta,
      intrinsic-delta fallback flagged)
- [x] Daily snapshot of exposures saved over time → "exposure drift" chart (`uv run python -m src.snapshot`, Drift tab)
- [x] Turn on themes / ETF proxies / macro factors from the registry (each verified end to end; also fixed Yahoo FX date alignment)
- [x] Website version, part 1: read-only FastAPI JSON API over the engine (`src/api.py`)
- [ ] Website version, part 2: a web front end on the API (framework to be chosen)

### Phase 8: Easier input for people not on IBKR
- [x] Manual entry: tickers with % weights or dollar values, FX toggle for the values' currency, weights short
      of 100% = cash; editable grid, paste lines, Check & save against Yahoo (`data/holdings.yaml`)
- [x] Screenshot / PDF import with Claude (structured output), reviewed in the editor; total-mismatch and
      low-confidence flags
- [x] London (pence) prices divided by 100 in weights
- [ ] Broker CSV import presets (Questrade, Wealthsimple, Schwab, Fidelity, ...) via a YAML column mapping
- [x] Revisit a "hybrid" factor mode: French data, with the lagged months estimated from ETF proxies.
      Worth it only for factors whose proxies track well. Nov 2026 daily correlations vs. French:
      MKT 1.00, SMB 0.95, HML 0.80, MOM 0.71, RMW 0.31. Built: `hybrid` mode, strong proxies only (corr >= 0.75)
