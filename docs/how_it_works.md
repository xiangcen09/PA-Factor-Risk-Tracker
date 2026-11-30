# Portfolio Factor Risk Tracker: how it works and how to read it

This guide explains what the tool measures, how each number is calculated, and how to interpret what
you see in the dashboard. You don't need to read the code to follow it.

**Contents**
1. [What the tool does](#1-what-the-tool-does)
2. [The pipeline at a glance](#2-the-pipeline-at-a-glance)
3. [Where the data comes from](#3-where-the-data-comes-from)
4. [The factors](#4-the-factors)
5. [Preparing returns](#5-preparing-returns)
6. [The regression, holding by holding](#6-the-regression-holding-by-holding)
7. [Orthogonalizing the sector factors](#7-orthogonalizing-the-sector-factors)
8. [From holdings to the portfolio: exposures and attribution](#8-from-holdings-to-the-portfolio-exposures-and-attribution)
9. [Correlations and hidden concentration](#9-correlations-and-hidden-concentration)
10. [Risk decomposition, currency risk and stress replays](#10-risk-decomposition-currency-risk-and-stress-replays)
11. [Snapshots and drift](#11-snapshots-and-drift)
12. [Reading the dashboard, tab by tab](#12-reading-the-dashboard-tab-by-tab)
13. [Interpreting the numbers: rules of thumb](#13-interpreting-the-numbers-rules-of-thumb)
14. [Limitations](#14-limitations)
15. [Glossary](#15-glossary)
16. [Commands and where settings live](#16-commands-and-where-settings-live)

---

## 1. What the tool does

The tool answers one question: **what is my portfolio really exposed to?**

A list of 30 stocks doesn't tell you much about risk. The tool breaks the portfolio down into a
small number of well-understood drivers, called **factors**: the market, small vs. large companies,
cheap vs. expensive stocks, momentum, sectors, and so on. For your current holdings it then reports:

- **Exposures (betas):** how much the portfolio moves when each factor moves.
- **Attribution:** which holdings create each exposure ("which names drive my momentum exposure?").
- **Hidden concentration:** groups of holdings that behave like one position, and how many
  independent bets you really have.
- **Risk sources:** how much of your volatility comes from each factor, from stock-specific moves,
  and from currency.
- **Stress replays:** what today's portfolio would have done in past crises.

It is **read-only**. It reads positions and prices; it never places, modifies or cancels orders.
It describes the risk you hold *today*. It does not forecast returns or recommend trades.

---

## 2. The pipeline at a glance

```
Positions (IBKR Flex or CSV)
   │  today's quantities, cash per currency, options
   ▼
Prices and FX (Yahoo) ──► daily returns in USD ──► minus the T-bill rate = excess returns
   │                                                       │
Factors (Ken French / ETF proxies / hybrid) ───────────────┤
   │  sectors orthogonalized against the academic factors   │
   ▼                                                       ▼
            One regression per holding (trailing 1-year window)
                                │  alpha, betas, t-stats, R²
                                ▼
   Today's weights × holding betas ──► portfolio exposures + attribution
                                │
         ┌──────────────────────┼──────────────────────┐
         ▼                      ▼                      ▼
   Correlations and      Risk decomposition,     Stress replays and
   clusters              effective bets, FX      daily snapshots
                                │
                                ▼
                  Dashboard, text report, JSON API
```

The key design choice: **today's weights are applied to each holding's own price history.** The
tool does *not* regress your account's actual past returns. Those mix in trades, deposits and
positions you no longer hold, so they would describe a portfolio you no longer own. How long you've
held a name doesn't matter. What matters is how that name has behaved.

---

## 3. Where the data comes from

| Data | Source | Notes |
|---|---|---|
| Positions | `data/positions.csv` (default), manual entry (`data/holdings.yaml`), or an IBKR Flex Query | Quantities, or % weights / dollar values that are converted to quantities at today's prices and exchange rates. Flex is a read-only report. A screenshot import reads holdings with Claude for you to review. |
| Prices | Yahoo Finance (via yfinance) | **Adjusted** closes, so dividends and splits are included (total return). |
| FX rates | Yahoo Finance (`CAD=X`, `JPY=X`, ...) | Units of currency per 1 USD. Yahoo dates FX values a day late; the tool shifts them back to the right session. |
| Academic factors | Ken French data library | Research-standard factor returns. **Published with a 1–3 month lag.** |
| ETF factor proxies | Yahoo Finance | Current to yesterday, but approximate (section 4). |
| Risk-free rate | Ken French `RF`, or the 13-week T-bill yield (`^IRX`) | Depends on the factor data mode. |

Everything downloaded is cached in `data/cache/`, so the dashboard doesn't re-download on every load.
"Refresh data" (or `uv run python -m src.data.refresh`) fetches fresh copies.

**IBKR's NAV vs. the tool's NLV.** With the Flex source, the Overview compares IBKR's own net asset
value with the net liquidation value the tool computes from the latest closes. A gap under about 2% is
timing; a bigger gap usually means a symbol maps to the wrong price ticker (fix it in
`config/ticker_map.yaml`).

---

## 4. The factors

A **factor** is a return series that represents one source of risk. Most are "long–short": the return
of one group of stocks minus another, so they capture a *difference* in behavior rather than the
market's direction.

### Academic factors (Fama–French 5 + Momentum + Short-Term Reversal, "FF7")

| Factor | What it is | Positive beta means the holding behaves like... |
|---|---|---|
| **MKT** | US stock market minus T-bills | the market (1.0 = moves one-for-one with it) |
| **SMB** (size) | small companies minus big companies | a small-cap stock |
| **HML** (value) | cheap (high book-to-market) minus expensive | a value stock; negative = growth stock |
| **RMW** (profitability) | robustly profitable minus weakly profitable | a profitable, "quality" company |
| **CMA** (investment) | conservative investors minus aggressive investors | a company that invests and grows its assets slowly |
| **MOM** (momentum) | last year's winners minus losers | a recent winner |
| **STREV** (short-term reversal) | last month's losers minus winners | something that tends to bounce back after a bad month |

Model presets switch on subsets: **CAPM** (MKT only), **FF3**, **Carhart** (FF3 + MOM), **FF5**,
**FF6** and **FF7** (all seven, the default).

### Industry factors (the 11 SPDR sector ETFs)

XLB materials, XLC communication services, XLE energy, XLF financials, XLI industrials, XLK
technology, XLP consumer staples, XLRE real estate, XLU utilities, XLV health care and XLY consumer
discretionary. These are **orthogonalized** before use (section 7), so a sector beta means "exposure
to that sector *beyond* what the academic factors already explain."

### Optional extra factors (off by default)

Themes (SEMIS = semiconductors via SMH, DEFENSE = aerospace and defense via ITA), macro (DURATION =
long Treasuries via TLT, CREDIT = high-yield minus Treasuries) and USD/CAD. Turn them on in the
sidebar.

### Three factor data modes

| Mode | What you get | Trade-off |
|---|---|---|
| **Ken French** (default) | The research-standard factors | Stops 1–3 months ago; regressions end on the last published date. |
| **ETF proxies** | Factors built from ETFs (e.g. size = IWM − IWB), current to yesterday | Approximate. Betas are **not on the French scale**. CMA and STREV have no proxy and are dropped. |
| **Hybrid** | French data where it exists; after that, MKT, SMB and HML are *estimated* from their ETF proxies | Current and on the French scale, but the most recent months are estimates. Factors with weak proxies (MOM, RMW) and none (CMA, STREV) are dropped. |

How closely each proxy tracks its French factor (daily correlation since 2015): MKT 1.00, SMB 0.95,
HML 0.80, MOM 0.71, RMW 0.31. In hybrid mode, the estimate is `a + b × proxy`, where `a` and `b` are
fitted on the last two years of overlap so the estimates stay on the French scale.

Every factor, group and preset is defined in `config/factors.yaml`. Adding a factor is a YAML-only
change.

---

## 5. Preparing returns

1. **Daily simple returns** from adjusted closes, measured between each security's own consecutive
   trading days. If a Toronto stock didn't trade on a Canadian holiday, the next day's return
   covers both days. That's the true move.
2. **Everything is converted to USD**, because the factors are USD returns. A CAD-listed stock's USD
   price is its CAD price divided by CAD per USD, so its USD return includes the currency move.
3. **Excess returns:** the holding's return minus that day's risk-free (T-bill) rate. Factors are
   already excess returns, so nothing is subtracted from them.
4. **The window:** the trailing **252 trading days** (about one year) ending on the last date for which
   every active factor has data. In Ken French mode that's the last French date, not today.
5. **Weekly option:** returns compounded into Friday-ending weeks, with a **104-week** (two-year)
   window. Use it for non-US listings. A Tokyo or Toronto stock closes at a different time than New
   York, which blurs same-day moves; weekly returns remove most of that.

---

## 6. The regression, holding by holding

For each holding, the tool fits this equation over the window:

```
excess return(t) = alpha + β_MKT × MKT(t) + β_SMB × SMB(t) + ... + β_XLY × XLY(t) + error(t)
```

It's an ordinary least squares (OLS) regression: it finds the alpha and betas that make the squared
errors as small as possible.

### What each output means

| Output | Meaning | How to read it |
|---|---|---|
| **Beta** (per factor) | How much the holding moves per 1-unit move in that factor | MKT β = 1.2: a 1% market move comes with a 1.2% move in the holding, all else equal. |
| **t-stat** | The beta divided by its standard error: how far from zero it is, relative to its uncertainty | Bigger \|t\| = more confidence the exposure is real. |
| **Stars** | `*` \|t\| ≥ 1.96 (95% confidence), `**` \|t\| ≥ 2.58 (99%) | No star = can't be distinguished from zero. |
| **Alpha** (annualized) | The average return the factors don't explain, × 252 (or × 52 weekly) | Mostly luck over one year (section 13). |
| **R²** | Share of the holding's daily variance the factors explain | 0.95 for an index ETF, often 0.2–0.6 for single stocks. |
| **n** | Observations used | Fewer than the window means a short history or missing days. |

### Newey–West standard errors

Daily returns have streaks of high and low volatility, and some autocorrelation. Plain OLS ignores
that and makes t-stats look too good. The tool uses **Newey–West (HAC)** standard errors, with 5 lags
for daily data and 2 for weekly, so the t-stats and stars are honest. The betas themselves are the same
as plain OLS; only their uncertainty changes.

### Short histories (IPOs, spinoffs, new ETFs)

| Days of data in the window | What happens | Flag |
|---|---|---|
| 126 or more | Regressed on its own data | `ok` |
| Under 126, proxy assigned | Uses the proxy's betas (`short_history_proxies` in `config/ticker_map.yaml`) | `proxy` |
| Under 126, no proxy | Regressed on the data it has; betas are noisy | `short_history` |
| Under 30 | Too little to regress; beta counted as 0 | `not_regressed` |

Nothing is dropped silently. Flagged names show in the Overview, and "Weight without betas" tells you
how much of the portfolio has no exposure estimate.

### Rolling betas

The same regression is repeated over a moving 126-day (or 52-week) window, one result per day. This
shows how a holding's or the portfolio's exposures have drifted over time, **with today's weights held
fixed**.

### Ridge (optional)

Ridge regression adds a penalty that pulls betas toward zero. It's useful when factors overlap so
much that their betas become unstable. The tool penalizes **only the sector factors**, so academic
betas are unchanged. With the default penalty of 0.1, a sector beta that doesn't overlap with anything
shrinks by about 9%; overlapping ones shrink more. Ridge betas are deliberately biased, so they have
**no t-stats** (shown as n/a).

### Collinearity check

When two factors move almost together, the regression can't tell them apart and both betas become
unreliable. The tool reports:

- **VIF** (variance inflation factor) per factor: how much that beta's uncertainty is inflated by
  overlap with the others. 1 means no overlap; above **10** triggers a warning.
- **Condition number** for the whole factor set: above **30** triggers a warning.

If you see a warning, turn on ridge or switch some of the overlapping factors off.

---

## 7. Orthogonalizing the sector factors

**The problem.** The tech ETF moves about 0.85 with the market. Put raw XLK next to MKT and the
regression can't tell "this stock rose because the market rose" from "this stock rose because tech
rose." The two betas take credit from each other and swing around.

**The fix.** For each sector, the tool asks: on each day, how much of the sector's move would the
academic factors have predicted? It subtracts that and keeps only the **surprise** (the residual).
"XLK" in the regression therefore means *tech's move beyond what market, size, value, momentum etc.
already explain*. The residual is computed on exactly the same dates as the regression, and inside
every rolling window for rolling betas.

**The guarantee.** Because the residuals are uncorrelated with the academic factors, switching sectors
on or off **leaves the academic betas exactly unchanged** (the Frisch–Waugh–Lovell theorem). The
tests check this on real data.

**What does change: t-stats.** Sectors explain extra noise, so the same betas get measured more
precisely and their t-stats usually rise. That's expected, not a contradiction.

**Example (sample portfolio, Sept 2026):** XOM's market beta was −0.25 with or without sector
factors. Adding the energy residual (XLE beta +1.04, t = 29) raised R² from 0.15 to 0.85. The
honest description changes from "an anti-market value stock with lots of noise" to "an energy bet."

---

## 8. From holdings to the portfolio: exposures and attribution

### Weights

- **Market value** = quantity × latest close, converted to CAD at today's exchange rate. (London prices
  are quoted in pence and are divided by 100 first.)
- **Manual entry** is converted to quantities first. A weight becomes weight × portfolio size in CAD; a
  dollar value is converted from the currency it was entered in (the FX toggle) into the holding's listing
  currency at today's rate. Either is then divided by the latest price. Weights short of 100% become cash,
  so the analysis then works exactly as with share counts.
- **Net liquidation value (NLV)** = the sum of all market values, including cash. Shorts count as
  negative.
- **Weight** = exposure ÷ NLV. For stocks and cash, exposure equals market value.
- **Cash** is a holding with **zero beta**, so it simply dilutes exposures. Foreign cash still carries
  currency risk.
- **Options** are delta-adjusted. An option counts as `delta × multiplier × quantity` shares of its
  underlying and carries the underlying's betas; its premium counts toward NLV. Delta comes from
  Black–Scholes, with implied volatility backed out from IBKR's mark price. If that fails (for
  example, a stale quote), delta falls back to 1 or 0 by moneyness and the option is flagged.

### Portfolio exposure = weighted sum of holding betas

```
portfolio β_factor = Σ (weight_i × β_factor,i)
```

Because OLS is linear, this is the same answer as regressing the whole portfolio at once, but it also
tells you where each exposure comes from.

### Attribution

The attribution table is just the pieces of that sum: **weight × beta** for each holding and factor.
Each column adds up to the portfolio's exposure to that factor. For example, if the portfolio's MOM
exposure is −0.24 and one holding contributes −0.15, that holding drives most of it.

### The two "portfolio" rows

| Row | How it's computed | Use it for |
|---|---|---|
| **Weighted sum of holdings** | Σ weight × beta, each holding on its own dates | Your headline exposures |
| **Synthetic portfolio regression** | Today's weights applied to the holdings' return histories, regressed as one series | R², t-stats, alpha for the portfolio as a whole |

They match closely when every holding has a full history. The synthetic regression can only use dates
when **every** holding traded, though. A recent IPO therefore shortens it (look at its `n`) and the two
rows can then differ a lot. In that case, trust the weighted-sum row.

---

## 9. Correlations and hidden concentration

All correlations use the same window, frequency and return series as the regressions.

### Two views

- **Total returns:** raw co-movement. The market dominates, so most US stocks correlate 0.3–0.6.
- **Residual returns (after factors):** what's left of each holding after removing its factor
  exposures. If two names still move together here, they share a risk **your factor model doesn't
  capture**, which is the truly hidden concentration.

### The heatmaps

Holdings are **clustered**: names that move together are placed next to each other, so blocks of
color show groups. Blue is positive, red negative, gray zero, on a fixed −1 to +1 scale. The holdings ×
factors heatmap uses total returns against the regression's factors (sectors orthogonalized), so it
lines up with the beta table.

### Flags

- **"These names behave like one position":** a group whose average pairwise correlation is at least
  **0.7** (total) or **0.5** (residual). The flag shows the average, the weakest pair and their combined
  weight.
- **Opposite pairs:** strongly negative correlation, meaning they partly hedge each other.
- **Circular holding:** a holding that is itself a factor input (e.g. holding XLU while XLU is a
  factor). Its R² near 1 is by construction, not a sign of diversification.

A note on timing: daily correlations understate co-movement between US and non-US listings, because
the markets close at different times. Weekly returns fix most of that.

---

## 10. Risk decomposition, currency risk and stress replays

### Where the risk comes from

Using the synthetic portfolio regression:

```
total variance = factor variance + specific variance
factor variance = b' Σ b      (b = portfolio betas, Σ = factor covariance matrix)
```

- **From factors / stock-specific:** the split of total variance. A high specific share means your
  risk is mostly in individual names, not in broad themes.
- **Each factor's share of risk** uses the Euler method: `β_k × cov(factor_k, portfolio's factor
  part) ÷ total variance`. The shares add up to the factor share. **A negative share means that factor
  offsets the others**, i.e. a hedge.
- **Each holding's share of risk** uses the same idea: `w_i × cov(r_i, portfolio) ÷ variance`. A name
  whose risk share is far above its weight is volatile, or moves with the rest of the portfolio.

Volatility is annualized, in USD terms, as excess return over T-bills.

### Effective number of bets

- **By weight:** `1 ÷ Σ weight²`. Ten equal positions = 10, ignoring correlation.
- **By risk** (Meucci's method): splits the portfolio into uncorrelated components and counts how
  evenly risk spreads across them. Ten names that move as one ≈ 1.

**The gap between the two is the hidden concentration.** For example, 10 holdings but 4.1 bets by risk.

### Exposure in dollars

- **Gross exposure** = Σ |weights| of non-cash holdings. **Net exposure** = longs minus shorts.
- **Beta-adjusted exposure** = market beta × NLV: "the portfolio moves like this much of the US
  market." A long/short book can be 150% gross but only 40% beta-adjusted.

### Currency risk in CAD terms

The portfolio's volatility and trailing return **in CAD**, compared with an **FX-neutral** version
where every holding is measured in its own currency (as if the currency risk were fully hedged,
ignoring hedging costs).

- **FX share of variance:** positive means currency moves add risk; negative means they offset stock
  moves. For a CAD investor, the USD often rises when stocks fall, which cushions selloffs.
- This section runs to the **latest price date**, because it needs no factor data. That's a different
  window from the factor decomposition; both dates are labeled.

### Stress replays

Each scenario in `config/stress_scenarios.yaml` (COVID 2020, the 2022 rate shock, the Aug 2024 yen
carry unwind, the Jan 2025 DeepSeek shock) is replayed with **today's weights**:

- **Actual:** what today's holdings really did between the start and end dates (close to close), in CAD
  and in USD. A holding that didn't exist yet uses its proxy if one is set; otherwise it falls back to
  its factor-implied return and is named in "Filled in."
- **Factor-implied:** today's betas × the factors' actual moves in that period. It ignores alpha and the
  T-bill return.

**Reading the gap:** if actual ≈ factor-implied, your factor exposures explain how the portfolio
behaves in a crisis. A big gap means stock-specific moves dominated, so that crisis would have hit you
differently than your betas suggest. The "by holding" detail shows which names drove it.

---

## 11. Snapshots and drift

Rolling betas hold today's weights fixed and look backward. **Snapshots** record what your *actual*
portfolio looked like on each day: exposures, volatility, effective bets, weights and currency mix.
The Drift tab charts them, so you see the effect of your trades as well as of markets.

- The dashboard saves **one snapshot per day** when it opens on its **default settings**. Experiments
  with other settings don't pollute the history.
- `uv run python -m src.snapshot` saves one from the command line. Schedule it (Windows Task Scheduler)
  so you never miss a day.
- Snapshots live in `data/snapshots/`. Git ignores this folder, because the files contain your
  holdings.

---

## 12. Reading the dashboard, tab by tab

**Always at the top:** the model, factor data mode, frequency and window, plus **how far the factor
data runs** (Ken French lags 1–3 months). In hybrid mode, a warning says which recent values are
estimates.

**Sidebar:** positions source, model preset, factor data mode, daily/weekly, window length, ridge,
individual factor checkboxes (grouped as in `factors.yaml`), and "Refresh data."

| Tab | What's there | Look for |
|---|---|---|
| **Overview** | NLV, USD/CAD exposure, holdings table with status, options table, IBKR NAV check | Flagged holdings; "weight without betas"; a NAV gap over 2% |
| **Factor regression** | One row per holding plus the portfolio: betas with stars, shaded by t-stat (blue +, red −; darker = `**`); collinearity check; rolling-beta charts | Large, starred exposures; R² per name; drift in rolling betas |
| **Attribution** | Portfolio exposure per factor; pick a factor to see which holdings drive it; full table | One or two names dominating an exposure |
| **Correlations** | Total/residual toggle, cluster warnings, clustered heatmaps, rolling pair correlation | Groups that behave like one position; residual correlations |
| **Risk** | Factor vs specific split, effective bets, beta-adjusted exposure, risk share vs weight, CAD vs hedged volatility, stress replays | Names with risk share ≫ weight; effective bets by risk ≪ by weight; stress losses |
| **Drift** | Exposures and risk metrics over time from daily snapshots | How your trades changed your exposures |

Every chart has a **table view** with the exact numbers.

---

## 13. Interpreting the numbers: rules of thumb

### Betas

- **MKT:** about 1.0 for a broad index; below 1 for defensive names (utilities, staples); 1.2–2.0 for
  high-beta tech or small caps. A portfolio MKT beta of 0.6 means a 10% market drop should cost you about
  6%, all else equal.
- **Style factors** (SMB, HML, RMW, CMA, MOM, STREV): magnitudes of 0.2–0.5 are meaningful tilts; above
  1 is a strong bet. Read the sign: negative HML = a growth tilt; negative MOM = positioned against recent
  winners.
- **Sector betas** are exposures *beyond* the academic factors. XLE +1.0 on an oil major means it moves
  with energy-specific news one-for-one; a negative XLK beta on a tech stock means it lagged other tech
  when tech outperformed.
- **Compare betas within one factor data mode.** ETF-mode betas are on a different scale from Ken French
  betas (a diluted proxy gives bigger betas), so don't compare an ETF-mode SMB with a French SMB.

### Significance

- **No star = treat the beta as "could be zero."** It may still be your best guess, but don't build a
  view on it.
- t-stats grow with more data and less noise. A starred beta on a short-history name is still fragile.

### R²

- **Low R² is not a bug.** It means the stock moves mostly for its own reasons (earnings, news, deals).
  Single stocks are often 0.2–0.5; non-US listings on daily data can be under 0.2 because of timing.
- High R² at the portfolio level (0.7+) means the factors capture most of your risk, so factor hedges
  would work. Low portfolio R² means your risk is in individual names.

### Alpha

- **Treat one-year alpha as mostly luck.** A stock that rallied 50% will show large alpha, but over 252
  days the uncertainty is huge; even a starred alpha rarely persists. Use alpha to understand what
  happened, not to predict.

### Attribution and risk shares

- An exposure driven by **one or two names** is fragile: selling one position changes it a lot.
- **Risk share ≫ weight** flags names that dominate your volatility: high-volatility names, or ones
  that move with everything else.
- **Negative risk contributions** are hedges, working as intended.

### Short positions

- A short has a negative weight, so it **reduces** the portfolio's exposure to whatever its betas are.
  Shorting a high-beta tech stock lowers both your MKT and XLK exposure.

### Currency

- "USD exposure (unhedged)" is the share of your portfolio that loses value in CAD if the USD falls.
  A positive FX share of variance means currency adds risk; a negative one means it has been cushioning
  your equity risk.

---

## 14. Limitations

- **The past is a guide, not a forecast.** Betas come from the last year (or two, weekly) and can change
  quickly, especially around regime shifts.
- **Ken French data lags 1–3 months.** Use hybrid or ETF mode for the most recent picture, knowing the
  trade-offs in section 4.
- **Short-history names** have noisy betas unless you assign a proxy.
- **Non-US listings** are measured against US factors, in USD. Lower R² is expected; weekly returns help.
- **Options** use Black–Scholes delta (European exercise, no dividends) and are treated linearly. Large
  moves are approximate, because the tool ignores gamma.
- **Stress replays** use today's weights and history. They show how *this* portfolio would have reacted,
  not what a future crisis will look like.
- **Unsupported positions** (bonds, futures, FX positions) are listed by name and left out of exposures.
- **Yahoo Finance is unofficial** and can have gaps or temporary outages; failures are shown, never hidden.

---

## 15. Glossary

| Term | Meaning |
|---|---|
| **Alpha** | Average return not explained by the factors (annualized). |
| **Attribution** | weight × beta: one holding's contribution to one portfolio exposure. |
| **Beta** | Sensitivity of a holding to a factor. |
| **Collinearity** | Factors that move together, making their betas unstable. |
| **Effective bets** | How many independent positions the portfolio is equivalent to. |
| **Euler contribution** | A way to split a total (variance) into parts that add up exactly. |
| **Excess return** | Return minus the risk-free (T-bill) rate. |
| **Factor** | A return series representing one source of risk. |
| **Newey–West** | Standard errors that stay honest when volatility clusters. |
| **NLV** | Net liquidation value: what the account is worth, including cash. |
| **Orthogonalize** | Remove from a factor the part other factors explain, keeping the residual. |
| **Proxy** | A stand-in with a longer history (for a factor or a newly listed holding). |
| **R²** | Share of variance explained by the factors. |
| **Residual** | The part of a return the model doesn't explain. |
| **Ridge** | A regression that shrinks unstable betas toward zero. |
| **Synthetic portfolio** | Today's weights applied to past returns. |
| **t-stat** | A beta relative to its uncertainty; \|t\| ≥ 1.96 is 95% significant. |
| **VIF** | Variance inflation factor: how much overlap inflates a beta's uncertainty. |

---

## 16. Commands and where settings live

| Task | Command |
|---|---|
| Open the dashboard | `uv run streamlit run src/app.py` (then http://localhost:8501) |
| Text report (portfolio) | `uv run python -m src.report` |
| Text report (any tickers) | `uv run python -m src.report --tickers SPY IWM` |
| Refresh all data | `uv run python -m src.data.refresh` |
| Check the IBKR connection | `uv run python -m src.data.flex --check` |
| Save today's snapshot | `uv run python -m src.snapshot` |
| JSON API | `uv run uvicorn src.api:app --host 127.0.0.1 --port 8600` (docs at `/docs`) |
| Run the tests | `uv run pytest` (internet tests: `uv run pytest -m network`) |

| File | What it controls |
|---|---|
| `config/factors.yaml` | Every factor, group, model preset and factor data mode |
| `config/settings.yaml` | Windows, minimum history, Newey–West lags, thresholds, ridge, base currency, positions source |
| `config/ticker_map.yaml` | IBKR symbol → Yahoo ticker overrides, exchange suffixes, short-history proxies |
| `config/stress_scenarios.yaml` | Stress replay periods |
| `.env` | IBKR Flex token and query ID (never committed) |
| `docs/ibkr_flex_setup.md` | How to set up the IBKR Flex Query |
