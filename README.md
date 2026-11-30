# Portfolio Factor Risk Tracker

A personal, **read-only** risk tool for a stock/ETF portfolio. It estimates the portfolio's factor
exposures (Fama–French 5 + Momentum + Short-Term Reversal, plus US sector factors), shows which
holdings drive each exposure, finds holdings that behave like one position, splits risk into its
sources (factors, stock-specific, currency), and replays historical crises with today's weights.

It runs on your own computer: a Streamlit dashboard, a text report and a small JSON API. Positions
come from a CSV you write, or from an Interactive Brokers Flex Query. **It never places, modifies or
cancels orders.**

> Not investment advice. The numbers describe past behavior of today's holdings; they don't forecast
> returns.

## Quick start

1. **Install [uv](https://docs.astral.sh/uv/)** (it manages Python and the libraries for you):
   - Windows: `winget install --id astral-sh.uv`
   - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. **Get the code and install** (uv downloads Python 3.12 if needed):
   ```
   git clone <this repo's URL>
   cd <the cloned folder>
   uv sync
   ```
3. **Add your positions.** Start from the sample portfolio:
   ```
   cp data/positions.example.csv data/positions.csv      # Windows: copy data\positions.example.csv data\positions.csv
   ```
   Then edit it with your holdings (format below). Git ignores `data/positions.csv`, so your holdings
   never get committed.
4. **Download data and open the dashboard:**
   ```
   uv run python -m src.data.refresh
   uv run streamlit run src/app.py
   ```
   Then open http://localhost:8501. The dashboard only accepts connections from your own computer.

## Positions file

`data/positions.csv`, one row per holding:

```
symbol,exchange,currency,quantity
AAPL,NASDAQ,USD,20
RY,TSE,CAD,37
IWM,ARCA,USD,-10
CASH,,CAD,5000
CASH,,USD,3000
```

- **exchange** uses IBKR's codes. Non-US exchanges get Yahoo's suffix automatically (TSE → `.TO`,
  TSEJ → `.T`, LSE → `.L`, …; the list is in `config/ticker_map.yaml`). US exchanges need none.
- **Shorts** are negative quantities. **Cash** is a `CASH` row per currency.
- **Options** (optional extra columns): `asset_class` (`OPT`), `underlying`, `multiplier`, `strike`,
  `expiry`, `put_call` (`C`/`P`) and `mark_price`. They're weighted by delta.
- If a symbol maps to the wrong Yahoo ticker, add an override in `config/ticker_map.local.yaml`.

## Interactive Brokers (optional)

Instead of the CSV, the tool can read your positions from an IBKR Flex Query (a read-only report).
Setup steps are in [docs/ibkr_flex_setup.md](docs/ibkr_flex_setup.md). Your token goes in `.env`,
which git ignores.

## Your own settings

The files in `config/` hold shared defaults. Put your personal choices in `*.local.yaml` files next to
them. They're merged on top key by key, and git ignores them. For example:

```yaml
# config/settings.local.yaml
base_currency: CAD          # the currency you measure your account in
positions_source: flex      # use IBKR instead of the CSV by default
```

```yaml
# config/ticker_map.local.yaml
short_history_proxies:
  NEWCO: XLK                # a recent IPO borrows XLK's history until it has its own
```

**Base currency:** the tool reports value and currency risk in `base_currency` (CAD by default). Set
yours in `config/settings.local.yaml`.

## Learn more

- **[docs/how_it_works.md](docs/how_it_works.md):** what every number means, how it's calculated, and
  how to interpret it. Start here.
- [docs/ibkr_flex_setup.md](docs/ibkr_flex_setup.md): connecting Interactive Brokers.
- `config/factors.yaml`: every factor and model preset. Adding a factor is a YAML-only change.

## Commands

| Task | Command |
|---|---|
| Dashboard | `uv run streamlit run src/app.py` |
| Text report | `uv run python -m src.report` (or `--tickers SPY IWM`) |
| Refresh data | `uv run python -m src.data.refresh` |
| Save today's exposure snapshot | `uv run python -m src.snapshot` |
| Check the IBKR connection | `uv run python -m src.data.flex --check` |
| JSON API | `uv run uvicorn src.api:app --host 127.0.0.1 --port 8600` |
| Tests | `uv run pytest` (internet tests: `uv run pytest -m network`) |

## Data sources and terms

- Prices and FX from Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance), which is
  unofficial and meant for personal use. Run the tool for yourself; don't host it as a service.
- Academic factors from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
  published with a 1–3 month lag.
- Downloads are cached in `data/cache/` (gitignored).

## License

[MIT](LICENSE). Use, copy and modify freely; keep the copyright notice. No warranty.
