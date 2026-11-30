# Connecting your IBKR account (Flex Query, read-only)

The tool reads your positions from an IBKR **Activity Flex Query** through the **Flex Web Service**.
That service can only *download reports*. It cannot place, modify or cancel orders. Your token and
query ID stay in `.env` (git ignores it), and the tool never prints them.

IBKR occasionally renames menus. If a name below doesn't match exactly, look for the closest one.

## 1. Create the Activity Flex Query

In **Client Portal → Performance & Reports → Flex Queries**, click **+** next to *Activity Flex Query*.

- **Query name:** for example `risk-tracker positions`
- **Sections to add, and the fields to tick in each.** Ticking more is fine; unknown fields are skipped.

| Section | Options | Fields to tick |
|---|---|---|
| **Open Positions** | *Summary* (not Lot) | Account ID, Currency, FX Rate To Base, Asset Class, Symbol, Description, Listing Exchange, Underlying Symbol, Underlying Listing Exchange, Multiplier, Strike, Expiry, Put/Call, Quantity, Mark Price, Position Value, Level of Detail |
| **Cash Report** | (default) | Currency, Ending Cash |
| **Net Asset Value (NAV) in Base** | (default) | Report Date, Total |

- **Delivery configuration:** Format **XML**, Period **Last Business Day**.
- Save it, then note the **Query ID** shown in the list of queries.

## 2. Turn on the Flex Web Service and get a token

On the same Flex Queries page, open **Flex Web Service Configuration** (the gear icon):

- Set it to **Enabled** and **generate a token**. Tokens expire, so pick the longest duration offered and
  put a reminder in your calendar to renew it.
- An IP restriction is optional but recommended if your home IP is stable.

## 3. Put both values in `.env`

```
copy .env.example .env
```

Open `.env` and fill in the two values:

```
IBKR_FLEX_TOKEN=<your token>
IBKR_FLEX_QUERY_ID=<your query id>
```

## 4. Check it

```
uv run python -m src.data.flex --check
```

This downloads a fresh statement and prints the statement date, IBKR's NAV, and the positions with
their price tickers. It never prints your token. Then:

- In the dashboard, set **Positions → IBKR Flex Query**. To make Flex the default everywhere, set
  `positions_source: flex` in `config/settings.yaml`.
- The Overview compares IBKR's NAV with the NLV this tool computes. A gap of more than about 2%
  usually means a symbol maps to the wrong price ticker (fix it in `config/ticker_map.yaml`), or a
  position type the tool doesn't support yet. Those are listed when you run `--check`.

## What is supported

- **Stocks and ETFs** (IBKR files ETFs under STK), long and short.
- **Equity options:** weighted by delta (implied volatility from IBKR's mark price, Black-Scholes delta).
- **Cash** in every currency.
- **Not supported yet:** bonds, futures, FX positions and others. These are left out and named, never
  silently dropped.

## Troubleshooting

| Message | Meaning |
|---|---|
| `IBKR Flex is not set up` | `.env` is missing or a value is empty |
| `code 1012` / `1015` | the token has expired or is wrong: generate a new one |
| `code 1014` | the query ID is wrong |
| `code 1018` | too many requests: wait a few minutes |
| `code 1013` | IP restriction: you're on a different network than the one allowed |
