"""Streamlit dashboard: a thin UI layer over src/models. No calculations here.

    uv run streamlit run src/app.py

Everything shown comes from analyze_portfolio (src/models/analysis.py) and the table builders in
src/models/tables.py; this file only lays out widgets, formats numbers and draws charts.
"""

import math
import sys
from pathlib import Path

# `streamlit run src/app.py` puts src/ on the import path, not the project root.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src.config import load_factor_registry, load_settings  # noqa: E402
from src.data.factors import preset_controlled_factors, resolve_specs, select_factors  # noqa: E402
from src.data.holdings import (INPUT_TYPES, LISTING, Holdings, clean_rows, holdings_path,  # noqa: E402
                               live_quote, live_units_per_usd, load_holdings, parse_pasted, resolve_live,
                               save_holdings)
from src.data.screenshot import extract, to_editor_rows  # noqa: E402
from src.data.positions import positions_fingerprint  # noqa: E402
from src.data.refresh import refresh_all_data  # noqa: E402
from src.models.analysis import (analyze_portfolio, correlation_view, holding_rolling_betas,  # noqa: E402
                                 pair_rolling_correlation)
from src.models.regression import significance_stars  # noqa: E402
from src.models.risk_report import build_risk_report, run_stress_tests  # noqa: E402
from src.data.snapshots import drift_table, has_snapshot, load_snapshots, save_snapshot  # noqa: E402
from src.models.snapshot import build_snapshot  # noqa: E402
from src.models.tables import (PORTFOLIO_ROW, factor_attribution, holdings_overview,  # noqa: E402
                               regression_tables)

st.set_page_config(page_title="Portfolio Factor Risk", layout="wide")

# ── Colors (reference data-viz palette; light and dark are separate, selected steps) ──
PALETTE = {
    "light": {"series": "#257de0", "series_2": "#f47230", "grid": "#e7e7e7", "baseline": "#c2c2c2", "ink": "#191919",
              "positive": ["#cce3fd", "#84b9f3"], "negative": ["#fbd3d3", "#f29a9a"],
              # Diverging blue (+1) / red (-1) with a neutral gray midpoint (0), equal arms.
              "diverging": [[0.0, "#b42d2e"], [0.25, "#f29a9a"], [0.5, "#efefef"],
                            [0.75, "#84b9f3"], [1.0, "#1757ac"]]},
    "dark": {"series": "#338ced", "series_2": "#e76624", "grid": "#303030", "baseline": "#474747", "ink": "#efefef",
             "positive": ["#153a66", "#1b64be"], "negative": ["#5c2020", "#a8302f"],
             "diverging": [[0.0, "#eb6263"], [0.25, "#8a2a2a"], [0.5, "#383838"],
                           [0.75, "#1b4f94"], [1.0, "#338ced"]]},
}
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def colors() -> dict:
    theme = getattr(getattr(st.context, "theme", None), "type", None)
    return PALETTE.get(theme, PALETTE["light"])


registry, settings = load_factor_registry(), load_settings()
modes = registry["factor_data_modes"]
PRESET_FACTORS = preset_controlled_factors(registry)
UNIT = {"daily": "trading days", "weekly": "weeks"}
WINDOW_LIMITS = {"daily": (60, 1260, 21), "weekly": (26, 260, 4)}  # min, max, step


# ── Cached engine calls ──────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def unavailable_factors(mode: str) -> list[str]:
    """Factors with no data in this mode (hybrid measures proxy quality on real data, hence the cache)."""
    return resolve_specs(registry, list(registry["factors"]), mode)[1]


@st.cache_data(show_spinner="Running factor regressions...")
def run_analysis(model, mode, frequency, factor_ids: tuple, ridge, window, positions_source, positions_version):
    # positions_version only makes the cache key change when the positions file changes.
    return analyze_portfolio(model=model, mode=mode, frequency=frequency, factor_ids=list(factor_ids),
                             ridge=ridge, window=window, positions_source=positions_source)


@st.cache_data(show_spinner=False)
def ibkr_reported_nav(settings_key: tuple):
    from src.data.flex import reported_nav  # cached statement; only used with the Flex source
    return reported_nav()


@st.cache_data(show_spinner="Computing rolling betas...")
def run_holding_rolling(settings_key: tuple, holding: str, _analysis):
    return holding_rolling_betas(_analysis, holding)


@st.cache_data(show_spinner="Computing correlations...")
def run_correlation_view(settings_key: tuple, kind: str, _analysis):
    return correlation_view(_analysis, kind)


@st.cache_data(show_spinner="Decomposing risk...")
def run_risk_report(settings_key: tuple, _analysis):
    return build_risk_report(_analysis)


@st.cache_data(show_spinner="Replaying stress scenarios...")
def run_stress(settings_key: tuple, _analysis):
    return run_stress_tests(_analysis)


# ── Sidebar ──────────────────────────────────────────────────────────────────
def reset_preset_checkboxes():
    """Picking a model preset resets the factors presets control (the academic ones)."""
    chosen = set(registry["models"][st.session_state.model])
    for factor_id in PRESET_FACTORS:
        st.session_state[f"factor_{factor_id}"] = factor_id in chosen


POSITION_SOURCES = {"csv": "CSV file (data/positions.csv)", "flex": "IBKR Flex Query (read-only)",
                    "holdings": "Manual entry (weights or values)"}

with st.sidebar:
    st.header("Settings")
    source_names = list(POSITION_SOURCES)
    positions_source = st.radio("Positions", source_names, format_func=POSITION_SOURCES.get,
                                index=source_names.index(settings.get("positions_source", "csv")),
                                help="CSV: share quantities in data/positions.csv. IBKR Flex: a read-only statement "
                                     "(token and query ID in .env, see docs/ibkr_flex_setup.md). Manual entry: "
                                     "tickers with % weights or dollar values, typed, pasted or read from a screenshot.")
    model_names = list(registry["models"])
    model = st.selectbox("Model preset", model_names, index=model_names.index(registry["default_model"]),
                         key="model", on_change=reset_preset_checkboxes,
                         help="Sets which academic factors are on. You can still toggle them below.")
    mode_names = list(modes)
    mode = st.radio("Factor data", mode_names, index=mode_names.index(registry["default_factor_data"]),
                    format_func=lambda name: modes[name]["label"],
                    help="Ken French: research-grade, lags 1-3 months. ETF proxies: current, approximate, "
                         "and their betas are not on the French scale.")
    frequency = st.radio("Return frequency", ["daily", "weekly"], horizontal=True,
                         index=["daily", "weekly"].index(settings["regression"]["return_frequency"]),
                         help="Weekly is more robust for TSX listings (different holidays and close times).")
    low, high, step = WINDOW_LIMITS[frequency]
    window = st.number_input(f"Regression window ({UNIT[frequency]})", min_value=low, max_value=high, step=step,
                             value=settings["regression"][frequency]["window"], key=f"window_{frequency}")
    ridge = st.toggle("Ridge on sector factors", value=settings["ridge"]["enabled"],
                      help=f"Shrinks unstable sector betas (penalty {settings['ridge']['penalty']}). "
                           "Academic betas are unchanged. Use it when collinearity is high.")

    st.subheader("Factors")
    unavailable = unavailable_factors(mode)
    default_on = set(select_factors(registry, model))
    factor_ids, unavailable_but_selected = [], []
    for index, (group_key, group) in enumerate(registry["groups"].items()):
        members = [fid for fid, spec in registry["factors"].items() if spec["group"] == group_key]
        if not members:
            continue
        with st.expander(group["label"], expanded=index == 0):
            for factor_id in members:
                key = f"factor_{factor_id}"
                if key not in st.session_state:
                    st.session_state[key] = factor_id in default_on
                is_unavailable = factor_id in unavailable
                checked = st.checkbox(f"{factor_id}: {registry['factors'][factor_id]['name']}", key=key,
                                      disabled=is_unavailable,
                                      help="No ETF proxy, so not available in this mode." if is_unavailable else None)
                if checked and is_unavailable:
                    unavailable_but_selected.append(factor_id)
                elif checked:
                    factor_ids.append(factor_id)

    st.divider()
    if st.button("Refresh data", help="Re-download positions (Flex), prices, FX rates and factor data."):
        with st.spinner("Downloading..."):
            failed = refresh_all_data(positions_source=positions_source)
        st.cache_data.clear()
        if failed:
            st.warning("Some downloads failed:\n\n" + "\n".join(f"- {k}: {v}" for k, v in failed.items()))
        else:
            st.success("Data refreshed.")
    st.caption("Read-only: this tool never places, modifies or cancels orders.")


# ── Run the analysis ─────────────────────────────────────────────────────────
st.title("Portfolio Factor Risk")
if not factor_ids:
    st.warning("Select at least one factor in the sidebar.")
    st.stop()


# ── Manual holdings editor (positions source: Manual entry) ──────────────────
def holdings_editor() -> None:
    """Type, paste or import holdings as % weights or dollar values; check against Yahoo, then save."""
    if "holdings_rows" not in st.session_state:
        saved = load_holdings()
        st.session_state.holdings_rows = clean_rows(saved.rows)
        st.session_state.holdings_settings = saved
        st.session_state.holdings_version = 0
    saved = st.session_state.holdings_settings

    with st.expander("Manual holdings", expanded=st.session_state.holdings_rows.empty):
        left, middle, right = st.columns(3)
        input_type = left.radio("Amounts are", list(INPUT_TYPES), horizontal=True,
                                index=list(INPUT_TYPES).index(saved.input),
                                format_func={"weights": "% weights", "values": "Dollar values"}.get)
        if input_type == "values":
            options = [LISTING, base] + [c for c in ["USD", "CAD", "EUR", "GBP", "JPY"] if c != base]
            value_currency = middle.selectbox(
                "Values are in (FX)", options, index=options.index(saved.value_currency) if saved.value_currency
                in options else 0, format_func=lambda c: "each holding's own currency" if c == LISTING else c,
                help="Amounts are converted to each holding's listing currency at today's rate. A row's own "
                     "currency column overrides this.")
            notional = saved.notional
        else:
            value_currency = saved.value_currency
            notional = middle.number_input(f"Portfolio size ({base})", min_value=1.0, value=float(saved.notional),
                                           step=10_000.0, help="Only used for dollar figures (NLV, beta-adjusted "
                                           "exposure). Weights under 100% leave the rest as cash; over 100% is leverage.")
        right.caption("Tickers in Yahoo format: `AAPL`, `SHOP.TO`, `7203.T`, `HSBA.L`. Use `CASH` (with a "
                      "currency) for cash. Negative amounts are shorts.")

        with st.popover("Import a screenshot or PDF"):
            st.caption("Claude reads the holdings from a broker screenshot or statement; you review them in the table "
                       "below before saving. The file is sent to Anthropic for processing (about 2-3 cents each). "
                       "Needs ANTHROPIC_API_KEY in .env.")
            upload = st.file_uploader("Screenshot or PDF", type=["png", "jpg", "jpeg", "webp", "gif", "pdf"])
            if upload is not None and st.button("Read holdings"):
                try:
                    with st.spinner("Reading the holdings..."):
                        result = to_editor_rows(extract(upload.getvalue(), upload.type), live_quote, live_units_per_usd)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state.holdings_rows = clean_rows(result.rows)
                    st.session_state.holdings_settings = Holdings("values", LISTING, saved.notional, result.rows)
                    st.session_state.holdings_version += 1
                    st.session_state.import_warnings = result.warnings or ["No issues found; still check each row."]
                    st.rerun()

        if st.session_state.get("import_warnings"):
            st.warning("**Review the imported rows before saving:**\n\n"
                       + "\n".join(f"- {w}" for w in st.session_state.import_warnings))

        with st.popover("Paste lines"):
            pasted = st.text_area("One per line, e.g. `AAPL 8%`, `SHOP.TO 5,000 CAD`, `cash 10% USD`", height=150)
            if st.button("Add to the table") and pasted.strip():
                rows, unreadable = parse_pasted(pasted)
                st.session_state.holdings_rows = clean_rows(pd.concat([st.session_state.holdings_rows, rows]))
                st.session_state.holdings_version += 1
                if unreadable:
                    st.warning("Couldn't read: " + "; ".join(unreadable))
                st.rerun()

        edited = st.data_editor(
            st.session_state.holdings_rows, num_rows="dynamic", width="stretch",
            key=f"holdings_editor_{st.session_state.holdings_version}",
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", required=True),
                "amount": st.column_config.NumberColumn("% weight" if input_type == "weights" else "Amount",
                                                        format="%.2f"),
                "currency": st.column_config.TextColumn("Currency (optional)", max_chars=3),
            })

        draft = Holdings(input_type, value_currency, notional, edited)
        if st.button("Check & save", type="primary"):
            with st.spinner("Checking tickers against Yahoo..."):
                resolved = resolve_live(draft)
            st.session_state.holdings_check = resolved
            if resolved.problems:
                st.error("Not saved. Fix these tickers first:\n\n" + "\n".join(f"- {p}" for p in resolved.problems))
            else:
                save_holdings(draft)
                st.session_state.holdings_rows = clean_rows(edited)
                st.session_state.holdings_settings = draft
                st.session_state.import_warnings = None
                st.success(f"Saved {len(clean_rows(edited))} holdings. Total {resolved.total_value:,.0f} {base}"
                           + (f"; {resolved.cash_remainder_weight:+.1f}% left as cash."
                              if input_type == "weights" and abs(resolved.cash_remainder_weight) > 1e-9 else "."))

        check = st.session_state.get("holdings_check")
        if check is not None and not check.table.empty:
            st.dataframe(check.table, width="stretch", hide_index=True, column_config={
                "price": st.column_config.NumberColumn("Price (listing ccy)", format="%.2f"),
                "value_base": st.column_config.NumberColumn(f"Value ({base})", format="localized"),
                "quantity": st.column_config.NumberColumn("Shares", format="%.2f"),
                "weight": st.column_config.NumberColumn("Weight", format="percent"),
            })


base = settings["base_currency"]
if positions_source == "holdings":
    holdings_editor()
    if clean_rows(st.session_state.holdings_rows).empty or not holdings_path().exists():
        st.info("Add holdings above and click **Check & save** to run the analysis.")
        st.stop()

settings_key = (model, mode, frequency, tuple(factor_ids), ridge, int(window), positions_source,
                positions_fingerprint(positions_source))
try:
    analysis = run_analysis(*settings_key)
except Exception as error:  # show the reason instead of a stack trace
    st.error(f"The analysis could not run: {error}")
    st.stop()

base = settings["base_currency"]
c = colors()
st.caption(f"Model {analysis.model} · {modes[analysis.mode]['label']} · {frequency}, "
           f"trailing {analysis.spec.window} {UNIT[frequency]} · Newey-West {analysis.spec.newey_west_lags} lags")

lag_days = (pd.Timestamp.today().normalize() - analysis.last_factor_date).days
lag_note = f"Factor data runs through **{analysis.last_factor_date.date()}** ({lag_days} days ago)."
if lag_days > 7:
    lag_note += " Regressions stop there. Ken French data lags 1-3 months; ETF proxies are current but approximate."
st.info(lag_note)
not_available = unavailable_but_selected + [f for f in analysis.dropped_factors if f not in unavailable_but_selected]
if not_available:
    st.info(f"Not available with {modes[analysis.mode]['label']}, so left out: **{', '.join(not_available)}** "
            "(no ETF proxy, or one that tracks it too loosely).")
if analysis.estimated_after:
    real_until = min(analysis.estimated_after.values()).date()
    st.warning(f"Data after **{real_until}** is estimated from ETF proxies for: "
               f"**{', '.join(analysis.estimated_after)}** (calibrated to the Ken French scale). "
               "Treat the most recent betas as provisional until Ken French publishes those months.")

risk = run_risk_report(settings_key, analysis)

# ── Daily snapshot (default settings only, so toggling experiments don't pollute the history) ──
default_frequency = settings["regression"]["return_frequency"]
default_ids = [f for f in select_factors(registry, registry["default_model"])
               if f not in unavailable_factors(registry["default_factor_data"])]
is_default_view = ((model, mode, frequency, ridge, int(window)) ==
                   (registry["default_model"], registry["default_factor_data"], default_frequency,
                    settings["ridge"]["enabled"], settings["regression"][default_frequency]["window"])
                   and set(factor_ids) == set(default_ids)
                   and positions_source == settings.get("positions_source", "csv"))
today = pd.Timestamp.today().normalize()
if is_default_view and not has_snapshot(today, analysis.model, analysis.mode, analysis.frequency):
    save_snapshot(build_snapshot(analysis, risk, today))
    st.toast("Saved today's exposure snapshot.")

overview_tab, regression_tab, attribution_tab, correlation_tab, risk_tab, drift_tab = st.tabs(
    ["Overview", "Factor regression", "Attribution", "Correlations", "Risk", "Drift"])


# ── Chart helpers (display only) ─────────────────────────────────────────────
def style_figure(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), font=dict(family=FONT),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    fig.update_xaxes(gridcolor=c["grid"], zeroline=False, linecolor=c["baseline"])
    fig.update_yaxes(gridcolor=c["grid"], zeroline=False, linecolor=c["baseline"])
    return fig


def horizontal_bars(values: pd.Series, label: str):
    """One series, one color; the bar direction shows the sign. Largest first, at the top."""
    fig = go.Figure(go.Bar(x=values.to_numpy(), y=list(values.index), orientation="h",
                           marker=dict(color=c["series"], cornerradius=4),
                           hovertemplate="%{y}: %{x:+.3f}<extra>" + label + "</extra>"))
    fig.add_vline(x=0, line=dict(color=c["baseline"], width=1))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(bargap=0.35)
    return style_figure(fig, height=max(220, 30 * len(values) + 60))


def paired_bars(first: pd.Series, second: pd.Series, first_name: str, second_name: str):
    """Two measures in the same unit side by side per row (categorical slots 1 and 2, with legend)."""
    fig = go.Figure()
    for values, name, color in [(first, first_name, c["series"]), (second, second_name, c["series_2"])]:
        fig.add_trace(go.Bar(x=values.to_numpy(), y=list(values.index), orientation="h", name=name,
                             marker=dict(color=color, cornerradius=4),
                             hovertemplate="%{y}: %{x:.1%}<extra>" + name + "</extra>"))
    fig.add_vline(x=0, line=dict(color=c["baseline"], width=1))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(tickformat=".0%")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    style_figure(fig, height=max(260, 44 * len(first) + 80))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.08, x=0))
    return fig


def percent(value) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:+.1%}"


def rolling_small_multiples(rolling: pd.DataFrame, markers: bool = False):
    """One small panel per factor (one series each), instead of many colored lines in one chart."""
    columns = 3
    rows = math.ceil(len(rolling.columns) / columns)
    fig = make_subplots(rows=rows, cols=columns, shared_xaxes=True, subplot_titles=list(rolling.columns),
                        vertical_spacing=0.25 / rows if rows > 1 else 0.1, horizontal_spacing=0.06)
    for i, factor in enumerate(rolling.columns):
        row, col = i // columns + 1, i % columns + 1
        fig.add_trace(go.Scatter(x=rolling.index, y=rolling[factor], mode="lines+markers" if markers else "lines",
                                 name=factor, line=dict(color=c["series"], width=2), marker=dict(size=8),
                                 hovertemplate="%{x|%Y-%m-%d}: %{y:+.2f}<extra>" + factor + "</extra>"),
                      row=row, col=col)
        fig.add_hline(y=0, line=dict(color=c["baseline"], width=1), row=row, col=col)
    fig.update_annotations(font=dict(size=13))
    return style_figure(fig, height=190 * rows + 40)


def correlation_heatmap(matrix: pd.DataFrame):
    """Fixed -1..+1 diverging scale (gray = 0). Values on hover and in the table view."""
    fig = go.Figure(go.Heatmap(
        z=matrix.to_numpy(), x=list(matrix.columns), y=list(matrix.index), zmin=-1, zmax=1,
        colorscale=c["diverging"], xgap=2, ygap=2,  # 2px surface gap between cells
        colorbar=dict(title="corr", thickness=12, tickvals=[-1, -0.5, 0, 0.5, 1]),
        hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return style_figure(fig, height=max(300, 34 * len(matrix) + 110))


def t_shading(t_stats: pd.DataFrame) -> pd.DataFrame:
    """CSS per cell: diverging blue (+) / red (-), stronger at |t| >= 2.58, none if not significant."""
    def css(t):
        if pd.isna(t) or abs(t) < 1.96:
            return ""
        shade = (c["positive"] if t > 0 else c["negative"])[1 if abs(t) >= 2.58 else 0]
        return f"background-color: {shade}; color: {c['ink']}"
    return t_stats.map(css)


# ── Overview ─────────────────────────────────────────────────────────────────
with overview_tab:
    overview = holdings_overview(analysis)
    currencies = analysis.currency_exposure
    tiles = st.columns(2 + len(currencies) + 1)
    tiles[0].metric("Net liquidation value", f"{analysis.nlv:,.0f} {base}")
    tiles[1].metric("Holdings", f"{(~analysis.weights['is_cash']).sum()}")
    for tile, (currency, share) in zip(tiles[2:], currencies.items()):
        label = f"{currency} exposure" + (" (unhedged)" if currency != base else "")
        tile.metric(label, f"{share:.1%}")
    tiles[-1].metric("Weight without betas", f"{analysis.uncovered_weight:.1%}",
                     help="Non-cash holdings with no price data or under the minimum history.")

    flagged = overview[~overview["status"].isin(["ok", "cash"])]
    for holding, row in flagged.iterrows():
        st.warning(f"**{holding}** ({row['status']}): {row['note'] or 'no price data'}")
    for ticker, error in analysis.failed_prices.items():
        st.error(f"**{ticker}**: no price data ({error})")

    if analysis.positions_source == "flex":
        nav, nav_currency, nav_date = ibkr_reported_nav(settings_key)
        if nav:
            gap = analysis.nlv / nav - 1 if nav_currency == base else None
            message = (f"IBKR reports a NAV of **{nav:,.0f} {nav_currency}** on {nav_date.date() if nav_date else 'n/a'}; "
                       f"this tool computes **{analysis.nlv:,.0f} {base}** from the latest closes")
            if gap is not None and abs(gap) > 0.02:
                st.warning(message + f" ({gap:+.1%}). A gap this large usually means a ticker mapping or price "
                           "problem (see config/ticker_map.yaml), or positions not supported yet.")
            else:
                st.caption(message + (f" ({gap:+.1%}, timing of prices)." if gap is not None else "."))

    st.dataframe(overview, width="stretch", column_config={
        "market_value": st.column_config.NumberColumn(f"Market value ({base})", format="localized"),
        "exposure_value": st.column_config.NumberColumn(f"Exposure ({base})", format="localized",
                                                        help="Equals market value, except options are delta-adjusted."),
        "weight": st.column_config.NumberColumn("Weight", format="percent"),
        "note": st.column_config.TextColumn("Note", width="large"),
    })

    if not analysis.options.empty:
        st.subheader("Options (delta-adjusted)")
        for _, option in analysis.options[analysis.options["delta_source"] != "implied vol"].iterrows():
            st.warning(f"**{option['symbol']}**: delta {option['delta']:+.2f} is the {option['delta_source']}.")
        st.dataframe(analysis.options.drop(columns=["ticker", "years"]), width="stretch", column_config={
            "implied_vol": st.column_config.NumberColumn("Implied vol", format="percent"),
            "delta": st.column_config.NumberColumn("Delta", format="%.2f"),
            "equivalent_shares": st.column_config.NumberColumn("Equivalent shares", format="%.0f"),
        })
        st.caption("Each option counts as delta × multiplier × quantity shares of its underlying (and carries "
                   "its betas); its premium counts toward NLV. Black-Scholes, no dividends, delta only: stress "
                   "replays treat options linearly, so large moves are approximate.")
    st.caption(f"Weights are % of net liquidation value in {base} at the latest close. "
               "USD exposure is the share of the portfolio in USD-denominated assets.")


# ── Factor regression ────────────────────────────────────────────────────────
with regression_tab:
    tables = regression_tables(analysis)
    betas, t_stats, summary = tables["betas"], tables["t_stats"], tables["summary"]
    show = st.radio("Show", ["Betas", "t-stats"], horizontal=True, label_visibility="collapsed")

    if show == "Betas":
        cells = pd.DataFrame({factor: [f"{b:+.2f}{significance_stars(t)}"
                                       for b, t in zip(betas[factor], t_stats[factor])]
                              for factor in betas.columns}, index=betas.index)
    else:
        cells = t_stats.map(lambda t: "n/a" if pd.isna(t) else f"{t:+.1f}")
    display = pd.concat([
        summary["weight"].map("{:.1%}".format).rename("Weight"),
        summary["status"].rename("Status"),
        pd.Series({name: f"{a:+.1%}{significance_stars(t)}" for name, a, t in
                   zip(summary.index, summary["alpha"], summary["alpha_t"])}, name="Alpha/yr"),
        cells,
        summary["r_squared"].map("{:.2f}".format).rename("R²"),
        summary["n_obs"].astype(int).rename("n"),
    ], axis=1)
    shading = pd.DataFrame("", index=display.index, columns=display.columns)
    shading[list(betas.columns)] = t_shading(t_stats)
    st.dataframe(display.style.apply(lambda _: shading, axis=None), width="stretch",
                 height=38 * (len(display) + 1))

    notes = ["Shading by Newey-West t-stat: blue = significantly positive, red = significantly negative; "
             "darker = |t| ≥ 2.58 (**), lighter = |t| ≥ 1.96 (*).",
             f"**{PORTFOLIO_ROW}** = today's weights applied to each holding's return history, regressed directly."]
    if analysis.orthogonalized:
        bases = sorted({b for bs in analysis.orthogonalized.values() for b in bs})
        notes.append(f"Sector factors are residuals vs. {', '.join(bases)}: their betas are the exposure beyond "
                     "what the academic factors explain, so toggling them leaves academic betas unchanged.")
    if analysis.ridge.on:
        notes.append("Ridge is on: sector betas are shrunk toward zero and have no t-stat (n/a).")
    st.caption("  \n".join(notes))

    report = analysis.collinearity
    if report.is_high:
        st.warning(f"Factors overlap enough to make some betas unstable (condition number "
                   f"{report.condition_number:.1f}, high VIFs: {', '.join(report.high_vifs.index)}). "
                   "Consider the ridge toggle or turning some of them off.")
    with st.expander(f"Collinearity check: condition number {report.condition_number:.1f}, "
                     f"max VIF {report.vifs.max():.1f}"):
        st.caption(f"VIF = how much a beta's uncertainty is inflated by overlap with the other factors "
                   f"(1 = none; warn above {report.max_vif:g}). Condition number warns above "
                   f"{report.max_condition_number:g}.")
        st.dataframe(report.vifs.rename("VIF").sort_values(ascending=False).to_frame().style.format("{:.1f}"))

    st.subheader("Rolling betas")
    regressed = [name for name in betas.index if name != PORTFOLIO_ROW]
    entity = st.selectbox("Show rolling betas for", [PORTFOLIO_ROW] + regressed)
    rolling = (analysis.rolling_exposures if entity == PORTFOLIO_ROW
               else run_holding_rolling(settings_key, entity, analysis)).dropna()
    default_factors = [f for f in rolling.columns if f in PRESET_FACTORS] or list(rolling.columns[:6])
    chosen = st.multiselect("Factors", list(rolling.columns), default=default_factors)
    if rolling.empty or not chosen:
        st.info("Not enough history for a rolling window." if rolling.empty else "Pick at least one factor.")
    else:
        st.plotly_chart(rolling_small_multiples(rolling[chosen]), width="stretch")
        st.caption(f"Each point is the beta over the {analysis.spec.rolling_window} {UNIT[frequency]} ending that "
                   "date. Each panel has its own scale; the gray line is zero.")
        with st.expander("Table view"):
            st.dataframe(rolling[chosen].iloc[::-1].style.format("{:+.2f}"), width="stretch")


# ── Attribution ──────────────────────────────────────────────────────────────
with attribution_tab:
    left, right = st.columns(2)
    with left:
        st.subheader("Portfolio exposures")
        st.plotly_chart(horizontal_bars(analysis.exposures, "portfolio beta"), width="stretch")
        st.caption("Portfolio beta per factor = sum of weight × holding beta (cash has zero beta).")
    with right:
        st.subheader("What drives one exposure")
        factor = st.selectbox("Factor", list(analysis.exposures.index))
        contributions = factor_attribution(analysis, factor)
        st.plotly_chart(horizontal_bars(contributions, f"{factor} contribution"), width="stretch")
        st.caption(f"Portfolio {factor} exposure {analysis.exposures[factor]:+.2f} = the sum of these bars "
                   "(weight × beta).")

    st.subheader("Attribution table")
    st.dataframe(analysis.attribution.style.format("{:+.3f}"), width="stretch")


# ── Correlations ─────────────────────────────────────────────────────────────
with correlation_tab:
    kind_label = st.radio("Correlation of", ["Total returns", "Residual returns (after factors)"], horizontal=True,
                          help="Total: raw co-movement, dominated by the market. Residual: what's left after "
                               "each holding's factor exposures; correlation here is risk your model misses.")
    kind = "residual" if kind_label.startswith("Residual") else "total"
    view = run_correlation_view(settings_key, kind, analysis)

    if view.clusters:
        for cluster in view.clusters:
            st.warning(f"**{', '.join(cluster.members)}** behave like one position: average correlation "
                       f"{cluster.average_correlation:.2f} (weakest pair {cluster.min_correlation:.2f}), "
                       f"**{cluster.combined_weight:.1%}** of NLV together.")
    else:
        st.success(f"No group of holdings has an average {kind} correlation above {view.threshold:g}.")
    for first_name, second_name, value in view.opposite_pairs:
        st.info(f"**{first_name}** and **{second_name}** move opposite each other ({value:+.2f}), "
                "so they partly hedge each other.")
    for holding, factors_used in analysis.circular_holdings.items():
        st.info(f"**{holding}** is itself an input to the {', '.join(factors_used)} factor, so its regression "
                "is circular (R² near 1, residual near 0). That's expected, not a sign of diversification.")
    if view.excluded:
        st.caption(f"Left out (too little history, no proxy): {', '.join(view.excluded)}.")

    st.subheader("Holdings × holdings")
    st.plotly_chart(correlation_heatmap(view.holdings), width="stretch")
    notes = [f"{view.n_obs} {UNIT[frequency]} ending {analysis.last_factor_date.date()}. Ordered by clustering, "
             "so names that move together sit next to each other."]
    if frequency == "daily" and (analysis.weights.loc[view.holdings.index, "currency"] != "USD").any():
        notes.append("Daily correlations understate co-movement for non-US listings (different close times "
                     "and holidays); the weekly frequency is more robust.")
    st.caption("  \n".join(notes))
    with st.expander("Table view"):
        st.dataframe(view.holdings.style.format("{:+.2f}"), width="stretch")

    st.subheader("Holdings × factors")
    st.plotly_chart(correlation_heatmap(view.holdings_vs_factors), width="stretch")
    st.caption("Total returns vs. the factors as used in the regression (sector factors are residuals after the "
               "academic factors), so this lines up with the beta table.")
    with st.expander("Table view"):
        st.dataframe(view.holdings_vs_factors.style.format("{:+.2f}"), width="stretch")

    st.subheader("Rolling correlation of a pair")
    names = list(view.holdings.index)
    if len(names) >= 2:
        pick_left, pick_right = st.columns(2)
        first = pick_left.selectbox("First holding", names, index=0)
        second = pick_right.selectbox("Second holding", [n for n in names if n != first], index=0)
        pair = pair_rolling_correlation(analysis, first, second)
        fig = go.Figure(go.Scatter(x=pair.index, y=pair.to_numpy(), mode="lines",
                                   line=dict(color=c["series"], width=2),
                                   hovertemplate="%{x|%Y-%m-%d}: %{y:+.2f}<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=c["baseline"], width=1))
        fig.update_yaxes(range=[-1, 1])
        st.plotly_chart(style_figure(fig, height=300), width="stretch")
        st.caption(f"{first} vs {second}, total returns, rolling {analysis.spec.rolling_window} {UNIT[frequency]}.")


# ── Risk ─────────────────────────────────────────────────────────────────────
with risk_tab:
    split = risk.decomposition

    st.subheader("Where the risk comes from")
    tiles = st.columns(5)
    if split is not None:
        tiles[0].metric("Volatility (annualized)", f"{split.total_vol:.1%}",
                        help="Today's weights over the regression window, in USD terms, excess of T-bills.")
        tiles[1].metric("From factors", f"{split.factor_share:.0%}")
        tiles[2].metric("Stock-specific", f"{split.specific_share:.0%}")
    tiles[3].metric("Effective bets (by weight)", f"{risk.effective_bets_weight:.1f}",
                    help="1 / sum of squared weights: 10 equal positions = 10, ignoring correlation.")
    tiles[4].metric("Effective bets (by risk)", f"{risk.effective_bets_risk:.1f}",
                    help="How evenly risk spreads over independent sources (Meucci). Names that move "
                         "together count as one. The gap to 'by weight' is hidden concentration.")

    tiles = st.columns(3)
    tiles[0].metric("Gross exposure", f"{risk.gross_exposure:.1%}", help="Sum of |weights| of non-cash holdings.")
    tiles[1].metric("Net exposure", f"{risk.net_exposure:.1%}", help="Longs minus shorts, % of NLV.")
    if risk.beta_adjusted_exposure is not None:
        tiles[2].metric(f"Beta-adjusted ({risk.market_factor})", f"{risk.beta_adjusted_exposure:,.0f} {base}",
                        help=f"{risk.market_factor} beta x NLV: the portfolio moves like this much of the market.")

    if split is not None:
        left, right = st.columns(2)
        with left:
            contributions = split.contributions.reindex(split.contributions.abs().sort_values(ascending=False).index)
            st.plotly_chart(horizontal_bars(contributions, "share of variance"), width="stretch")
            st.caption(f"Each factor's share of total variance (stock-specific: {split.specific_share:.0%}). "
                       "Negative = that factor offsets the others. Window "
                       f"{risk.decomposition_window[0].date()} to {risk.decomposition_window[1].date()}.")
        with right:
            order = risk.holding_risk.index
            st.plotly_chart(paired_bars(risk.holding_weight.reindex(order), risk.holding_risk,
                                        "Weight", "Share of risk"), width="stretch")
            st.caption("A name whose risk share is well above its weight is volatile or moves with the others.")
        with st.expander("Table view"):
            st.dataframe(pd.DataFrame({"weight": risk.holding_weight, "share of risk": risk.holding_risk})
                         .style.format("{:.1%}"), width="stretch")

    st.subheader(f"Currency risk in {base} terms")
    if risk.fx is not None:
        fx = risk.fx
        tiles = st.columns(4)
        tiles[0].metric(f"Volatility in {base}", f"{fx.base_vol:.1%}")
        tiles[1].metric("If currency were hedged", f"{fx.fx_neutral_vol:.1%}",
                        help="Each holding in its own currency (ignores hedging costs).")
        tiles[2].metric("FX share of variance", f"{fx.contributions['fx']:+.0%}",
                        help="Negative = currency moves offset stock moves (USD tends to rise when stocks fall).")
        tiles[3].metric(f"Trailing return in {base}", f"{fx.base_return:+.1%}",
                        delta=f"{fx.base_return - fx.fx_neutral_return:+.1%} from FX", delta_color="off")
        st.caption(f"Today's weights, {fx.n_obs} {UNIT[frequency]} from {risk.fx_window[0].date()} to "
                   f"{risk.fx_window[1].date()} (latest prices; no factor data needed). Not the same window as above.")

    st.subheader("Stress replays (today's weights)")
    scenarios = run_stress(settings_key, analysis)
    summary = pd.DataFrame([{
        "Scenario": s.name, "Period": f"{s.start.date()} to {s.end.date()}",
        f"Actual ({base})": percent(s.actual_base), "Actual (USD)": percent(s.actual_usd),
        f"Factor-implied ({base})": percent(s.implied_base),
        "Filled in": ", ".join(s.filled_in + [f"{m} (left out)" for m in s.missing]),
    } for s in scenarios]).set_index("Scenario")
    st.dataframe(summary, width="stretch")
    st.caption("Actual = what today's holdings (or their short-history proxies) really did. Factor-implied = "
               "today's betas x the factors' moves in that period (no alpha, no T-bill return); n/a if factor "
               "data doesn't reach back. Scenarios live in config/stress_scenarios.yaml.")
    for s in scenarios:
        with st.expander(f"{s.name}: by holding", expanded=False):
            if s.note:
                st.caption(s.note)
            detail = s.holdings[["weight", "method", "return_usd", "return_base", "contribution_base", "implied_usd"]]
            st.dataframe(detail.rename(columns={"return_base": f"return ({base})", "return_usd": "return (USD)",
                                                "contribution_base": f"contribution ({base})",
                                                "implied_usd": "factor-implied (USD)"})
                         .style.format({"weight": "{:.1%}", "return (USD)": percent, f"return ({base})": percent,
                                        f"contribution ({base})": percent, "factor-implied (USD)": percent}),
                         width="stretch")


# ── Drift: how the actual portfolio's exposures change over time ─────────────
with drift_tab:
    snapshots = load_snapshots()
    exposures_over_time = drift_table(snapshots, analysis.model, analysis.mode, analysis.frequency, "exposure")
    metrics_over_time = drift_table(snapshots, analysis.model, analysis.mode, analysis.frequency, "metric")
    weights_over_time = drift_table(snapshots, analysis.model, analysis.mode, analysis.frequency, "weight")

    st.caption("A snapshot of the actual portfolio is saved once a day when the dashboard opens on its default "
               "settings, or whenever `uv run python -m src.snapshot` runs (schedule it to never miss a day). "
               "Unlike rolling betas, snapshots capture drift from your trades as well as from markets.")
    if exposures_over_time.empty:
        st.info("No snapshots yet for these settings. Snapshots are saved for the default settings "
                f"({registry['default_model']}, {modes[registry['default_factor_data']]['label']}, "
                f"{default_frequency}).")
    else:
        count = len(exposures_over_time)
        if count < 2:
            st.info(f"{count} snapshot so far ({exposures_over_time.index[0].date()}). "
                    "The charts fill in as daily snapshots accumulate.")
        st.subheader("Portfolio exposures over time")
        shown = [f for f in exposures_over_time.columns if f in PRESET_FACTORS] or list(exposures_over_time.columns)
        picked = st.multiselect("Exposures", list(exposures_over_time.columns), default=shown, key="drift_factors")
        if picked:
            st.plotly_chart(rolling_small_multiples(exposures_over_time[picked], markers=True), width="stretch")
        st.subheader("Risk metrics over time")
        metric_names = [m for m in ["volatility", "factor_share", "effective_bets_risk", "effective_bets_weight",
                                    "beta_adjusted_exposure", "net_exposure"] if m in metrics_over_time.columns]
        if metric_names:
            st.plotly_chart(rolling_small_multiples(metrics_over_time[metric_names], markers=True), width="stretch")
        with st.expander("Table view"):
            st.dataframe(pd.concat({"exposure": exposures_over_time, "metric": metrics_over_time,
                                    "weight": weights_over_time}, axis=1).iloc[::-1], width="stretch")
