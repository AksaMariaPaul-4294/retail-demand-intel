"""Store / Inventory Manager dashboard - Retail Demand Forecasting & Replenishment Intelligence.

    streamlit run app/streamlit_app.py

Every number on screen carries a provenance badge:
    OBSERVED  = from the cleaned UCI sales history
    PREDICTED = model forecast (LightGBM / fallback rules)
    SIMULATED = inventory, lead-time and cost assumptions (the dataset has no stock data)
"""
from __future__ import annotations

import glob
import json
import zlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retail.config import load_config  # noqa: E402
from retail.inventory import policy as pol  # noqa: E402
from retail.inventory.replenish import recommend  # noqa: E402
from retail.inventory.simulate import POLICIES, build_inputs, scenario_arrays, simulate_series  # noqa: E402

st.set_page_config(page_title="Retail Replenishment Intelligence", page_icon="📦", layout="wide")

CFG = load_config()
ART = CFG.artifacts_dir()
TODAY = pd.Timestamp(CFG["forecast"]["operational_origin"])

# ---------- palette (validated reference palette, light mode) ----------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STORE_COLOR = {"UK": SERIES[0], "EU": SERIES[1], "IE": SERIES[2], "ROW": SERIES[3]}
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
RISK_COLOR = {"Low": STATUS["good"], "Medium": STATUS["warning"], "High": STATUS["critical"]}
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STORE_NAMES = {"UK": "United Kingdom", "EU": "Europe", "IE": "Ireland", "ROW": "Rest of World"}


def style(fig: go.Figure, height=340, legend=True) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height + (40 if legend else 0),
                      margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(color=INK, size=13), hovermode="x unified" if legend else "closest",
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, title=None),
                      showlegend=legend, plot_bgcolor="white")
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK2))
    fig.update_traces(selector=dict(type="scatter"), line=dict(width=2))
    fig.update_traces(selector=dict(type="bar"), marker_line_width=0)
    return fig


def badge(kind: str) -> str:
    color = {"OBSERVED": "green", "PREDICTED": "blue", "SIMULATED": "orange", "DERIVED": "violet"}[kind]
    return f":{color}-badge[{kind}]"


def kpi(col, label, value, kind, help_text=None, delta=None):
    with col:
        st.metric(label, value, delta=delta, help=help_text, border=True)
        st.markdown(badge(kind))


# ---------------------------------------------------------------- data loading
@st.cache_data(show_spinner=False)
def pq(rel: str) -> pd.DataFrame:
    return pd.read_parquet(ART / rel)


@st.cache_data(show_spinner=False)
def csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(ART / rel)


@st.cache_data(show_spinner=False)
def js(rel: str):
    p = ART / rel
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def run_history() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(ART / "runs" / "run_*.json"))):
        d = json.loads(Path(f).read_text())
        for s in d["steps"]:
            rows.append({"run_id": d["run_id"], "started_utc": d["started_utc"], "run_status": d["status"],
                         "stage_arg": d.get("stage"), "step": s["step"], "step_status": s["status"],
                         "seconds": s.get("seconds"), "error": s.get("error", "")})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def dq_results() -> pd.DataFrame:
    """Latest result of every data-quality check across runs."""
    latest = {}
    for f in sorted(glob.glob(str(ART / "runs" / "run_*.json"))):
        d = json.loads(Path(f).read_text())
        for s in d["steps"]:
            for c in s.get("metrics", {}).get("dq", []) or []:
                latest[c["check"]] = {**c, "step": s["step"], "run_id": d["run_id"]}
    return pd.DataFrame(latest.values())


@st.cache_resource(show_spinner="Preparing simulation inputs...")
def sim_inputs():
    _, inputs = build_inputs(CFG)
    return inputs


def need(path: str) -> bool:
    if not (ART / path).exists():
        st.error(f"Missing artifact `{path}`. Run `bash scripts/run_all.sh` first (see README).")
        return False
    return True


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📦 Replenishment Intelligence")
st.sidebar.caption(f"Business day **{TODAY:%a %d %b %Y}** · horizon {CFG['forecast']['horizon_days']} days")
PAGES = ["Morning brief", "Demand trends", "Forecast explorer", "Stock risk", "Reorder actions",
         "What-if & policies", "Model & data health"]
page = st.sidebar.radio("Page", PAGES, label_visibility="collapsed")
if not need("serving/sku_dim") or not need("inventory/recommendations.parquet"):
    st.stop()
all_stores = ["UK", "EU", "IE", "ROW"]
cats = sorted(pq("serving/sku_dim").category.unique())
f_store = st.sidebar.multiselect("Store (regional channel)", all_stores, default=all_stores,
                                 format_func=lambda s: f"{s} - {STORE_NAMES[s]}")
f_cat = st.sidebar.multiselect("Category", cats, default=cats)
st.sidebar.divider()
st.sidebar.markdown(f"{badge('OBSERVED')} sales history  \n{badge('PREDICTED')} model forecasts  \n"
                    f"{badge('SIMULATED')} stock, lead times, costs  \n{badge('DERIVED')} rule-based fields")
st.sidebar.caption("Stores = countries grouped into 4 regional channels of one UK online retailer. "
                   "Categories are derived from product descriptions with keyword rules.")


def filt(df: pd.DataFrame) -> pd.DataFrame:
    out = df
    if "store_id" in out:
        out = out[out.store_id.isin(f_store)]
    if "category" in out:
        out = out[out.category.isin(f_cat)]
    return out


REC = filt(pq("inventory/recommendations.parquet"))
FC = filt(pq("forecast/operational_forecast.parquet"))


# ================================================================ PAGES
def page_brief():
    st.title("Morning brief")
    st.caption(f"What a store manager needs at 9am on {TODAY:%d %b %Y}: how trading went, what will sell, "
               "what will run out, and what to order.")
    daily = filt(pq("serving/daily_store_category"))
    daily["sale_date"] = pd.to_datetime(daily.sale_date)
    last30 = daily[daily.sale_date > TODAY - pd.Timedelta(days=30)]
    prev30 = daily[(daily.sale_date <= TODAY - pd.Timedelta(days=30)) & (daily.sale_date > TODAY - pd.Timedelta(days=60))]
    sm = filt(pq("serving/01_kpi_store_month"))
    sm_recent = sm[sm.month >= (TODAY - pd.Timedelta(days=90)).strftime("%Y-%m")]
    rr = filt(pq("serving/03_kpi_return_rate"))
    comp = csv("forecast/model_comparison.csv").set_index("model")
    rev, rev_prev = last30.revenue.sum(), prev30.revenue.sum()

    c = st.columns(4)
    kpi(c[0], "Revenue, last 30 days", f"£{rev:,.0f}", "OBSERVED", delta=f"{100 * (rev / rev_prev - 1):+.1f}% vs prior 30d")
    kpi(c[1], "Units sold, last 30 days", f"{last30.qty.sum():,.0f}", "OBSERVED")
    kpi(c[2], "Avg order value (last 3 months)", f"£{(sm_recent.revenue.sum() / max(sm_recent.orders.sum(), 1)):,.0f}", "OBSERVED")
    kpi(c[3], "Return rate (units)", f"{100 * rr.returned_units.sum() / rr.sold_units.sum():.1f}%", "OBSERVED")
    c = st.columns(4)
    risk14 = (REC.stockout_risk_14d >= 0.5).mean()
    kpi(c[0], "Stock-risk rate (14 days)", f"{100 * risk14:.1f}%", "SIMULATED",
        "Share of active store-SKUs with >= 50% probability of running out in the next 14 days.")
    kpi(c[1], "Estimated lost sales, 14 days", f"£{REC.est_lost_sales_gbp_14d.sum():,.0f}", "SIMULATED",
        "Expected units short x selling price, from forecast distribution vs simulated stock.")
    kpi(c[2], "Excess stock value", f"£{REC.excess_value_gbp.sum():,.0f}", "SIMULATED",
        "Stock beyond the order-up-to level + 30 days of cover, at unit cost.")
    dos = REC.days_of_supply.replace(np.inf, np.nan).median()
    kpi(c[3], "Median days of supply", f"{dos:.0f} days", "SIMULATED")
    c = st.columns(4)
    kpi(c[0], "Forecast units, next 14 days", f"{FC.forecast.sum():,.0f}", "PREDICTED")
    kpi(c[1], "Forecast WAPE (14-day totals)", f"{comp.loc['lgbm_point', 'total14_wape']:.1%}", "PREDICTED",
        "Weighted absolute % error of 14-day demand totals in the rolling backtest.",
        delta=f"{100 * (comp.loc['ma28', 'total14_wape'] - comp.loc['lgbm_point', 'total14_wape']):.1f} pts better than best baseline",)
    kpi(c[2], "Forecast bias", f"{comp.loc['lgbm_point', 'daily_bias']:+.1%}", "PREDICTED",
        "Negative = forecast below actual on average (risk of under-ordering).")
    n_orders = REC.action.isin(["ORDER NOW", "Order this week"]).sum()
    kpi(c[3], "Reorder recommendations", f"{n_orders:,}", "SIMULATED",
        f"£{REC.order_value_gbp.sum():,.0f} total order value at cost")

    st.subheader("Top 10 actions today")
    st.markdown(f"{badge('PREDICTED')} {badge('SIMULATED')} Ranked by stockout risk x expected lost sales.")
    top = REC.sort_values("priority_score", ascending=False).head(10)
    show_actions(top)

    st.subheader("Data status")
    data_status_panel(compact=True)


def show_actions(df: pd.DataFrame, height=400):
    sku = pq("serving/sku_dim")[["stock_code", "description"]]
    d = df.merge(sku, on="stock_code", how="left")
    cols = ["action", "store_id", "stock_code", "description", "category", "on_hand", "mu_d", "days_of_supply",
            "stockout_risk_7d", "stockout_risk_14d", "reorder_point", "order_qty", "reorder_date",
            "expected_arrival", "est_lost_sales_gbp_14d", "supplier_group", "method"]
    st.dataframe(
        d[cols], hide_index=True, width="stretch", height=height,
        column_config={
            "action": "Action", "store_id": "Store", "stock_code": "SKU", "description": "Product",
            "on_hand": st.column_config.NumberColumn("On hand (sim.)", format="%d"),
            "mu_d": st.column_config.NumberColumn("Forecast / open day", format="%.1f"),
            "days_of_supply": st.column_config.NumberColumn("Days of supply", format="%.0f"),
            "stockout_risk_7d": st.column_config.ProgressColumn("Risk 7d", min_value=0, max_value=1, format="percent"),
            "stockout_risk_14d": st.column_config.ProgressColumn("Risk 14d", min_value=0, max_value=1, format="percent"),
            "reorder_point": st.column_config.NumberColumn("Reorder point", format="%.0f"),
            "order_qty": st.column_config.NumberColumn("Order qty", format="%d"),
            "reorder_date": st.column_config.DateColumn("Order by"),
            "expected_arrival": st.column_config.DateColumn("Arrives ~"),
            "est_lost_sales_gbp_14d": st.column_config.NumberColumn("Est. lost sales 14d", format="£%.0f"),
            "supplier_group": "Supplier", "method": "Forecast method",
        })


def data_status_panel(compact=False):
    hist = run_history()
    dq = dq_results()
    stream = ART / "stream_metrics.jsonl"
    c = st.columns(4)
    if len(hist):
        last = hist.sort_values("started_utc").iloc[-1]
        ok = (hist.groupby("run_id").run_status.first() == "SUCCESS").sum()
        c[0].metric("Last pipeline run", last.started_utc.replace("T", " ")[:16] + " UTC", f"{last.run_status}",
                    delta_color="normal" if last.run_status == "SUCCESS" else "inverse", border=True)
        c[1].metric("Successful runs", f"{ok} / {hist.run_id.nunique()}", border=True)
    if len(dq):
        c[2].metric("Data-quality checks passing", f"{int(dq.passed.sum())} / {len(dq)}",
                    delta="all critical pass" if dq[dq.critical].passed.all() else "CRITICAL FAILURE",
                    delta_color="normal" if dq[dq.critical].passed.all() else "inverse", border=True)
    if stream.exists():
        lines = [json.loads(x) for x in stream.read_text().splitlines() if x.strip()]
        if lines:
            c[3].metric("Simulated stream", f"{len(lines)} micro-batches",
                        f"latest data {lines[-1]['data_to']}", border=True)
    else:
        c[3].metric("Simulated stream", "not run", border=True)
    m = js("runs/latest_run.json")
    if not compact and m:
        st.json(m, expanded=False)


def page_trends():
    st.title("Demand trends")
    st.markdown(f"{badge('OBSERVED')} Descriptive and diagnostic analytics on the cleaned sales history "
                "(Dec 2009 – Dec 2011).")
    sm = filt(pq("serving/01_kpi_store_month"))
    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(sm, x="month", y="revenue", color="store_id", color_discrete_map=STORE_COLOR,
                      title="Q1 · Monthly revenue by store (£)", labels={"revenue": "Revenue (£)", "month": ""})
        st.plotly_chart(style(fig), width="stretch")
        st.caption("UK dominates (~85% of revenue). Every store peaks in Sep–Nov ahead of Christmas.")
    with c2:
        cm = filt(pq("serving/02_kpi_category_month"))
        piv = cm.pivot_table(index="category", columns="month", values="units", aggfunc="sum").fillna(0)
        piv = piv.div(piv.max(axis=1), axis=0)
        fig = px.imshow(piv, color_continuous_scale=SEQ, aspect="auto",
                        title="Q2 · Seasonality by category (units, scaled per category)",
                        labels=dict(color="Share of peak"))
        st.plotly_chart(style(fig, legend=False), width="stretch")
        st.caption("Seasonal & Christmas items are near-zero outside Sep–Dec: static reorder rules fail for them.")
    c1, c2 = st.columns(2)
    with c1:
        wd = filt(pq("serving/05_kpi_weekday_pattern"))
        wd = wd.sort_values("dow")
        fig = px.bar(wd, x="weekday", y="avg_daily_units", color="store_id", barmode="group",
                     color_discrete_map=STORE_COLOR, title="Q3 · Average units per open day, by weekday",
                     labels={"avg_daily_units": "Units / day", "weekday": ""})
        st.plotly_chart(style(fig), width="stretch")
        st.caption("Thursday is the busiest day; Sunday is light; the business does not trade on Saturdays "
                   "(one exception in two years), so Saturdays are treated as closed, not zero demand.")
    with c2:
        he = pq("serving/06_kpi_holiday_season_effect")
        he["segment"] = he.season.str[2:] + np.where(he.within_3_days_before_holiday, " · pre-holiday", "")
        fig = px.bar(he, x="segment", y="avg_daily_units", title="Q4 · Season & holiday effect (all stores)",
                     labels={"avg_daily_units": "Units / open day", "segment": ""},
                     color_discrete_sequence=[SERIES[0]], hover_data=["open_days"])
        st.plotly_chart(style(fig, legend=False), width="stretch")
        st.caption("Sep–Nov demand is ~55% above Mar–Aug. Days just before bank holidays are quieter (B2B buyers).")
    c1, c2 = st.columns(2)
    with c1:
        rr = filt(pq("serving/03_kpi_return_rate"))
        g = rr.groupby("category")[["sold_units", "returned_units"]].sum().reset_index()
        g["return_rate"] = g.returned_units / g.sold_units
        fig = px.bar(g.sort_values("return_rate"), x="return_rate", y="category", orientation="h",
                     title="Q5 · Return rate by category", labels={"return_rate": "Returned / sold units", "category": ""},
                     color_discrete_sequence=[SERIES[0]])
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style(fig, legend=False), width="stretch")
    with c2:
        du = filt(pq("serving/07_kpi_discount_uplift"))
        fig = px.bar(du, x="avg_units_when_sold", y="category", color="day_type", barmode="group", orientation="h",
                     color_discrete_map={"discount_day": SERIES[1], "normal_day": SERIES[0]},
                     title="Q6 · Units per sale-day on 'discount days' vs normal",
                     labels={"avg_units_when_sold": "Avg units when sold", "category": ""})
        st.plotly_chart(style(fig), width="stretch")
        st.markdown(f"{badge('DERIVED')} A 'discount day' = average price < 90% of the SKU's usual price. "
                    "The 4–5x uplift is mostly **reverse causality** (bulk buyers get lower unit prices), so this "
                    "proxy is *not* used as a model feature.")
    st.subheader("ABC analysis and demand types")
    c1, c2 = st.columns(2)
    with c1:
        abc = filt(pq("serving/04_kpi_abc_skus"))
        s = abc.groupby("abc_class").agg(skus=("stock_code", "size"), revenue=("revenue", "sum")).reset_index()
        s["revenue_share"] = s.revenue / s.revenue.sum()
        s["sku_share"] = s.skus / s.skus.sum()
        st.dataframe(s, hide_index=True, width="stretch", column_config={
            "revenue": st.column_config.NumberColumn("Revenue", format="£%.0f"),
            "revenue_share": st.column_config.NumberColumn("Revenue share", format="percent"),
            "sku_share": st.column_config.NumberColumn("SKU share", format="percent")})
        st.caption("A-class: the top ~20% of SKUs generate 80% of revenue; they get the most attention.")
    with c2:
        dc = filt(pq("serving/08_kpi_demand_class"))
        fig = px.bar(dc, x="store_id", y="series", color="demand_class", barmode="stack",
                     color_discrete_sequence=SERIES, title="Store-SKU series by demand type (Syntetos–Boylan)",
                     labels={"series": "Series", "store_id": ""})
        st.plotly_chart(style(fig), width="stretch")
        st.caption("Most series are intermittent or lumpy (many zero days): this is why daily WAPE is high "
                   "and why 14-day totals matter for ordering.")


def page_forecast():
    st.title("Forecast explorer")
    st.markdown(f"{badge('OBSERVED')} history · {badge('PREDICTED')} next 14 days with P90 band")
    sku = pq("serving/sku_dim")[["stock_code", "description"]]
    opts = (REC.merge(sku, on="stock_code").sort_values("fc_14d", ascending=False))
    if opts.empty:
        st.info("No series for the current filters.")
        return
    labels = (opts.store_id + " · " + opts.stock_code + " · " + opts.description.str.slice(0, 40)).tolist()
    c1, c2 = st.columns([3, 1])
    choice = c1.selectbox("Store · SKU (sorted by forecast volume)", range(len(labels)), format_func=lambda i: labels[i])
    horizon = c2.radio("Horizon", [7, 14], index=1, horizontal=True)
    row = opts.iloc[choice]
    store, code = row.store_id, row.stock_code
    hist = pq("serving/daily_store_sku_recent")
    hist = hist[(hist.store_id == store) & (hist.stock_code == code)].copy()
    hist["sale_date"] = pd.to_datetime(hist.sale_date)
    hist = hist[hist.sale_date > TODAY - pd.Timedelta(days=120)]
    f = FC[(FC.store_id == store) & (FC.stock_code == code) & (FC.horizon_day <= horizon)]
    bt = pq("forecast/backtest_predictions.parquet")
    bt = bt[(bt.store_id == store) & (bt.stock_code == code)]

    fig = go.Figure()
    hopen = hist[hist.is_open == 1]
    fig.add_trace(go.Scatter(x=hopen.sale_date, y=hopen.qty_demand, name="Actual demand (observed)",
                             line=dict(color=INK2, width=1.5), mode="lines"))
    if len(bt):
        fig.add_trace(go.Scatter(x=bt.sale_date, y=bt.lgbm_point, name="Backtest forecast",
                                 line=dict(color=SERIES[1], width=2, dash="dot"), mode="lines"))
    fo = f[f.is_open == 1]
    # P90 band = area between the forecast and the P90 line
    fig.add_trace(go.Scatter(x=fo.sale_date, y=fo.forecast, line=dict(width=0, color=SERIES[0]),
                             mode="lines", showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fo.sale_date, y=fo.p90, name="P90 high-demand band", mode="lines",
                             line=dict(width=1, color=SERIES[0], dash="dot"), fill="tonexty",
                             fillcolor="rgba(37,125,224,0.15)"))
    fig.add_trace(go.Scatter(x=fo.sale_date, y=fo.forecast, name="Forecast (predicted)",
                             line=dict(color=SERIES[0], width=2.5), mode="lines+markers", marker=dict(size=8)))
    fig.add_vline(x=TODAY, line_dash="dash", line_color=INK2)
    fig.add_annotation(x=TODAY, y=1, yref="paper", text="today", showarrow=False, xanchor="right", font=dict(color=INK2))
    fig.update_layout(title=f"{store} · {code} · {row.description}", yaxis_title="Units per open day")
    st.plotly_chart(style(fig, 420), width="stretch")

    c = st.columns(4)
    kpi(c[0], f"Forecast units, next {horizon}d", f"{f.forecast.sum():,.0f}", "PREDICTED")
    kpi(c[1], f"P90 units, next {horizon}d", f"{f.p90.sum():,.0f}", "PREDICTED")
    kpi(c[2], "Method", {"lgbm": "LightGBM", "ma28_sparse": "28-day avg (sparse)",
                         "launch_prior": "Launch prior (new SKU)"}[row.method], "DERIVED")
    if len(bt):
        from retail.forecasting.common import wape
        kpi(c[3], "This series' backtest WAPE (daily)", f"{wape(bt.qty_demand, bt.lgbm_point):.0%}", "PREDICTED")

    if row.method == "lgbm":
        st.subheader("Why this forecast? (TreeSHAP drivers, summed over 14 days)")
        drv = pq("forecast/forecast_drivers.parquet")
        drv = drv[(drv.store_id == store) & (drv.stock_code == code)].copy()
        drv["abs"] = drv.contribution.abs()
        drv = drv.nlargest(8, "abs").sort_values("contribution")
        drv["direction"] = np.where(drv.contribution >= 0, "raises forecast", "lowers forecast")
        fig = px.bar(drv, x="contribution", y="feature", orientation="h", color="direction",
                     color_discrete_map={"raises forecast": SERIES[0], "lowers forecast": SERIES[1]},
                     labels={"contribution": "Contribution (model output units)", "feature": ""})
        st.plotly_chart(style(fig, 300), width="stretch")
        st.caption("Contributions are on the model's internal (log-link Tweedie) scale; positive bars push the "
                   "forecast up. Lags are >= 14 days so every feature is known on the forecast date.")
    else:
        st.info("This series is forecast with a transparent fallback rule (not enough history for the model). "
                "New SKUs use the category × store launch prior; sparse SKUs use the 28-open-day average.")
    with st.expander("Forecast table"):
        st.dataframe(f[["sale_date", "is_open", "forecast", "p50", "p90", "method", "label"]], hide_index=True)


def page_risk():
    st.title("Stock risk")
    st.markdown(f"{badge('PREDICTED')} demand × {badge('SIMULATED')} stock on hand → probability of running "
                "out before replenishment, assuming no new stock arrives in the window.")
    h = st.radio("Window", ["7 days", "14 days"], index=1, horizontal=True)
    col = "stockout_risk_7d" if h == "7 days" else "stockout_risk_14d"
    r = REC.copy()
    r["high"] = r[col] >= 0.5
    piv = r.pivot_table(index="category", columns="store_id", values="high", aggfunc="mean")
    cnt = r.pivot_table(index="category", columns="store_id", values="high", aggfunc="size")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.imshow(piv, color_continuous_scale=SEQ, zmin=0, zmax=max(0.5, float(np.nanmax(piv.values))),
                        text_auto=".0%", aspect="auto",
                        title=f"Share of store-SKUs with ≥50% stockout risk in {h}",
                        labels=dict(color="High-risk share", x="Store", y=""))
        fig.update_traces(customdata=cnt.values, hovertemplate="%{y} · %{x}<br>high-risk share %{z:.0%}<br>series %{customdata}")
        st.plotly_chart(style(fig, 420, legend=False), width="stretch")
    with c2:
        band = r.assign(band=pol.risk_band(r[col])).groupby(["store_id", "band"]).size().reset_index(name="series")
        fig = px.bar(band, x="store_id", y="series", color="band", color_discrete_map=RISK_COLOR,
                     category_orders={"band": ["High", "Medium", "Low"]},
                     title="Series by risk band (High ≥50%, Medium 20–50%)", labels={"store_id": "", "series": "Series"})
        st.plotly_chart(style(fig, 420), width="stretch")
    c = st.columns(3)
    kpi(c[0], f"High-risk series ({h})", f"{int(r.high.sum()):,}", "SIMULATED")
    kpi(c[1], "Expected units short, 14d", f"{r.exp_short_units_14d.sum():,.0f}", "SIMULATED")
    kpi(c[2], "Estimated lost sales, 14d", f"£{r.est_lost_sales_gbp_14d.sum():,.0f}", "SIMULATED")
    st.subheader("Highest-risk store-SKUs")
    min_risk = st.slider("Minimum risk", 0.0, 1.0, 0.5, 0.05)
    show_actions(r[r[col] >= min_risk].sort_values([col, "est_lost_sales_gbp_14d"], ascending=False).head(200), 420)
    st.caption("Risk uses a Normal approximation of 7/14-day demand (mean = forecast, sd = backtest forecast "
               "error x √open days). For very intermittent items this is approximate - see limitations.")


def page_reorder():
    st.title("Reorder actions")
    st.markdown(f"{badge('PREDICTED')} {badge('SIMULATED')} Weekly-review order-up-to policy at "
                f"{int(100 * CFG['inventory']['service_level'])}% service level. Safety stock covers demand AND "
                "lead-time uncertainty: SS = z·√(L·σd² + μd²·σL²).")
    acts = st.multiselect("Show actions", ["ORDER NOW", "Order this week", "Overstocked - hold", "OK"],
                          default=["ORDER NOW", "Order this week"])
    sup = st.multiselect("Supplier group (lead time)", ["A", "B", "C"], default=["A", "B", "C"],
                         format_func=lambda g: f"{g} (~{CFG['inventory']['supplier_groups'][g]['lead_mean']} days)")
    r = REC[REC.action.isin(acts) & REC.supplier_group.isin(sup)].sort_values("priority_score", ascending=False)
    c = st.columns(4)
    kpi(c[0], "Lines to order", f"{(r.order_qty > 0).sum():,}", "SIMULATED")
    kpi(c[1], "Units to order", f"{r.order_qty.sum():,.0f}", "SIMULATED")
    kpi(c[2], "Order value at cost", f"£{r.order_value_gbp.sum():,.0f}", "SIMULATED")
    kpi(c[3], "Overstocked series (hold)", f"{(REC.action == 'Overstocked - hold').sum():,}", "SIMULATED",
        f"£{REC.excess_value_gbp.sum():,.0f} tied up · £{REC.excess_holding_cost_gbp_month.sum():,.0f}/month to hold")
    show_actions(r, 520)
    st.download_button("⬇ Download purchase list (CSV)", r.to_csv(index=False).encode(),
                       file_name=f"reorder_list_{TODAY:%Y%m%d}.csv", mime="text/csv")
    by = r.groupby(["supplier_group", "store_id"]).order_value_gbp.sum().reset_index()
    fig = px.bar(by, x="supplier_group", y="order_value_gbp", color="store_id", color_discrete_map=STORE_COLOR,
                 title="Order value by supplier group", labels={"order_value_gbp": "£ at cost", "supplier_group": "Supplier"})
    st.plotly_chart(style(fig, 300), width="stretch")


def page_whatif():
    st.title("What-if & replenishment policies")
    tab1, tab2 = st.tabs(["Portfolio what-if", "Policy simulator (stretch goal)"])
    with tab1:
        st.markdown(f"{badge('SIMULATED')} Change the assumptions and see how risk, orders and costs respond.")
        c = st.columns(4)
        sl = c[0].slider("Service level", 0.80, 0.995, float(CFG["inventory"]["service_level"]), 0.005)
        lead = c[1].slider("Supplier delay (+days)", 0, 21, 0)
        dm = c[2].slider("Demand shock (x)", 0.5, 2.5, 1.0, 0.1)
        rev = c[3].slider("Review period (days)", 1, 14, CFG["inventory"]["review_period_days"])
        base, new = what_if(sl0 := CFG["inventory"]["service_level"], 0, 1.0, CFG["inventory"]["review_period_days"]), \
            what_if(sl, lead, dm, rev)
        base, new = filt(base), filt(new)
        c = st.columns(4)
        for col, label, fn, fmt in [
            (c[0], "Stock-risk rate 14d", lambda d: (d.stockout_risk_14d >= 0.5).mean(), "{:.1%}"),
            (c[1], "Est. lost sales 14d", lambda d: d.est_lost_sales_gbp_14d.sum(), "£{:,.0f}"),
            (c[2], "Order value (at cost)", lambda d: d.order_value_gbp.sum(), "£{:,.0f}"),
            (c[3], "Safety stock units", lambda d: d.safety_stock.sum(), "{:,.0f}"),
        ]:
            b, n = fn(base), fn(new)
            col.metric(label, fmt.format(n), delta=fmt.format(n - b).replace("£-", "-£"), delta_color="off", border=True)
        bands = pd.concat([
            base.assign(view="Baseline", band=pol.risk_band(base.stockout_risk_14d)),
            new.assign(view="Your scenario", band=pol.risk_band(new.stockout_risk_14d))])
        bands = bands.groupby(["view", "band"]).size().reset_index(name="series")
        fig = px.bar(bands, x="band", y="series", color="view", barmode="group",
                     category_orders={"band": ["High", "Medium", "Low"]},
                     color_discrete_map={"Baseline": "#9c9c9c", "Your scenario": SERIES[0]},
                     title="Store-SKUs by 14-day stockout-risk band", labels={"band": "", "series": "Series"})
        st.plotly_chart(style(fig, 300), width="stretch")
        acts = pd.concat([base.assign(view="Baseline"), new.assign(view="Your scenario")])
        acts = acts.groupby(["view", "action"]).size().reset_index(name="series")
        st.dataframe(acts.pivot(index="action", columns="view", values="series").fillna(0).astype(int), width="stretch")
        st.caption(f"Baseline = {int(sl0 * 100)}% service level, no delay, no shock, weekly review. Stock on hand is "
                   "held fixed (simulated snapshot) while the assumptions change.")
    with tab2:
        st.markdown(f"{badge('OBSERVED')} demand (15 Oct – 9 Dec 2011) · {badge('PREDICTED')} backtest forecasts "
                    f"(no look-ahead) · {badge('SIMULATED')} stock, lead times, costs")
        pc = csv("inventory/policy_comparison.csv")
        names = {"sQ_static": "(s,Q) static", "RS_static": "Weekly, historical avg",
                 "RS_forecast": "Weekly, forecast", "RS_p90": "Weekly, P90 forecast"}
        pc["policy_name"] = pc.policy.map(names)
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(pc, x="scenario", y="fill_rate", color="policy_name", barmode="group",
                         color_discrete_sequence=SERIES, title="Fill rate by policy and shock scenario (300 top series)",
                         labels={"fill_rate": "Fill rate", "scenario": ""},
                         category_orders={"scenario": ["base", "promo_shock", "supplier_delay", "combined"]})
            fig.update_yaxes(tickformat=".0%", range=[0.75, 1])
            st.plotly_chart(style(fig), width="stretch")
        with c2:
            fig = px.bar(pc, x="scenario", y="total_cost_gbp", color="policy_name", barmode="group",
                         color_discrete_sequence=SERIES, title="Total cost = holding + ordering + lost margin (£)",
                         labels={"total_cost_gbp": "£", "scenario": ""},
                         category_orders={"scenario": ["base", "promo_shock", "supplier_delay", "combined"]})
            st.plotly_chart(style(fig), width="stretch")
        st.dataframe(pc.drop(columns="policy"), hide_index=True, width="stretch", column_config={
            "fill_rate": st.column_config.NumberColumn(format="percent"),
            "stockout_days_pct": st.column_config.NumberColumn("Stockout days", format="percent"),
            "lost_sales_gbp": st.column_config.NumberColumn(format="£%.0f"),
            "avg_stock_value_gbp": st.column_config.NumberColumn(format="£%.0f"),
            "holding_cost_gbp": st.column_config.NumberColumn(format="£%.0f"),
            "total_cost_gbp": st.column_config.NumberColumn(format="£%.0f")})
        st.subheader("Simulate one series")
        inputs = sim_inputs()
        keys = sorted(inputs.keys())
        sku = pq("serving/sku_dim").set_index("stock_code").description
        k = st.selectbox("Series", range(len(keys)), format_func=lambda i: f"{keys[i][0]} · {keys[i][1]} · {sku.get(keys[i][1], '')[:40]}")
        c = st.columns(4)
        p = c[0].selectbox("Policy", POLICIES, index=2, format_func=lambda x: names[x])
        scen = c[1].selectbox("Scenario", ["base", "promo_shock", "supplier_delay", "combined"])
        sl = c[2].slider("Service level ", 0.80, 0.995, 0.95, 0.005)
        x = inputs[keys[k]]
        mult, shift = scenario_arrays(x, scen, CFG["inventory"])
        extra = c[3].slider("Extra supplier delay (days)", 0, 14, 0)
        res = simulate_series(x, p, service_level=sl, demand_mult=mult, lead_shift=shift + extra,
                              seed=zlib.crc32(keys[k][1].encode()) % 10_000)
        tr = res.pop("trajectory")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tr.date, y=tr.on_hand, name="Stock on hand (simulated)",
                                 line=dict(color=SERIES[0], width=2), fill="tozeroy", fillcolor="rgba(37,125,224,0.10)"))
        fig.add_trace(go.Bar(x=tr.date, y=tr.demand, name="Demand (observed x shock)", marker_color=GRID))
        fig.add_trace(go.Bar(x=tr.date, y=-tr.lost, name="Lost sales (units)", marker_color=STATUS["critical"]))
        fig.add_trace(go.Scatter(x=tr.date[tr.arrived > 0], y=tr.on_hand[tr.arrived > 0], mode="markers",
                                 name="Delivery arrives", marker=dict(size=10, symbol="triangle-up", color=SERIES[5])))
        fig.update_layout(barmode="overlay", yaxis_title="Units", title=f"{names[p]} · {scen}")
        st.plotly_chart(style(fig, 380), width="stretch")
        c = st.columns(5)
        c[0].metric("Fill rate", f"{res['fill_rate']:.1%}", border=True)
        c[1].metric("Stockout days", f"{res['stockout_days_pct']:.0%}", border=True)
        c[2].metric("Lost sales", f"£{res['lost_sales_gbp']:,.0f}", border=True)
        c[3].metric("Orders placed", f"{res['orders']}", border=True)
        c[4].metric("Total cost", f"£{res['total_cost_gbp']:,.0f}", border=True)


@st.cache_data(show_spinner="Recomputing recommendations...")
def what_if(sl, lead, dm, rev):
    m = pq("inventory/inventory_master.parquet")
    fc = pq("forecast/operational_forecast.parquet")
    err = pq("inventory/demand_uncertainty.parquet")
    return recommend(m, fc, err, sl, rev, CFG["inventory"]["holding_cost_rate_annual"], TODAY,
                     lead_shift=lead, demand_mult=dm)


def page_health():
    st.title("Model & data health")
    t1, t2, t3, t4 = st.tabs(["Forecast accuracy", "Error analysis", "Pipeline & data quality", "Limitations"])
    with t1:
        st.markdown(f"{badge('PREDICTED')} Rolling-origin backtest: 4 folds × 14 days "
                    f"({', '.join(CFG['forecast']['backtest_origins'])}); train only on data up to each origin.")
        comp = csv("forecast/model_comparison.csv")
        nice = {"naive": "Naive (last value)", "seasonal_naive": "Seasonal naive (same weekday)",
                "ma28": "Moving average 28d", "lgbm_point": "LightGBM (Tweedie)", "lgbm_p50": "LightGBM P50",
                "mllib_gbt": "Spark MLlib GBT", "mllib_rf": "Spark MLlib Random Forest"}
        comp["Model"] = comp.model.map(nice)
        comp["kind"] = np.where(comp.model.isin(["naive", "seasonal_naive", "ma28"]), "baseline", "model")
        c1, c2 = st.columns(2)
        with c1:
            d = comp.sort_values("total14_wape")
            fig = px.bar(d, x="total14_wape", y="Model", orientation="h", color="kind",
                         color_discrete_map={"baseline": "#9c9c9c", "model": SERIES[0]},
                         title="WAPE of 14-day demand totals (lower is better)", labels={"total14_wape": "WAPE", "Model": ""})
            fig.update_xaxes(tickformat=".0%")
            st.plotly_chart(style(fig), width="stretch")
        with c2:
            bf = csv("forecast/metrics_by_fold.csv")
            ml = ART / "forecast" / "mllib_metrics.csv"
            if ml.exists():
                bf = pd.concat([bf, pd.read_csv(ml)[["fold", "origin", "model", "wape", "smape", "bias", "mae"]]])
            bf["Model"] = bf.model.map(nice)
            sel = bf[bf.model.isin(["seasonal_naive", "ma28", "lgbm_point", "mllib_gbt"])]
            fig = px.line(sel, x="origin", y="wape", color="Model", markers=True,
                          color_discrete_map={nice["seasonal_naive"]: "#9c9c9c", nice["ma28"]: SERIES[1],
                                              nice["lgbm_point"]: SERIES[0], nice["mllib_gbt"]: SERIES[2]},
                          title="Daily WAPE per fold (stability over time)", labels={"wape": "WAPE", "origin": "Forecast origin"})
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(style(fig), width="stretch")
        st.dataframe(comp.drop(columns=["model", "kind"]).set_index("Model").round(4), width="stretch")
        s = js("forecast/backtest_summary.json")
        c = st.columns(3)
        c[0].metric("P90 coverage (target 90%)", f"{s['p90_coverage']:.1%}", border=True)
        cs = s["cold_start"]
        c[1].metric("Cold-start bias (mean prior)", f"{cs['mean_prior_bias']:+.1%}", border=True,
                    help=f"{cs['evaluated_new_series']} launches evaluated. Median prior: WAPE "
                         f"{cs['median_prior_wape']:.0%}, bias {cs['median_prior_bias']:+.0%}.")
        c[2].metric("Test rows scored", f"{s['test_rows']:,}", border=True)
        st.markdown("**Reading the metrics.** Daily WAPE near 100% is normal for intermittent SKU-day demand "
                    "(most days are 0 or 1-2 units). Replenishment orders cover 1–4 weeks, so the **14-day-total "
                    "WAPE** is the decision-relevant number. sMAPE is shown for completeness but penalises any "
                    "small forecast on a zero day with 200%, so it favours models that predict exact zeros.")
        c1, c2 = st.columns(2)
        with c1:
            fi = csv("forecast/shap_global.csv").head(12).sort_values("mean_abs_shap")
            fig = px.bar(fi, x="mean_abs_shap", y="feature", orientation="h", color_discrete_sequence=[SERIES[0]],
                         title="Global feature impact (mean |TreeSHAP|, last fold)", labels={"mean_abs_shap": "", "feature": ""})
            st.plotly_chart(style(fig, 380, legend=False), width="stretch")
        with c2:
            hz = csv("forecast/error_by_horizon_day.csv")
            hz = hz.melt(id_vars="horizon_day", value_vars=["seasonal_naive_wape", "lgbm_point_wape"],
                         var_name="model", value_name="wape")
            hz["model"] = hz.model.map({"seasonal_naive_wape": "Seasonal naive", "lgbm_point_wape": "LightGBM"})
            fig = px.line(hz, x="horizon_day", y="wape", color="model", markers=True,
                          color_discrete_sequence=[SERIES[1], SERIES[0]],
                          title="Error by days ahead", labels={"horizon_day": "Days after origin", "wape": "Daily WAPE"})
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(style(fig, 380), width="stretch")
    with t2:
        st.markdown("**Q · How does forecast error vary by category and store?**")
        c1, c2 = st.columns(2)
        for col, dim, title in [(c1, "category", "by category"), (c2, "store_id", "by store")]:
            e = csv(f"forecast/error_by_{dim}.csv")
            e = e.melt(id_vars=[dim, "rows", "actual_units"], value_vars=["seasonal_naive_wape", "lgbm_point_wape"],
                       var_name="model", value_name="wape")
            e["model"] = e.model.map({"seasonal_naive_wape": "Seasonal naive", "lgbm_point_wape": "LightGBM"})
            fig = px.bar(e, x="wape", y=dim, color="model", barmode="group", orientation="h",
                         color_discrete_map={"Seasonal naive": "#9c9c9c", "LightGBM": SERIES[0]},
                         title=f"Daily WAPE {title}", labels={"wape": "WAPE", dim: ""}, hover_data=["actual_units"])
            fig.update_xaxes(tickformat=".0%")
            col.plotly_chart(style(fig, 380), width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            e = csv("forecast/error_by_demand_class.csv")
            st.markdown("**By demand type**")
            st.dataframe(e.round(3), hide_index=True, width="stretch")
        with c2:
            e = csv("forecast/error_by_abc_class.csv")
            st.markdown("**By ABC class**")
            st.dataframe(e.round(3), hide_index=True, width="stretch")
        st.markdown("**Largest error contributors** - mostly bulk-order spikes that no history could predict.")
        st.dataframe(csv("forecast/top_error_series.csv").round(2), hide_index=True, width="stretch")
    with t3:
        data_status_panel()
        dq = dq_results()
        if len(dq):
            dq["status"] = np.where(dq.passed, "✅ pass", np.where(dq.critical, "⛔ FAIL", "⚠️ warn"))
            st.dataframe(dq[["status", "check", "value", "threshold", "critical", "step"]].astype(str),
                         hide_index=True, width="stretch")
        c1, c2, c3 = st.columns(3)
        mr, pig, bm = js("crosscheck_mapreduce.json"), js("crosscheck_pig.json"), js("benchmarks.json")
        with c1:
            st.markdown("**MapReduce vs Spark**")
            st.write("✅ all counters match" if mr and mr["all_match"] else ("⚠️ mismatch" if mr else "not run yet"))
            if mr:
                st.caption(f"{mr['comparisons']} country × metric counters compared")
        with c2:
            st.markdown("**Pig vs Spark SQL**")
            st.write("✅ store × month KPIs match" if pig and pig["all_match"] else ("⚠️ mismatch" if pig else "not run yet (run pig/)"))
        with c3:
            st.markdown("**Storage benchmark**")
            if bm:
                st.write(f"CSV scan {bm['csv_full_scan_sec']}s → partitioned Parquet {bm['parquet_partition_pruned_sec']}s")
                st.caption("Partition pruning confirmed in the physical plan" if bm["parquet_plan_has_partition_filter"] else "")
        stream = ART / "stream_metrics.jsonl"
        if stream.exists():
            st.markdown(f"**Simulated stream micro-batches** {badge('SIMULATED')}")
            st.dataframe(pd.read_json(stream, lines=True), hide_index=True, width="stretch")
        rh = run_history()
        if len(rh):
            st.markdown("**Pipeline step history**")
            st.dataframe(rh.sort_values("started_utc", ascending=False), hide_index=True, width="stretch")
    with t4:
        st.markdown(Path(ROOT / "docs" / "limitations.md").read_text() if (ROOT / "docs" / "limitations.md").exists()
                    else "See docs/limitations.md")


{"Morning brief": page_brief, "Demand trends": page_trends, "Forecast explorer": page_forecast,
 "Stock risk": page_risk, "Reorder actions": page_reorder, "What-if & policies": page_whatif,
 "Model & data health": page_health}[page]()
