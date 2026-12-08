"""Day-by-day inventory simulation: compares replenishment policies under shocks (stretch goal).

Demand = the OBSERVED daily demand during the backtest period (2011-10-15 .. 2011-12-09).
Stock, lead times and costs = SIMULATED (config.inventory). Forecasts = backtest forecasts
that were made at each fold's origin, so no policy ever sees the future.

Policies
  sQ_static      continuous review: when position <= s order EOQ (s, Q from history)
  RS_static      weekly review, order up to S from HISTORICAL mean/std
  RS_forecast    weekly review, order up to S from the LightGBM forecast for the next L+R days
  RS_p90         weekly review, order up to the sum of P90 forecasts for the next L+R days
Scenarios
  base, promo_shock (unplanned demand x1.8 for 7 days), supplier_delay (+7 days lead time
  for orders placed 1-21 Nov), combined.

    python -m retail.inventory.simulate
"""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import load_config
from . import policy as pol

KEYS = ["store_id", "stock_code"]
POLICIES = ["sQ_static", "RS_static", "RS_forecast", "RS_p90"]


@dataclass
class SeriesInputs:
    dates: np.ndarray          # datetime64[D], all calendar days
    is_open: np.ndarray        # 0/1
    demand: np.ndarray         # observed demand (0 on closed days)
    forecast: np.ndarray       # point forecast known at the fold origin (0 if closed)
    p90: np.ndarray
    fold_end: np.ndarray       # index of the last day covered by the forecast available on that day
    price: float
    unit_cost: float
    lead_mean: float
    lead_std: float
    hist_mu: float             # historical mean daily demand (open days, 91 days before the period)
    hist_sigma: float


def simulate_series(x: SeriesInputs, policy: str, *, service_level=0.95, review=7, order_cost=15.0,
                    holding_rate=0.25, demand_mult=None, lead_shift=None, seed=0, start_stock=None) -> dict:
    """Simulate one series under one policy. Returns KPIs + the daily trajectory."""
    n = len(x.dates)
    rng = np.random.default_rng(seed)
    lt_draws = np.maximum(1, np.round(rng.normal(x.lead_mean, x.lead_std, 200))).astype(int)
    z = pol.z_value(service_level)
    demand = x.demand * (demand_mult if demand_mult is not None else 1.0)
    lead_shift = lead_shift if lead_shift is not None else np.zeros(n)
    ss = float(pol.safety_stock(z, x.hist_mu, x.hist_sigma, x.lead_mean + review, x.lead_std))
    S_static = float(pol.order_up_to(x.hist_mu, x.lead_mean, review, ss))
    ss_cont = float(pol.safety_stock(z, x.hist_mu, x.hist_sigma, x.lead_mean, x.lead_std))
    s_cont = float(pol.reorder_point(x.hist_mu, x.lead_mean, ss_cont))
    Q = max(1.0, float(pol.eoq(x.hist_mu * 365 * pol.OPEN_FRACTION, order_cost, x.unit_cost, holding_rate)))
    on_hand = float(S_static if start_stock is None else start_stock)
    pipeline: list[tuple[int, float]] = []
    n_orders = 0
    rows = []
    for t in range(n):
        arrived = sum(q for d, q in pipeline if d == t)
        pipeline = [(d, q) for d, q in pipeline if d != t]
        on_hand += arrived
        dmd = demand[t] if x.is_open[t] else 0.0
        sold = min(on_hand, dmd)
        lost = dmd - sold
        on_hand -= sold
        position = on_hand + sum(q for _, q in pipeline)
        order = 0.0
        is_review = (t % review == 0)
        L = int(lt_draws[n_orders % len(lt_draws)] + lead_shift[t])
        if policy == "sQ_static":
            if position <= s_cont:
                order = Q * np.ceil((s_cont - position) / Q + 1e-9)
        elif is_review:
            if policy == "RS_static":
                target = S_static
            else:
                horizon_end = t + int(round(x.lead_mean)) + review
                k = min(horizon_end, x.fold_end[t])
                arr = x.forecast if policy == "RS_forecast" else x.p90
                known = arr[t + 1:k + 1].sum()
                rate = arr[t + 1:k + 1].mean() if k > t else x.hist_mu * pol.OPEN_FRACTION
                target = known + max(0, horizon_end - k) * rate
                if policy == "RS_forecast":
                    target += ss
            order = max(0.0, target - position)
        order = float(np.ceil(order))
        if order > 0:
            pipeline.append((t + L, order))
            n_orders += 1
        rows.append((x.dates[t], dmd, sold, lost, on_hand, order, arrived))
    tr = pd.DataFrame(rows, columns=["date", "demand", "sold", "lost", "on_hand", "order", "arrived"])
    open_days = max(int(x.is_open.sum()), 1)
    holding = float((tr.on_hand * x.unit_cost * holding_rate / 365).sum())
    lost_margin = float(tr.lost.sum() * (x.price - x.unit_cost))
    return {
        "fill_rate": float(tr.sold.sum() / max(tr.demand.sum(), 1e-9)),
        "stockout_days_pct": float(((tr.lost > 0) & (x.is_open == 1)).sum() / open_days),
        "lost_units": float(tr.lost.sum()), "lost_sales_gbp": float(tr.lost.sum() * x.price),
        "avg_stock_value_gbp": float((tr.on_hand * x.unit_cost).mean()),
        "holding_cost_gbp": holding, "orders": n_orders, "ordering_cost_gbp": n_orders * order_cost,
        "lost_margin_gbp": lost_margin, "total_cost_gbp": holding + n_orders * order_cost + lost_margin,
        "trajectory": tr,
    }


def build_inputs(cfg, n_series: int = 300) -> tuple[pd.DataFrame, dict[tuple, SeriesInputs]]:
    art = cfg.artifacts_dir()
    inv = cfg["inventory"]
    origins = [pd.Timestamp(o) for o in cfg["forecast"]["backtest_origins"]]
    H = cfg["forecast"]["horizon_days"]
    start, end = origins[0] + pd.Timedelta(days=1), origins[-1] + pd.Timedelta(days=H)
    bt = pd.read_parquet(art / "forecast" / "backtest_predictions.parquet")
    daily = pd.read_parquet(art / "serving" / "daily_store_sku_recent")
    daily["sale_date"] = pd.to_datetime(daily.sale_date)
    master = pd.read_parquet(art / "inventory" / "inventory_master.parquet")
    # top series by revenue in the history window (the ones that matter most to a manager)
    hist = daily[(daily.sale_date <= origins[0]) & (daily.sale_date > origins[0] - pd.Timedelta(days=91))]
    top = (hist.groupby(KEYS).revenue.sum().reset_index().merge(bt[KEYS].drop_duplicates(), on=KEYS)
               .merge(master[KEYS], on=KEYS).nlargest(n_series, "revenue")[KEYS])
    hist_open = hist[hist.is_open == 1]
    hs = hist_open.groupby(KEYS).qty_demand.agg(["mean", "std"]).reset_index()
    per = daily[(daily.sale_date >= start) & (daily.sale_date <= end)].merge(top, on=KEYS)
    per = per.merge(bt[KEYS + ["sale_date", "lgbm_point", "lgbm_p90", "fold"]], on=KEYS + ["sale_date"], how="left")
    per = per.sort_values(KEYS + ["sale_date"])
    fold_end_date = {i + 1: o + pd.Timedelta(days=H) for i, o in enumerate(origins)}
    inputs = {}
    for key, g in per.groupby(KEYS):
        g = g.reset_index(drop=True)
        # which fold's forecast is 'current' on each day = fold whose origin < day <= origin+H
        fold_idx = np.searchsorted(np.array(origins, dtype="datetime64[ns]"), g.sale_date.values, side="left")
        fe_dates = [fold_end_date.get(i, end) for i in fold_idx]
        fe = np.searchsorted(g.sale_date.values, np.array(fe_dates, dtype="datetime64[ns]"), side="right") - 1
        m = master[(master.store_id == key[0]) & (master.stock_code == key[1])].iloc[0]
        h = hs[(hs.store_id == key[0]) & (hs.stock_code == key[1])]
        inputs[key] = SeriesInputs(
            dates=g.sale_date.values.astype("datetime64[D]"), is_open=g.is_open.values.astype(int),
            demand=g.qty_demand.values.astype(float), forecast=g.lgbm_point.fillna(0).values,
            p90=g.lgbm_p90.fillna(0).values, fold_end=fe, price=float(m.ref_price), unit_cost=float(m.unit_cost),
            lead_mean=float(m.lead_time_mean), lead_std=float(m.lead_time_std),
            hist_mu=float(h["mean"].iloc[0]) if len(h) else 0.0,
            hist_sigma=float(h["std"].fillna(0).iloc[0]) if len(h) else 0.0)
    per[KEYS + ["sale_date", "is_open", "qty_demand", "lgbm_point", "lgbm_p90", "fold", "category"]] \
        .to_parquet(art / "inventory" / "sim_inputs.parquet", index=False)
    return top, inputs


def scenario_arrays(x: SeriesInputs, scenario: str, inv: dict):
    n = len(x.dates)
    mult, shift = np.ones(n), np.zeros(n)
    sh = inv["shocks"]
    if scenario in ("promo_shock", "combined"):
        s = np.datetime64("2011-11-14")
        mult[(x.dates >= s) & (x.dates < s + np.timedelta64(sh["promo_days"], "D"))] = sh["promo_uplift"]
    if scenario in ("supplier_delay", "combined"):
        shift[(x.dates >= np.datetime64("2011-11-01")) & (x.dates <= np.datetime64("2011-11-21"))] = sh["supplier_delay_days"]
    return mult, shift


def run():
    cfg = load_config()
    inv = cfg["inventory"]
    top, inputs = build_inputs(cfg)
    rows = []
    for (store, sku), x in inputs.items():
        for scen in ["base", "promo_shock", "supplier_delay", "combined"]:
            mult, shift = scenario_arrays(x, scen, inv)
            for p in POLICIES:
                r = simulate_series(x, p, service_level=inv["service_level"], review=inv["review_period_days"],
                                    order_cost=inv["order_cost_gbp"], holding_rate=inv["holding_cost_rate_annual"],
                                    demand_mult=mult, lead_shift=shift, seed=zlib.crc32(sku.encode()) % 10_000)
                r.pop("trajectory")
                rows.append({"store_id": store, "stock_code": sku, "scenario": scen, "policy": p, **r})
    R = pd.DataFrame(rows)
    out = cfg.artifacts_dir() / "inventory"
    R.to_parquet(out / "policy_series_results.parquet", index=False)
    agg = R.groupby(["scenario", "policy"]).agg(
        series=("stock_code", "size"), fill_rate=("fill_rate", "mean"),
        stockout_days_pct=("stockout_days_pct", "mean"), lost_sales_gbp=("lost_sales_gbp", "sum"),
        avg_stock_value_gbp=("avg_stock_value_gbp", "sum"), holding_cost_gbp=("holding_cost_gbp", "sum"),
        orders=("orders", "sum"), total_cost_gbp=("total_cost_gbp", "sum")).reset_index()
    agg.to_csv(out / "policy_comparison.csv", index=False)
    print(agg.round(3).to_string(index=False))
    (out / "simulation_meta.json").write_text(json.dumps({
        "series_simulated": len(inputs), "period": "2011-10-15..2011-12-09",
        "demand": "OBSERVED", "stock/lead time/cost": "SIMULATED", "forecasts": "PREDICTED (backtest, no look-ahead)",
        "shocks": inv["shocks"]}, indent=2))


if __name__ == "__main__":
    run()
