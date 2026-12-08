"""Stock-risk scoring and reorder recommendations for 'today' (2011-12-09).

!! The dataset has NO inventory data. Stock on hand, lead times and costs are
!! SIMULATED with documented, seeded assumptions (config.inventory) and every such
!! column is labelled SIMULATED in outputs and in the dashboard.

Outputs: artifacts/inventory/inventory_master.parquet   (SIMULATED fields per series)
         artifacts/inventory/recommendations.parquet    (risk, ROP, order qty/date, costs)
         artifacts/inventory/summary.json

    python -m retail.inventory.replenish
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from ..config import load_config
from . import policy as pol

KEYS = ["store_id", "stock_code"]


def supplier_group(stock_code: str, groups: dict) -> str:
    """Deterministic supplier assignment by hashing the SKU (same SKU -> same supplier everywhere)."""
    u = int(hashlib.md5(stock_code.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for g, spec in groups.items():
        acc += spec["share"]
        if u <= acc:
            return g
    return list(groups)[-1]


def build_master(cfg, fc: pd.DataFrame, daily: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    inv = cfg["inventory"]
    series = fc[KEYS + ["category", "method"]].drop_duplicates(KEYS)
    recent = daily[(daily.sale_date > today - pd.Timedelta(days=90)) & (daily.qty > 0)]
    price = recent.groupby(KEYS).avg_price.median().rename("ref_price").reset_index()
    sku_price = daily[daily.qty > 0].groupby("stock_code").avg_price.median().rename("sku_price").reset_index()
    m = series.merge(price, on=KEYS, how="left").merge(sku_price, on="stock_code", how="left")
    m["ref_price"] = m.ref_price.fillna(m.sku_price).fillna(1.0).round(2)
    m["unit_cost"] = (m.ref_price * inv["unit_cost_ratio"]).round(3)
    groups = inv["supplier_groups"]
    m["supplier_group"] = [supplier_group(s, groups) for s in m.stock_code]
    m["lead_time_mean"] = m.supplier_group.map({g: v["lead_mean"] for g, v in groups.items()})
    m["lead_time_std"] = m.supplier_group.map({g: v["lead_std"] for g, v in groups.items()})
    return m.drop(columns="sku_price")


def simulate_on_hand(order_up_to: np.ndarray, seed: int) -> np.ndarray:
    """Seeded snapshot of stock on hand as a multiple of each series' order-up-to level S.

    Mix chosen to resemble a typical store: 20% under-stocked (0-0.5 S), 60% normal
    (0.5-1.3 S), 20% over-stocked (1.3-3 S). Rounded to whole units.
    """
    rng = np.random.default_rng(seed)
    n = len(order_up_to)
    u = rng.random(n)
    mult = np.where(u < 0.20, rng.uniform(0.0, 0.5, n),
           np.where(u < 0.80, rng.uniform(0.5, 1.3, n), rng.uniform(1.3, 3.0, n)))
    return np.round(mult * np.asarray(order_up_to)).astype(int)


def recommend(m: pd.DataFrame, fc: pd.DataFrame, err: pd.DataFrame, service_level: float, review: int,
              holding_rate: float, today: pd.Timestamp, lead_shift: float = 0.0, demand_mult: float = 1.0) -> pd.DataFrame:
    """Vectorised recommendation for all series. lead_shift / demand_mult support what-if analysis."""
    f = fc.copy()
    f["forecast"] *= demand_mult
    f["p90"] *= demand_mult
    agg = f.groupby(KEYS).apply(lambda g: pd.Series({
        "mu_d": g.loc[g.is_open == 1, "forecast"].mean(),
        "fc_7d": g.loc[g.horizon_day <= 7, "forecast"].sum(),
        "fc_14d": g.forecast.sum(),
        "p90_14d": g.p90.sum(),
        "open_7d": int(g.loc[g.horizon_day <= 7, "is_open"].sum()),
        "open_14d": int(g.is_open.sum()),
    }), include_groups=False).reset_index()
    r = m.merge(agg, on=KEYS, how="left").merge(err, on=KEYS, how="left")
    r["sigma_d"] = r.sigma_d.fillna(r.mu_d.fillna(0)).clip(lower=0.1) * demand_mult ** 0.5
    z = pol.z_value(service_level)
    L = r.lead_time_mean + lead_shift
    r["safety_stock"] = pol.safety_stock(z, r.mu_d, r.sigma_d, L, r.lead_time_std).round(1)
    r["reorder_point"] = pol.reorder_point(r.mu_d, L, r.safety_stock).round(1)
    r["order_up_to"] = pol.order_up_to(r.mu_d, L, review, r.safety_stock).round(1)
    pos = r.on_hand + r.on_order
    r["days_of_supply"] = pol.days_of_supply(r.on_hand, r.mu_d).round(1)
    for h in (7, 14):
        sig = r.sigma_d * np.sqrt(r[f"open_{h}d"].clip(lower=1))
        r[f"stockout_risk_{h}d"] = pol.stockout_probability(r.on_hand, r[f"fc_{h}d"], sig).round(3)
    sig14 = r.sigma_d * np.sqrt(r.open_14d.clip(lower=1))
    r["exp_short_units_14d"] = pol.expected_shortage(r.on_hand, r.fc_14d, sig14).round(1)
    r["est_lost_sales_gbp_14d"] = (r.exp_short_units_14d * r.ref_price).round(2)
    # Excess = stock beyond the order-up-to level PLUS 30 days of extra cover (clearly not needed soon)
    r["excess_units"] = np.maximum(0, r.on_hand - (r.order_up_to + r.mu_d * 30 * pol.OPEN_FRACTION)).round(0)
    r["excess_value_gbp"] = (r.excess_units * r.unit_cost).round(2)
    r["excess_holding_cost_gbp_month"] = (r.excess_value_gbp * holding_rate / 12).round(2)
    # When does the inventory position reach the reorder point?
    daily_use = (r.mu_d * pol.OPEN_FRACTION).replace(0, np.nan)
    days_to_rop = ((pos - r.reorder_point) / daily_use).fillna(np.inf)
    r["reorder_in_days"] = np.where(pos <= r.reorder_point, 0, np.floor(days_to_rop)).astype(float)
    r["order_qty"] = pol.ceil_int(r.order_up_to - np.minimum(pos, r.reorder_point))
    r.loc[r.mu_d <= 0, "order_qty"] = 0
    r["reorder_date"] = [today + pd.Timedelta(days=int(d)) if np.isfinite(d) and d <= 60 else pd.NaT
                         for d in r.reorder_in_days.to_numpy()]
    r["expected_arrival"] = r.reorder_date + pd.to_timedelta(L.round(), unit="D")
    must = r.order_qty > 0
    r["action"] = np.where(must & (r.reorder_in_days == 0), "ORDER NOW",
                  np.where(must & (r.reorder_in_days <= 7), "Order this week",
                  np.where(r.excess_units > 0, "Overstocked - hold", "OK")))
    r["risk_band_14d"] = pol.risk_band(r.stockout_risk_14d)
    r["order_value_gbp"] = (np.where(r.action.isin(["ORDER NOW", "Order this week"]), r.order_qty, 0)
                            * r.unit_cost).round(2)
    r["priority_score"] = (r.stockout_risk_14d * (r.est_lost_sales_gbp_14d + 1)).round(3)
    return r


def run():
    cfg = load_config()
    inv, fcfg = cfg["inventory"], cfg["forecast"]
    today = pd.Timestamp(fcfg["operational_origin"])
    art = cfg.artifacts_dir()
    out = art / "inventory"
    out.mkdir(parents=True, exist_ok=True)

    fc = pd.read_parquet(art / "forecast" / "operational_forecast.parquet")
    daily = pd.read_parquet(art / "serving" / "daily_store_sku_recent")
    daily["sale_date"] = pd.to_datetime(daily.sale_date)
    m = build_master(cfg, fc, daily, today)

    # demand uncertainty: backtest forecast-error std (modelled) or recent demand std (fallbacks)
    ses = pd.read_parquet(art / "forecast" / "series_error_stats.parquet")[KEYS + ["err_std_daily"]]
    hist = daily[(daily.is_open == 1) & (daily.sale_date > today - pd.Timedelta(days=60))]
    sd = hist.groupby(KEYS).qty_demand.std().rename("sd_recent").reset_index()
    err = sd.merge(ses, on=KEYS, how="outer")
    err["sigma_d"] = err.err_std_daily.fillna(err.sd_recent)
    err = err[KEYS + ["sigma_d"]]
    err.to_parquet(out / "demand_uncertainty.parquet", index=False)

    # 1st pass with empty stock gives each series' order-up-to level S; stock is then simulated around S
    m["on_hand"], m["on_order"] = 0, 0
    pre = recommend(m, fc, err, inv["service_level"], inv["review_period_days"],
                    inv["holding_cost_rate_annual"], today)
    m["on_hand"] = simulate_on_hand(pre["order_up_to"].values, cfg["project"]["random_seed"])
    m["inventory_label"] = "SIMULATED"
    m.to_parquet(out / "inventory_master.parquet", index=False)
    rec = recommend(m, fc, err, inv["service_level"], inv["review_period_days"],
                    inv["holding_cost_rate_annual"], today)
    rec.to_parquet(out / "recommendations.parquet", index=False)
    summary = {
        "as_of": str(today.date()), "series": int(len(rec)), "service_level": inv["service_level"],
        "stock_risk_rate_7d": round(float((rec.stockout_risk_7d >= 0.5).mean()), 4),
        "stock_risk_rate_14d": round(float((rec.stockout_risk_14d >= 0.5).mean()), 4),
        "orders_now": int((rec.action == "ORDER NOW").sum()),
        "orders_this_week": int((rec.action == "Order this week").sum()),
        "overstocked_series": int((rec.excess_units > 0).sum()),
        "est_lost_sales_gbp_14d": round(float(rec.est_lost_sales_gbp_14d.sum()), 2),
        "excess_stock_value_gbp": round(float(rec.excess_value_gbp.sum()), 2),
        "excess_holding_cost_gbp_month": round(float(rec.excess_holding_cost_gbp_month.sum()), 2),
        "median_days_of_supply": round(float(rec.days_of_supply.replace(np.inf, np.nan).median()), 1),
        "label": "Inventory figures are SIMULATED; forecasts are PREDICTED; sales history is OBSERVED.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
