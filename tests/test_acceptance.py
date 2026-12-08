"""Automated user-acceptance scenarios (see docs/requirements.md, AC-1 .. AC-8)."""
import json

import numpy as np
import pandas as pd

from conftest import ARTIFACTS, needs_artifacts

pytestmark = needs_artifacts


def rec():
    return pd.read_parquet(ARTIFACTS / "inventory" / "recommendations.parquet")


def test_ac1_every_active_series_has_a_14_day_forecast():
    fc = pd.read_parquet(ARTIFACTS / "forecast" / "operational_forecast.parquet")
    per = fc.groupby(["store_id", "stock_code"]).horizon_day.nunique()
    assert (per == 14).all()
    assert (fc.forecast >= 0).all() and (fc.p90 >= fc.forecast - 1e-9).all()


def test_ac2_closed_days_have_zero_forecast():
    fc = pd.read_parquet(ARTIFACTS / "forecast" / "operational_forecast.parquet")
    assert (fc.loc[fc.is_open == 0, "forecast"] == 0).all()


def test_ac3_order_now_means_reorder_point_reached_within_a_day():
    """ORDER NOW = inventory position is at/below the reorder point now, or will be within one day."""
    from retail.inventory.policy import OPEN_FRACTION
    r = rec()
    now = r[r.action == "ORDER NOW"]
    one_day = now.mu_d * OPEN_FRACTION
    assert ((now.on_hand + now.on_order) <= now.reorder_point + one_day + 1e-9).all()
    assert (now[now.mu_d > 0].order_qty > 0).all()


def test_ac4_risk_is_a_probability_and_14d_at_least_7d():
    r = rec()
    assert r.stockout_risk_7d.between(0, 1).all() and r.stockout_risk_14d.between(0, 1).all()
    assert (r.stockout_risk_14d >= r.stockout_risk_7d - 0.02).mean() > 0.97


def test_ac5_model_beats_best_baseline_on_14_day_totals():
    comp = pd.read_csv(ARTIFACTS / "forecast" / "model_comparison.csv").set_index("model")
    best_baseline = comp.loc[["naive", "seasonal_naive", "ma28"], "total14_wape"].min()
    assert comp.loc["lgbm_point", "total14_wape"] < best_baseline


def test_ac6_p90_band_is_calibrated():
    s = json.loads((ARTIFACTS / "forecast" / "backtest_summary.json").read_text())
    assert 0.85 <= s["p90_coverage"] <= 0.95


def test_ac7_forecast_policy_reduces_lost_sales_vs_static():
    pc = pd.read_csv(ARTIFACTS / "inventory" / "policy_comparison.csv")
    for scen, g in pc.groupby("scenario"):
        g = g.set_index("policy")
        assert g.loc["RS_forecast", "lost_sales_gbp"] < g.loc["RS_static", "lost_sales_gbp"], scen


def test_ac8_higher_service_level_never_lowers_safety_stock():
    from retail.config import load_config
    from retail.inventory.replenish import recommend
    cfg = load_config()
    m = pd.read_parquet(ARTIFACTS / "inventory" / "inventory_master.parquet").head(300)
    fc = pd.read_parquet(ARTIFACTS / "forecast" / "operational_forecast.parquet")
    fc = fc.merge(m[["store_id", "stock_code"]])
    err = pd.read_parquet(ARTIFACTS / "inventory" / "demand_uncertainty.parquet")
    today = pd.Timestamp(cfg["forecast"]["operational_origin"])
    a = recommend(m, fc, err, 0.90, 7, 0.25, today).set_index(["store_id", "stock_code"]).safety_stock
    b = recommend(m, fc, err, 0.99, 7, 0.25, today).set_index(["store_id", "stock_code"]).safety_stock
    assert (b >= a - 1e-9).all()
