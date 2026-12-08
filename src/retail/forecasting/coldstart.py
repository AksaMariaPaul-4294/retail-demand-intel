"""Cold-start rule for new SKUs (no sales history in a store) and its evaluation.

Rule ("launch prior"): a new SKU's expected daily demand in its first 14 open days =
the MEAN first-14-open-day average demand of SKUs of the SAME CATEGORY launched in
the SAME STORE during the previous 365 days. Falls back to the store-wide median, then
to the global median. As history accumulates (>= 30 sale days) the SKU moves to the
global LightGBM model.

Evaluation: every SKU-store launched between cutoff and the last backtest origin is
forecast with priors computed ONLY from launches completed before cutoff.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import wape, bias


def launch_curves(daily: pd.DataFrame, days: int = 14) -> pd.DataFrame:
    """Average demand per open day over the first `days` open days of each series."""
    # only true launches: series whose first sale lies inside the loaded window
    d = daily[(daily.is_open == 1) & (daily.first_sale >= daily.sale_date.min())]
    d = d.sort_values(["store_id", "stock_code", "sale_date"])
    d = d.assign(k=d.groupby(["store_id", "stock_code"]).cumcount())
    first = d[d.k < days]
    g = first.groupby(["store_id", "stock_code", "category"]).agg(
        launch_date=("first_sale", "first"), launch_avg=("qty_demand", "mean"),
        n=("qty_demand", "size"), launch_end=("sale_date", "max")).reset_index()
    return g[g.n == days]


def priors_from(curves: pd.DataFrame, as_of: pd.Timestamp, window_days: int = 365, stat: str = "mean") -> dict:
    """MEAN is the default: it is (near) unbiased for total launch volume, which is what an
    initial stock order needs. MEDIAN has lower per-SKU error but under-forecasts heavily
    (most launches sell little, a few sell a lot) - both are reported in the evaluation."""
    c = curves[(curves.launch_end <= as_of) & (curves.launch_date > as_of - pd.Timedelta(days=window_days))]
    return {"cat_store": c.groupby(["store_id", "category"]).launch_avg.agg(stat).to_dict(),
            "store": c.groupby("store_id").launch_avg.agg(stat).to_dict(),
            "global": float(c.launch_avg.agg(stat)) if len(c) else 0.0, "n_launches": int(len(c))}


def prior_for(priors: dict, store: str, category: str) -> float:
    return priors["cat_store"].get((store, category), priors["store"].get(store, priors["global"]))


def evaluate_cold_start(cfg, cutoff: str = "2011-07-01") -> dict:
    daily = pd.read_parquet(cfg.artifacts_dir() / "serving" / "daily_store_sku_recent")
    daily["sale_date"] = pd.to_datetime(daily.sale_date)
    daily["first_sale"] = pd.to_datetime(daily.first_sale)
    curves = launch_curves(daily)
    cut = pd.Timestamp(cutoff)
    last_origin = pd.Timestamp(cfg["forecast"]["backtest_origins"][-1])
    test = curves[(curves.launch_date > cut) & (curves.launch_end <= last_origin)].copy()
    y = test.launch_avg.values
    res = {"rule": "category x store launch prior (first 14 open days), launches in prior 365 days",
           "chosen_statistic": "mean", "evaluated_new_series": int(len(test))}
    for stat in ("mean", "median"):
        pri = priors_from(curves, cut, stat=stat)
        p = [prior_for(pri, s, c) for s, c in zip(test.store_id, test.category)]
        res[f"{stat}_prior_wape"] = round(wape(y, p), 4)
        res[f"{stat}_prior_bias"] = round(bias(y, p), 4)
        res["priors_built_from_launches"] = pri["n_launches"]
    res["zero_forecast_wape"] = 1.0
    return res

if __name__ == "__main__":
    from ..config import load_config
    print(evaluate_cold_start(load_config()))
