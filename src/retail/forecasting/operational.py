"""Operational ('today') forecast: next 14 days for every ACTIVE store-SKU series.

today = config.forecast.operational_origin (last date in the data, 2011-12-09).
Method per series (column `method`):
    lgbm         : >= 30 sale days of history -> global LightGBM (point, P50, P90)
    ma28_sparse  : older but sparse series    -> 28-open-day moving average (best baseline)
    launch_prior : launched < 30 days ago     -> category x store launch prior (cold start)
Active = sold at least once in the last 90 days.

Outputs: artifacts/forecast/operational_forecast.parquet  (series x day)
         artifacts/forecast/forecast_drivers.parquet      (TreeSHAP contribution per series x feature)

    python -m retail.forecasting.operational
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import load_config
from .coldstart import launch_curves, prior_for, priors_from
from .common import FEATURES, KEYS, load_features
from .models import GlobalForecaster


def run():
    cfg = load_config()
    fc = cfg["forecast"]
    H, today = fc["horizon_days"], pd.Timestamp(fc["operational_origin"])
    out = cfg.artifacts_dir() / "forecast"
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- LightGBM for modelled series ----------------
    df = load_features(cfg)
    train = df[(df.sale_date <= today) & (df.sale_date > today - pd.Timedelta(days=fc["train_lookback_days"]))
               & (df.is_open == 1) & (df.is_future == 0)]
    fut = df[df.is_future == 1].copy()
    model = GlobalForecaster(fc["lightgbm"], cfg["project"]["random_seed"]).fit(train)
    p = model.predict(fut)
    fut["forecast"], fut["p50"], fut["p90"] = p["point"].values, p["p50"].values, p["p90"].values
    fut["method"] = "lgbm"
    lgbm_fc = fut[KEYS + ["sale_date", "is_open", "category", "forecast", "p50", "p90", "method"]].copy()
    for c in ["store_id", "category"]:
        lgbm_fc[c] = lgbm_fc[c].astype(str)

    # TreeSHAP drivers, summed over the 14-day horizon per series
    contrib = model.models["point"].predict(fut[FEATURES], pred_contrib=True)
    C = pd.DataFrame(contrib[:, :-1], columns=FEATURES)
    C[KEYS] = fut[KEYS].astype(str).values
    drivers = C.groupby(KEYS).sum().reset_index().melt(id_vars=KEYS, var_name="feature", value_name="contribution")
    drivers.to_parquet(out / "forecast_drivers.parquet", index=False)

    # ---------------- fallbacks for the other active series ----------------
    daily = pd.read_parquet(cfg.artifacts_dir() / "serving" / "daily_store_sku_recent")
    daily["sale_date"] = pd.to_datetime(daily.sale_date)
    daily["first_sale"] = pd.to_datetime(daily.first_sale)
    recent = daily[daily.sale_date > today - pd.Timedelta(days=90)]
    active = recent[recent.qty_demand > 0][KEYS + ["category"]].drop_duplicates()
    modelled = lgbm_fc[KEYS].drop_duplicates()
    other = active.merge(modelled, on=KEYS, how="left", indicator=True)
    other = other[other["_merge"] == "left_only"].drop(columns="_merge")
    first = daily.groupby(KEYS).first_sale.first().reset_index()
    other = other.merge(first, on=KEYS, how="left")
    other["age_days"] = (today - other.first_sale).dt.days

    open_hist = daily[(daily.is_open == 1) & (daily.sale_date <= today)].sort_values("sale_date")
    ma28 = open_hist.groupby(KEYS).qty_demand.apply(lambda s: s.tail(28).mean()).rename("ma28").reset_index()
    sd28 = open_hist.groupby(KEYS).qty_demand.apply(lambda s: s.tail(28).std()).rename("sd28").reset_index()
    other = other.merge(ma28, on=KEYS, how="left").merge(sd28, on=KEYS, how="left")
    pri = priors_from(launch_curves(daily), today, stat="mean")
    other["prior"] = [prior_for(pri, s, c) for s, c in zip(other.store_id, other.category)]
    other["method"] = np.where(other.age_days < 30, "launch_prior", "ma28_sparse")
    other["rate"] = np.where(other.method == "launch_prior", other.prior, other.ma28.fillna(0))

    cal = fut[["sale_date", "is_open"]].drop_duplicates()
    fb = other.merge(cal, how="cross")
    fb["forecast"] = fb.rate * fb.is_open
    fb["p50"] = fb.forecast
    # simple upper band for fallbacks: rate + 1.28 * daily sd (Normal 90%), sparse-safe
    fb["p90"] = (fb.rate + 1.28 * fb.sd28.fillna(fb.rate)) * fb.is_open
    fb = fb[KEYS + ["sale_date", "is_open", "category", "forecast", "p50", "p90", "method"]]

    allfc = pd.concat([lgbm_fc, fb], ignore_index=True)
    allfc["origin"] = today
    allfc["horizon_day"] = (allfc.sale_date - today).dt.days
    allfc["label"] = "PREDICTED"
    allfc.to_parquet(out / "operational_forecast.parquet", index=False)
    print(allfc.groupby("method").agg(series=("stock_code", lambda s: s.nunique()),
                                      units_14d=("forecast", "sum")).round(0))


if __name__ == "__main__":
    run()
