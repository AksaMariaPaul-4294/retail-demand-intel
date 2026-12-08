"""Shared forecasting utilities: data loading, time-based splits, metrics, baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config

TARGET = "qty_demand"
KEYS = ["store_id", "stock_code"]
NUMERIC_FEATURES = [
    "lag_14", "lag_21", "lag_28", "lag_35", "lag_42", "lag_364",
    "roll_mean_7", "roll_mean_28", "roll_mean_91", "roll_std_28", "roll_max_28",
    "nonzero_frac_28", "price_ref_28", "series_age_days",
    "dow", "month", "week_of_year", "day_of_month", "days_to_xmas", "is_holiday",
]
CATEGORICAL_FEATURES = ["store_id", "category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_features(cfg: Config) -> pd.DataFrame:
    df = pd.read_parquet(cfg.artifacts_dir() / "features")
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype("category")
    return df.sort_values(KEYS + ["sale_date"]).reset_index(drop=True)


def split(df: pd.DataFrame, origin: str, horizon: int, lookback: int):
    """Time-based split around a forecast origin (no shuffling, no future rows in train).

    train: open days in (origin - lookback, origin]
    test : open days in (origin, origin + horizon]
    """
    o = pd.Timestamp(origin)
    tr = df[(df.sale_date <= o) & (df.sale_date > o - pd.Timedelta(days=lookback))
            & (df.is_open == 1) & (df.is_future == 0)]
    te = df[(df.sale_date > o) & (df.sale_date <= o + pd.Timedelta(days=horizon)) & (df.is_open == 1)]
    assert tr.sale_date.max() <= o < te.sale_date.min(), "leakage: train overlaps test"
    return tr, te


# ------------------------------- metrics -----------------------------------
def wape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(y.sum(), 1e-9))


def smape(y, yhat) -> float:
    """Symmetric MAPE in %, with 0/0 counted as a perfect forecast (common for intermittent demand)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    den = np.abs(y) + np.abs(yhat)
    r = np.where(den == 0, 0.0, 2 * np.abs(y - yhat) / np.where(den == 0, 1, den))
    return float(100 * r.mean())


def bias(y, yhat) -> float:
    """(forecast - actual) / actual. Positive = over-forecasting (excess stock risk)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float((yhat - y).sum() / max(y.sum(), 1e-9))


def coverage(y, upper) -> float:
    return float((np.asarray(y) <= np.asarray(upper)).mean())


def metric_row(y, yhat) -> dict:
    return {"wape": wape(y, yhat), "smape": smape(y, yhat), "bias": bias(y, yhat),
            "mae": float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))}


# ------------------------------- baselines ---------------------------------
def baseline_forecasts(hist: pd.DataFrame, test: pd.DataFrame, origin: str) -> pd.DataFrame:
    """Naive, seasonal-naive and 28-day moving average, using ONLY history <= origin.

    naive          : demand on the last open day at/before the origin
    seasonal_naive : demand on the same weekday in the last week before the origin
                     (t - 7k, smallest k with t - 7k <= origin)
    ma28           : mean demand over the last 28 open days before the origin
    """
    o = pd.Timestamp(origin)
    h = hist[(hist.sale_date <= o) & (hist.is_future == 0)]
    h_open = h[h.is_open == 1]
    last = h_open.sort_values("sale_date").groupby(KEYS, observed=True)[TARGET].last().rename("naive")
    ma = (h_open.sort_values("sale_date").groupby(KEYS, observed=True)[TARGET]
          .apply(lambda s: s.tail(28).mean()).rename("ma28"))
    out = test[KEYS + ["sale_date"]].copy()
    k = np.ceil((out.sale_date - o).dt.days / 7).astype(int)
    out["ref_date"] = out.sale_date - pd.to_timedelta(7 * k, unit="D")
    ref = h[KEYS + ["sale_date", TARGET]].rename(columns={"sale_date": "ref_date", TARGET: "seasonal_naive"})
    out = out.merge(ref, on=KEYS + ["ref_date"], how="left")
    out = out.merge(last.reset_index(), on=KEYS, how="left").merge(ma.reset_index(), on=KEYS, how="left")
    return out.drop(columns="ref_date").fillna({"seasonal_naive": 0, "naive": 0, "ma28": 0})
