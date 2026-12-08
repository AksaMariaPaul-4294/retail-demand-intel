"""Metrics, leakage-safe splits, baselines and the global model."""
import numpy as np
import pandas as pd
import pytest

from retail.forecasting.common import FEATURES, baseline_forecasts, bias, coverage, smape, split, wape
from retail.forecasting.models import GlobalForecaster


def test_wape_and_bias():
    assert wape([10, 0, 10], [10, 0, 10]) == 0
    assert wape([10, 10], [0, 0]) == 1
    assert bias([10, 10], [12, 12]) == pytest.approx(0.2)       # over-forecast is positive
    assert bias([10, 10], [8, 8]) == pytest.approx(-0.2)


def test_smape_zero_zero_is_perfect():
    assert smape([0, 0], [0, 0]) == 0
    assert smape([0], [1]) == pytest.approx(200)


def test_coverage():
    assert coverage([1, 2, 3, 4], [2, 2, 2, 5]) == 0.75


def _frame(n_days=200, series=3, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2011-01-01", periods=n_days)
    rows = []
    for s in range(series):
        for d in dates:
            rows.append({"store_id": "UK", "stock_code": f"S{s}", "sale_date": d, "category": "Other",
                         "is_open": int(d.dayofweek != 5), "is_future": 0,
                         "qty_demand": int(rng.poisson(5 + 3 * (d.dayofweek == 3))) * int(d.dayofweek != 5)})
    df = pd.DataFrame(rows)
    for f in FEATURES:
        if f not in df:
            df[f] = rng.normal(size=len(df))
    df["dow"] = df.sale_date.dt.dayofweek
    for c in ["store_id", "category"]:
        df[c] = df[c].astype("category")
    return df


def test_split_has_no_overlap():
    df = _frame()
    tr, te = split(df, "2011-06-01", 14, 90)
    assert tr.sale_date.max() <= pd.Timestamp("2011-06-01") < te.sale_date.min()
    assert te.sale_date.max() <= pd.Timestamp("2011-06-15")
    assert (tr.is_open == 1).all() and (te.is_open == 1).all()


def test_seasonal_naive_uses_last_week_before_origin():
    df = _frame()
    origin = "2011-06-01"
    _, te = split(df, origin, 14, 90)
    b = baseline_forecasts(df, te, origin)
    s0 = df[df.stock_code == "S0"].set_index("sale_date").qty_demand
    for d in [pd.Timestamp("2011-06-02"), pd.Timestamp("2011-06-12")]:
        k = int(np.ceil((d - pd.Timestamp(origin)).days / 7))
        expected = s0[d - pd.Timedelta(days=7 * k)]
        got = b[(b.stock_code == "S0") & (b.sale_date == d)].seasonal_naive.iloc[0]
        assert got == expected
        assert d - pd.Timedelta(days=7 * k) <= pd.Timestamp(origin)     # never peeks past the origin


def test_global_model_outputs_are_sane():
    df = _frame(series=4)
    tr, te = split(df, "2011-06-01", 14, 120)
    te = pd.concat([te, df[(df.sale_date == "2011-06-04")]])          # include a closed Saturday
    m = GlobalForecaster({"n_estimators": 30, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 5,
                          "subsample": 1.0, "colsample_bytree": 1.0}).fit(tr)
    p = m.predict(te)
    assert (p >= 0).all().all()
    assert (p["p90"] >= p["p50"]).all()                                 # quantiles never cross
    assert (p.loc[te.is_open.values == 0] == 0).all().all()             # closed day -> zero demand
    assert set(m.feature_importance().feature) == set(FEATURES)
